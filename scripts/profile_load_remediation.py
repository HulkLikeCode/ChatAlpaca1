"""Produce credential-free, repeatable page-load and gap-refresh evidence.

Pass a repository checkout path to compare another commit:
    python scripts/profile_load_remediation.py /path/to/checkout
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from contextlib import nullcontext
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import Session


def main() -> None:
    repository_root = (
        Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).parents[1]
    )
    sys.path.insert(0, str(repository_root))
    with tempfile.TemporaryDirectory(prefix="chat-alpaca-profile-") as temp_dir:
        os.environ["DATABASE_URL"] = f"sqlite:///{temp_dir}/profile.db"
        os.environ.pop("ALPACA_API_KEY", None)
        os.environ.pop("ALPACA_SECRET_KEY", None)

        import streamlit_app as dashboard
        from chat_alpaca.bootstrap import initialize_application
        from chat_alpaca.historical_data import (
            BarValue,
            HistoricalDataService,
            HistoricalRequest,
            ProviderDataset,
            SqlHistoricalDataRepository,
        )
        from chat_alpaca.market_calendar import market_session_index
        from chat_alpaca.models import Base, HoldingLot, Portfolio, PortfolioTransaction

        started = time.perf_counter()
        initialize_application()
        initialization_seconds = time.perf_counter() - started

        portfolio = Portfolio(id=100, name="Profile", cash=Decimal("1000"))
        portfolio.holdings = [
            HoldingLot(
                symbol=symbol,
                shares=Decimal("1"),
                acquired_on=acquired,
                cost_basis=Decimal("100"),
            )
            for symbol, acquired in (
                ("AAPL", date(2018, 1, 2)),
                ("CAVA", date(2023, 6, 15)),
                ("CRML", date(2024, 4, 1)),
            )
        ]
        portfolio.transactions = [
            PortfolioTransaction(
                id=index,
                transaction_date=lot.acquired_on,
                kind="opening_position",
                action="Opening Position",
                symbol=lot.symbol,
                quantity=Decimal("1"),
                price=Decimal("100"),
                cash_delta=Decimal("0"),
                source="profile",
            )
            for index, lot in enumerate(portfolio.holdings, 1)
        ]

        acquisitions: list[dict[str, object]] = []

        def simulated_acquisition(request):
            symbol_days = sum(
                (window.end - window.start).days + 1
                for window in getattr(request, "symbol_windows", ())
            ) or len(request.symbols) * ((request.end - request.start).days + 1)
            time.sleep(symbol_days * 0.00001)
            acquisitions.append(
                {
                    "symbols": len(request.symbols),
                    "start": request.start.isoformat(),
                    "end": request.end.isoformat(),
                    "symbol_days": symbol_days,
                }
            )
            frame = pd.DataFrame(
                {symbol: [100.0] for symbol in request.symbols},
                index=pd.to_datetime([request.end]),
            )
            return frame, None

        dashboard._historical_data_with_cache_fallback = simulated_acquisition
        dashboard.st.markdown = lambda *_args, **_kwargs: None
        header_started = time.perf_counter()
        closes, _ = dashboard.get_prices(
            [portfolio],
            date(2018, 1, 2),
            date.today(),
        )
        context = dashboard.build_portfolio_calculation_context(
            [portfolio],
            closes,
            include_reconstruction=False,
        )
        dashboard.render_master_valuation_summary([portfolio], closes, context)
        master_ready_seconds = time.perf_counter() - header_started

        dashboard.st.expander = lambda *_args, **_kwargs: nullcontext()
        dashboard.st.caption = lambda *_args, **_kwargs: None
        dashboard.st.dataframe = lambda *_args, **_kwargs: None
        dashboard.st.markdown = lambda *_args, **_kwargs: None
        tab_started = time.perf_counter()
        dashboard.render_architecture()
        architecture_tab_seconds = time.perf_counter() - tab_started

        engine = create_engine("sqlite://")
        Base.metadata.create_all(engine)
        provider = SimpleNamespace(name="profile", requests=[], fetch_seconds=0.0)

        def fetch(request):
            provider.requests.append(request)
            fetch_started = time.perf_counter()
            time.sleep(0.01)
            provider.fetch_seconds += time.perf_counter() - fetch_started
            return ProviderDataset(
                provider="profile",
                source="profile_empty_gap",
                feed="iex",
                timeframe="1Day",
                adjustment=request.adjustment,
                retrieved_at=datetime.now(timezone.utc),
                bars=(),
                request_metadata={},
            )

        provider.fetch = fetch
        request_start = date(2024, 1, 2)
        request_end = date(2024, 3, 29)
        sessions = tuple(
            timestamp.date()
            for timestamp in market_session_index(
                request_start,
                request_end,
                completed_only=False,
            )
        )
        gaps = {
            "AAPL": {date(2024, 1, 16)},
            "CAVA": {date(2024, 2, 15)},
            "CRML": {date(2024, 3, 15)},
        }

        def bar(symbol: str, day: date) -> BarValue:
            value = Decimal("100")
            return BarValue(symbol, day, value, value, value, value)

        with Session(engine) as session:
            repository = SqlHistoricalDataRepository(session)
            repository.persist(
                ProviderDataset(
                    provider="profile",
                    source="profile_cached",
                    feed="iex",
                    timeframe="1Day",
                    adjustment=HistoricalRequest(
                        ("AAPL",), request_start, request_end
                    ).adjustment,
                    retrieved_at=datetime.now(timezone.utc),
                    bars=tuple(
                        bar(symbol, day)
                        for symbol in gaps
                        for day in sessions
                        if day not in gaps[symbol]
                    ),
                    request_metadata={},
                )
            )
            request = HistoricalRequest(tuple(gaps), request_start, request_end)
            query_started = time.perf_counter()
            repository.coverage(request)
            repository_query_seconds = time.perf_counter() - query_started
            service = HistoricalDataService(repository, provider)
            refresh_started = time.perf_counter()
            service.get(request)
            service.get(request)
            repeated_refresh_seconds = time.perf_counter() - refresh_started

        print(
            json.dumps(
                {
                    "repository": str(repository_root),
                    "application_initialization_seconds": round(
                        initialization_seconds, 6
                    ),
                    "master_ready_seconds": round(master_ready_seconds, 6),
                    "master_acquisitions": acquisitions,
                    "historical_repository_query_seconds": round(
                        repository_query_seconds, 6
                    ),
                    "repeated_gap_refresh_seconds": round(
                        repeated_refresh_seconds, 6
                    ),
                    "provider_requests": len(provider.requests),
                    "provider_fetch_seconds": round(provider.fetch_seconds, 6),
                    "missing_fetch_attempts": [
                        {
                            "symbols": len(item.symbols),
                            "start": item.start.isoformat(),
                            "end": item.end.isoformat(),
                        }
                        for item in provider.requests
                    ],
                    "architecture_tab_seconds": round(architecture_tab_seconds, 6),
                    "manage_trade_architecture_deep_history": (
                        {
                            page: dashboard.page_requires_deep_history(page)
                            for page in ("Manage", "Trade", "Architecture")
                        }
                        if hasattr(dashboard, "page_requires_deep_history")
                        else {
                            "Manage": True,
                            "Trade": True,
                            "Architecture": True,
                        }
                    ),
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
