"""Produce credential-free, repeatable page-load and gap-refresh evidence.

Pass a repository checkout path to compare another commit:
    python scripts/profile_load_remediation.py /path/to/checkout

The `--at-scale` flag (default: on) additionally builds a documented-ceiling
fixture (20 portfolios, ~400 held symbols at a 6:1 stock:ETF ratio, lots and
transactions from 2018 to present) and measures reconstruction scaling,
per-page render cost, database query behavior, and Alpaca call efficiency at
that scale. Pass `--no-at-scale` to reproduce only the original one-portfolio
fixture measurements.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from contextlib import nullcontext
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, event, insert
from sqlalchemy.orm import Session

STOCK_SYMBOL_COUNT = 343
ETF_SYMBOL_COUNT = 57
AT_SCALE_PORTFOLIO_COUNT = 20
AT_SCALE_SYMBOLS_PER_PORTFOLIO = (STOCK_SYMBOL_COUNT + ETF_SYMBOL_COUNT) // AT_SCALE_PORTFOLIO_COUNT
FIXTURE_START = date(2018, 1, 2)
PAGE_RENDER_PORTFOLIO_COUNT = 4


def _at_scale_symbols() -> list[str]:
    """~400 symbols at roughly a 6:1 stock:ETF ratio, matching the documented ceiling."""
    stocks = [f"STK{index:04d}" for index in range(1, STOCK_SYMBOL_COUNT + 1)]
    etfs = [f"ETF{index:03d}" for index in range(1, ETF_SYMBOL_COUNT + 1)]
    return stocks + etfs


def _at_scale_portfolios(symbols: list[str], portfolio_count: int, base_id: int):
    """Build in-memory portfolios with lots and transactions from 2018 to present.

    Each portfolio holds a disjoint slice of symbols at the target ratio. Each held
    symbol gets two lots (an opening position and a follow-on buy) plus six dividend
    events and two interest/fee events, giving a transaction count a realistic
    multiple of the holding count (about 5.5x here).
    """
    from chat_alpaca.models import HoldingLot, Portfolio, PortfolioTransaction

    today = date.today()
    per_portfolio = len(symbols) // portfolio_count
    portfolios = []
    transaction_id = 1
    for index in range(portfolio_count):
        slice_symbols = symbols[index * per_portfolio : (index + 1) * per_portfolio]
        portfolio = Portfolio(
            id=base_id + index,
            name=f"AtScale{index}",
            cash=Decimal("5000"),
            account_type="unknown",
        )
        holdings = []
        transactions = []
        for symbol in slice_symbols:
            opened = FIXTURE_START + timedelta(days=30)
            followed_on = FIXTURE_START + timedelta(days=200)
            for acquired, shares in ((opened, Decimal("10")), (followed_on, Decimal("5"))):
                if acquired > today:
                    continue
                holdings.append(
                    HoldingLot(
                        symbol=symbol,
                        shares=shares,
                        acquired_on=acquired,
                        cost_basis=Decimal("100"),
                    )
                )
                kind = "opening_position" if acquired == opened else "buy"
                transactions.append(
                    PortfolioTransaction(
                        id=transaction_id,
                        transaction_date=acquired,
                        kind=kind,
                        action=kind.replace("_", " ").title(),
                        symbol=symbol,
                        quantity=shares,
                        price=Decimal("100"),
                        cash_delta=Decimal("0") if kind == "opening_position" else Decimal("-500"),
                        source="profile",
                    )
                )
                transaction_id += 1
            for period in range(6):
                event_date = opened + timedelta(days=200 * (period + 1))
                if event_date > today:
                    break
                transactions.append(
                    PortfolioTransaction(
                        id=transaction_id,
                        transaction_date=event_date,
                        kind="dividend",
                        action="Dividend",
                        symbol=symbol,
                        quantity=None,
                        price=None,
                        cash_delta=Decimal("5"),
                        source="profile",
                    )
                )
                transaction_id += 1
            for kind, cash_delta in (("interest", Decimal("2")), ("fee", Decimal("-1"))):
                event_date = opened + timedelta(days=400)
                if event_date > today:
                    continue
                transactions.append(
                    PortfolioTransaction(
                        id=transaction_id,
                        transaction_date=event_date,
                        kind=kind,
                        action=kind.title(),
                        symbol=symbol if kind == "fee" else None,
                        quantity=None,
                        price=None,
                        cash_delta=cash_delta,
                        source="profile",
                    )
                )
                transaction_id += 1
        portfolio.holdings = holdings
        portfolio.transactions = transactions
        portfolios.append(portfolio)
    return portfolios


def _synthetic_price_frame(symbols: list[str], start: date, end: date, *, seed: int = 7):
    """A dense, gap-free daily-close frame for CPU-cost profiling, not I/O profiling."""
    index = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    walk = 100 + np.cumsum(rng.normal(0, 0.5, size=(len(index), len(symbols))), axis=0)
    frame = pd.DataFrame(np.clip(walk, 1.0, None), index=index, columns=symbols)
    frame.attrs["warnings"] = ()
    return frame


def _measure_reconstruction_scaling(
    all_portfolios, symbols_per_portfolio: int, closes: pd.DataFrame
) -> list[dict[str, object]]:
    from chat_alpaca.historical_data import (
        PORTFOLIO_ACCOUNTING_ADJUSTMENT,
        HistoricalCoverageResult,
    )
    from chat_alpaca.reconstruction import ReconstructionRequest, reconstruct_from_coverage

    start = closes.index.min().date()
    end = closes.index.max().date()
    coverage = HistoricalCoverageResult(
        data=closes,
        source="profile",
        feed=None,
        adjustment=PORTFOLIO_ACCOUNTING_ADJUSTMENT.value,
        coverage_start=start,
        coverage_end=end,
        missing_symbols=(),
        missing_date_ranges={},
        warnings=(),
        freshness=dict.fromkeys(closes.columns),
        usable=True,
        usability="profile at-scale fixture",
    )
    results = []
    for portfolio_count in (2, 10, len(all_portfolios)):
        subset = all_portfolios[:portfolio_count]
        request = ReconstructionRequest(tuple(portfolio.id for portfolio in subset), start, end)
        transaction_count = sum(len(portfolio.transactions) for portfolio in subset)
        holding_count = sum(len(portfolio.holdings) for portfolio in subset)
        symbol_count = portfolio_count * symbols_per_portfolio
        symbol_days = symbol_count * len(closes.index)
        started = time.perf_counter()
        reconstruct_from_coverage(subset, request, coverage)
        elapsed = time.perf_counter() - started
        results.append(
            {
                "portfolios": portfolio_count,
                "symbols": symbol_count,
                "trading_days": len(closes.index),
                "symbol_days": symbol_days,
                "holding_lots": holding_count,
                "transactions": transaction_count,
                "seconds": round(elapsed, 6),
            }
        )
    return results


def _measure_page_renders(dashboard, portfolios, closes: pd.DataFrame) -> dict[str, object]:
    benchmark_closes = _synthetic_price_frame(["SPY"], FIXTURE_START, date.today(), seed=11)

    def simulated_acquisition(request):
        frame = pd.DataFrame(
            {symbol: [100.0] for symbol in request.symbols},
            index=pd.to_datetime([request.end]),
        )
        return frame, None

    dashboard._historical_data_with_cache_fallback = simulated_acquisition
    dashboard.st.markdown = lambda *_args, **_kwargs: None
    dashboard.st.caption = lambda *_args, **_kwargs: None
    dashboard.st.dataframe = lambda *_args, **_kwargs: None
    dashboard.st.expander = lambda *_args, **_kwargs: nullcontext()

    custom_end = date.today()
    custom_start = custom_end - timedelta(days=365)

    pages = {
        "Overview": lambda: dashboard.render_overview(
            portfolios, closes, None, custom_start, custom_end, benchmark_closes
        ),
        "Compare": lambda: dashboard.render_compare(
            portfolios, closes, custom_start, custom_end, benchmark_closes
        ),
        "Forecast": lambda: dashboard.render_forecast(portfolios, closes),
        "Hypothetical": lambda: dashboard.render_hypothetical_analysis(
            portfolios, closes, benchmark_closes, editable=True
        ),
        "Monitor": lambda: dashboard.render_active_monitoring(portfolios, closes, editable=True),
    }
    results: dict[str, object] = {}
    for page, render in pages.items():
        for phase in ("cold", "warm"):
            started = time.perf_counter()
            try:
                render()
                elapsed = time.perf_counter() - started
                results.setdefault(page, {})[phase] = round(elapsed, 6)
            except Exception as exc:  # pragma: no cover - diagnostic path only
                results.setdefault(page, {})[phase] = f"error: {type(exc).__name__}: {exc}"
    return results


def _measure_database_queries(symbols: list[str], start: date, end: date) -> dict[str, object]:
    from chat_alpaca.historical_data import HistoricalRequest, SqlHistoricalDataRepository
    from chat_alpaca.models import Base, DailyBar, Instrument, MarketDataset

    with tempfile.TemporaryDirectory(prefix="chat-alpaca-profile-db-") as db_dir:
        engine = create_engine(f"sqlite:///{db_dir}/coverage.db")
        Base.metadata.create_all(engine)
        index = pd.bdate_range(start, end)

        setup_started = time.perf_counter()
        with Session(engine) as session:
            dataset = MarketDataset(
                provider="profile",
                source="profile_at_scale",
                feed="iex",
                timeframe="1Day",
                adjustment_method="split",
                retrieved_at=datetime.now(timezone.utc),
                coverage_start=start,
                coverage_end=end,
                quality_status="valid",
                validation_warnings="[]",
                override_priority=100,
                request_metadata="{}",
            )
            session.add(dataset)
            session.flush()
            session.execute(
                insert(Instrument),
                [
                    {
                        "canonical_symbol": symbol,
                        "asset_type": "equity",
                        "is_active": True,
                        "base_currency": "USD",
                    }
                    for symbol in symbols
                ],
            )
            session.flush()
            id_by_symbol = {
                row.canonical_symbol: row.id
                for row in session.execute(Instrument.__table__.select()).all()
            }
            bars = [
                {
                    "instrument_id": id_by_symbol[symbol],
                    "bar_date": day.date(),
                    "open": 100,
                    "high": 101,
                    "low": 99,
                    "close": 100,
                    "volume": None,
                    "trade_count": None,
                    "vwap": None,
                    "dataset_id": dataset.id,
                }
                for symbol in symbols
                for day in index
            ]
            session.execute(insert(DailyBar), bars)
            session.commit()
        setup_seconds = time.perf_counter() - setup_started

        with Session(engine) as session:
            statement_count = 0

            def _count_statement(*_args, **_kwargs) -> None:
                nonlocal statement_count
                statement_count += 1

            event.listen(engine, "before_cursor_execute", _count_statement)
            repository = SqlHistoricalDataRepository(session)
            request = HistoricalRequest(tuple(symbols), start, end)
            query_started = time.perf_counter()
            repository.coverage(request)
            query_seconds = time.perf_counter() - query_started
            event.remove(engine, "before_cursor_execute", _count_statement)

            explained = (
                session.connection()
                .exec_driver_sql(
                    "EXPLAIN QUERY PLAN "
                    "SELECT daily_bars.id FROM daily_bars "
                    "JOIN instruments ON daily_bars.instrument_id = instruments.id "
                    "JOIN market_datasets ON daily_bars.dataset_id = market_datasets.id "
                    "WHERE instruments.canonical_symbol IN "
                    f"({','.join('?' for _ in symbols)}) "
                    "AND daily_bars.bar_date BETWEEN ? AND ?",
                    (*symbols, start.isoformat(), end.isoformat()),
                )
                .fetchall()
            )

        return {
            "rows": len(bars),
            "bulk_insert_setup_seconds": round(setup_seconds, 6),
            "coverage_query_seconds": round(query_seconds, 6),
            "sql_statements_for_one_coverage_call": statement_count,
            "query_plan": [" | ".join(str(value) for value in row) for row in explained],
        }


def _measure_alpaca_efficiency(symbols: list[str]) -> dict[str, object]:
    from chat_alpaca.historical_data import (
        HistoricalDataService,
        HistoricalRequest,
        ProviderDataset,
        SqlHistoricalDataRepository,
    )
    from chat_alpaca.models import Base

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    requests: list[object] = []

    def fetch(request):
        requests.append(request)
        return ProviderDataset(
            provider="profile",
            source="profile_household_acquisition",
            feed="iex",
            timeframe="1Day",
            adjustment=request.adjustment,
            retrieved_at=datetime.now(timezone.utc),
            bars=(),
            request_metadata={},
        )

    provider = SimpleNamespace(name="profile", fetch=fetch)
    with Session(engine) as session:
        repository = SqlHistoricalDataRepository(session)
        service = HistoricalDataService(repository, provider)
        request = HistoricalRequest(tuple(symbols), FIXTURE_START, date.today())
        service.get(request)

    symbols_per_call = [len(item.symbols) for item in requests]
    return {
        "total_symbols_requested": len(symbols),
        "provider_calls_for_initial_household_acquisition": len(requests),
        "symbols_per_call": symbols_per_call,
        "basic_plan_calls_per_minute_limit": 200,
        "basic_plan_stream_symbol_cap": 30,
        "snapshot_batch_size_reference": "chat_alpaca.realtime.SnapshotBatcher default batch_size=100",
    }


def _baseline_fixture_measurements(
    repository_root: Path, dashboard, temp_dir: str
) -> dict[str, object]:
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
                adjustment=HistoricalRequest(("AAPL",), request_start, request_end).adjustment,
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

    return {
        "repository": str(repository_root),
        "application_initialization_seconds": round(initialization_seconds, 6),
        "master_ready_seconds": round(master_ready_seconds, 6),
        "master_acquisitions": acquisitions,
        "historical_repository_query_seconds": round(repository_query_seconds, 6),
        "repeated_gap_refresh_seconds": round(repeated_refresh_seconds, 6),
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", nargs="?", default=None)
    parser.add_argument("--at-scale", dest="at_scale", action="store_true", default=True)
    parser.add_argument("--no-at-scale", dest="at_scale", action="store_false")
    args = parser.parse_args()

    repository_root = Path(args.checkout).resolve() if args.checkout else Path(__file__).parents[1]
    sys.path.insert(0, str(repository_root))
    with tempfile.TemporaryDirectory(prefix="chat-alpaca-profile-") as temp_dir:
        os.environ["DATABASE_URL"] = f"sqlite:///{temp_dir}/profile.db"
        os.environ.pop("ALPACA_API_KEY", None)
        os.environ.pop("ALPACA_SECRET_KEY", None)

        import streamlit_app as dashboard

        payload: dict[str, object] = {
            "baseline": _baseline_fixture_measurements(repository_root, dashboard, temp_dir),
        }

        if args.at_scale:
            symbols = _at_scale_symbols()
            today = date.today()
            all_portfolios = _at_scale_portfolios(symbols, AT_SCALE_PORTFOLIO_COUNT, base_id=10_000)
            full_closes = _synthetic_price_frame(symbols, FIXTURE_START, today)

            reconstruction_scaling = _measure_reconstruction_scaling(
                all_portfolios, AT_SCALE_SYMBOLS_PER_PORTFOLIO, full_closes
            )

            page_symbols = symbols[: PAGE_RENDER_PORTFOLIO_COUNT * AT_SCALE_SYMBOLS_PER_PORTFOLIO]
            page_portfolios = _at_scale_portfolios(
                page_symbols, PAGE_RENDER_PORTFOLIO_COUNT, base_id=20_000
            )
            page_closes = full_closes[page_symbols]
            page_render = _measure_page_renders(dashboard, page_portfolios, page_closes)

            database_queries = _measure_database_queries(
                symbols, today - timedelta(days=730), today
            )
            alpaca_efficiency = _measure_alpaca_efficiency(symbols)

            payload["at_scale"] = {
                "fixture": {
                    "portfolios": AT_SCALE_PORTFOLIO_COUNT,
                    "distinct_symbols": len(symbols),
                    "stock_symbols": STOCK_SYMBOL_COUNT,
                    "etf_symbols": ETF_SYMBOL_COUNT,
                    "history_start": FIXTURE_START.isoformat(),
                    "history_end": today.isoformat(),
                    "trading_days": len(full_closes.index),
                    "total_holding_lots": sum(len(p.holdings) for p in all_portfolios),
                    "total_transactions": sum(len(p.transactions) for p in all_portfolios),
                    "page_render_portfolios": PAGE_RENDER_PORTFOLIO_COUNT,
                    "page_render_symbols": len(page_symbols),
                },
                "reconstruction_scaling": reconstruction_scaling,
                "page_render_seconds": page_render,
                "database_queries": database_queries,
                "alpaca_efficiency": alpaca_efficiency,
                "closes_frame_memory_bytes": int(full_closes.memory_usage(deep=True).sum()),
            }

        print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
