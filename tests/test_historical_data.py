from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from sqlalchemy import func, select

from chat_alpaca.historical_data import (
    AlpacaHistoricalProvider,
    BarValue,
    CsvHistoricalImporter,
    DailyBarValidator,
    DatasetValidationError,
    HistoricalDataService,
    HistoricalRequest,
    PriceAdjustment,
    ProviderDataset,
    SqlHistoricalDataRepository,
)
from chat_alpaca.market_calendar import market_session_index
from chat_alpaca.models import DailyBar, MarketDataset, ProxyAssignment


def _bar(symbol: str, day: date, close: str = "10") -> BarValue:
    value = Decimal(close)
    return BarValue(
        symbol=symbol,
        bar_date=day,
        open=value,
        high=value + 1,
        low=value - 1,
        close=value,
        volume=Decimal("100"),
        trade_count=12,
        vwap=value,
    )


def _dataset(
    bars: tuple[BarValue, ...],
    *,
    adjustment: PriceAdjustment = PriceAdjustment.SPLIT,
    priority: int = 100,
    source: str = "alpaca_historical",
    metadata: dict[str, object] | None = None,
    warnings: tuple[str, ...] = (),
) -> ProviderDataset:
    return ProviderDataset(
        provider="alpaca",
        source=source,
        feed="iex",
        timeframe="1Day",
        adjustment=adjustment,
        retrieved_at=datetime.now(timezone.utc),
        bars=bars,
        request_metadata=metadata or {},
        warnings=warnings,
        override_priority=priority,
    )


class _Provider:
    name = "fake"

    def __init__(self) -> None:
        self.requests: list[HistoricalRequest] = []

    def fetch(self, request: HistoricalRequest) -> ProviderDataset:
        self.requests.append(request)
        bars = tuple(
            _bar(symbol, timestamp.date())
            for symbol in request.symbols
            for timestamp in pd.bdate_range(request.start, request.end)
        )
        return _dataset(bars)


def test_alpaca_dataset_persistence_and_provenance(session) -> None:
    index = pd.MultiIndex.from_tuples(
        [("ABC", pd.Timestamp("2026-01-05", tz="UTC"))],
        names=["symbol", "timestamp"],
    )
    frame = pd.DataFrame(
        {
            "open": [9.0],
            "high": [11.0],
            "low": [8.0],
            "close": [10.0],
            "volume": [1000],
            "trade_count": [50],
            "vwap": [9.8],
        },
        index=index,
    )
    client = SimpleNamespace(get_stock_bars=lambda _request: SimpleNamespace(df=frame))
    settings = SimpleNamespace(
        alpaca_data_feed="iex",
        alpaca_configured=True,
        alpaca_api_key="key-do-not-store",
        alpaca_secret_key="secret-do-not-store",
    )
    provider = AlpacaHistoricalProvider(client, settings, requests_per_minute=0)
    repository = SqlHistoricalDataRepository(session)

    persisted = repository.persist(
        provider.fetch(HistoricalRequest(("ABC",), date(2026, 1, 5), date(2026, 1, 5)))
    )

    dataset = session.get(MarketDataset, persisted.dataset_id)
    bar = session.scalar(select(DailyBar))
    assert dataset is not None
    assert dataset.provider == "alpaca"
    assert dataset.feed == "iex"
    assert dataset.adjustment_method == "split"
    assert dataset.coverage_start == dataset.coverage_end == date(2026, 1, 5)
    assert bar is not None
    assert bar.trade_count == 50
    assert bar.vwap == Decimal("9.80000000")
    persisted_text = dataset.request_metadata
    assert "key-do-not-store" not in persisted_text
    assert "secret-do-not-store" not in persisted_text


@pytest.mark.parametrize(
    "vwap",
    [Decimal("0"), Decimal("-5"), Decimal("Infinity"), "not-numeric"],
)
def test_validator_normalizes_invalid_vwap_without_losing_ohlc(vwap: object) -> None:
    source = _bar("ABC", date(2026, 1, 5))
    result = DailyBarValidator().validate((BarValue(**{**source.__dict__, "vwap": vwap}),))

    assert len(result.bars) == 1
    assert result.bars[0].close == Decimal("10")
    assert result.bars[0].vwap is None
    assert not result.exclusions
    assert any("ABC 2026-01-05: vwap" in warning for warning in result.warnings)


@pytest.mark.parametrize("vwap", [None, float("nan")])
def test_alpaca_adapter_preserves_missing_vwap(vwap: object) -> None:
    index = pd.MultiIndex.from_tuples(
        [("ABC", pd.Timestamp("2026-01-05", tz="UTC"))],
        names=["symbol", "timestamp"],
    )
    frame = pd.DataFrame(
        {
            "open": [9.0],
            "high": [11.0],
            "low": [8.0],
            "close": [10.0],
            "vwap": [vwap],
        },
        index=index,
    )

    bars = AlpacaHistoricalProvider._bars(frame, ("ABC",))
    result = DailyBarValidator().validate(bars)

    assert len(result.bars) == 1
    assert result.bars[0].vwap is None
    assert not result.warnings
    assert not result.exclusions


def test_alpaca_adapter_defers_invalid_optional_fields_to_validator() -> None:
    index = pd.MultiIndex.from_tuples(
        [("ABC", pd.Timestamp("2026-01-05", tz="UTC"))],
        names=["symbol", "timestamp"],
    )
    frame = pd.DataFrame(
        {
            "open": [9.0],
            "high": [11.0],
            "low": [8.0],
            "close": [10.0],
            "volume": ["not-volume"],
            "trade_count": ["not-count"],
            "vwap": ["not-vwap"],
        },
        index=index,
    )

    result = DailyBarValidator().validate(AlpacaHistoricalProvider._bars(frame, ("ABC",)))

    assert len(result.bars) == 1
    assert result.bars[0].close == Decimal("10.0")
    assert result.bars[0].volume is None
    assert result.bars[0].trade_count is None
    assert result.bars[0].vwap is None
    assert not result.exclusions
    assert {warning.split(": ", 1)[1].split()[0] for warning in result.warnings} == {
        "trade_count",
        "volume",
        "vwap",
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("volume", Decimal("-1")),
        ("volume", Decimal("Infinity")),
        ("volume", "invalid"),
        ("trade_count", -1),
        ("trade_count", float("inf")),
        ("trade_count", "invalid"),
    ],
)
def test_validator_normalizes_invalid_ancillary_counts(field: str, value: object) -> None:
    source = _bar("ABC", date(2026, 1, 5))
    result = DailyBarValidator().validate((BarValue(**{**source.__dict__, field: value}),))

    assert len(result.bars) == 1
    assert getattr(result.bars[0], field) is None
    assert not result.exclusions
    assert any(field in warning for warning in result.warnings)


def test_provider_persists_valid_sibling_when_an_essential_bar_is_invalid(session) -> None:
    index = pd.MultiIndex.from_tuples(
        [
            ("GOOD", pd.Timestamp("2026-01-05", tz="UTC")),
            ("BAD", pd.Timestamp("2026-01-05", tz="UTC")),
        ],
        names=["symbol", "timestamp"],
    )
    frame = pd.DataFrame(
        {
            "open": [9.0, 9.0],
            "high": [11.0, 8.0],
            "low": [8.0, 7.0],
            "close": [10.0, 10.0],
            "volume": [1000, 1000],
            "trade_count": [50, 50],
            "vwap": [0.0, 9.8],
        },
        index=index,
    )
    client = SimpleNamespace(get_stock_bars=lambda _request: SimpleNamespace(df=frame))
    settings = SimpleNamespace(
        alpaca_data_feed="iex",
        alpaca_configured=True,
        alpaca_api_key="test-key",
        alpaca_secret_key="test-secret",
    )
    provider = AlpacaHistoricalProvider(client, settings, requests_per_minute=0)
    repository = SqlHistoricalDataRepository(session)

    persisted = repository.persist(
        provider.fetch(HistoricalRequest(("BAD", "GOOD"), date(2026, 1, 5), date(2026, 1, 5)))
    )
    result = repository.coverage(
        HistoricalRequest(("BAD", "GOOD"), date(2026, 1, 5), date(2026, 1, 5))
    )
    dataset = session.get(MarketDataset, persisted.dataset_id)

    assert list(result.data["GOOD"].dropna()) == [10.0]
    assert result.data["BAD"].isna().all()
    assert result.missing_symbols == ("BAD",)
    assert session.scalar(select(func.count()).select_from(DailyBar)) == 1
    assert dataset is not None
    warnings = json.loads(dataset.validation_warnings)
    assert any("GOOD 2026-01-05: vwap" in warning for warning in warnings)
    assert any("BAD 2026-01-05: OHLC" in warning for warning in warnings)


def test_stored_optional_warnings_are_compacted_without_changing_audit_detail(session) -> None:
    days = tuple(date(2022, 7, day) for day in range(18, 23))
    bars = tuple(BarValue(**{**_bar("CRML", day).__dict__, "vwap": Decimal("0")}) for day in days)
    repository = SqlHistoricalDataRepository(session)

    persisted = repository.persist(_dataset(bars))
    result = repository.coverage(HistoricalRequest(("CRML",), days[0], days[-1]))
    dataset = session.get(MarketDataset, persisted.dataset_id)

    assert result.usable
    assert dataset is not None
    stored = json.loads(dataset.validation_warnings)
    assert len(stored) == 5
    assert all("vwap was invalid and normalized to None" in warning for warning in stored)
    assert result.warnings == ()
    assert result.diagnostics == (
        "Historical data note: CRML VWAP was unavailable for 5 sessions "
        "from 7/18/22 through 7/22/22; confirmed OHLC values remain usable.",
    )
    assert not any("normalized to None" in warning for warning in result.warnings)


def test_optional_warning_compaction_groups_each_symbol_and_field(session) -> None:
    first_day = date(2022, 7, 18)
    second_day = date(2022, 7, 19)
    crml = BarValue(
        **{
            **_bar("CRML", first_day).__dict__,
            "volume": Decimal("-1"),
        }
    )
    xyz_first = BarValue(
        **{
            **_bar("XYZ", first_day).__dict__,
            "trade_count": -1,
        }
    )
    xyz_second = BarValue(
        **{
            **_bar("XYZ", second_day).__dict__,
            "trade_count": -1,
        }
    )
    repository = SqlHistoricalDataRepository(session)
    repository.persist(_dataset((crml, _bar("CRML", second_day), xyz_first, xyz_second)))

    result = repository.coverage(HistoricalRequest(("CRML", "XYZ"), first_day, second_day))

    assert result.usable
    assert result.warnings == ()
    assert result.diagnostics == (
        "Historical data note: CRML volume was unavailable for 1 session on 7/18/22; "
        "confirmed OHLC values remain usable.",
        "Historical data note: XYZ trade count was unavailable for 2 sessions "
        "from 7/18/22 through 7/19/22; confirmed OHLC values remain usable.",
    )


def test_duplicate_optional_warning_is_shown_once_per_report(session) -> None:
    day = date(2022, 7, 18)
    detail = f"CRML {day}: vwap was invalid and normalized to None."
    repository = SqlHistoricalDataRepository(session)
    repository.persist(_dataset((_bar("CRML", day),), warnings=(detail, detail)))

    result = repository.coverage(HistoricalRequest(("CRML",), day, day))

    assert result.warnings == ()
    assert result.diagnostics == (
        "Historical data note: CRML VWAP was unavailable for 1 session on 7/18/22; "
        "confirmed OHLC values remain usable.",
    )


def test_essential_exclusions_remain_actionable_after_warning_compaction(session) -> None:
    day = date(2022, 7, 18)
    invalid = BarValue(
        **{
            **_bar("BAD", day).__dict__,
            "high": Decimal("8"),
        }
    )
    repository = SqlHistoricalDataRepository(session)
    repository.persist(_dataset((_bar("GOOD", day), invalid)))

    result = repository.coverage(HistoricalRequest(("BAD", "GOOD"), day, day))

    assert any("BAD 2022-07-18: OHLC values" in warning for warning in result.warnings)
    assert any("Missing daily observations for BAD" in item for item in result.diagnostics)
    assert not any(warning.startswith("Historical data note: BAD") for warning in result.warnings)


def test_duplicate_provider_bar_is_excluded_without_losing_unique_siblings() -> None:
    day = date(2026, 1, 5)
    result = DailyBarValidator().validate(
        (_bar("ABC", day, "10"), _bar("ABC", day, "11"), _bar("XYZ", day, "20"))
    )

    assert [(bar.symbol, bar.close) for bar in result.bars] == [
        ("ABC", Decimal("10")),
        ("XYZ", Decimal("20")),
    ]
    assert len(result.exclusions) == 1
    assert "Duplicate daily bar for ABC" in result.exclusions[0]


def test_incremental_refresh_fetches_only_missing_range(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    provider = _Provider()
    service = HistoricalDataService(repository, provider)
    request = HistoricalRequest(("ABC",), date(2026, 1, 5), date(2026, 1, 7))

    first = service.get(request)
    second = service.get(request)

    assert first.usable
    assert second.usable
    assert [(item.start, item.end) for item in provider.requests] == [
        (date(2026, 1, 5), date(2026, 1, 7))
    ]
    assert session.scalar(select(func.count()).select_from(MarketDataset)) == 1


def test_adjustment_datasets_remain_separate(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    day = date(2026, 1, 5)
    repository.persist(_dataset((_bar("ABC", day, "10"),)))
    repository.persist(
        _dataset(
            (_bar("ABC", day, "12"),),
            adjustment=PriceAdjustment.TOTAL_RETURN,
        )
    )

    split = repository.coverage(HistoricalRequest(("ABC",), day, day))
    total_return = repository.coverage(
        HistoricalRequest(("ABC",), day, day, PriceAdjustment.TOTAL_RETURN)
    )

    assert split.data.loc[pd.Timestamp(day), "ABC"] == 10
    assert total_return.data.loc[pd.Timestamp(day), "ABC"] == 12
    assert split.adjustment == "split"
    assert total_return.adjustment == "all"


def test_duplicate_csv_import_returns_original_dataset(session) -> None:
    content = b"Symbol,Date,Open,High,Low,Close,Volume\nABC,2026-01-05,9,11,8,10,100\n"
    importer = CsvHistoricalImporter(SqlHistoricalDataRepository(session))

    first = importer.import_bytes(content, adjustment=PriceAdjustment.RAW)
    second = importer.import_bytes(content, adjustment=PriceAdjustment.RAW)

    assert not first.duplicate
    assert second == type(second)(first.dataset_id, duplicate=True)
    assert session.scalar(select(func.count()).select_from(MarketDataset)) == 1


def test_precedence_is_deterministic_and_conflicts_warn(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    day = date(2026, 1, 5)
    repository.persist(_dataset((_bar("ABC", day, "9"),), priority=50, source="csv_import"))
    repository.persist(
        _dataset((_bar("ABC", day, "10"),), priority=100, source="alpaca_historical")
    )

    result = repository.coverage(HistoricalRequest(("ABC",), day, day))

    assert result.data.loc[pd.Timestamp(day), "ABC"] == 10
    assert result.source == "alpaca_historical"
    assert any("selected alpaca_historical priority 100" in item for item in result.warnings)
    assert session.scalar(select(func.count()).select_from(DailyBar)) == 2


def test_equal_source_revisions_are_consolidated_without_conflict_warning(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    day = date(2026, 7, 20)
    older = _dataset((_bar("ABC", day, "9"), _bar("XYZ", day, "19")))
    newer = _dataset((_bar("ABC", day, "10"), _bar("XYZ", day, "20")))
    older = ProviderDataset(
        **{**older.__dict__, "retrieved_at": datetime(2026, 7, 20, 20, tzinfo=timezone.utc)}
    )
    newer = ProviderDataset(
        **{**newer.__dict__, "retrieved_at": datetime(2026, 7, 20, 21, tzinfo=timezone.utc)}
    )
    repository.persist(older)
    repository.persist(newer)

    result = repository.coverage(HistoricalRequest(("ABC", "XYZ"), day, day))

    assert result.data.loc[pd.Timestamp(day), "ABC"] == 10
    assert result.data.loc[pd.Timestamp(day), "XYZ"] == 20
    assert not any(item.startswith("Conflicting") for item in result.warnings)
    revisions = [item for item in result.provenance if item.startswith("Historical data note:")]
    assert len(revisions) == 1
    assert "updated 2 split-adjusted closing prices across 2 symbols" in revisions[0]
    assert "newest IEX values are in use" in revisions[0]


def test_partial_symbol_coverage_and_missing_dates_are_explicit(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    repository.persist(
        _dataset(
            (
                _bar("ABC", date(2026, 1, 5)),
                _bar("ABC", date(2026, 1, 7)),
            )
        )
    )

    result = repository.coverage(
        HistoricalRequest(("ABC", "MISSING"), date(2026, 1, 5), date(2026, 1, 7))
    )

    assert result.missing_symbols == ("MISSING",)
    assert result.missing_date_ranges["ABC"] == ((date(2026, 1, 6), date(2026, 1, 6)),)
    assert result.missing_date_ranges["MISSING"] == ((date(2026, 1, 5), date(2026, 1, 7)),)
    assert not result.usable
    assert pd.isna(result.data.loc[pd.Timestamp("2026-01-05"), "MISSING"])


def test_coverage_frame_assigns_each_close_to_its_own_date_and_symbol(session) -> None:
    """Pin the pivoted frame construction: each observed close must land at its exact
    (date, symbol) cell, never transposed or bled into a neighboring column/row, and a
    symbol with no observed bars on a date still reads back as unavailable, not zero."""
    repository = SqlHistoricalDataRepository(session)
    repository.persist(
        _dataset(
            (
                _bar("AAA", date(2026, 1, 5), close="11"),
                _bar("AAA", date(2026, 1, 6), close="12"),
                _bar("BBB", date(2026, 1, 6), close="21"),
                _bar("BBB", date(2026, 1, 7), close="23"),
                _bar("CCC", date(2026, 1, 7), close="31"),
            )
        )
    )

    result = repository.coverage(
        HistoricalRequest(("AAA", "BBB", "CCC"), date(2026, 1, 5), date(2026, 1, 7))
    )
    data = result.data

    assert float(data.loc[pd.Timestamp("2026-01-05"), "AAA"]) == 11.0
    assert float(data.loc[pd.Timestamp("2026-01-06"), "AAA"]) == 12.0
    assert float(data.loc[pd.Timestamp("2026-01-06"), "BBB"]) == 21.0
    assert float(data.loc[pd.Timestamp("2026-01-07"), "BBB"]) == 23.0
    assert float(data.loc[pd.Timestamp("2026-01-07"), "CCC"]) == 31.0
    assert pd.isna(data.loc[pd.Timestamp("2026-01-05"), "BBB"])
    assert pd.isna(data.loc[pd.Timestamp("2026-01-05"), "CCC"])
    assert pd.isna(data.loc[pd.Timestamp("2026-01-06"), "CCC"])
    assert pd.isna(data.loc[pd.Timestamp("2026-01-07"), "AAA"])
    assert list(data.columns) == ["AAA", "BBB", "CCC"]


def test_symbol_required_start_excludes_pre_exposure_dates_from_missing_coverage(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    repository.persist(
        _dataset(
            (
                _bar("CAVA", date(2026, 1, 7)),
                _bar("CAVA", date(2026, 1, 8)),
                _bar("CAVA", date(2026, 1, 9)),
            )
        )
    )
    request = HistoricalRequest(
        ("CAVA",),
        date(2026, 1, 5),
        date(2026, 1, 9),
        required_starts=(("CAVA", date(2026, 1, 7)),),
    )

    result = repository.coverage(request)

    assert result.usable
    assert result.missing_date_ranges == {}
    assert not any("2026-01-05" in item for item in result.diagnostics)


def test_genuine_post_start_gap_remains_null_and_diagnostic(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    repository.persist(
        _dataset(
            (
                _bar("CAVA", date(2026, 1, 7)),
                _bar("CAVA", date(2026, 1, 9)),
            )
        )
    )
    request = HistoricalRequest(
        ("CAVA",),
        date(2026, 1, 5),
        date(2026, 1, 9),
        required_starts=(("CAVA", date(2026, 1, 7)),),
    )

    result = repository.coverage(request)

    assert pd.isna(result.data.loc[pd.Timestamp("2026-01-08"), "CAVA"])
    assert result.missing_date_ranges == {"CAVA": ((date(2026, 1, 8), date(2026, 1, 8)),)}
    assert any("2026-01-08" in item for item in result.diagnostics)


def test_permanent_ancient_gap_is_not_retried_by_normal_refresh(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    repository.persist(
        _dataset(
            (
                _bar("ABC", date(2026, 1, 5)),
                _bar("ABC", date(2026, 1, 7)),
            )
        )
    )
    provider = _Provider()
    service = HistoricalDataService(repository, provider)
    request = HistoricalRequest(("ABC",), date(2026, 1, 5), date(2026, 1, 7))

    first = service.get(request)
    second = service.get(request)

    assert (
        first.missing_date_ranges
        == second.missing_date_ranges
        == {"ABC": ((date(2026, 1, 6), date(2026, 1, 6)),)}
    )
    assert provider.requests == []


def test_initial_multi_symbol_fetch_is_bounded_to_one_provider_call(session) -> None:
    provider = _Provider()
    service = HistoricalDataService(SqlHistoricalDataRepository(session), provider)

    result = service.get(HistoricalRequest(("ABC", "XYZ"), date(2026, 1, 5), date(2026, 1, 7)))

    assert result.usable
    assert len(provider.requests) == 1
    assert provider.requests[0].symbols == ("ABC", "XYZ")


@pytest.mark.parametrize(
    ("start", "end", "bar_dates"),
    [
        (
            date(2026, 5, 22),
            date(2026, 5, 26),
            (date(2026, 5, 22), date(2026, 5, 26)),
        ),
        (
            date(2026, 6, 18),
            date(2026, 6, 22),
            (date(2026, 6, 18), date(2026, 6, 22)),
        ),
        (
            date(2026, 7, 2),
            date(2026, 7, 6),
            (date(2026, 7, 2), date(2026, 7, 6)),
        ),
    ],
)
def test_exchange_holidays_are_not_missing_coverage(
    session, start: date, end: date, bar_dates: tuple[date, ...]
) -> None:
    repository = SqlHistoricalDataRepository(session)
    repository.persist(_dataset(tuple(_bar("ABC", day) for day in bar_dates)))

    result = repository.coverage(HistoricalRequest(("ABC",), start, end))

    assert result.usable
    assert result.missing_date_ranges == {}
    assert not any("Missing daily observations" in warning for warning in result.warnings)


def test_january_9_2025_is_not_missing_for_any_requested_symbol(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    repository.persist(
        _dataset(
            tuple(
                _bar(symbol, day)
                for symbol in ("ABC", "XYZ")
                for day in (date(2025, 1, 8), date(2025, 1, 10))
            )
        )
    )

    result = repository.coverage(
        HistoricalRequest(("ABC", "XYZ"), date(2025, 1, 8), date(2025, 1, 10))
    )

    assert result.usable
    assert result.missing_date_ranges == {}
    assert date(2025, 1, 9) not in set(result.data.index.date)


def test_dataset_warning_for_unrequested_symbol_is_not_replayed(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    repository.persist(
        _dataset(
            (_bar("AAPL", date(2026, 7, 17)),),
            warnings=("Alpaca returned no split daily bars for SPAXX.",),
        )
    )

    result = repository.coverage(HistoricalRequest(("AAPL",), date(2026, 7, 17), date(2026, 7, 17)))

    assert result.usable
    assert "Alpaca returned no split daily bars for SPAXX." not in result.warnings

    requested = repository.coverage(
        HistoricalRequest(("AAPL", "SPAXX"), date(2026, 7, 17), date(2026, 7, 17))
    )
    assert "Alpaca returned no split daily bars for SPAXX." in requested.diagnostics


def test_incremental_refresh_does_not_refetch_covered_peer_symbols(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    repository.persist(
        _dataset(
            tuple(
                _bar("ABC", timestamp.date())
                for timestamp in pd.bdate_range(date(2026, 1, 5), date(2026, 1, 7))
            )
        )
    )
    provider = _Provider()
    service = HistoricalDataService(repository, provider)

    result = service.get(HistoricalRequest(("ABC", "XYZ"), date(2026, 1, 5), date(2026, 1, 7)))

    assert result.usable
    assert [item.symbols for item in provider.requests] == [("XYZ",)]


@pytest.mark.parametrize(
    "content, message",
    [
        (b"Date,Open,High,Low,Close\n2026-01-05,9,11,8,10\n", "symbol"),
        (b"Symbol,Date,Open,High,Low,Close\nABC,2026-01-05,0,11,8,10\n", "positive"),
        (b"Symbol,Date,Open,High,Low,Close\nABC,2026-01-05,9,8,7,10\n", "bounds"),
        (
            b"Symbol,Date,Open,High,Low,Close\nABC,2026-01-05,9,11,8,10\n"
            b"ABC,2026-01-05,9,11,8,10\n",
            "Duplicate",
        ),
    ],
)
def test_invalid_csv_is_rejected(session, content: bytes, message: str) -> None:
    importer = CsvHistoricalImporter(SqlHistoricalDataRepository(session))

    with pytest.raises(DatasetValidationError, match=message):
        importer.import_bytes(content, adjustment=PriceAdjustment.RAW)


def test_essential_invalid_csv_row_rejects_file_atomically(session) -> None:
    content = (
        b"Symbol,Date,Open,High,Low,Close,Volume\n"
        b"GOOD,2026-01-05,9,11,8,10,100\n"
        b"BAD,2026-01-05,9,8,7,10,100\n"
    )
    importer = CsvHistoricalImporter(SqlHistoricalDataRepository(session))

    with pytest.raises(DatasetValidationError, match="CSV import rejected.*BAD.*OHLC"):
        importer.import_bytes(content, adjustment=PriceAdjustment.RAW)

    assert session.scalar(select(func.count()).select_from(MarketDataset)) == 0
    assert session.scalar(select(func.count()).select_from(DailyBar)) == 0


def test_csv_optional_fields_are_normalized_with_persisted_warnings(session) -> None:
    content = (
        b"Symbol,Date,Open,High,Low,Close,Volume,Trade Count,VWAP\n"
        b"ABC,2026-01-05,9,11,8,10,invalid,-1,0\n"
    )
    importer = CsvHistoricalImporter(SqlHistoricalDataRepository(session))

    persisted = importer.import_bytes(content, adjustment=PriceAdjustment.RAW)
    dataset = session.get(MarketDataset, persisted.dataset_id)
    bar = session.scalar(select(DailyBar))

    assert dataset is not None
    assert bar is not None
    assert bar.close == Decimal("10.00000000")
    assert bar.volume is None
    assert bar.trade_count is None
    assert bar.vwap is None
    assert len(json.loads(dataset.validation_warnings)) == 3


def test_csv_requires_explicit_adjustment_metadata(session) -> None:
    importer = CsvHistoricalImporter(SqlHistoricalDataRepository(session))

    with pytest.raises(DatasetValidationError, match="Stooq dividend adjustment is not assumed"):
        importer.import_bytes(b"ignored", adjustment=None)


def test_proxy_assignment_records_rationale(session) -> None:
    repository = SqlHistoricalDataRepository(session)

    created = repository.record_proxy(
        target_symbol="NEW",
        proxy_symbol="SPY",
        effective_from=date(2026, 1, 1),
        reason="Limited issuer history",
        confidence=Decimal("0.75"),
        data_sufficiency_rationale="Only 40 daily observations are available.",
        assignment_source="manual",
    )

    stored = session.scalar(select(ProxyAssignment))
    assert stored is not None
    assert stored.id == created.id
    assert stored.proxy_instrument.canonical_symbol == "SPY"
    assert stored.data_sufficiency_rationale.startswith("Only 40")
    assert stored.assignment_source == "manual"


def test_sensitive_request_metadata_is_redacted_and_never_logged(session, caplog) -> None:
    repository = SqlHistoricalDataRepository(session)
    secret = "especially-sensitive-secret"

    persisted = repository.persist(
        _dataset(
            (_bar("ABC", date(2026, 1, 5)),),
            metadata={"api_key": "public-looking-key", "nested": {"token": secret}},
        )
    )

    dataset = session.get(MarketDataset, persisted.dataset_id)
    assert dataset is not None
    metadata = json.loads(dataset.request_metadata)
    assert metadata["api_key"] == "[REDACTED]"
    assert metadata["nested"]["token"] == "[REDACTED]"
    assert secret not in dataset.request_metadata
    assert secret not in caplog.text


def test_stale_complete_coverage_refreshes_only_trailing_range(session) -> None:
    repository = SqlHistoricalDataRepository(session)
    old = datetime.now(timezone.utc) - timedelta(days=2)
    repository.persist(
        ProviderDataset(
            **{
                **_dataset((_bar("ABC", date(2026, 1, 5)),)).__dict__,
                "retrieved_at": old,
            }
        )
    )
    provider = _Provider()
    service = HistoricalDataService(repository, provider, stale_after=timedelta(hours=1))

    service.get(HistoricalRequest(("ABC",), date(2026, 1, 5), date(2026, 1, 5)))

    assert [(item.start, item.end) for item in provider.requests] == [
        (date(2026, 1, 5), date(2026, 1, 5))
    ]


@pytest.mark.parametrize(
    ("now", "last_session"),
    [
        (datetime(2026, 7, 26, 12, tzinfo=ZoneInfo("America/New_York")), date(2026, 7, 24)),
        (datetime(2026, 7, 3, 18, tzinfo=ZoneInfo("America/New_York")), date(2026, 7, 2)),
    ],
)
def test_refresh_ends_at_last_completed_exchange_session(
    session, now: datetime, last_session: date
) -> None:
    request_start = last_session - timedelta(days=7)
    cached_bars = tuple(
        _bar("ABC", timestamp.date())
        for timestamp in market_session_index(
            request_start,
            last_session,
            now=now,
            completed_only=False,
        )
    )
    repository = SqlHistoricalDataRepository(session)
    repository.persist(
        ProviderDataset(
            **{
                **_dataset(cached_bars).__dict__,
                "retrieved_at": now.astimezone(timezone.utc) - timedelta(days=2),
            }
        )
    )
    provider = _Provider()
    service = HistoricalDataService(
        repository,
        provider,
        stale_after=timedelta(hours=1),
        clock=lambda: now,
    )

    result = service.get(HistoricalRequest(("ABC",), request_start, now.date()))

    assert result.usable
    assert result.coverage_end == last_session
    assert [(item.start, item.end) for item in provider.requests] == [(last_session, last_session)]


def test_refresh_is_skipped_when_cache_is_ahead_of_completed_cutoff(session) -> None:
    now = datetime(2026, 7, 24, 10, tzinfo=ZoneInfo("America/New_York"))
    repository = SqlHistoricalDataRepository(session)
    repository.persist(
        ProviderDataset(
            **{
                **_dataset(
                    (
                        _bar("ABC", date(2026, 7, 23)),
                        _bar("ABC", date(2026, 7, 24)),
                    )
                ).__dict__,
                "retrieved_at": now.astimezone(timezone.utc) - timedelta(days=2),
            }
        )
    )
    provider = _Provider()

    result = HistoricalDataService(
        repository,
        provider,
        stale_after=timedelta(hours=1),
        clock=lambda: now,
    ).get(HistoricalRequest(("ABC",), date(2026, 7, 23), date(2026, 7, 24)))

    assert provider.requests == []
    assert result.coverage_end == date(2026, 7, 24)
