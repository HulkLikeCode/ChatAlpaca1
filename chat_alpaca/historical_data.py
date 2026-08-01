from __future__ import annotations

import hashlib
import io
import json
import math
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from datetime import time as datetime_time
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Protocol

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from chat_alpaca.config import Settings, get_settings
from chat_alpaca.load_profiling import provider_fetch, repository_query
from chat_alpaca.market_calendar import completed_session_cutoff, market_session_index
from chat_alpaca.models import DailyBar, Instrument, MarketDataset, ProxyAssignment
from chat_alpaca.portfolio_service import normalize_symbol


class PriceAdjustment(str, Enum):
    RAW = "raw"
    SPLIT = "split"
    DIVIDEND = "dividend"
    TOTAL_RETURN = "all"


PORTFOLIO_ACCOUNTING_ADJUSTMENT = PriceAdjustment.SPLIT
BENCHMARK_TOTAL_RETURN_ADJUSTMENT = PriceAdjustment.TOTAL_RETURN
ALLOWED_ADJUSTMENTS = {item.value for item in PriceAdjustment}


class HistoricalDataError(RuntimeError):
    pass


class DatasetValidationError(ValueError):
    pass


@dataclass(frozen=True)
class HistoricalRequest:
    symbols: tuple[str, ...]
    start: date
    end: date
    adjustment: PriceAdjustment = PORTFOLIO_ACCOUNTING_ADJUSTMENT
    timeframe: str = "1Day"
    required_starts: tuple[tuple[str, date], ...] = ()

    def __post_init__(self) -> None:
        normalized = tuple(sorted({normalize_symbol(symbol) for symbol in self.symbols}))
        if not normalized:
            raise ValueError("At least one symbol is required.")
        if self.start > self.end:
            raise ValueError("Historical-data start date must be on or before the end date.")
        if self.timeframe != "1Day":
            raise ValueError("Phase 3 supports daily bars only.")
        required_starts = tuple(
            sorted(
                (normalize_symbol(symbol), required_start)
                for symbol, required_start in self.required_starts
            )
        )
        if len({symbol for symbol, _ in required_starts}) != len(required_starts):
            raise ValueError("Each historical symbol can have only one required start.")
        if required_starts and {symbol for symbol, _ in required_starts} != set(normalized):
            raise ValueError("Required starts must exactly match requested symbols.")
        if any(
            required_start < self.start or required_start > self.end
            for _, required_start in required_starts
        ):
            raise ValueError("Required starts must remain inside the historical request.")
        object.__setattr__(self, "symbols", normalized)
        object.__setattr__(self, "adjustment", PriceAdjustment(self.adjustment))
        object.__setattr__(self, "required_starts", required_starts)

    def required_start(self, symbol: str) -> date:
        return dict(self.required_starts).get(normalize_symbol(symbol), self.start)


@dataclass(frozen=True)
class BarValue:
    symbol: str
    bar_date: date
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal | None = None
    trade_count: int | None = None
    vwap: Decimal | None = None


@dataclass(frozen=True)
class DailyBarValidationResult:
    """Validated bars plus non-fatal normalization and exclusion diagnostics."""

    bars: tuple[BarValue, ...]
    warnings: tuple[str, ...]
    exclusions: tuple[str, ...]


@dataclass(frozen=True)
class ProviderDataset:
    provider: str
    source: str
    feed: str | None
    timeframe: str
    adjustment: PriceAdjustment
    retrieved_at: datetime
    bars: tuple[BarValue, ...]
    request_metadata: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    override_priority: int = 100
    imported_file_hash: str | None = None


@dataclass(frozen=True)
class PersistedDataset:
    dataset_id: int
    duplicate: bool = False


@dataclass(frozen=True)
class HistoricalCoverageResult:
    data: pd.DataFrame
    source: str | tuple[str, ...]
    feed: str | tuple[str, ...] | None
    adjustment: str
    coverage_start: date | None
    coverage_end: date | None
    missing_symbols: tuple[str, ...]
    missing_date_ranges: Mapping[str, tuple[tuple[date, date], ...]]
    warnings: tuple[str, ...]
    freshness: Mapping[str, datetime | None]
    usable: bool
    usability: str
    diagnostics: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()


class HistoricalDataProvider(Protocol):
    name: str

    def fetch(self, request: HistoricalRequest) -> ProviderDataset: ...


class HistoricalDataRepository(Protocol):
    def persist(self, dataset: ProviderDataset) -> PersistedDataset: ...

    def coverage(self, request: HistoricalRequest) -> HistoricalCoverageResult: ...


def _json_default(value: object) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


_SENSITIVE_FRAGMENTS = ("api_key", "apikey", "secret", "password", "authorization", "token")
_NO_BARS_WARNING = re.compile(
    r"^Alpaca returned no (?:raw|split|dividend|all) daily bars for ([A-Z0-9.\-/]+)\.$"
)
_OPTIONAL_NORMALIZATION_WARNING = re.compile(
    r"^(?P<symbol>[A-Z0-9.\-]+) "
    r"(?P<bar_date>\d{4}-\d{2}-\d{2}): "
    r"(?P<field>vwap|volume|trade_count) was invalid and normalized to None\.$",
    re.IGNORECASE,
)


def _warning_applies_to_symbols(warning: object, symbols: Iterable[str]) -> bool:
    """Keep dataset warnings relevant to the symbols in the current coverage request."""
    if not isinstance(warning, str):
        return True
    requested = set(symbols)
    match = _NO_BARS_WARNING.fullmatch(warning)
    if match is not None:
        return match.group(1) in requested
    optional_match = _OPTIONAL_NORMALIZATION_WARNING.fullmatch(warning)
    return optional_match is None or optional_match.group("symbol").upper() in requested


def _compact_optional_normalization_warnings(warnings: Iterable[str]) -> tuple[str, ...]:
    """Collapse stored ancillary-field diagnostics without losing actionable warnings."""
    retained: list[str] = []
    observations: dict[tuple[str, str], set[date]] = {}
    for warning in dict.fromkeys(warnings):
        match = _OPTIONAL_NORMALIZATION_WARNING.fullmatch(warning)
        if match is None:
            retained.append(warning)
            continue
        key = (match.group("symbol").upper(), match.group("field").lower())
        observations.setdefault(key, set()).add(date.fromisoformat(match.group("bar_date")))

    field_labels = {
        "vwap": "VWAP",
        "volume": "volume",
        "trade_count": "trade count",
    }
    for (symbol, field_name), dates in sorted(observations.items()):
        ordered = sorted(dates)
        count = len(ordered)
        first = ordered[0]
        last = ordered[-1]
        date_range = (
            f"on {first.month}/{first.day}/{first:%y}"
            if count == 1
            else (
                f"from {first.month}/{first.day}/{first:%y} "
                f"through {last.month}/{last.day}/{last:%y}"
            )
        )
        retained.append(
            f"Historical data note: {symbol} {field_labels[field_name]} was unavailable "
            f"for {count} session{'s' if count != 1 else ''} {date_range}; "
            "confirmed OHLC values remain usable."
        )
    return tuple(retained)


def sanitize_request_metadata(
    metadata: Mapping[str, Any], *, sensitive_values: Iterable[str] = ()
) -> dict[str, Any]:
    """Return JSON-safe request metadata with credential-shaped data removed."""
    secrets = {value for value in sensitive_values if value}

    def clean(value: Any, key: str = "") -> Any:
        lowered = key.lower()
        if any(fragment in lowered for fragment in _SENSITIVE_FRAGMENTS):
            return "[REDACTED]"
        if isinstance(value, Mapping):
            return {
                str(child_key): clean(child, str(child_key)) for child_key, child in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [clean(child, key) for child in value]
        rendered = str(value)
        if rendered in secrets:
            return "[REDACTED]"
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return rendered

    return clean(metadata)


def _decimal(value: Any, field_name: str) -> Decimal:
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise DatasetValidationError(f"{field_name} must be numeric.") from exc
    if not parsed.is_finite():
        raise DatasetValidationError(f"{field_name} must be finite.")
    return parsed


class DailyBarValidator:
    """Validate and normalize provider-neutral daily bars before persistence."""

    def validate(self, bars: Sequence[BarValue]) -> DailyBarValidationResult:
        normalized: list[BarValue] = []
        warnings: list[str] = []
        exclusions: list[str] = []
        seen: set[tuple[str, date]] = set()
        for source_bar in bars:
            raw_symbol = source_bar.symbol
            raw_date = source_bar.bar_date
            symbol_label = "<missing symbol>" if _is_missing(raw_symbol) else str(raw_symbol)
            date_label = "<missing date>" if _is_missing(raw_date) else str(raw_date)
            identity = f"{symbol_label} {date_label}"
            try:
                if _is_missing(raw_symbol) or not str(raw_symbol).strip():
                    raise DatasetValidationError("symbol is required.")
                symbol = normalize_symbol(raw_symbol)
                if not isinstance(raw_date, date) or isinstance(raw_date, datetime):
                    raise DatasetValidationError("date is required and must be a calendar date.")
                values = {
                    name: _decimal(getattr(source_bar, name), name)
                    for name in ("open", "high", "low", "close")
                }
            except (DatasetValidationError, ValueError, TypeError) as exc:
                exclusions.append(f"{identity}: excluded daily bar because {exc}")
                continue
            if any(value <= 0 for value in values.values()):
                exclusions.append(f"{symbol} {source_bar.bar_date}: prices must be positive.")
                continue
            if values["high"] < max(values.values()) or values["low"] > min(values.values()):
                exclusions.append(
                    f"{symbol} {source_bar.bar_date}: OHLC values fall outside high/low bounds."
                )
                continue
            key = (symbol, source_bar.bar_date)
            if key in seen:
                exclusions.append(f"Duplicate daily bar for {symbol} on {source_bar.bar_date}.")
                continue
            seen.add(key)
            volume = self._optional_decimal(
                source_bar.volume,
                field_name="volume",
                symbol=symbol,
                bar_date=source_bar.bar_date,
                warnings=warnings,
            )
            if volume is not None and volume < 0:
                warnings.append(
                    f"{symbol} {source_bar.bar_date}: volume was invalid and normalized to None."
                )
                volume = None
            vwap = self._optional_decimal(
                source_bar.vwap,
                field_name="vwap",
                symbol=symbol,
                bar_date=source_bar.bar_date,
                warnings=warnings,
            )
            if vwap is not None and vwap <= 0:
                warnings.append(
                    f"{symbol} {source_bar.bar_date}: vwap was invalid and normalized to None."
                )
                vwap = None
            trade_count = self._optional_trade_count(
                source_bar.trade_count,
                symbol=symbol,
                bar_date=source_bar.bar_date,
                warnings=warnings,
            )
            normalized.append(
                BarValue(
                    symbol=symbol,
                    bar_date=source_bar.bar_date,
                    open=values["open"],
                    high=values["high"],
                    low=values["low"],
                    close=values["close"],
                    volume=volume,
                    trade_count=trade_count,
                    vwap=vwap,
                )
            )
        return DailyBarValidationResult(
            bars=tuple(sorted(normalized, key=lambda bar: (bar.symbol, bar.bar_date))),
            warnings=tuple(warnings),
            exclusions=tuple(exclusions),
        )

    @staticmethod
    def _optional_decimal(
        value: object,
        *,
        field_name: str,
        symbol: str,
        bar_date: date,
        warnings: list[str],
    ) -> Decimal | None:
        if _is_missing(value):
            return None
        try:
            return _decimal(value, field_name)
        except DatasetValidationError:
            warnings.append(
                f"{symbol} {bar_date}: {field_name} was invalid and normalized to None."
            )
            return None

    @staticmethod
    def _optional_trade_count(
        value: object,
        *,
        symbol: str,
        bar_date: date,
        warnings: list[str],
    ) -> int | None:
        if _is_missing(value):
            return None
        try:
            parsed = Decimal(str(value))
            if not parsed.is_finite() or parsed < 0 or parsed != parsed.to_integral_value():
                raise ValueError
            return int(parsed)
        except (InvalidOperation, ValueError, TypeError):
            warnings.append(f"{symbol} {bar_date}: trade_count was invalid and normalized to None.")
            return None


def _ranges(
    dates: Iterable[date], expected_dates: Iterable[date] | None = None
) -> tuple[tuple[date, date], ...]:
    missing = set(dates)
    if not missing:
        return ()
    calendar = sorted(set(expected_dates) if expected_dates is not None else missing)
    ranges: list[tuple[date, date]] = []
    start: date | None = None
    previous: date | None = None
    for current in calendar:
        if current in missing:
            start = current if start is None else start
            previous = current
        elif start is not None and previous is not None:
            ranges.append((start, previous))
            start = previous = None
    if start is not None and previous is not None:
        ranges.append((start, previous))
    return tuple(ranges)


def _collapsed(values: Iterable[str | None]) -> str | tuple[str, ...] | None:
    unique = tuple(sorted({value for value in values if value}))
    if not unique:
        return None
    return unique[0] if len(unique) == 1 else unique


class SqlHistoricalDataRepository:
    def __init__(self, session: Session, validator: DailyBarValidator | None = None) -> None:
        self.session = session
        self.validator = validator or DailyBarValidator()

    def instrument(self, symbol: str, *, asset_type: str = "equity") -> Instrument:
        canonical = normalize_symbol(symbol)
        existing = self.session.scalar(
            select(Instrument).where(Instrument.canonical_symbol == canonical)
        )
        if existing is not None:
            return existing
        item = Instrument(
            canonical_symbol=canonical,
            asset_type=asset_type,
            is_active=True,
            base_currency="USD",
        )
        self.session.add(item)
        self.session.flush()
        return item

    def persist(self, dataset: ProviderDataset) -> PersistedDataset:
        adjustment = PriceAdjustment(dataset.adjustment)
        if dataset.imported_file_hash:
            duplicate = self.session.scalar(
                select(MarketDataset).where(
                    MarketDataset.imported_file_hash == dataset.imported_file_hash
                )
            )
            if duplicate is not None:
                return PersistedDataset(duplicate.id, duplicate=True)

        validation = self.validator.validate(dataset.bars)
        bars = validation.bars
        warnings = (*dataset.warnings, *validation.warnings, *validation.exclusions)
        coverage_dates = [bar.bar_date for bar in bars]
        metadata = sanitize_request_metadata(dataset.request_metadata)
        record = MarketDataset(
            provider=dataset.provider,
            source=dataset.source,
            feed=dataset.feed,
            timeframe=dataset.timeframe,
            adjustment_method=adjustment.value,
            retrieved_at=dataset.retrieved_at,
            coverage_start=min(coverage_dates, default=None),
            coverage_end=max(coverage_dates, default=None),
            quality_status="warning" if warnings else "valid",
            validation_warnings=json.dumps(warnings),
            override_priority=dataset.override_priority,
            imported_file_hash=dataset.imported_file_hash,
            request_metadata=json.dumps(metadata, default=_json_default, sort_keys=True),
        )
        self.session.add(record)
        self.session.flush()
        instruments = {symbol: self.instrument(symbol) for symbol in {bar.symbol for bar in bars}}
        self.session.add_all(
            DailyBar(
                instrument_id=instruments[bar.symbol].id,
                bar_date=bar.bar_date,
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                trade_count=bar.trade_count,
                vwap=bar.vwap,
                dataset_id=record.id,
            )
            for bar in bars
        )
        self.session.flush()
        return PersistedDataset(record.id)

    def _candidate_query(
        self, request: HistoricalRequest
    ) -> Select[tuple[DailyBar, Instrument, MarketDataset]]:
        return (
            select(DailyBar, Instrument, MarketDataset)
            .join(Instrument, DailyBar.instrument_id == Instrument.id)
            .join(MarketDataset, DailyBar.dataset_id == MarketDataset.id)
            .where(
                Instrument.canonical_symbol.in_(request.symbols),
                DailyBar.bar_date.between(request.start, request.end),
                MarketDataset.timeframe == request.timeframe,
                MarketDataset.adjustment_method == request.adjustment.value,
                MarketDataset.quality_status.in_(("valid", "warning")),
            )
            .order_by(
                Instrument.canonical_symbol,
                DailyBar.bar_date,
                MarketDataset.override_priority.desc(),
                MarketDataset.retrieved_at.desc(),
                MarketDataset.id.desc(),
            )
        )

    def coverage(self, request: HistoricalRequest) -> HistoricalCoverageResult:
        with repository_query():
            rows = self.session.execute(self._candidate_query(request)).all()
        selected: dict[tuple[str, date], tuple[DailyBar, MarketDataset]] = {}
        actionable_warnings: list[str] = []
        diagnostics: list[str] = []
        provenance: list[str] = []
        revisions: dict[tuple[str, str, str | None, int], set[tuple[str, date]]] = {}
        for bar, instrument, dataset in rows:
            key = (instrument.canonical_symbol, bar.bar_date)
            existing = selected.get(key)
            if existing is None:
                selected[key] = (bar, dataset)
                continue
            chosen_bar, chosen_dataset = existing
            if bar.close != chosen_bar.close:
                chosen_provenance = (
                    chosen_dataset.provider,
                    chosen_dataset.source,
                    chosen_dataset.feed,
                    chosen_dataset.override_priority,
                )
                candidate_provenance = (
                    dataset.provider,
                    dataset.source,
                    dataset.feed,
                    dataset.override_priority,
                )
                if chosen_provenance == candidate_provenance:
                    revisions.setdefault(chosen_provenance, set()).add(key)
                    continue
                actionable_warnings.append(
                    f"Conflicting {request.adjustment.value} close for {key[0]} on {key[1]}; "
                    f"selected {chosen_dataset.source} priority "
                    f"{chosen_dataset.override_priority} over {dataset.source} priority "
                    f"{dataset.override_priority}."
                )

        for (provider, source, feed, _priority), revised in sorted(
            revisions.items(), key=lambda item: repr(item[0])
        ):
            symbols = {symbol for symbol, _ in revised}
            dates = {bar_date for _, bar_date in revised}
            date_label = (
                str(next(iter(dates))) if len(dates) == 1 else f"{min(dates)} through {max(dates)}"
            )
            provenance.append(
                f"Historical data note: {provider.title()} updated {len(revised)} "
                f"{request.adjustment.value}-adjusted closing prices across "
                f"{len(symbols)} symbols on {date_label}; the newest "
                f"{feed.upper() if feed else source} values are in use."
            )

        by_symbol: dict[str, dict[date, tuple[DailyBar, MarketDataset]]] = {
            symbol: {} for symbol in request.symbols
        }
        for (symbol, bar_date), value in selected.items():
            by_symbol[symbol][bar_date] = value
        all_expected_sessions = {
            timestamp.date() for timestamp in market_session_index(request.start, request.end)
        }
        expected_by_symbol = {
            symbol: {day for day in all_expected_sessions if day >= request.required_start(symbol)}
            for symbol in request.symbols
        }
        missing_symbols = tuple(
            sorted(
                symbol
                for symbol, values in by_symbol.items()
                if expected_by_symbol[symbol] and not values
            )
        )
        missing_ranges = {
            symbol: _ranges(
                expected_by_symbol[symbol] - set(values),
                expected_by_symbol[symbol],
            )
            for symbol, values in by_symbol.items()
            if expected_by_symbol[symbol] - set(values)
        }
        for symbol, ranges in missing_ranges.items():
            rendered = ", ".join(
                str(start) if start == end else f"{start} to {end}" for start, end in ranges
            )
            diagnostics.append(f"Missing daily observations for {symbol}: {rendered}.")

        observed_index = sorted({bar_date for values in by_symbol.values() for bar_date in values})
        index = sorted(
            {
                *observed_index,
                *(day for expected in expected_by_symbol.values() for day in expected),
            }
        )
        frame_index = pd.DatetimeIndex(index)
        chosen_datasets: dict[int, MarketDataset] = {}
        freshness: dict[str, datetime | None] = {}
        # Collect (date, symbol, close) once per observed bar and pivot in one
        # vectorized pass instead of a scalar .loc assignment per observation,
        # which dominates coverage() cost at hundreds of symbols x years of bars.
        records: list[tuple[date, str, float]] = []
        for symbol, values in by_symbol.items():
            for bar_date, (bar, dataset) in values.items():
                records.append((bar_date, symbol, float(bar.close)))
                chosen_datasets[dataset.id] = dataset
            retrievals = [dataset.retrieved_at for _, dataset in values.values()]
            freshness[symbol] = max(retrievals, default=None)
        if records:
            long_frame = pd.DataFrame.from_records(records, columns=["bar_date", "symbol", "close"])
            long_frame["bar_date"] = pd.to_datetime(long_frame["bar_date"])
            frame = long_frame.pivot(index="bar_date", columns="symbol", values="close").reindex(
                index=frame_index, columns=request.symbols
            )
        else:
            frame = pd.DataFrame(index=frame_index, columns=request.symbols, dtype=float)
        frame = frame.sort_index()
        frame.attrs["last_price_dates"] = {
            symbol: max(values) for symbol, values in by_symbol.items() if values
        }
        frame.attrs["freshness"] = freshness
        frame.attrs["adjustment"] = request.adjustment.value
        coverage_dates = list(observed_index)
        sources = [dataset.source for dataset in chosen_datasets.values()]
        feeds = [dataset.feed for dataset in chosen_datasets.values()]
        for dataset in chosen_datasets.values():
            try:
                stored_warnings = json.loads(dataset.validation_warnings)
                for warning in stored_warnings:
                    if not _warning_applies_to_symbols(warning, request.symbols):
                        continue
                    if _OPTIONAL_NORMALIZATION_WARNING.fullmatch(str(warning)):
                        diagnostics.append(warning)
                    elif _NO_BARS_WARNING.fullmatch(str(warning)):
                        diagnostics.append(warning)
                    else:
                        actionable_warnings.append(warning)
            except (json.JSONDecodeError, TypeError):
                diagnostics.append(
                    f"Dataset {dataset.id} has unreadable stored validation warnings."
                )
        frame.attrs["dataset_ids"] = tuple(sorted(chosen_datasets))
        frame.attrs["source"] = _collapsed(sources) or "none"
        frame.attrs["feed"] = _collapsed(feeds)
        compacted_diagnostics = _compact_optional_normalization_warnings(diagnostics)
        frame.attrs["warnings"] = tuple(dict.fromkeys(actionable_warnings))
        frame.attrs["diagnostics"] = compacted_diagnostics
        frame.attrs["provenance"] = tuple(dict.fromkeys(provenance))
        complete = not missing_symbols and not missing_ranges
        usability = (
            "complete for the requested calculation"
            if complete
            else "not complete for calculations requiring every requested daily observation"
        )
        return HistoricalCoverageResult(
            data=frame,
            source=_collapsed(sources) or "none",
            feed=_collapsed(feeds),
            adjustment=request.adjustment.value,
            coverage_start=min(coverage_dates, default=None),
            coverage_end=max(coverage_dates, default=None),
            missing_symbols=missing_symbols,
            missing_date_ranges=missing_ranges,
            warnings=tuple(dict.fromkeys(actionable_warnings)),
            freshness=freshness,
            usable=complete,
            usability=usability,
            diagnostics=compacted_diagnostics,
            provenance=tuple(dict.fromkeys(provenance)),
        )

    def record_proxy(
        self,
        *,
        target_symbol: str,
        effective_from: date,
        reason: str,
        data_sufficiency_rationale: str,
        assignment_source: str,
        proxy_symbol: str | None = None,
        proxy_series: str | None = None,
        effective_to: date | None = None,
        confidence: Decimal | None = None,
    ) -> ProxyAssignment:
        if (proxy_symbol is None) == (proxy_series is None):
            raise ValueError("Specify exactly one proxy symbol or proxy series.")
        if assignment_source not in {"manual", "automatic"}:
            raise ValueError("Proxy assignment source must be manual or automatic.")
        if confidence is not None and not Decimal("0") <= confidence <= Decimal("1"):
            raise ValueError("Proxy confidence must be between zero and one.")
        target = self.instrument(target_symbol)
        proxy = self.instrument(proxy_symbol) if proxy_symbol else None
        assignment = ProxyAssignment(
            target_instrument_id=target.id,
            proxy_instrument_id=proxy.id if proxy else None,
            proxy_series=proxy_series,
            effective_from=effective_from,
            effective_to=effective_to,
            reason=reason,
            confidence=confidence,
            data_sufficiency_rationale=data_sufficiency_rationale,
            assignment_source=assignment_source,
        )
        self.session.add(assignment)
        self.session.flush()
        return assignment


class _RateLimiter:
    def __init__(self, requests_per_minute: int) -> None:
        self.interval = 60 / requests_per_minute if requests_per_minute > 0 else 0
        self._last_request = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            delay = self.interval - (time.monotonic() - self._last_request)
            if delay > 0:
                time.sleep(delay)
            self._last_request = time.monotonic()


_DEFAULT_ALPACA_RATE_LIMITER = _RateLimiter(200)


class AlpacaHistoricalProvider:
    name = "alpaca"

    def __init__(
        self,
        client: StockHistoricalDataClient | None = None,
        settings: Settings | None = None,
        *,
        requests_per_minute: int = 200,
    ) -> None:
        self.settings = settings or get_settings()
        if client is None:
            if not self.settings.alpaca_configured:
                raise HistoricalDataError("Alpaca market-data credentials are not configured.")
            client = StockHistoricalDataClient(
                api_key=self.settings.alpaca_api_key,
                secret_key=self.settings.alpaca_secret_key,
            )
        self.client = client
        self.rate_limiter = (
            _DEFAULT_ALPACA_RATE_LIMITER
            if requests_per_minute == 200
            else _RateLimiter(requests_per_minute)
        )

    def fetch(self, request: HistoricalRequest) -> ProviderDataset:
        feed_name = self.settings.alpaca_data_feed
        feed = {
            "iex": DataFeed.IEX,
            "sip": DataFeed.SIP,
            "delayed_sip": DataFeed.DELAYED_SIP,
        }.get(feed_name, DataFeed.IEX)
        adjustment = {
            PriceAdjustment.RAW: Adjustment.RAW,
            PriceAdjustment.SPLIT: Adjustment.SPLIT,
            PriceAdjustment.DIVIDEND: Adjustment.DIVIDEND,
            PriceAdjustment.TOTAL_RETURN: Adjustment.ALL,
        }[request.adjustment]
        provider_request = StockBarsRequest(
            symbol_or_symbols=list(request.symbols),
            timeframe=TimeFrame.Day,
            start=datetime.combine(request.start, datetime_time.min, tzinfo=timezone.utc),
            end=datetime.combine(request.end, datetime_time.max, tzinfo=timezone.utc),
            adjustment=adjustment,
            feed=feed,
        )
        self.rate_limiter.wait()
        with provider_fetch(
            symbol_count=len(request.symbols),
            start=request.start,
            end=request.end,
        ):
            frame = self.client.get_stock_bars(provider_request).df
        bars = self._bars(frame, request.symbols)
        returned = {bar.symbol for bar in bars}
        warnings = tuple(
            f"Alpaca returned no {request.adjustment.value} daily bars for {symbol}."
            for symbol in request.symbols
            if symbol not in returned
        )
        metadata = sanitize_request_metadata(
            {
                "symbols": request.symbols,
                "start": request.start,
                "end": request.end,
                "timeframe": request.timeframe,
                "adjustment": request.adjustment.value,
                "feed": feed_name,
            },
            sensitive_values=(
                getattr(self.settings, "alpaca_api_key", ""),
                getattr(self.settings, "alpaca_secret_key", ""),
            ),
        )
        return ProviderDataset(
            provider=self.name,
            source="alpaca_historical",
            feed=feed_name,
            timeframe=request.timeframe,
            adjustment=request.adjustment,
            retrieved_at=datetime.now(timezone.utc),
            bars=bars,
            request_metadata=metadata,
            warnings=warnings,
            override_priority=100,
        )

    @staticmethod
    def _bars(frame: pd.DataFrame, requested_symbols: Sequence[str]) -> tuple[BarValue, ...]:
        if frame.empty:
            return ()
        rows = frame.reset_index()
        if "symbol" not in rows:
            rows["symbol"] = requested_symbols[0]
        timestamp_column = "timestamp" if "timestamp" in rows else rows.columns[0]
        result: list[BarValue] = []
        for row in rows.to_dict(orient="records"):
            raw_timestamp = row.get(timestamp_column)
            try:
                bar_date: object = pd.Timestamp(raw_timestamp).date()
            except (TypeError, ValueError):
                bar_date = raw_timestamp
            result.append(
                BarValue(
                    symbol=row.get("symbol"),
                    bar_date=bar_date,
                    open=row.get("open"),
                    high=row.get("high"),
                    low=row.get("low"),
                    close=row.get("close"),
                    volume=_provider_optional_value(row.get("volume")),
                    trade_count=_provider_optional_value(row.get("trade_count")),
                    vwap=_provider_optional_value(row.get("vwap")),
                )
            )
        return tuple(result)


class NegativeGapCache:
    """Process-local TTL suppression for provider-confirmed empty bounded ranges."""

    def __init__(self, ttl: timedelta = timedelta(hours=24)) -> None:
        self.ttl = ttl
        self._entries: dict[tuple[str, date, date, PriceAdjustment, str], datetime] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(
        symbol: str,
        start: date,
        end: date,
        adjustment: PriceAdjustment,
        timeframe: str,
    ) -> tuple[str, date, date, PriceAdjustment, str]:
        return (normalize_symbol(symbol), start, end, adjustment, timeframe)

    def contains(
        self,
        symbol: str,
        start: date,
        end: date,
        adjustment: PriceAdjustment,
        timeframe: str,
        *,
        now: datetime,
    ) -> bool:
        key = self._key(symbol, start, end, adjustment, timeframe)
        with self._lock:
            expires_at = self._entries.get(key)
            if expires_at is None:
                return False
            if expires_at <= now:
                self._entries.pop(key, None)
                return False
            return True

    def record(
        self,
        symbol: str,
        start: date,
        end: date,
        adjustment: PriceAdjustment,
        timeframe: str,
        *,
        now: datetime,
    ) -> None:
        with self._lock:
            self._entries[self._key(symbol, start, end, adjustment, timeframe)] = now + self.ttl


class HistoricalDataService:
    """Resolve durable data first; ordinary refreshes fetch only initial data and stale tails."""

    def __init__(
        self,
        repository: SqlHistoricalDataRepository,
        provider: HistoricalDataProvider,
        *,
        stale_after: timedelta = timedelta(hours=12),
        clock: Callable[[], datetime] | None = None,
        negative_gap_cache: NegativeGapCache | None = None,
    ) -> None:
        self.repository = repository
        self.provider = provider
        self.stale_after = stale_after
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.negative_gap_cache = negative_gap_cache or NegativeGapCache()

    def get(
        self,
        request: HistoricalRequest,
        *,
        refresh: bool = True,
        repair_missing: bool = False,
    ) -> HistoricalCoverageResult:
        cached = self.repository.coverage(request)
        if not refresh:
            return cached
        now = self.clock()
        cutoff = min(request.end, completed_session_cutoff(now))
        completed_sessions = market_session_index(
            request.start,
            cutoff,
            now=now,
            completed_only=False,
        )
        effective_end = completed_sessions[-1].date() if not completed_sessions.empty else None
        stale_symbols = {
            symbol
            for symbol, fetched_at in cached.freshness.items()
            if fetched_at is None or now - _aware(fetched_at) > self.stale_after
        }
        if effective_end is None:
            return cached
        symbols_by_range: dict[tuple[date, date], set[str]] = {}
        for symbol in request.symbols:
            values = (
                cached.data[symbol].dropna() if symbol in cached.data else pd.Series(dtype=float)
            )
            if values.empty:
                fetch_start = request.required_start(symbol)
                if fetch_start <= effective_end:
                    symbols_by_range.setdefault((fetch_start, effective_end), set()).add(symbol)
                continue

            if repair_missing:
                for missing_start, missing_end in cached.missing_date_ranges.get(symbol, ()):
                    if missing_start <= effective_end:
                        symbols_by_range.setdefault(
                            (missing_start, min(missing_end, effective_end)), set()
                        ).add(symbol)

            if symbol not in stale_symbols:
                continue
            latest = pd.Timestamp(values.index.max()).date()
            tail_start = latest
            if tail_start <= effective_end:
                symbols_by_range.setdefault((tail_start, effective_end), set()).add(symbol)

        for (range_start, range_end), symbols in sorted(symbols_by_range.items()):
            fetch_start = max(range_start, request.start)
            fetch_end = min(range_end, effective_end) if effective_end is not None else None
            if fetch_end is None or fetch_start > fetch_end:
                continue
            eligible_symbols = tuple(
                sorted(
                    symbol
                    for symbol in symbols
                    if repair_missing
                    or not self.negative_gap_cache.contains(
                        symbol,
                        fetch_start,
                        fetch_end,
                        request.adjustment,
                        request.timeframe,
                        now=now,
                    )
                )
            )
            if not eligible_symbols:
                continue
            response = self.provider.fetch(
                HistoricalRequest(
                    eligible_symbols,
                    fetch_start,
                    fetch_end,
                    request.adjustment,
                    request.timeframe,
                )
            )
            self.repository.persist(response)
            returned_symbols = {bar.symbol for bar in response.bars}
            for symbol in set(eligible_symbols) - returned_symbols:
                self.negative_gap_cache.record(
                    symbol,
                    fetch_start,
                    fetch_end,
                    request.adjustment,
                    request.timeframe,
                    now=now,
                )
        return self.repository.coverage(request)


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


class CsvHistoricalImporter:
    """Validate Stooq-like daily CSV without inferring dividend adjustment."""

    def __init__(self, repository: SqlHistoricalDataRepository) -> None:
        self.repository = repository

    def import_bytes(
        self,
        content: bytes,
        *,
        adjustment: PriceAdjustment | str | None,
        source: str = "stooq_csv",
        feed: str | None = None,
        override_priority: int = 50,
        imported_at: datetime | None = None,
    ) -> PersistedDataset:
        if adjustment is None:
            raise DatasetValidationError(
                "CSV adjustment metadata is required; Stooq dividend adjustment is not assumed."
            )
        try:
            parsed_adjustment = PriceAdjustment(adjustment)
        except ValueError as exc:
            raise DatasetValidationError(
                f"Unsupported adjustment metadata; expected one of {sorted(ALLOWED_ADJUSTMENTS)}."
            ) from exc
        file_hash = hashlib.sha256(content).hexdigest()
        existing = self.repository.session.scalar(
            select(MarketDataset).where(MarketDataset.imported_file_hash == file_hash)
        )
        if existing is not None:
            return PersistedDataset(existing.id, duplicate=True)
        try:
            frame = pd.read_csv(io.BytesIO(content))
        except Exception as exc:
            raise DatasetValidationError("CSV could not be parsed.") from exc
        columns = {str(column).strip().lower().strip("<>"): column for column in frame.columns}
        required = {"symbol", "date", "open", "high", "low", "close"}
        missing = sorted(required - set(columns))
        if missing:
            raise DatasetValidationError(f"CSV is missing required columns: {', '.join(missing)}.")
        if frame.empty:
            raise DatasetValidationError("CSV must contain at least one daily bar.")
        bars: list[BarValue] = []
        for row_number, row in enumerate(frame.to_dict(orient="records"), start=2):
            try:
                parsed_date = pd.to_datetime(row[columns["date"]], errors="raise").date()
                symbol = normalize_symbol(str(row[columns["symbol"]]))
                if not symbol or symbol in {"NAN", "NONE"}:
                    raise DatasetValidationError("symbol is required")
                trade_value = _provider_optional_value(row.get(columns.get("trade count")))
                bars.append(
                    BarValue(
                        symbol=symbol,
                        bar_date=parsed_date,
                        open=row[columns["open"]],
                        high=row[columns["high"]],
                        low=row[columns["low"]],
                        close=row[columns["close"]],
                        volume=_provider_optional_value(row.get(columns.get("volume"))),
                        trade_count=trade_value,
                        vwap=_provider_optional_value(row.get(columns.get("vwap"))),
                    )
                )
            except (DatasetValidationError, ValueError, TypeError) as exc:
                raise DatasetValidationError(f"Invalid CSV row {row_number}: {exc}") from exc
        validation = self.repository.validator.validate(bars)
        if validation.exclusions:
            raise DatasetValidationError(
                "CSV import rejected because one or more rows were invalid: "
                + " ".join(validation.exclusions)
            )
        return self.repository.persist(
            ProviderDataset(
                provider="csv",
                source=source,
                feed=feed,
                timeframe="1Day",
                adjustment=parsed_adjustment,
                retrieved_at=imported_at or datetime.now(timezone.utc),
                bars=validation.bars,
                request_metadata={
                    "format": "stooq-like-daily-csv",
                    "row_count": len(validation.bars),
                    "adjustment_supplied_by_importer": parsed_adjustment.value,
                },
                warnings=validation.warnings,
                override_priority=override_priority,
                imported_file_hash=file_hash,
            )
        )


def _is_missing(value: object) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _provider_optional_value(value: object) -> object | None:
    if _is_missing(value):
        return None
    return value
