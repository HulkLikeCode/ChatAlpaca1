from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date
from time import perf_counter

LOGGER = logging.getLogger(__name__)


@dataclass
class LoadProfile:
    """Credential-free timings and acquisition counts for one Streamlit rerun."""

    started_at: float = field(default_factory=perf_counter)
    phases: dict[str, float] = field(default_factory=dict)
    repository_query_seconds: float = 0.0
    provider_fetch_seconds: float = 0.0
    provider_requests: int = 0
    missing_fetch_attempts: list[dict[str, object]] = field(default_factory=list)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        started = perf_counter()
        try:
            yield
        finally:
            self.phases[name] = self.phases.get(name, 0.0) + perf_counter() - started

    def summary(self) -> dict[str, object]:
        return {
            "total_seconds": round(perf_counter() - self.started_at, 6),
            "phases": {name: round(value, 6) for name, value in self.phases.items()},
            "repository_query_seconds": round(self.repository_query_seconds, 6),
            "provider_fetch_seconds": round(self.provider_fetch_seconds, 6),
            "provider_requests": self.provider_requests,
            "missing_fetch_attempts": self.missing_fetch_attempts,
        }


_ACTIVE_PROFILE: ContextVar[LoadProfile | None] = ContextVar(
    "chat_alpaca_active_load_profile",
    default=None,
)


@contextmanager
def profile_rerun() -> Iterator[LoadProfile]:
    profile = LoadProfile()
    token = _ACTIVE_PROFILE.set(profile)
    try:
        yield profile
    finally:
        _ACTIVE_PROFILE.reset(token)
        LOGGER.info("Streamlit load profile: %s", json.dumps(profile.summary(), sort_keys=True))


@contextmanager
def repository_query() -> Iterator[None]:
    started = perf_counter()
    try:
        yield
    finally:
        if profile := _ACTIVE_PROFILE.get():
            profile.repository_query_seconds += perf_counter() - started


@contextmanager
def provider_fetch(
    *,
    symbol_count: int,
    start: date,
    end: date,
) -> Iterator[None]:
    profile = _ACTIVE_PROFILE.get()
    if profile is not None:
        profile.provider_requests += 1
        profile.missing_fetch_attempts.append(
            {
                "symbol_count": symbol_count,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "calendar_days": (end - start).days + 1,
            }
        )
    started = perf_counter()
    try:
        yield
    finally:
        if profile is not None:
            profile.provider_fetch_seconds += perf_counter() - started
