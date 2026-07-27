from datetime import date, datetime
from zoneinfo import ZoneInfo

from chat_alpaca.market_calendar import format_eastern_timestamp, market_session_index


def test_eastern_timestamp_is_compact_and_daylight_aware() -> None:
    assert (
        format_eastern_timestamp(datetime(2026, 7, 20, 19, 42, tzinfo=ZoneInfo("UTC")))
        == "7/20/26 3:42pm EDT"
    )
    assert (
        format_eastern_timestamp(datetime(2026, 1, 20, 19, 42, tzinfo=ZoneInfo("UTC")))
        == "1/20/26 2:42pm EST"
    )
    assert format_eastern_timestamp(None) == "—"


def test_market_sessions_exclude_holidays_and_in_progress_date() -> None:
    sessions = market_session_index(
        date(2026, 5, 22),
        date(2026, 7, 20),
        now=datetime(2026, 7, 20, 10, tzinfo=ZoneInfo("America/New_York")),
    )
    dates = set(sessions.date)

    assert date(2026, 5, 25) not in dates  # Memorial Day
    assert date(2026, 6, 19) not in dates  # Juneteenth
    assert date(2026, 7, 3) not in dates  # observed Independence Day
    assert date(2026, 7, 20) not in dates  # no completed daily close yet
    assert date(2026, 7, 17) in dates


def test_market_sessions_include_known_completed_trading_days() -> None:
    sessions = market_session_index(
        date(2026, 4, 2),
        date(2026, 4, 6),
        now=datetime(2026, 4, 7, 9, tzinfo=ZoneInfo("America/New_York")),
    )

    assert list(sessions.date) == [date(2026, 4, 2), date(2026, 4, 6)]


def test_session_is_available_after_daily_bar_delay() -> None:
    sessions = market_session_index(
        date(2026, 7, 20),
        date(2026, 7, 20),
        now=datetime(2026, 7, 20, 16, 16, tzinfo=ZoneInfo("America/New_York")),
    )

    assert list(sessions.date) == [date(2026, 7, 20)]


def test_ad_hoc_market_closures_are_excluded_with_surrounding_sessions_present() -> None:
    bush_mourning = set(
        market_session_index(
            date(2018, 12, 4),
            date(2018, 12, 6),
            completed_only=False,
        ).date
    )
    carter_mourning = set(
        market_session_index(
            date(2025, 1, 8),
            date(2025, 1, 10),
            completed_only=False,
        ).date
    )

    assert bush_mourning == {date(2018, 12, 4), date(2018, 12, 6)}
    assert carter_mourning == {date(2025, 1, 8), date(2025, 1, 10)}
