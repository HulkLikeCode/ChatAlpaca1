from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import streamlit_app as dashboard
from chat_alpaca.bootstrap import (
    _reset_bootstrap_state_for_tests,
    initialize_application,
)
from chat_alpaca.config import get_settings
from chat_alpaca.db import get_engine, get_session_factory, session_scope
from chat_alpaca.historical_data import (
    BarValue,
    PriceAdjustment,
    ProviderDataset,
    SqlHistoricalDataRepository,
)
from chat_alpaca.market_calendar import market_session_index
from chat_alpaca.models import HoldingLot, Portfolio
from chat_alpaca.portfolio_service import TransactionDraft, record_transaction
from chat_alpaca.presentation import date_preset_range, retirement_date_for_horizon
from chat_alpaca.reports import HistoricalDataRequest
from chat_alpaca.scenarios import ScenarioType
from chat_alpaca.theme import THEME_CSS, VIOLET_COLOR, purple_header_table
from streamlit_app import cached_historical_data, dollars

APP_FILE = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
SELECT_PORTFOLIO_OPTION = "__select_portfolio__"


def synthetic_transaction(
    transaction_date: date,
    kind: str,
    cash_delta: str,
    *,
    symbol: str | None = None,
    quantity: str | None = None,
    price: str | None = None,
) -> TransactionDraft:
    return TransactionDraft(
        transaction_date,
        kind.replace("_", " ").title(),
        kind,
        symbol,
        f"Synthetic {kind.replace('_', ' ')}",
        Decimal(quantity) if quantity is not None else None,
        Decimal(price) if price is not None else None,
        None,
        Decimal(cash_delta),
    )


@pytest.fixture(scope="module", autouse=True)
def isolated_app_database(tmp_path_factory: pytest.TempPathFactory):
    """Give AppTest deterministic synthetic ledger data, independent of ignored files."""
    database_path = tmp_path_factory.mktemp("streamlit-app") / "app.db"
    previous_database_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = f"sqlite:///{database_path}"
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    _reset_bootstrap_state_for_tests()
    cached_historical_data.clear()

    portfolios = initialize_application()
    synthetic_transactions = (
        (
            portfolios[0].id,
            synthetic_transaction(date(2026, 5, 15), "cash_adjustment", "1000"),
        ),
        (
            portfolios[0].id,
            synthetic_transaction(
                date(2026, 5, 15),
                "opening_position",
                "0",
                symbol="AAPL",
                quantity="4",
                price="100",
            ),
        ),
        (
            portfolios[0].id,
            synthetic_transaction(
                date(2026, 6, 15),
                "dividend",
                "12.50",
                symbol="AAPL",
            ),
        ),
        (
            portfolios[1].id,
            synthetic_transaction(date(2026, 5, 15), "cash_adjustment", "2000"),
        ),
        (
            portfolios[1].id,
            synthetic_transaction(
                date(2026, 5, 15),
                "opening_position",
                "0",
                symbol="MSFT",
                quantity="5",
                price="200",
            ),
        ),
        (
            portfolios[1].id,
            synthetic_transaction(date(2026, 6, 16), "interest", "5"),
        ),
    )
    with session_scope() as session:
        for portfolio_id, transaction in synthetic_transactions:
            record_transaction(session, portfolio_id, transaction, source="test")

    yield

    get_engine().dispose()
    get_session_factory.cache_clear()
    get_engine.cache_clear()
    _reset_bootstrap_state_for_tests()
    cached_historical_data.clear()
    if previous_database_url is None:
        os.environ.pop("DATABASE_URL", None)
    else:
        os.environ["DATABASE_URL"] = previous_database_url
    get_settings.cache_clear()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "$0"),
        (1234, "$1,234"),
        (-1234, "$-1,234"),
        (1234.56, "$1,235"),
        (123456789, "$123,456,789"),
    ],
)
def test_dollars_preserves_whole_dollar_formatting(value: object, expected: str) -> None:
    assert dollars(value) == expected


def viewer_app(page: str = "Overview") -> AppTest:
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.session_state["access_role"] = "user"
    app.session_state["active_page"] = page
    return app.run()


def performance_table_html(app: AppTest) -> str:
    return next(
        item.value
        for item in app.markdown
        if isinstance(item.value, str)
        and item.value.startswith('<div class="portfolio-performance-scroll"')
    )


def test_warm_cache_survives_transient_provider_refresh_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = HistoricalDataRequest(
        ("AAPL",),
        date(2026, 7, 20),
        date(2026, 7, 24),
        "portfolio_accounting",
    )
    cached = pd.DataFrame(
        {"AAPL": [200.0]},
        index=pd.to_datetime(["2026-07-24"]),
    )

    def fail_refresh(_request: HistoricalDataRequest) -> pd.DataFrame:
        raise TimeoutError("provider detail must not reach the user")

    def cache_only(received: HistoricalDataRequest, *, refresh: bool = True) -> pd.DataFrame:
        assert received == request
        assert not refresh
        return cached

    monkeypatch.setattr(dashboard, "cached_historical_data", fail_refresh)
    monkeypatch.setattr(dashboard, "acquire_historical_data", cache_only)

    result, note = dashboard._historical_data_with_cache_fallback(request)

    pd.testing.assert_frame_equal(result, cached)
    assert note == "The provider refresh failed; cached confirmed market data is being shown."
    assert "provider detail" not in note


def test_cold_cache_and_provider_failure_remain_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = HistoricalDataRequest(
        ("SPY",),
        date(2026, 7, 20),
        date(2026, 7, 24),
        "benchmark_total_return",
    )

    def fail_refresh(_request: HistoricalDataRequest) -> pd.DataFrame:
        raise TimeoutError("provider detail must not reach the user")

    def empty_cache(received: HistoricalDataRequest, *, refresh: bool = True) -> pd.DataFrame:
        assert received == request
        assert not refresh
        return pd.DataFrame()

    monkeypatch.setattr(dashboard, "cached_historical_data", fail_refresh)
    monkeypatch.setattr(dashboard, "acquire_historical_data", empty_cache)

    result, note = dashboard._historical_data_with_cache_fallback(request)

    assert result.empty
    assert note is not None
    assert "no cached data is available" in note
    assert "provider detail" not in note


def test_unauthenticated_app_only_renders_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADMIN_PASSWORD", "admin-test-password")
    monkeypatch.setenv("USER_PASSWORD", "user-test-password")
    get_settings.cache_clear()
    try:
        app = AppTest.from_file(APP_FILE, default_timeout=30)
        app.session_state["active_page"] = "Manage"
        app.run()
    finally:
        get_settings.cache_clear()

    assert not app.exception
    assert [item.label for item in app.text_input] == ["Password"]
    assert not app.tabs


@pytest.mark.parametrize(
    ("password", "expected_role", "has_admin_controls"),
    [
        ("admin-test-password", "admin", True),
        ("user-test-password", "user", False),
    ],
)
def test_password_selects_the_expected_permission_role(
    monkeypatch: pytest.MonkeyPatch,
    password: str,
    expected_role: str,
    has_admin_controls: bool,
) -> None:
    monkeypatch.setenv("ADMIN_PASSWORD", "admin-test-password")
    monkeypatch.setenv("USER_PASSWORD", "user-test-password")
    get_settings.cache_clear()
    try:
        app = AppTest.from_file(APP_FILE, default_timeout=30)
        app.session_state["active_page"] = "Manage"
        app.run()
        app.text_input[0].set_value(password)
        next(item for item in app.button if item.label == "Sign in").click().run()
    finally:
        get_settings.cache_clear()

    assert app.session_state["access_role"] == expected_role
    assert ("transaction_target" in [item.key for item in app.selectbox]) is has_admin_controls
    trade_app = AppTest.from_file(APP_FILE, default_timeout=30)
    trade_app.session_state["access_role"] = expected_role
    trade_app.session_state["active_page"] = "Trade"
    trade_app.run()
    assert (
        "Submit assigned order" in [item.label for item in trade_app.button]
    ) is has_admin_controls


def test_read_only_app_renders_overview_and_lazy_navigation() -> None:
    app = viewer_app()

    assert not app.exception
    assert not any("portfolios · benchmarks · Alpaca orders" in item.value for item in app.markdown)
    assert [tab.label for tab in app.tabs] == [
        "Overview",
        "Monitor",
        "Compare",
        "Forecast",
        "Hypothetical",
        "Manage",
        "Trade",
        "Architecture",
    ]
    assert any("portfolio-card" in text.value for text in app.markdown)
    assert "Selected Totals" not in [item.label for item in app.metric]
    currency_metrics = [str(item.value) for item in app.metric if str(item.value).startswith("$")]
    assert currency_metrics
    assert all("." not in value for value in currency_metrics)
    assert not app.checkbox
    assert any(item.label.startswith("Portfolios · Applied:") for item in app.multiselect)
    portfolio_selector = next(
        item for item in app.multiselect if item.label.startswith("Portfolios · Applied:")
    )
    assert portfolio_selector.value == ["__all_portfolios__"]
    assert [item.label for item in app.date_input] == ["Custom Start", "Custom End"]
    assert app.date_input[0].value == date(2026, 5, 15)
    assert "Exact holdings" in [item.label for item in app.expander]
    assert "By portfolio / lot" in app.radio[0].options
    gain_loss = performance_table_html(app)
    assert "<table" in gain_loss
    assert '<th scope="col" class="text-cell">Portfolio</th>' in gain_loss
    assert '<th scope="col" class="numeric-cell">Cash</th>' in gain_loss
    assert "$" in gain_loss
    assert "Cash positions" not in [item.label for item in app.expander]
    assert not any("latest market value" in item.value for item in app.markdown)

    portfolio_grid = next(
        item.value for item in app.markdown if item.value.startswith('<div class="portfolio-grid">')
    )
    assert portfolio_grid.count('<div class="portfolio-card">') > 1
    assert "CDT Div" in portfolio_grid
    assert portfolio_grid.index("Cash:") < portfolio_grid.index("CDT Div:")
    assert ".00" not in portfolio_grid
    assert "symbols" not in portfolio_grid
    assert "\n" not in portfolio_grid
    assert "Portfolio values" not in [item.label for item in app.expander]
    assert any("performance-status" in item.value for item in app.markdown)
    assert not app.get("file_uploader")
    assert "Record transaction" not in [item.label for item in app.button]
    assert "Submit assigned order" not in [item.label for item in app.button]


def test_metric_and_portfolio_cards_share_compact_theme_dimensions() -> None:
    assert '[data-testid="stMetricLabel"]' in THEME_CSS
    assert "color: var(--violet) !important" in THEME_CSS
    assert THEME_CSS.count("min-height: 104px") == 2
    assert THEME_CSS.count("padding: .72rem .85rem") == 2
    assert ".portfolio-card .value {color: var(--ink); font-size: 1.55rem" in THEME_CSS


def test_header_rollover_and_alerts_use_narrow_theme_selectors() -> None:
    assert 'header[data-testid="stHeader"] {' in THEME_CSS
    assert "pointer-events: none" in THEME_CSS
    assert '[data-testid="stToolbar"]:hover' in THEME_CSS
    assert '[data-testid="stToolbar"]:focus-within' in THEME_CSS
    assert 'header[data-testid="stHeader"]:hover' not in THEME_CSS
    assert '[data-testid="stAlert"]' in THEME_CSS
    assert "var(--cyan)" in THEME_CSS
    for prohibited in ("#ff0000", "#00ff00", "#ffff00", "#ffa500"):
        assert prohibited not in THEME_CSS.lower()


def test_purple_header_style_is_scoped_to_the_table_header() -> None:
    styled = purple_header_table(pd.DataFrame({"Alpha": [1.0]}))

    assert styled.table_styles == [{"selector": "th", "props": [("color", VIOLET_COLOR)]}]


def test_historical_data_notes_are_subdued_but_essential_warnings_are_actionable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captions: list[str] = []
    warnings: list[str] = []
    monkeypatch.setattr(dashboard.st, "caption", captions.append)
    monkeypatch.setattr(dashboard.st, "warning", warnings.append)

    note = (
        "Historical data note: CRML VWAP was unavailable for 5 sessions "
        "from 7/18/22 through 7/22/22; confirmed OHLC values remain usable."
    )
    essential = "CRML 2022-07-18: prices must be positive."
    dashboard._render_warning(note)
    dashboard._render_warning(essential)

    assert captions == [note]
    assert warnings == [essential]


def test_gain_loss_table_reconciles_display_and_scopes_numeric_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_row = SimpleNamespace(
        portfolio="Example",
        total_portfolio_value=187_600.0,
        holdings_market_value=127_850.0,
        cash=59_750.0,
        all_time=1_000.0,
        daily=200.0,
        custom=300.0,
        alpha=0.0123,
        beta=0.95,
        alpha_beta_observations=60,
    )
    captured: dict[str, object] = {}

    def capture(data, **kwargs) -> None:
        captured["html"] = data
        captured.update(kwargs)

    monkeypatch.setattr(dashboard.st, "markdown", capture)

    dashboard._render_portfolio_performance_table(
        SimpleNamespace(rows=(source_row,)),
        regular_market_hours=False,
        pulse=None,
        fresh_portfolios=set(),
        key_prefix="test",
    )

    html = captured["html"]
    assert "$187,600" in html
    assert "$127,800" in html
    assert "$59,800" in html
    assert source_row.total_portfolio_value == 187_600
    assert source_row.holdings_market_value == 127_850
    assert source_row.cash == 59_750

    assert '<th scope="col" class="text-cell">Portfolio</th>' in html
    assert html.count('<th scope="col" class="numeric-cell">') == 9
    assert html.count('class="numeric-cell"') >= 18
    assert 'role="region"' in html
    assert 'tabindex="0"' in html
    assert captured["unsafe_allow_html"] is True


def test_gain_loss_table_escapes_dynamic_text_and_preserves_stale_styling() -> None:
    row = SimpleNamespace(
        portfolio="<script>alert('x')</script>",
        total_portfolio_value=300.0,
        holdings_market_value=200.0,
        cash=100.0,
        all_time=10.0,
        daily=5.0,
        custom=2.0,
        alpha=None,
        beta=None,
        alpha_beta_observations=0,
    )

    html = dashboard._portfolio_performance_table_html(
        SimpleNamespace(rows=(row,)),
        regular_market_hours=True,
        pulse=object(),
        fresh_portfolios=set(),
    )

    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert 'class="numeric-cell stale-value"' in html
    assert ".portfolio-performance-table .numeric-cell {text-align: right;}" in THEME_CSS
    assert "overflow-x: auto" in THEME_CSS


def test_master_strip_uses_reconciled_display_rounding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    portfolio = Portfolio(id=999, name="Rounded", cash=Decimal("59750"))
    portfolio.holdings = [
        HoldingLot(
            symbol="ABC",
            shares=Decimal("1"),
            acquired_on=date(2026, 1, 1),
            cost_basis=Decimal("100"),
        )
    ]
    closes = pd.DataFrame(
        {"ABC": [127_850.0]},
        index=pd.to_datetime(["2026-01-02"]),
    )
    context = dashboard.build_portfolio_calculation_context(
        [portfolio],
        closes,
        include_reconstruction=False,
    )
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        dashboard.st,
        "markdown",
        lambda value, **kwargs: captured.update(html=value, **kwargs),
    )

    dashboard.render_master_valuation_summary([portfolio], closes, context)

    html = str(captured["html"])
    assert "$187,600" in html
    assert "$127,800" in html
    assert "$59,800" in html


@pytest.mark.parametrize("page", ["Manage", "Trade", "Architecture"])
def test_non_analytics_pages_do_not_require_deep_history(page: str) -> None:
    assert not dashboard.page_requires_deep_history(page)


@pytest.mark.parametrize(
    "page",
    ["Overview", "Monitor", "Compare", "Forecast", "Hypothetical"],
)
def test_analytics_pages_require_lazy_deep_history(page: str) -> None:
    assert dashboard.page_requires_deep_history(page)


def test_master_valuation_path_uses_lightweight_held_symbol_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    portfolio = Portfolio(id=999, name="Current", cash=Decimal("0"))
    portfolio.holdings = [
        HoldingLot(
            symbol="AAPL",
            shares=Decimal("1"),
            acquired_on=date(2018, 1, 1),
            cost_basis=Decimal("10"),
        )
    ]
    captured: dict[str, HistoricalDataRequest] = {}

    def acquire(request: HistoricalDataRequest):
        captured["request"] = request
        return pd.DataFrame(), None

    monkeypatch.setattr(dashboard, "_historical_data_with_cache_fallback", acquire)

    dashboard.get_prices([portfolio], date(2018, 1, 1), date.today())

    request = captured["request"]
    assert request.symbols == ("AAPL",)
    assert request.start == date.today() - timedelta(days=14)


def test_comparison_defaults_to_spy_benchmark() -> None:
    app = viewer_app("Compare")

    benchmark_selector = next(item for item in app.multiselect if item.label == "Benchmark ETFs")
    assert benchmark_selector.value == ["SPY"]
    assert benchmark_selector.options == [
        "SPY — S&P 500 large-cap U.S. equity benchmark ETF",
        "QQQ — Nasdaq-100 large growth and technology-heavy benchmark ETF",
        "IWM — Russell 2000 small-cap U.S. equity benchmark ETF",
        "DIA — Dow Jones Industrial Average blue-chip U.S. equity benchmark ETF",
        "VTI — Total U.S. stock market benchmark ETF",
        "VT — Vanguard total world stock market benchmark ETF",
        "EFA — Developed markets ex-U.S. equity benchmark ETF",
        "EEM — Emerging markets equity benchmark ETF",
        "AGG — U.S. aggregate bond market benchmark ETF",
        "BND — Total U.S. bond market benchmark ETF",
        "TLT — Long-term U.S. Treasury bond benchmark ETF",
        "IEF — Intermediate-term U.S. Treasury bond benchmark ETF",
        "SHY — Short-term U.S. Treasury bond benchmark ETF",
        "LQD — Investment-grade U.S. corporate bond benchmark ETF",
    ]
    extras = next(item for item in app.multiselect if item.label == "Additional stocks or ETFs")
    assert extras.proto.accept_new_options
    assert extras.proto.placeholder == "Start typing a ticker or security name"


def test_portfolio_income_chart_uses_two_purple_series() -> None:
    app = viewer_app("Overview")

    income_chart = json.loads(app.get("plotly_chart")[0].proto.spec)

    assert [trace["marker"]["color"] for trace in income_chart["data"]] == [
        "#9B72FF",
        "#D0B7FF",
    ]


def test_monitor_consolidates_movers_and_simplifies_freshness() -> None:
    app = viewer_app("Monitor")

    movers = next(
        item.value
        for item in app.dataframe
        if "Daily change" in item.value and "Share of net daily P/L" in item.value
    )
    assert movers.columns[movers.columns.get_loc("Staleness reason") + 1] == "Portfolio"
    assert movers["Symbol"].is_unique
    assert "Freshness" not in movers
    assert any("stale-symbol-alert" in item.value for item in app.markdown)
    portfolio_contribution = next(
        item.value
        for item in app.dataframe
        if "Portfolio" in item.value
        and "Daily contribution" in item.value
        and "Realized volatility" in item.value
    )
    assert list(portfolio_contribution.columns) == [
        "Portfolio",
        "Daily contribution",
        "Share of net daily P/L",
        "Value",
        "Staleness reason",
        "Realized volatility",
        "21-session SPY correlation",
    ]
    assert not app.metric


def test_forecast_target_and_methodology_render_together() -> None:
    app = viewer_app("Forecast")

    target = next(item for item in app.number_input if item.label == "Target portfolio value ($)")
    assert target.disabled
    next(item for item in app.checkbox if item.label == "Set a target value").check().run()

    target = next(item for item in app.number_input if item.label == "Target portfolio value ($)")
    assert not target.disabled
    assert any(item.label.startswith("Chance of reaching") for item in app.metric)
    assert any("10,000 reproducible monthly" in item.value for item in app.caption)
    assert "Projection scope" not in [item.label for item in app.selectbox]
    assert "Scenario preset" not in [item.label for item in app.selectbox]
    horizon = next(item for item in app.select_slider if item.label == "Forecast horizon (years)")
    assert horizon.value == 10
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert {"75th percentile", "95th percentile"} <= {trace.get("name") for trace in chart["data"]}
    assert [trace.get("name") for trace in chart["data"][:5]] == [
        "95th percentile",
        "5th–95th percentile",
        "75th percentile",
        "25th–75th percentile",
        "Median scenario",
    ]
    assert all(trace.get("hoverinfo") == "skip" for trace in chart["data"][:5])
    assert chart["data"][5]["name"] == "Sorted percentile values"
    assert chart["data"][5]["showlegend"] is False
    assert any(item.value.startswith("Forecast scope:") for item in app.caption)


def test_deterministic_v15_2_controls_are_visible_and_use_independent_defaults() -> None:
    app = viewer_app("Forecast")

    scenario = next(item for item in app.selectbox if item.label == "Scenario")
    assert scenario.value == ScenarioType.AS_IS
    assert scenario.options == [
        "As Is",
        "Market Decline",
        "Holding Decline",
        "Dividend Reduction",
        "Inflation Increase",
        "Low Return",
        "Retirement-Date Decline",
    ]
    number_values = {item.label: item.value for item in app.number_input}
    assert number_values["Market Decline (%)"] == 0
    assert number_values["Holding Decline (%)"] == 0
    assert number_values["Dividend Reduction (%)"] == 0
    assert number_values["Contribution Amount ($/month)"] == 0
    assert number_values["Inflation (%)"] == 3
    assert number_values["Inflation Increase (%)"] == 0
    assert number_values["Spending ($/year)"] == 0
    assert number_values["Expected Return (%/year)"] == 7
    assert number_values["Low Return (%/year)"] == 4
    assert number_values["Horizon Years"] == 10
    holding = next(item for item in app.selectbox if item.label == "Holding Symbol")
    assert holding.value is None
    retirement = next(item for item in app.text_input if item.label == "Retirement Date")
    assert retirement.disabled
    assert retirement.value == retirement_date_for_horizon(date.today(), 10).strftime("%B %Y")
    absent = {
        "Sector",
        "Sector Decline",
        "Contribution Interruption Months",
        "Historical Start",
        "Historical End",
    }
    all_labels = {
        item.label
        for collection in (
            app.selectbox,
            app.number_input,
            app.text_input,
            app.date_input,
        )
        for item in collection
    }
    assert absent.isdisjoint(all_labels)
    assert app.session_state["forecast_annual_return"] == 7
    assert app.session_state["det_expected_return"] == 7

    next(item for item in app.number_input if item.label == "Horizon Years").set_value(1).run()
    retirement = next(item for item in app.text_input if item.label == "Retirement Date")
    assert retirement.value == retirement_date_for_horizon(date.today(), 1).strftime("%B %Y")


def test_active_deterministic_ui_does_not_resolve_sector_metadata(monkeypatch) -> None:
    import chat_alpaca.classification as classification

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("V.15.2 deterministic controls must not resolve sector metadata")

    monkeypatch.setattr(classification, "resolve_security_metadata", fail_if_called)
    app = viewer_app("Forecast")

    assert not app.exception
    assert any(item.label == "Scenario" for item in app.selectbox)


def test_incomplete_data_warnings_are_presented_without_credentials() -> None:
    app = viewer_app("Forecast")

    assert any("explicitly uses cost basis plus cash" in item.value for item in app.warning)
    assert any("Market-price coverage unavailable" in item.value for item in app.caption)


def test_phase_2_owner_manage_controls_render() -> None:
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.session_state["owner_authenticated"] = True
    app.session_state["active_page"] = "Manage"
    app.run()

    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Overview",
        "Monitor",
        "Compare",
        "Forecast",
        "Hypothetical",
        "Manage",
        "Trade",
        "Architecture",
    ]
    assert sum(item.label.startswith("Portfolios · Applied:") for item in app.multiselect) == 1
    assert "Transaction type filter" in [item.label for item in app.multiselect]
    assert "Portfolio" in [item.label for item in app.selectbox]
    assert "Import target portfolio" in [item.label for item in app.selectbox]
    assert "Portfolio action" in [item.label for item in app.selectbox]
    target_selector = next(item for item in app.selectbox if item.key == "transaction_target")
    csv_selector = next(item for item in app.selectbox if item.label == "Import target portfolio")
    assert target_selector.value == SELECT_PORTFOLIO_OPTION
    assert csv_selector.value == SELECT_PORTFOLIO_OPTION
    assert "Date (M/D/YY)" in [item.label for item in app.text_input]
    assert not app.metric
    assert [item.label for item in app.date_input] == ["Custom Start", "Custom End"]
    manage_sections = [item.label for item in app.expander]
    assert manage_sections.index("Transactions") < manage_sections.index("Add transaction")
    assert manage_sections.index("Add transaction") < manage_sections.index("Brokerage CSV")
    assert manage_sections.index("Brokerage CSV") < manage_sections.index(
        "Portfolio administration"
    )
    assert [item.label for item in app.expander if item.proto.expanded] == [
        "Transactions",
    ]
    assert not app.get("download_button")
    assert not any("Quantity totals by symbol" in item.value for item in app.markdown)


def test_manage_targets_follow_single_master_portfolio_and_blank_for_multiple() -> None:
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.session_state["owner_authenticated"] = True
    app.session_state["active_page"] = "Manage"
    app.run()

    master_selector = next(
        item for item in app.multiselect if item.label.startswith("Portfolios · Applied:")
    )
    apply_button = next(item for item in app.button if item.label == "Apply")
    master_selector.set_value([1])
    apply_button.click().run()

    target_selector = next(item for item in app.selectbox if item.key == "transaction_target")
    csv_selector = next(item for item in app.selectbox if item.label == "Import target portfolio")
    assert target_selector.value == 1
    assert csv_selector.value == 1
    assert "Date (M/D/YY)" in [item.label for item in app.text_input]
    assert [item.label for item in app.get("download_button")] == [
        "Download Brokerage CSV template"
    ]

    master_selector = next(
        item for item in app.multiselect if item.label.startswith("Portfolios · Applied:")
    )
    apply_button = next(item for item in app.button if item.label == "Apply")
    master_selector.set_value([1, 2])
    apply_button.click().run()

    target_selector = next(item for item in app.selectbox if item.key == "transaction_target")
    csv_selector = next(item for item in app.selectbox if item.label == "Import target portfolio")
    assert target_selector.value == SELECT_PORTFOLIO_OPTION
    assert csv_selector.value == SELECT_PORTFOLIO_OPTION


def test_add_transaction_customizes_fields_and_validates_trade_symbols() -> None:
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.session_state["owner_authenticated"] = True
    app.session_state["active_page"] = "Manage"
    app.run()

    master_selector = next(
        item for item in app.multiselect if item.label.startswith("Portfolios · Applied:")
    )
    apply_button = next(item for item in app.button if item.label == "Apply")
    master_selector.set_value([1])
    apply_button.click().run()

    symbol = next(item for item in app.text_input if item.key == "add_transaction_symbol")
    symbol.set_value("BAD SYMBOL").run()
    record = next(item for item in app.button if item.key == "record_manual_transaction")
    assert record.disabled
    assert any("Invalid stock or ETF symbol" in item.value for item in app.error)

    symbol = next(item for item in app.text_input if item.key == "add_transaction_symbol")
    symbol.set_value("aapl").run()
    assert (
        next(item for item in app.text_input if item.key == "add_transaction_symbol").value
        == "AAPL"
    )

    next(item for item in app.number_input if item.key == "add_transaction_quantity").set_value(2.0)
    next(item for item in app.number_input if item.key == "add_transaction_price").set_value(10.0)
    next(item for item in app.number_input if item.key == "add_transaction_fees").set_value(
        1.0
    ).run()
    calculated_cash = next(
        item for item in app.number_input if item.key == "add_transaction_calculated_cash"
    )
    assert calculated_cash.value == -21.0
    assert calculated_cash.disabled

    kind = next(item for item in app.selectbox if item.key == "add_transaction_kind")
    kind.set_value("cash_adjustment").run()
    assert not any(item.key == "add_transaction_symbol" for item in app.text_input)
    assert not any(item.key == "add_transaction_quantity" for item in app.number_input)
    assert not any(item.key == "add_transaction_price" for item in app.number_input)
    assert not any(item.key == "add_transaction_fees" for item in app.number_input)
    cash_change = next(item for item in app.number_input if item.key == "add_transaction_cash")
    assert not cash_change.disabled


def test_master_filters_apply_portfolios_and_dates_together() -> None:
    app = viewer_app()
    first_portfolio_id = 1
    initial_summary = next(
        item.value
        for item in app.markdown
        if item.value.startswith('<div class="master-value-strip"')
    )

    app.multiselect[0].set_value([first_portfolio_id])
    app.date_input[0].set_value(date(2026, 6, 1))
    app.date_input[1].set_value(date(2026, 6, 30))
    next(item for item in app.button if item.label == "Apply").click().run()

    assert not app.exception
    assert app.session_state["master_portfolio_ids"] == [first_portfolio_id]
    assert app.session_state["master_start_date"] == date(2026, 6, 1)
    assert app.session_state["master_end_date"] == date(2026, 6, 30)
    applied_summary = next(
        item.value
        for item in app.markdown
        if item.value.startswith('<div class="master-value-strip"')
    )
    assert "TPV" in applied_summary
    assert "Holdings" in applied_summary
    assert "Cash" in applied_summary
    assert "Total selected portfolio value" in applied_summary
    assert "Selected portfolios’ total holdings value" in applied_summary
    assert "Selected portfolios’ total cash value" in applied_summary
    assert applied_summary != initial_summary
    portfolio_grid = next(
        item.value for item in app.markdown if item.value.startswith('<div class="portfolio-grid">')
    )
    assert portfolio_grid.count('<div class="portfolio-card">') == 1


def test_master_controls_and_valuation_render_inside_one_keyed_shell() -> None:
    app = viewer_app()

    def descendants(element):
        for child in getattr(element, "children", {}).values():
            yield child
            yield from descendants(child)

    shell = next(
        element
        for element in descendants(app._tree[0])
        if getattr(getattr(element, "proto", None), "id", "").endswith("-master_shell")
    )
    shell_descendants = list(descendants(shell))

    assert not app.exception
    assert any(
        getattr(getattr(element, "proto", None), "id", "").endswith("-master_controls")
        for element in shell_descendants
    )
    assert any(
        isinstance(getattr(element, "value", None), str)
        and element.value.startswith('<div class="master-value-strip"')
        for element in shell_descendants
    )
    assert ".st-key-master_shell {" in THEME_CSS
    assert "@media (max-width: 640px)" in THEME_CSS
    assert "margin: -.05rem" not in THEME_CSS


def test_master_date_preset_applies_immediately_and_updates_custom_inputs() -> None:
    app = viewer_app()

    assert [item.label for item in app.button[:6]] == ["5D", "1M", "6M", "YTD", "1Y", "5Y"]
    next(item for item in app.button if item.label == "1M").click().run()

    expected_start, expected_end = date_preset_range("1M", date.today())
    assert app.session_state["master_start_date"] == expected_start
    assert app.session_state["master_end_date"] == expected_end
    assert app.date_input[0].value == expected_start
    assert app.date_input[1].value == expected_end


def test_gain_loss_tables_use_alpha_label_shared_footnote_and_no_summary_tiles() -> None:
    for page in ("Overview", "Compare"):
        app = viewer_app(page)
        table = performance_table_html(app)
        assert ">Alpha</th>" in table
        assert "Annualized market-model" not in table
        assert any(
            item.value == "Alpha = Annualized market model-intercept, RF assumed 0%"
            for item in app.caption
        )
        assert "Selected Totals" not in [item.label for item in app.metric]


def test_compare_performance_is_expanded_by_default() -> None:
    app = viewer_app("Compare")

    comparison = next(item for item in app.expander if item.label == "Performance comparison")
    assert comparison.proto.expanded


def test_compare_value_table_precedes_its_notes_and_warnings() -> None:
    app = viewer_app("Compare")
    expander = next(item for item in app.expander if item.label == "Portfolio value and gain/loss")

    def descendants(node):
        for child in node.children.values():
            yield child
            if hasattr(child, "children"):
                yield from descendants(child)

    items = list(descendants(expander))
    table_index = next(
        index
        for index, item in enumerate(items)
        if item.__class__.__name__ == "Markdown" and "portfolio-performance-scroll" in item.value
    )
    explanatory_indices = [
        index
        for index, item in enumerate(items)
        if item.__class__.__name__ in {"Caption", "Warning", "Info", "Error"}
        or (item.__class__.__name__ == "Markdown" and "performance-status" in item.value)
    ]
    assert explanatory_indices
    assert table_index < min(explanatory_indices)


def test_exact_holdings_summary_and_detail_column_order() -> None:
    app = viewer_app()
    expected_summary = [
        "Symbol",
        "Avg/share",
        "Confirmed Valuation Date",
        "As of",
        "Confirmed price",
        "Confirmed value",
        "Latest symbol price",
        "Latest symbol date",
        "Latest/indicative value",
        "Cost basis",
        "Unrealized gain/loss",
        "Latest close change",
        "Change dates",
        "Current-lot unrealized custom change",
        "Alpha",
        "Beta",
        "Alpha/Beta observations",
        "Shares",
        "Portfolios",
    ]
    summary = next(
        item.value for item in app.dataframe if list(item.value.columns) == expected_summary
    )
    assert list(summary.columns) == expected_summary

    app.radio[0].set_value("By portfolio / lot").run()
    expected_detail = [
        "Symbol",
        "Avg/share",
        "Confirmed Valuation Date",
        "As of",
        "Confirmed price",
        "Confirmed value",
        "Latest symbol price",
        "Latest symbol date",
        "Latest/indicative value",
        "Cost basis",
        "Unrealized gain/loss",
        "Latest close change",
        "Change dates",
        "Current-lot unrealized custom change",
        "Alpha",
        "Beta",
        "Alpha/Beta observations",
        "Shares",
        "Portfolio",
        "Acquired",
    ]
    detail = next(
        item.value for item in app.dataframe if list(item.value.columns) == expected_detail
    )
    assert list(detail.columns) == expected_detail
    assert pd.api.types.is_numeric_dtype(detail["Shares"])
    for column in (
        "Avg/share",
        "Confirmed price",
        "Confirmed value",
        "Latest symbol price",
        "Latest/indicative value",
        "Cost basis",
    ):
        assert pd.api.types.is_numeric_dtype(detail[column])
    assert any(
        "Current-lot unrealized custom change uses only open lots and price movement. It excludes "
        "sold lots and income and is not the portfolio Custom gain/loss measure." in item.value
        for item in app.caption
    )
    assert any(
        "Monitoring overlay — mixed-date values are non-additive unless all symbol dates match."
        in item.value
        for item in app.caption
    )
    assert any(
        "Normalized quarterly income scales the selected period to 91.3125 days. It is not a "
        "forecast and may be unstable for periods shorter than 30 days." in item.value
        for item in app.caption
    )


def test_income_source_table_groups_by_month_portfolio_type_and_source() -> None:
    app = viewer_app()

    sources = next(
        item.value
        for item in app.dataframe
        if list(item.value.columns)
        == ["Month", "Portfolio", "Income type", "Source", "Cash received"]
    )

    assert not sources.empty
    assert not sources.duplicated(["Month", "Portfolio", "Income type", "Source"]).any()


def test_confirmed_cache_survives_refresh_failure_across_data_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = date(2026, 5, 8)
    end = date.today()
    sessions = tuple(timestamp.date() for timestamp in market_session_index(start, end))
    assert sessions

    def bars(symbol: str, close: str) -> tuple[BarValue, ...]:
        price = Decimal(close)
        return tuple(
            BarValue(
                symbol=symbol,
                bar_date=day,
                open=price,
                high=price + 1,
                low=price - 1,
                close=price,
                volume=Decimal("1000"),
                trade_count=100,
                vwap=price,
            )
            for day in sessions
        )

    retrieved_at = datetime.now(timezone.utc) - timedelta(days=2)
    with session_scope() as session:
        repository = SqlHistoricalDataRepository(session)
        repository.persist(
            ProviderDataset(
                provider="test",
                source="closed_market_fixture",
                feed="iex",
                timeframe="1Day",
                adjustment=PriceAdjustment.SPLIT,
                retrieved_at=retrieved_at,
                bars=(*bars("AAPL", "150"), *bars("MSFT", "250")),
            )
        )
        repository.persist(
            ProviderDataset(
                provider="test",
                source="closed_market_fixture",
                feed="iex",
                timeframe="1Day",
                adjustment=PriceAdjustment.TOTAL_RETURN,
                retrieved_at=retrieved_at,
                bars=bars("SPY", "400"),
            )
        )

    def fail_provider():
        raise TimeoutError("simulated closed-market refresh failure")

    monkeypatch.setattr("chat_alpaca.market_data._client", fail_provider)

    overview = viewer_app("Overview")
    summary = next(
        item.value
        for item in overview.dataframe
        if "Confirmed price" in item.value.columns and "Portfolios" in item.value.columns
    )
    strip = next(
        item.value
        for item in overview.markdown
        if isinstance(item.value, str) and item.value.startswith('<div class="master-value-strip"')
    )
    overview_gain_loss = performance_table_html(overview)

    assert not overview.exception
    assert set(summary["Confirmed price"]) == {150.0, 250.0}
    assert set(summary["Confirmed value"]) == {600.0, 1250.0}
    assert "$4,900" in strip
    assert "$1,900" in strip
    assert "$3,000" in strip
    assert "$1,600" in overview_gain_loss
    assert "$1,300" in overview_gain_loss
    assert not any("cost basis is shown" in item.value for item in overview.info)
    assert any("cached confirmed market data" in item.value for item in overview.caption)

    compare = viewer_app("Compare")
    compare_gain_loss = performance_table_html(compare)
    assert not compare.exception
    assert compare.get("plotly_chart")
    assert compare_gain_loss == overview_gain_loss
    assert not any("No market data was returned" in item.value for item in compare.info)
    assert any("cached confirmed market data" in item.value for item in compare.caption)

    forecast = viewer_app("Forecast")
    assert not forecast.exception
    assert any(
        "Starting value for selected portfolios: $4,868." in item.value for item in forecast.caption
    )
    assert not any("cost basis" in item.value.lower() for item in forecast.warning)
