# Historical coverage and load remediation evidence

## Method

Baseline commit: `3ee90c68689669de7f0fd7e092a81f2a93fb219d`.

Remediation branch: `historical-coverage-load-remediation`.

Measurements used `scripts/profile_load_remediation.py` on the same machine and Python 3.12.10
environment. Each side ran three fresh-process repetitions against a temporary SQLite database.
Reported times are medians. Provider work is simulated with a fixed 10 ms delay so the comparison
is credential-free and reproducible; these are local controlled measurements, not production
latency claims.

The master fixture has three currently held symbols first acquired in 2018, 2023, and 2024. The
gap fixture has three persisted symbols, each with one permanent ancient missing session, and
executes two ordinary refreshes. The active-tab timing renders Architecture with Streamlit output
captured locally.

## Before and after

| Measurement | Baseline | Remediated |
| --- | ---: | ---: |
| Application initialization | 0.216410 s | 0.222136 s |
| Master controls and valuation ready | 0.106704 s | 0.008905 s |
| Master request symbol-days | 9,405 | 45 |
| Master request span | 2017-12-26–2026-07-26 | 2026-07-12–2026-07-26 |
| One historical repository coverage query | 0.062720 s | 0.051075 s |
| Two ordinary loads with three permanent ancient gaps | 0.303343 s | 0.225023 s |
| Provider calls for those two ordinary loads | 6 | 0 |
| Simulated provider-fetch time for those loads | about 0.060 s | 0.000 s |
| Missing-range attempts | 6 one-session attempts | 0 |
| Architecture active-tab build | 0.000768 s | 0.000483 s |
| Manage / Trade / Architecture initiate deep history | yes / yes / yes | no / no / no |

The master-ready improvement in this fixture is 91.7%, and the requested symbol-day volume falls
99.5%. Application initialization is effectively unchanged; the remediation targets acquisition
that previously followed initialization and blocked the master strip.

## Request-flow confirmation

At baseline, `main()` called `get_prices()` before creating or inspecting tabs. `get_prices()`
selected every held or transacted symbol, moved the common request start to the household's
earliest transaction or lot, and requested through today. `HistoricalDataService.get()` then
synchronously scheduled every missing range. Consequently, Overview and every non-analytics page
paid the same initial deep-history cost, and a permanent gap was attempted after every ordinary
cache refresh.

The remediated flow:

- builds the master strip from currently held symbols over a 14-calendar-day recent window;
- waits until the active tab is known before requesting calculation history;
- gives each historical symbol its own immutable required start;
- performs initial bounded acquisition for a new symbol and stale-tail refresh for existing data;
- leaves permanent internal gaps null and diagnostic during ordinary loads;
- exposes `repair_missing=True` as the explicit bounded repair path;
- uses a process-local 24-hour negative cache for provider-confirmed empty bounded ranges; and
- records credential-free rerun telemetry for initialization, master readiness, repository queries,
  provider fetches and spans, and active-tab build time.

Provider failure still falls back to durable confirmed cache-only coverage. No historical rows,
dataset provenance, or audit metadata are deleted.

## Visual verification

The screenshots use synthetic labels and values rendered by the production table builder. The
second row is intentionally stale to verify the retained muted-blue treatment.

Desktop:

![Desktop portfolio performance alignment](../screenshots/portfolio-performance-desktop.png)

Narrow viewport with horizontal overflow:

![Narrow portfolio performance alignment](../screenshots/portfolio-performance-narrow.png)

The first column header and row headers are left-aligned. All numeric headers and cells are
right-aligned through documented table classes. The narrow wrapper keeps a horizontal scroll
region rather than targeting Streamlit-generated class names.

## Verification

The literal baseline commands initially resolved `python` to Apple Python 2.7.16: the environment
verifier failed with a syntax error, and Black, Ruff, and Pytest were unavailable. After activating
the existing Python 3.12.10 virtual environment, baseline results were:

- environment verification: passed;
- Black: unavailable (`No module named black`);
- Ruff: passed;
- Pytest: 483 passed, 1 third-party deprecation warning in 55.80 seconds.

Black was installed locally so the requested final command could be executed exactly. Final
results were:

- `python scripts/verify_environment.py`: passed on Python 3.12.10;
- `python -m black --check .`: failed because 56 baseline repository files would be reformatted;
- `python -m ruff check .`: passed;
- `python -m pytest -q`: 503 passed, 1 unchanged third-party deprecation warning in 55.37 seconds.

The branch does not perform a repository-wide Black rewrite because that would be an unrelated
broad change. No database migration was added.
