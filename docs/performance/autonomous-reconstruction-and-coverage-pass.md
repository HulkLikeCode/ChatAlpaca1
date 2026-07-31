# Autonomous reconstruction and coverage vectorization evidence

## Method

Baseline commit: `a381e6f` (merged `historical-coverage-load-remediation`), the same baseline the
prior remediation doc used before its own work.

Working branch: `claude/perf-autonomous-pass-5lxo5l` (opened as PR from a `perf/autonomous-pass`
scope; see the harness-extension commit `94be645`, the reconstruction fix `f67cb0b`, and the
coverage-frame fix `e30b4a0`).

Measurements used the extended `scripts/profile_load_remediation.py` (`--at-scale`, the default) on
the same machine and a Python 3.12.10 virtual environment. Each side ran three fresh Python
processes against a temporary SQLite database; reported figures are medians. The historical-market
harness fixture and the reconstruction/page-render fixture are entirely in-process (no network
calls, no `ALPACA_API_KEY`); the database fixture writes to a real temporary SQLite file to keep the
query-cost measurement representative of local development, which is the supported non-production
target per `README.md`. These are local controlled measurements, not production latency claims.

"Before" numbers were captured either from a `git worktree` of commit `94be645` (harness present,
fix not yet applied) or, for the coverage-frame fix, from the reconstruction-fix commit `f67cb0b`
itself, so each fix is isolated against the immediately preceding state.

## Fixtures

`scripts/profile_load_remediation.py --at-scale` builds the documented ceiling: 20 portfolios, 400
distinct held symbols (343 stocks / 57 ETFs, a 6:1 ratio), lots and transactions from 2018-01-02
through today. Each held symbol gets two lots (an opening position and a follow-on buy), six
dividend events, and one interest and one fee event, for 800 total holding lots and 4,000 total
transactions — a 5x transaction-to-holding-lot multiple. A dense, gap-free synthetic close-price
frame (numpy random walk, fixed seed) covers the same 2018-present span (2,239 trading days) so that
reconstruction and page-render measurements isolate CPU cost from data-acquisition I/O, which the
prior remediation doc already measured separately.

The database-query fixture bulk-inserts 400 symbols x ~2 years of daily bars (209,200 rows) into a
temporary SQLite file via one bulk `INSERT`, then times a single `SqlHistoricalDataRepository.
coverage()` call over the full stored range, counting SQL statements with a SQLAlchemy
`before_cursor_execute` listener and capturing `EXPLAIN QUERY PLAN`.

Page-render timing uses a quarter-scale fixture (4 portfolios / 80 symbols, same full date range)
against the real `render_overview`, `render_compare`, `render_forecast`,
`render_hypothetical_analysis`, and `render_active_monitoring` functions with only the four
Streamlit output primitives that have no headless behavior stubbed (`markdown`, `caption`,
`dataframe`, `expander`); every other Streamlit call (columns, forms, widgets, `session_state`)
executes for real in Streamlit's documented bare-mode fallback. Historical-data acquisition itself
is monkeypatched to return instantly, matching the existing harness's `simulated_acquisition`
pattern, so these numbers measure post-acquisition render/computation cost specifically, not
network or database latency (covered by the separate coverage-query measurement).

## Findings, ranked by measured cost

| Rank | Finding | Measured cost | Root cause |
| --- | --- | ---: | --- |
| 1 | `reconstruct_from_coverage` / `_daily_for_portfolio` | 105.8 s at 20 portfolios / 400 symbols / 2,239 days | O(days x symbols) scalar `pandas.DataFrame.loc` get/set in nested Python loops, executed fresh on every Streamlit rerun of Overview/Compare because it sits outside all three `st.cache_data`/`st.cache_resource` decorators |
| 2 | `SqlHistoricalDataRepository.coverage()` | 27.1 s over 209,200 `daily_bars` rows | Same scalar-`.loc`-per-row anti-pattern building the returned close-price frame, plus ORM entity hydration for the joined query |
| 3 | Missing `daily_bars(instrument_id, bar_date)` composite index | measured, no improvement | SQLite's existing single-column `instrument_id` index already narrows to a small per-symbol row set before the `bar_date` filter at this scale; **attempted and reverted**, see below |
| — | `bootstrap_forecasting`, `parametric_forecasting`, `retirement` Monte Carlo loops | not a measured bottleneck | Independent code-reading audit (cited below) found the reachable simulation loops already vectorized across simulations x holdings per month; `retirement.py` is not imported by `streamlit_app.py` at all today |
| — | `realtime.py` snapshot batching / rate limiter | not a measured bottleneck | `SnapshotBatcher` already batches ~400 symbols into 4 REST calls per refresh cycle (batch size 100); `SlidingWindowRateLimiter` is non-blocking and stays well under the 200-call/minute Basic-plan budget at this scale; the 30-symbol stream cap is enforced and the remainder correctly falls back to the batched snapshot path |

Findings 1 and 2 were fixed this pass (below). Finding 3 was implemented, measured, and reverted
per this session's rule that a change must beat its predicted improvement or be discarded. The two
forecasting/real-time rows are reported for completeness from a read-only code audit (not a new
harness measurement) because they were not reachable hot paths for `DEEP_HISTORY_PAGES` at the
measured scale; see "Deferred and out-of-scope findings" below.

## Before and after

### Reconstruction (`chat_alpaca/reconstruction.py`, commit `f67cb0b`)

| Measurement | Before | After | Change |
| --- | ---: | ---: | ---: |
| `reconstruct_from_coverage`, 2 portfolios / 40 symbols | 10.389 s | 1.703 s | -83.6% |
| `reconstruct_from_coverage`, 10 portfolios / 200 symbols | 49.391 s | 8.267 s | -83.3% |
| `reconstruct_from_coverage`, 20 portfolios / 400 symbols (ceiling) | 105.785 s | 16.555 s | -84.4% |
| Overview page render, 4 portfolios / 80 symbols, cold | 21.716 s | 5.221 s | -76.0% |
| Overview page render, cold vs. warm | 21.716 s / 21.984 s | 5.221 s / 5.022 s | cold ≈ warm both sides (expected: still uncached, only cheaper) |
| Compare page render, 4 portfolios / 80 symbols, cold | 20.203 s | 3.789 s | -81.2% |
| Compare page render, cold vs. warm | 20.203 s / 19.970 s | 3.789 s / 3.866 s | cold ≈ warm both sides |
| Forecast / Hypothetical / Monitor page render | ~1.2 s / ~4 ms / ~0 s | unchanged within noise | these pages use `household_valuation` (O(symbols)), not full reconstruction |

### Coverage query (`chat_alpaca/historical_data.py`, commit `e30b4a0`)

| Measurement | Before | After | Change |
| --- | ---: | ---: | ---: |
| `coverage()`, 400 symbols x 209,200 rows | 27.094 s | 13.126 s | -51.6% |
| SQL statements per `coverage()` call | 1 | 1 | unchanged (no N+1; confirmed by statement-count instrumentation both sides) |

### Reverted: composite `daily_bars(instrument_id, bar_date)` index

Added the index to the `DailyBar` model plus an Alembic migration (`20260721_0006`), then measured
`coverage()` twice: once against the full stored range (as above) and once against a realistic
30-day tail query against 8 years of stored history for 400 symbols (the pattern coverage checks and
stale-tail refreshes actually issue). Median `coverage()` time was statistically unchanged in both
cases (27.094 s -> 27.012 s full-range; ~1.3 s either way for the narrow-tail case), and
`EXPLAIN QUERY PLAN` confirmed the query already narrowed via the existing single-column
`instrument_id` index to a small per-symbol row set before applying the `bar_date` filter — the
composite index changed the plan's shape but not its measured cost at this table size. Per this
session's rule 3 ("if a change does not beat its predicted improvement... revert it"), the model
change, migration file, and `CURRENT_REVISION` bump were discarded (`git checkout` / file removal)
rather than committed. This is reported here, not silently dropped, because it is exactly the kind
of result the unattended-review process exists to catch.

## Request-flow confirmation

Both fixes preserve their function signatures and every semantic invariant listed in the task:

- **Reconstruction** (`_daily_for_portfolio`): cash and position deltas are now accumulated per
  transaction (bounded by transaction count, using the same `_event_timestamp` same-day-or-next-
  session bucketing already used for dividends/interest/fees elsewhere in the file) and then
  cumulatively summed with one vectorized `.cumsum()`, replacing a per-day while-loop that did the
  identical bucketing one comparison at a time. Market value is now a masked matrix product
  (`positions * price_matrix.where(held, 0.0)`) summed row-wise with `skipna=False`, so a missing
  price for a symbol that is not currently held never marks a day incomplete, while a missing price
  for a symbol that *is* held still propagates to `NaN` for that day — never zero, never
  forward-filled. The reconstruction ledger replay, gain/loss exclusions, TWR/XIRR math, and every
  downstream consumer are untouched.
- **Coverage** (`SqlHistoricalDataRepository.coverage()`): the SQL query, missing-range detection,
  provenance/warning handling, and freshness calculation are untouched. Only the final frame
  construction changed, from one scalar assignment per observed bar to collecting `(date, symbol,
  close)` tuples during the existing per-symbol loop and pivoting once. Column order, dtype, and
  NaN-for-unobserved-cell semantics are identical (pinned by the new test below).
- Both changes ship with a **new pinning test** in addition to the full existing suite passing
  unmodified: `test_closed_symbol_missing_price_never_masks_a_second_still_held_symbol`
  (`tests/test_reconstruction.py`) and
  `test_coverage_frame_assigns_each_close_to_its_own_date_and_symbol`
  (`tests/test_historical_data.py`). No existing test was modified, weakened, or skipped.
- No schema change shipped (the one attempted migration was reverted before commit).
- Confirmed all-time performance, the ledger-as-source-of-truth invariant, indicative-overlay
  separation, one common household valuation date, no forward-filling, and permanent-gap-stays-null
  are all exercised unchanged by the existing 503-test suite plus the 2 new tests (505 total).

## Deferred and out-of-scope findings

- **`coverage()` ORM hydration** (~10 s of the remaining ~13 s at 209,200 rows): the joined query
  returns full `DailyBar`/`Instrument`/`MarketDataset` ORM entities; selecting scalar columns instead
  would avoid SQLAlchemy identity-map construction for ~630,000 objects at this scale, but touches
  every field `coverage()` reads off the joined rows (provenance, priority, warnings, retrieval
  time) and was judged too broad a change to make and verify unattended in the time available. Left
  for a future, reviewed pass.
- **`bootstrap_forecasting.py` / `parametric_forecasting.py` rolling backtests and sensitivity
  sweeps**: each re-runs a full Monte Carlo simulation once per rolling origin / swept parameter
  value (O(H) or O(N) full simulations). Neither is imported by `streamlit_app.py` today, so neither
  is a `DEEP_HISTORY_PAGES` cost at present; not touched.
- **`retirement.py`**: not imported by `streamlit_app.py` at all (confirmed by grep); its
  month-by-month accumulation loop is already vectorized across simulations x accounts x holdings.
  No action taken because there is no reachable page cost to fix.
- **`realtime.py` Monitor-page correlation/covariance recomputation** (`market_context_metrics`,
  `portfolio_monitor_metrics`): recomputed every rerun by design (live data), and not a measured
  bottleneck at 400 symbols in this fixture (Monitor page render was sub-millisecond throughout).
  Left uncached.

No correctness or safety bug was found during this pass. Paper mode and all live-trading gates were
not touched.

## Verification

```text
.venv/bin/python -m ruff format --check .   # 73 files already formatted
.venv/bin/python -m ruff check .            # All checks passed!
.venv/bin/python -m pytest -q               # 505 passed, 1 unchanged third-party deprecation warning
```

Run after each commit in this pass, including after the reverted composite-index attempt was
discarded, so the final state above reflects only the two shipped changes plus the ruff-version pin
and harness extension.

The measurements above are local, single-machine, single-process-per-run figures with a
synthetic fixture; they demonstrate the algorithmic improvement (removing an O(rows) scalar-pandas
anti-pattern in two places) rather than a production SLA. Production PostgreSQL query-planner
behavior for the reverted composite-index attempt was not measured and could differ from the SQLite
result reported here; if the coverage-query cost becomes production-relevant, re-measuring against
Postgres before deciding on that specific index is recommended.
