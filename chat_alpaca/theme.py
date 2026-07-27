STALE_VALUE_COLOR = "#86A7D8"
VIOLET_COLOR = "#9B72FF"


THEME_CSS = """
<style>
:root {
  --ink: #f7f8ff;
  --muted: #8f9bb7;
  --panel: rgba(12, 17, 31, 0.92);
  --line: rgba(105, 126, 255, 0.24);
  --blue: #4d8dff;
  --cyan: #67d7ff;
  --violet: #9b72ff;
  --stale: __STALE_VALUE_COLOR__;
}
.stApp {
  background:
    radial-gradient(circle at 10% 0%, rgba(62, 83, 196, .20), transparent 32rem),
    radial-gradient(circle at 92% 12%, rgba(115, 62, 190, .18), transparent 30rem),
    #05060a;
  color: var(--ink);
}
header[data-testid="stHeader"] {
  pointer-events: none;
  background: transparent;
}
header[data-testid="stHeader"] [data-testid="stToolbar"] {
  pointer-events: auto;
  opacity: 0;
  transition: opacity .18s ease-in-out;
}
header[data-testid="stHeader"] [data-testid="stToolbar"]:hover,
header[data-testid="stHeader"] [data-testid="stToolbar"]:focus-within {
  opacity: 1;
}
.block-container {max-width: 1380px; padding-top: .7rem; padding-bottom: 3rem;}
h1, h2, h3 {letter-spacing: -0.035em; color: var(--ink);}
[data-testid="stCaptionContainer"] {margin-top: -.2rem; margin-bottom: -.35rem;}
[data-testid="stCaptionContainer"], .stCaption {color: var(--muted) !important;}
[data-testid="stMetric"] {
  background: linear-gradient(145deg, rgba(15,22,42,.96), rgba(8,11,22,.96));
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: .72rem .85rem;
  min-height: 104px;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
  color: var(--violet) !important;
  font-size: .72rem !important;
  font-weight: 800 !important;
  letter-spacing: .06em;
  line-height: 1.15;
}
[data-testid="stMetricValue"] {
  color: var(--ink);
  font-size: 1.55rem;
  font-weight: 760;
  line-height: 1.15;
}
[data-testid="stMetricDelta"] {color: var(--cyan) !important;}
[class*="st-key-stale_metric_"] [data-testid="stMetricValue"] {
  color: var(--stale) !important;
}
[class*="st-key-compact_transaction_"] [data-testid="stVerticalBlock"] {gap: .45rem;}
[class*="st-key-compact_transaction_"] [data-testid="stForm"] {
  padding: .65rem .8rem;
}
[class*="st-key-compact_transaction_"] [data-testid="stForm"]
  [data-testid="stVerticalBlock"] {gap: .35rem;}
.st-key-master_shell {
  position: sticky;
  top: 3.75rem;
  z-index: 999;
  margin: 0 0 .2rem;
  padding: .35rem .75rem .2rem;
  border: 1px solid var(--line);
  border-radius: 14px;
  background: rgba(7, 10, 19, .94);
  box-shadow: 0 12px 34px rgba(0, 0, 0, .34);
  backdrop-filter: blur(16px);
}
.st-key-master_shell > [data-testid="stVerticalBlock"] {gap: .2rem;}
.st-key-master_controls {padding: 0;}
.st-key-master_controls [data-testid="stForm"] {border: 0; padding: 0;}
.master-value-strip {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  margin: 0;
  border-top: 1px solid var(--line);
}
.master-value-cell {
  display: flex;
  align-items: baseline;
  justify-content: center;
  gap: .55rem;
  padding: .2rem .55rem .28rem;
  min-width: 0;
}
.master-value-cell + .master-value-cell {border-left: 1px solid var(--line);}
.master-value-cell span {
  color: var(--violet);
  font-size: .68rem;
  font-weight: 800;
  letter-spacing: .04em;
}
.master-value-cell strong {
  color: var(--ink);
  font-size: clamp(.72rem, 1.2vw, .86rem);
  overflow-wrap: anywhere;
  text-align: center;
}
.portfolio-performance-scroll {
  width: 100%;
  overflow-x: auto;
  border: 1px solid var(--line);
  border-radius: 10px;
}
.portfolio-performance-table {
  width: 100%;
  min-width: 1040px;
  border-collapse: collapse;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}
.portfolio-performance-table th,
.portfolio-performance-table td {
  padding: .48rem .62rem;
  border-bottom: 1px solid rgba(105, 126, 255, .15);
  white-space: nowrap;
}
.portfolio-performance-table thead th {
  color: var(--violet);
  font-size: .78rem;
  font-weight: 800;
}
.portfolio-performance-table .text-cell {text-align: left;}
.portfolio-performance-table .numeric-cell {text-align: right;}
.portfolio-performance-table tbody th {font-weight: 600;}
.portfolio-performance-table tbody tr:last-child th,
.portfolio-performance-table tbody tr:last-child td {border-bottom: 0;}
.portfolio-performance-table .stale-value {color: var(--stale);}
@media (max-width: 640px) {
  .st-key-master_shell {padding: .35rem .55rem .25rem;}
  .master-value-strip {grid-template-columns: minmax(0, 1fr);}
  .master-value-cell {justify-content: space-between; padding: .3rem .35rem;}
  .master-value-cell + .master-value-cell {
    border-top: 1px solid var(--line);
    border-left: 0;
  }
  .master-value-cell strong {font-size: .86rem;}
}
[class*="st-key-master_date_preset_"] button {
  min-height: 1.85rem;
  padding: .15rem .45rem;
  font-size: .72rem;
  font-weight: 800;
}
.portfolio-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
  gap: .75rem;
}
.portfolio-card {
  background: linear-gradient(145deg, rgba(15,22,42,.96), rgba(8,11,22,.96));
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: .72rem .85rem;
  min-height: 104px;
}
.portfolio-card .eyebrow {color: var(--violet); font-size: .72rem; font-weight: 800; letter-spacing: .06em; line-height: 1.15;}
.portfolio-card .value {color: var(--ink); font-size: 1.55rem; font-weight: 760; line-height: 1.15; margin-top: .35rem; white-space: nowrap;}
.portfolio-card .detail {color: var(--muted); font-size: .82rem; margin-top: .25rem;}
.performance-status {
  display: flex;
  flex-wrap: wrap;
  gap: .28rem .75rem;
  margin: .35rem 0 .45rem;
  color: var(--muted);
  font-size: .78rem;
  line-height: 1.25;
}
.performance-status span + span::before {
  content: "·";
  margin-right: .75rem;
  color: rgba(143, 155, 183, .58);
}
.stButton > button, .stDownloadButton > button {
  border-radius: 10px;
  border: 1px solid rgba(105,126,255,.45);
  background: linear-gradient(110deg, rgba(38,76,153,.9), rgba(93,56,154,.9));
  color: white;
}
.stButton > button:hover {border-color: var(--cyan); color: white;}
[data-baseweb="tab-list"] {gap: .25rem; border-bottom: 1px solid var(--line);}
[data-baseweb="tab"] {height: 2.65rem; padding: 0 .8rem; color: var(--muted);}
[aria-selected="true"] {color: white !important;}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {border: 1px solid var(--line); border-radius: 12px; overflow: hidden;}
[data-testid="stAlert"] {
  background: linear-gradient(110deg, rgba(19,27,52,.94), rgba(45,31,76,.88));
  border: 1px solid rgba(103,215,255,.38);
  color: var(--ink);
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] a {color: var(--ink) !important;}
[data-testid="stAlert"] svg {fill: var(--cyan) !important; color: var(--cyan) !important;}
.stale-symbol-alert {
  margin: .35rem 0 .75rem;
  padding: .75rem 1rem;
  border: 1px solid rgba(134, 167, 216, .58);
  border-radius: 12px;
  background: rgba(78, 116, 174, .16);
  color: #b9cbea;
}
hr {border-color: var(--line);}
</style>
""".replace("__STALE_VALUE_COLOR__", STALE_VALUE_COLOR)


PLOT_COLORS = [
    "#67D7FF",
    "#4D8DFF",
    "#9B72FF",
    "#D0B7FF",
    "#6F7DFF",
    "#FFFFFF",
    "#4662A8",
    "#8064C9",
    "#8FB8FF",
]


def purple_header_table(frame: object) -> object:
    """Apply a table-local header color without targeting Streamlit internals."""
    styler = frame if hasattr(frame, "set_table_styles") else frame.style
    return styler.set_table_styles(
        [{"selector": "th", "props": [("color", VIOLET_COLOR)]}],
        overwrite=False,
    )
