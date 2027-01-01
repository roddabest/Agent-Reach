"""A self-contained HTML report for a backtest: results table, equity and drawdown charts, daily data.

No extra Python packages; the page draws its charts with a little inline JavaScript and works offline.
"""

from __future__ import annotations

import html
import json
import math
from typing import Any, Sequence

import pandas as pd

# Color follows the strategy, never its position in the list: a run without "ai" keeps rules orange.
# Slots 1-3 of the validated default palette are safe in any combination. Slots 4-5 (yellow, magenta) are
# not safe next to every other slot, so runs with more than three strategies rely on the end-of-line labels
# and the table view to tell lines apart.
SERIES = {
    "ai": {"label": "Claude (AI)", "slot": 1},
    "rules": {"label": "Rules (SMA 20/50)", "slot": 2},
    "hold": {"label": "Buy and hold", "slot": 3},
    "rsi2": {"label": "RSI(2) dip buying", "slot": 4},
    "trend200": {"label": "200-day trend", "slot": 5},
}

METRIC_COLUMNS = [
    ("final_equity", "Final equity", lambda v: f"${v:,.0f}"),
    ("return_pct", "Return", lambda v: f"{v:+.2f}%"),
    ("max_drawdown_pct", "Worst drawdown", lambda v: f"{v:.2f}%"),
    ("sharpe", "Sharpe", lambda v: f"{v:.2f}"),
    ("trades", "Trades", lambda v: f"{int(v)}"),
    ("win_rate_pct", "Win rate", lambda v: f"{v:.1f}%"),
]


def _fmt(v: Any, f) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f(v)


def build_report(table: pd.DataFrame, results: Sequence[Any], meta: dict[str, Any]) -> str:
    """table: metrics indexed by strategy name. results: objects with .name and .equity (date-indexed Series)."""
    curves = pd.DataFrame({r.name: r.equity for r in results}).sort_index()
    drawdown = (curves / curves.cummax() - 1) * 100
    series = [
        {"key": name, "label": SERIES.get(name, {"label": name})["label"],
         "slot": SERIES.get(name, {"slot": 6})["slot"]}
        for name in curves.columns
    ]
    data = {
        "dates": [d.strftime("%Y-%m-%d") for d in curves.index],
        "series": series,
        "equity": {c: [round(float(v), 2) for v in curves[c]] for c in curves.columns},
        "drawdown": {c: [round(float(v), 2) for v in drawdown[c]] for c in curves.columns},
        "startingCash": meta["starting_cash"],
    }

    rows = []
    for name in table.index:
        label = SERIES.get(name, {"label": name})["label"]
        slot = SERIES.get(name, {"slot": 6})["slot"]
        cells = "".join(f"<td>{html.escape(_fmt(table.loc[name, k], f))}</td>" for k, _, f in METRIC_COLUMNS)
        rows.append(f'<tr><th scope="row"><span class="key" style="background:var(--series-{slot})"></span>'
                    f"{html.escape(label)}</th>{cells}</tr>")
    head = "".join(f"<th scope=\"col\">{html.escape(t)}</th>" for _, t, _ in METRIC_COLUMNS)

    notes = [html.escape(n) for n in meta.get("notes", [])]
    subtitle = html.escape(
        f"{', '.join(meta['symbols'])} · {meta['start']} to {meta['end']} · {meta['days']} trading days · "
        f"${meta['starting_cash']:,.0f} starting cash · decisions every {meta['every']} day(s)"
    )
    return (TEMPLATE
            .replace("__SUBTITLE__", subtitle)
            .replace("__HEAD__", head)
            .replace("__ROWS__", "".join(rows))
            .replace("__NOTES__", "".join(f"<li>{n}</li>" for n in notes))
            # JSON inside <script>: escape "<" so no string in the data can close the tag.
            .replace("__DATA__", json.dumps(data).replace("<", "\\u003c")))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Backtest report</title>
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f9; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894; --series-4: #f2a600; --series-5: #ee7fac; --series-6: #008a17;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05; --series-5: #e24d8b; --series-6: #0aac23;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
  --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05; --series-5: #e24d8b; --series-6: #0aac23;
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { background: var(--page); color: var(--text-primary); min-height: 100vh; padding: 32px 24px;
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1040px; margin: 0 auto; }
h1 { font-size: 22px; font-weight: 600; margin: 0 0 4px; }
h2 { font-size: 15px; font-weight: 600; margin: 0 0 2px; }
.sub { color: var(--text-secondary); margin: 0 0 20px; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 16px; }
.card .sub { margin-bottom: 12px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 8px 10px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th[scope="row"], thead th:first-child { text-align: left; font-weight: 500; }
thead th { color: var(--text-secondary); font-weight: 500; font-size: 12px; }
tbody tr:last-child th, tbody tr:last-child td { border-bottom: 0; }
.key { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 8px; vertical-align: -1px; }
.legend { display: flex; gap: 18px; flex-wrap: wrap; color: var(--text-secondary); font-size: 13px; margin-bottom: 8px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { display: inline-block; width: 16px; height: 2px; border-radius: 1px; }
.chart { position: relative; }
.chart svg { display: block; width: 100%; height: auto; overflow: visible; }
.chart svg:focus { outline: none; }
.chart svg:focus-visible { outline: 2px solid var(--series-1); outline-offset: 4px; border-radius: 4px; }
.tick { fill: var(--text-secondary); font-size: 12px; font-variant-numeric: tabular-nums; }
.endlabel { fill: var(--text-primary); font-size: 12px; font-weight: 500; }
.reflabel { fill: var(--text-secondary); font-size: 12px; stroke: var(--surface-1); stroke-width: 4px; paint-order: stroke; stroke-linejoin: round; }
.tip { position: absolute; top: 0; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; box-shadow: 0 4px 16px rgba(0,0,0,0.12); font-size: 12px; min-width: 170px;
  opacity: 0; transition: opacity 80ms; }
.tip .date { color: var(--text-secondary); margin-bottom: 4px; }
.tip .row { display: flex; align-items: center; gap: 8px; }
.tip .row i { width: 12px; height: 2px; border-radius: 1px; flex: none; }
.tip .row b { font-weight: 600; font-variant-numeric: tabular-nums; }
.tip .row span { color: var(--text-secondary); }
details summary { cursor: pointer; color: var(--text-secondary); }
.scroll { max-height: 360px; overflow: auto; margin-top: 12px; }
ul.notes { color: var(--text-secondary); margin: 0; padding-left: 18px; }
</style>
</head>
<body>
<div class="viz-root">
<main>
  <h1>Backtest report</h1>
  <p class="sub">__SUBTITLE__</p>

  <section class="card">
    <h2>Results</h2>
    <p class="sub">Paper trading on past prices. Not a prediction of future returns.</p>
    <table><thead><tr><th scope="col">Strategy</th>__HEAD__</tr></thead><tbody>__ROWS__</tbody></table>
  </section>

  <section class="card">
    <h2>Account value</h2>
    <p class="sub">Daily equity at the close, in dollars</p>
    <div class="legend" id="legend-equity"></div>
    <div class="chart" id="chart-equity"></div>
  </section>

  <section class="card">
    <h2>Drawdown</h2>
    <p class="sub">How far each strategy sat below its own previous high, in percent</p>
    <div class="legend" id="legend-drawdown"></div>
    <div class="chart" id="chart-drawdown"></div>
  </section>

  <section class="card">
    <details>
      <summary>Daily data table</summary>
      <div class="scroll"><table id="data-table"></table></div>
    </details>
  </section>

  <section class="card">
    <h2>Notes</h2>
    <ul class="notes">__NOTES__</ul>
  </section>
</main>
</div>
<script>
const DATA = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const W = 960, M = { top: 16, right: 150, bottom: 30, left: 64 };
const dates = DATA.dates.map(d => new Date(d + "T00:00:00"));
const fmtDate = (d, opts) => d.toLocaleDateString("en-US", opts || { month: "short", day: "numeric", year: "numeric" });
const money = v => "$" + Math.round(v).toLocaleString("en-US");
const moneyTick = v => Math.abs(v) >= 1e6 ? "$" + (v / 1e6).toFixed(1).replace(/\.0$/, "") + "M"
  : Math.abs(v) >= 1e4 ? "$" + (v / 1e3).toFixed(0) + "K" : "$" + v.toLocaleString("en-US");
const pct = v => (v > 0 ? "+" : "") + v.toFixed(2) + "%";
const pctTick = v => v.toFixed(0) + "%";

function el(name, attrs, parent) {
  const n = document.createElementNS(NS, name);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(n);
  return n;
}

function niceTicks(lo, hi, count) {
  const span = hi - lo || Math.abs(hi) || 1;
  const raw = span / count, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= count) || 10 * mag;
  const start = Math.floor(lo / step) * step, end = Math.ceil(hi / step) * step;
  const out = [];
  for (let v = start; v <= end + step / 2; v += step) out.push(+v.toFixed(10));
  return out;
}

function legend(id) {
  const box = document.getElementById(id);
  DATA.series.forEach(s => {
    const item = document.createElement("span");
    const key = document.createElement("i");
    key.style.background = `var(--series-${s.slot})`;
    item.appendChild(key);
    item.appendChild(document.createTextNode(s.label));
    box.appendChild(item);
  });
}

function lineChart({ id, values, height, yFmt, tipFmt, endFmt, ref, yMaxAtZero }) {
  const box = document.getElementById(id);
  const H = height, iw = W - M.left - M.right, ih = H - M.top - M.bottom;
  const all = DATA.series.flatMap(s => values[s.key]);
  let lo = Math.min(...all), hi = Math.max(...all);
  if (ref) { lo = Math.min(lo, ref.value); hi = Math.max(hi, ref.value); }
  if (yMaxAtZero) hi = 0;
  const ticks = niceTicks(lo, hi, 5);
  const y0 = ticks[0], y1 = ticks[ticks.length - 1];
  const n = dates.length;
  const x = i => M.left + (n === 1 ? iw / 2 : (i / (n - 1)) * iw);
  const y = v => M.top + ih - ((v - y0) / (y1 - y0 || 1)) * ih;

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0",
    "aria-label": box.previousElementSibling.previousElementSibling.textContent + " chart. Use the left and right arrow keys to read values by day." }, box);

  // Gridlines and y ticks
  ticks.forEach(t => {
    el("line", { x1: M.left, x2: M.left + iw, y1: y(t), y2: y(t), stroke: "var(--grid)", "stroke-width": 1 }, svg);
    el("text", { x: M.left - 10, y: y(t) + 4, "text-anchor": "end", class: "tick" }, svg).textContent = yFmt(t);
  });
  el("line", { x1: M.left, x2: M.left + iw, y1: M.top + ih, y2: M.top + ih, stroke: "var(--axis)", "stroke-width": 1 }, svg);

  // X ticks: about six evenly spaced dates
  // Over a year of data: every label is "Mon YYYY". Shorter: "Mon D", naming the year when it changes.
  const xCount = Math.min(6, n);
  const longSpan = (dates[n - 1] - dates[0]) > 366 * 864e5;
  let lastYear = null;
  for (let k = 0; k < xCount; k++) {
    const i = Math.round((k / Math.max(1, xCount - 1)) * (n - 1));
    const anchor = k === 0 ? "start" : k === xCount - 1 ? "end" : "middle";
    const year = dates[i].getFullYear();
    el("text", { x: x(i), y: H - 8, "text-anchor": anchor, class: "tick" }, svg)
      .textContent = longSpan ? fmtDate(dates[i], { month: "short", year: "numeric" }) : fmtDate(dates[i], year !== lastYear ? { month: "short", day: "numeric", year: "numeric" } : { month: "short", day: "numeric" });
    lastYear = year;
  }

  // Reference line: over the grid, under the data lines
  if (ref) {
    el("line", { x1: M.left, x2: M.left + iw, y1: y(ref.value), y2: y(ref.value), stroke: "var(--text-secondary)",
      "stroke-width": 1.5, "stroke-dasharray": "6 4" }, svg);
  }

  // Lines
  DATA.series.forEach(s => {
    const d = values[s.key].map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + "," + y(v).toFixed(1)).join("");
    el("path", { d, fill: "none", stroke: `var(--series-${s.slot})`, "stroke-width": 2,
      "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
  });

  if (ref) el("text", { x: M.left + 6, y: y(ref.value) - 6, class: "reflabel" }, svg).textContent = ref.label;

  // End dots, and end labels only where they won't collide (legend + tooltip cover the rest)
  const ends = DATA.series.map(s => ({ s, v: values[s.key][n - 1], py: y(values[s.key][n - 1]) }))
    .sort((a, b) => a.py - b.py);
  ends.forEach((e, k) => {
    el("circle", { cx: x(n - 1), cy: e.py, r: 4, fill: `var(--series-${e.s.slot})`, stroke: "var(--surface-1)", "stroke-width": 2 }, svg);
    const clear = (k === 0 || e.py - ends[k - 1].py >= 16) && (k === ends.length - 1 || ends[k + 1].py - e.py >= 16);
    if (clear) {
      const t = el("text", { x: x(n - 1) + 10, y: e.py + 4, class: "endlabel" }, svg);
      t.textContent = e.s.label.split(" (")[0] + " " + endFmt(e.v);
    }
  });

  // Crosshair + tooltip (one readout for every series)
  const hair = el("line", { y1: M.top, y2: M.top + ih, stroke: "var(--axis)", "stroke-width": 1, opacity: 0 }, svg);
  const dots = DATA.series.map(s => el("circle", { r: 4, fill: `var(--series-${s.slot})`, stroke: "var(--surface-1)",
    "stroke-width": 2, opacity: 0 }, svg));
  const hit = el("rect", { x: M.left, y: M.top, width: iw, height: ih, fill: "transparent" }, svg);
  const tip = document.createElement("div");
  tip.className = "tip";
  box.appendChild(tip);
  let cur = n - 1;

  function show(i) {
    cur = Math.max(0, Math.min(n - 1, i));
    const px = x(cur);
    hair.setAttribute("x1", px); hair.setAttribute("x2", px); hair.setAttribute("opacity", 1);
    DATA.series.forEach((s, k) => {
      dots[k].setAttribute("cx", px); dots[k].setAttribute("cy", y(values[s.key][cur])); dots[k].setAttribute("opacity", 1);
    });
    tip.replaceChildren();
    const head = document.createElement("div");
    head.className = "date"; head.textContent = fmtDate(dates[cur]);
    tip.appendChild(head);
    DATA.series.slice().sort((a, b) => values[b.key][cur] - values[a.key][cur]).forEach(s => {
      const row = document.createElement("div"); row.className = "row";
      const key = document.createElement("i"); key.style.background = `var(--series-${s.slot})`;
      const val = document.createElement("b"); val.textContent = tipFmt(values[s.key][cur]);
      const name = document.createElement("span"); name.textContent = s.label;
      row.append(key, val, name); tip.appendChild(row);
    });
    const scale = box.clientWidth / W;
    const left = px * scale, tw = tip.offsetWidth;
    tip.style.left = (left + 14 + tw > box.clientWidth ? left - 14 - tw : left + 14) + "px";
    tip.style.top = (M.top * scale) + "px";
    tip.style.opacity = 1;
  }
  function hide() {
    hair.setAttribute("opacity", 0); dots.forEach(d => d.setAttribute("opacity", 0)); tip.style.opacity = 0;
  }
  hit.addEventListener("pointermove", ev => {
    const r = svg.getBoundingClientRect();
    const sx = (ev.clientX - r.left) * (W / r.width);
    show(Math.round(((sx - M.left) / iw) * (n - 1)));
  });
  hit.addEventListener("pointerleave", hide);
  svg.addEventListener("focus", () => show(cur));
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", ev => {
    const step = ev.shiftKey ? 10 : 1;
    if (ev.key === "ArrowLeft") { show(cur - step); ev.preventDefault(); }
    if (ev.key === "ArrowRight") { show(cur + step); ev.preventDefault(); }
    if (ev.key === "Home") { show(0); ev.preventDefault(); }
    if (ev.key === "End") { show(n - 1); ev.preventDefault(); }
  });
}

legend("legend-equity");
legend("legend-drawdown");
lineChart({ id: "chart-equity", values: DATA.equity, height: 360, yFmt: moneyTick, tipFmt: money, endFmt: moneyTick,
  ref: { value: DATA.startingCash, label: "Start " + moneyTick(DATA.startingCash) } });
lineChart({ id: "chart-drawdown", values: DATA.drawdown, height: 240, yFmt: pctTick, tipFmt: pct,
  endFmt: v => v.toFixed(1) + "%", yMaxAtZero: true });

// Table view: every value the charts show, reachable without hovering
(function () {
  const t = document.getElementById("data-table");
  const head = t.createTHead().insertRow();
  const cols = ["Date"].concat(DATA.series.flatMap(s => [s.label + " equity", s.label + " drawdown"]));
  cols.forEach((c, i) => { const th = document.createElement("th"); th.scope = "col"; th.textContent = c; head.appendChild(th); });
  const body = t.createTBody();
  DATA.dates.forEach((d, i) => {
    const r = body.insertRow();
    const th = document.createElement("th"); th.scope = "row"; th.textContent = d; r.appendChild(th);
    DATA.series.forEach(s => {
      r.insertCell().textContent = money(DATA.equity[s.key][i]);
      r.insertCell().textContent = DATA.drawdown[s.key][i].toFixed(2) + "%";
    });
  });
})();
</script>
</body>
</html>
"""
