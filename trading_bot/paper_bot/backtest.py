"""Replay past trading days through the same cycle the live bot runs, and compare strategies.

Strategies:
  ai    - Claude decides (costs API calls; see estimate_ai_calls)
  rules - the no-AI 20/50-day moving-average baseline
  rsi2  - Connors-style dip buying: RSI(2) under 10 above the 200-day average (see brain.RSI2Brain)
  trend200 - hold while above the 200-day average, sell below it (see brain.Trend200Brain)
  hold  - buy-and-hold: equal dollars in every ticker on day one, never trade

Every strategy starts with the same cash and runs on the same days.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from dataclasses import dataclass, field, replace
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .brain import Brain, Decision
from .broker import PaperBroker
from .bot import run_cycle
from .config import Settings

PRICE_FIELDS = ("last_close", "sma_20", "sma_50", "sma_200", "high_20d", "low_20d", "prev_high", "atr_14")


# ---- data ---------------------------------------------------------------

def load_history(symbols: list[str], start: str, end: str, warmup_days: int = 300) -> dict[str, pd.DataFrame]:
    """Download daily bars from (start - warmup) to end so indicators are ready on day one."""
    import yfinance as yf

    begin = (pd.Timestamp(start) - pd.tseries.offsets.BDay(warmup_days)).date().isoformat()
    stop = (pd.Timestamp(end) + pd.Timedelta(days=1)).date().isoformat()  # yfinance's end is exclusive
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = yf.download(sym, start=begin, end=stop, interval="1d", progress=False, auto_adjust=True)
        if df is None or df.empty:
            raise ValueError(f"No history for {sym}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        out[sym] = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return out


def trading_days(history: dict[str, pd.DataFrame], start: str, end: str) -> list[pd.Timestamp]:
    """Days in [start, end] on which every ticker has a bar."""
    common = None
    for df in history.values():
        idx = df.index[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        common = idx if common is None else common.intersection(idx)
    return list(common if common is not None else [])


# ---- brains used only in backtests -------------------------------------

class BlindBrain:
    """Hides the ticker, the date and the price level from the AI.

    Claude was trained on data that covers past market moves, so asking it about "AAPL on 2026-03-02"
    lets it remember what happened next. Showing it "STOCK_1", with prices rescaled so the last close
    is 100, keeps the shape of the chart but removes what it could recognize.
    """

    def __init__(self, inner: Brain, symbols: list[str]):
        self.inner = inner
        self.aliases = {s: f"STOCK_{i + 1}" for i, s in enumerate(symbols)}

    def decide(self, snap: dict[str, Any], position: dict[str, Any] | None, account: dict[str, Any]) -> Decision:
        scale = 100.0 / snap["last_close"]
        # Headlines would name the company and the date, so they're dropped too.
        blind = {k: v for k, v in snap.items() if k not in ("as_of", "recent_headlines", "news_error")}
        blind["symbol"] = self.aliases.get(snap["symbol"], "STOCK")
        for k in PRICE_FIELDS:
            if blind.get(k) is not None:
                blind[k] = round(blind[k] * scale, 2)
        blind["last_10_closes"] = [round(x * scale, 2) for x in snap["last_10_closes"]]
        blind["note"] = "Prices are rescaled so the latest close is 100. Ticker and date are hidden."
        if position:
            position = {**position, "avg_cost": round(position["avg_cost"] * scale, 2)}
        return self.inner.decide(blind, position, account)


class CachingBrain:
    """Remembers each answer on disk, so re-running the same backtest doesn't pay for the same call twice."""

    def __init__(self, inner: Brain, cache_path: Path, tag: str):
        self.inner = inner
        self.path = Path(cache_path)
        self.tag = tag
        self.calls = 0
        self.hits = 0
        self.cache: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row["decision"]

    def decide(self, snap: dict[str, Any], position: dict[str, Any] | None, account: dict[str, Any]) -> Decision:
        raw = json.dumps([self.tag, snap, position, account], sort_keys=True, default=str)
        key = hashlib.sha256(raw.encode()).hexdigest()
        if key in self.cache:
            self.hits += 1
            return Decision.model_validate(self.cache[key])
        decision = self.inner.decide(snap, position, account)
        self.calls += 1
        self.cache[key] = decision.model_dump()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"key": key, "decision": self.cache[key]}) + "\n")
        return decision


# ---- simulation ---------------------------------------------------------

@dataclass
class Result:
    name: str
    equity: pd.Series
    trades: list[dict] = field(default_factory=list)


def _close_on(history: dict[str, pd.DataFrame], day: pd.Timestamp) -> dict[str, float]:
    return {s: float(df.loc[:day, "Close"].iloc[-1]) for s, df in history.items()}


def simulate(name: str, settings: Settings, brain: Brain, history: dict[str, pd.DataFrame],
             days: list[pd.Timestamp], every: int = 1) -> Result:
    """Step through the days; the brain is asked on every `every`-th day, and equity is marked daily."""
    sim_now = {"t": datetime.now(timezone.utc)}
    tmp = Path(tempfile.mkdtemp()) / "unused.json"  # never written: persist=False
    broker = PaperBroker(tmp, settings.starting_cash, settings.commission, settings.slippage_pct,
                         clock=lambda: sim_now["t"])
    curve = {}
    for i, day in enumerate(days):
        if i % every == 0:
            # 21:00 UTC is after the 4pm ET close, matching when the live bot should run.
            sim_now["t"] = datetime.combine(day.date(), time(21, 0), tzinfo=timezone.utc)
            results = run_cycle(settings, brain, broker, lambda sym, *_: history[sym].loc[:day], persist=False)
            errors = [r for r in results if r.get("status") == "error"]
            if errors:
                # The live bot skips a failing ticker and carries on; a backtest that did that would
                # report the failures as "held" and look like a real result.
                raise RuntimeError(f"{name} on {day.date()}: {errors[0]['symbol']} {errors[0]['detail']}")
        curve[day] = broker.portfolio.equity(_close_on(history, day))
    return Result(name, pd.Series(curve), broker.portfolio.trades)


def buy_and_hold(settings: Settings, history: dict[str, pd.DataFrame], days: list[pd.Timestamp]) -> Result:
    first = _close_on(history, days[0])
    per_stock = settings.starting_cash / len(history)
    cash = settings.starting_cash
    shares: dict[str, int] = {}
    trades = []
    for sym, px in first.items():
        fill = px * (1 + settings.slippage_pct)
        qty = math.floor((per_stock - settings.commission) / fill)
        shares[sym] = qty
        cash -= qty * fill + settings.commission
        trades.append({"time": str(days[0].date()), "side": "BUY", "symbol": sym, "qty": qty, "price": round(fill, 4)})
    curve = {d: cash + sum(q * p for q, p in zip(shares.values(), _close_on(history, d).values())) for d in days}
    return Result("hold", pd.Series(curve), trades)


# ---- scoring ------------------------------------------------------------

def metrics(r: Result, starting_cash: float) -> dict[str, Any]:
    eq = r.equity
    daily = eq.pct_change().dropna()
    sells = [t for t in r.trades if t["side"] == "SELL" and "realized_pnl" in t]
    sharpe = float(daily.mean() / daily.std() * math.sqrt(252)) if len(daily) > 1 and daily.std() > 0 else float("nan")
    return {
        "strategy": r.name,
        "final_equity": round(float(eq.iloc[-1]), 2),
        "return_pct": round((float(eq.iloc[-1]) / starting_cash - 1) * 100, 2),
        "max_drawdown_pct": round(float((eq / eq.cummax() - 1).min() * 100), 2),
        "sharpe": round(sharpe, 2) if not math.isnan(sharpe) else None,
        "trades": len(r.trades),
        "win_rate_pct": round(sum(t["realized_pnl"] > 0 for t in sells) / len(sells) * 100, 1) if sells else None,
    }


def estimate_ai_calls(n_days: int, n_symbols: int, every: int) -> int:
    return math.ceil(n_days / every) * n_symbols


def run_backtest(settings: Settings, history: dict[str, pd.DataFrame], days: list[pd.Timestamp],
                 strategies: dict[str, Brain | None], every: int = 1) -> tuple[pd.DataFrame, list[Result]]:
    """strategies maps a name to a brain; None means buy-and-hold."""
    results = []
    for name, brain in strategies.items():
        s = replace(settings, symbols=list(history))
        results.append(buy_and_hold(s, history, days) if brain is None else simulate(name, s, brain, history, days, every))
    table = pd.DataFrame([metrics(r, settings.starting_cash) for r in results]).set_index("strategy")
    return table, results
