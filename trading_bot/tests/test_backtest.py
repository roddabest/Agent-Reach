import numpy as np
import pandas as pd
import pytest

from paper_bot.backtest import (BlindBrain, CachingBrain, buy_and_hold, estimate_ai_calls, metrics,
                                run_backtest, trading_days)
from paper_bot.brain import Decision, RuleBrain
from paper_bot.config import Settings


def bars(prices, start="2026-01-01"):
    idx = pd.date_range(start, periods=len(prices), freq="B")
    p = np.array(prices, dtype=float)
    return pd.DataFrame({"Open": p, "High": p, "Low": p, "Close": p, "Volume": 1e6}, index=idx)


@pytest.fixture
def history():
    # 60 warm-up days flat, then 40 days rising 1%/day.
    up = [100.0] * 60 + [100 * 1.01 ** i for i in range(1, 41)]
    return {"UP": bars(up), "FLAT": bars([50.0] * 100)}


def window(history):
    idx = history["UP"].index
    return str(idx[60].date()), str(idx[-1].date())


class SpyBrain:
    def __init__(self, decision):
        self.decision = decision
        self.seen = []

    def decide(self, snap, position, account):
        self.seen.append((snap, position))
        return self.decision


def test_trading_days_respects_window(history):
    start, end = window(history)
    days = trading_days(history, start, end)
    assert len(days) == 40 and str(days[0].date()) == start


def test_buy_and_hold_tracks_prices():
    s = Settings(slippage_pct=0, starting_cash=10_000)
    h = {"A": bars([100, 110, 121])}
    r = buy_and_hold(s, h, list(h["A"].index))
    assert r.equity.iloc[0] == pytest.approx(10_000)
    assert r.equity.iloc[-1] == pytest.approx(12_100)


def test_never_sees_the_future(history):
    start, end = window(history)
    days = trading_days(history, start, end)
    brain = SpyBrain(Decision(action="hold", size_pct=0, confidence=0, reasoning=""))
    run_backtest(Settings(), history, days, {"ai": brain})
    asof = [snap["as_of"] for snap, _ in brain.seen if snap["symbol"] == "UP"]
    assert asof == [str(d.date()) for d in days]


def test_simulated_clock_resets_daily_trade_cap(history):
    start, end = window(history)
    days = trading_days(history, start, end)
    always_buy = SpyBrain(Decision(action="buy", size_pct=10, confidence=0.9, reasoning="x"))
    s = Settings(max_trades_per_day=1)
    _, results = run_backtest(s, history, days, {"ai": always_buy})
    trade_days = {t["time"][:10] for t in results[0].trades}
    assert len(results[0].trades) == len(trade_days) > 10  # one per simulated day, not one in total


def test_every_n_days_cuts_calls(history):
    start, end = window(history)
    days = trading_days(history, start, end)
    brain = SpyBrain(Decision(action="hold", size_pct=0, confidence=0, reasoning=""))
    run_backtest(Settings(), history, days, {"ai": brain}, every=5)
    assert len(brain.seen) == estimate_ai_calls(len(days), 2, 5) == 16


def test_rules_beat_cash_in_a_steady_uptrend(history):
    start, end = window(history)
    days = trading_days(history, start, end)
    table, _ = run_backtest(Settings(), history, days, {"rules": RuleBrain(), "hold": None})
    assert table.loc["rules", "return_pct"] > 0
    assert table.loc["hold", "return_pct"] > table.loc["rules", "return_pct"]  # rules are capped at 20%/stock


def test_blind_brain_hides_ticker_date_and_price_level():
    inner = SpyBrain(Decision(action="hold", size_pct=0, confidence=0, reasoning=""))
    snap = {"symbol": "NVDA", "as_of": "2026-03-02", "last_close": 250.0, "sma_20": 200.0, "sma_50": None,
            "high_20d": 260.0, "low_20d": 190.0, "last_10_closes": [240.0, 250.0], "rsi_14": 55}
    BlindBrain(inner, ["AAPL", "NVDA"]).decide(snap, {"avg_cost": 125.0, "shares": 3}, {})
    seen, pos = inner.seen[0]
    assert seen["symbol"] == "STOCK_2" and "as_of" not in seen
    assert seen["last_close"] == 100 and seen["sma_20"] == 80 and seen["sma_50"] is None
    assert seen["last_10_closes"] == [96.0, 100.0] and pos["avg_cost"] == 50
    assert "NVDA" not in str(seen) and "2026" not in str(seen)


def test_caching_brain_reuses_answers(tmp_path):
    inner = SpyBrain(Decision(action="buy", size_pct=50, confidence=0.8, reasoning="r"))
    path = tmp_path / "cache.jsonl"
    a = CachingBrain(inner, path, "m")
    a.decide({"x": 1}, None, {})
    a.decide({"x": 1}, None, {})
    b = CachingBrain(inner, path, "m")
    assert b.decide({"x": 1}, None, {}).size_pct == 50
    assert (a.calls, a.hits, b.calls, len(inner.seen)) == (1, 1, 0, 1)
    CachingBrain(inner, path, "other-model").decide({"x": 1}, None, {})
    assert len(inner.seen) == 2


def test_metrics_drawdown():
    from paper_bot.backtest import Result
    r = Result("x", pd.Series([100.0, 120.0, 90.0, 110.0]))
    m = metrics(r, 100.0)
    assert m["return_pct"] == 10 and m["max_drawdown_pct"] == -25


def test_brain_errors_stop_the_backtest(history):
    class Broken:
        def decide(self, *a):
            raise ConnectionError("no credentials")

    start, end = window(history)
    with pytest.raises(RuntimeError, match="no credentials"):
        run_backtest(Settings(), history, trading_days(history, start, end), {"ai": Broken()})
