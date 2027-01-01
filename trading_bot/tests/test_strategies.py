import numpy as np
import pandas as pd

from paper_bot.brain import RSI2Brain, Trend200Brain
from paper_bot.data import _atr, _rsi_wilder, snapshot


def make_bars(prices):
    idx = pd.date_range("2025-01-01", periods=len(prices), freq="B")
    p = np.array(prices, dtype=float)
    return pd.DataFrame({"Open": p, "High": p + 1, "Low": p - 1, "Close": p, "Volume": 1_000_000}, index=idx)


ACCOUNT = {"cash": 100_000, "equity": 100_000, "max_position_pct_of_equity": 20.0, "max_trade_pct_of_equity": 10.0}


def test_snapshot_has_new_indicators():
    snap = snapshot("T", make_bars(list(range(100, 320))))  # 220 rising bars
    assert snap["sma_200"] == round(np.mean(range(120, 320)), 2)
    assert snap["rsi_2"] == 100.0
    assert snap["prev_high"] == 319  # yesterday's close 318 + 1
    assert snap["atr_14"] == 2.0      # High - Low = 2 every day, no gaps bigger than that


def test_sma_200_missing_with_short_history():
    assert snapshot("T", make_bars(list(range(100, 160))))["sma_200"] is None


def test_rsi2_low_after_sharp_drop_and_atr_counts_gaps():
    close = pd.Series([100.0] * 10 + [95.0, 90.0])
    assert _rsi_wilder(close, 2) < 5
    bars = make_bars([100] * 15 + [110])  # a 10-point gap up on the last day
    assert _atr(bars, 14) > 2.0


def snap(**kw):
    base = {"last_close": 110.0, "sma_200": 100.0, "rsi_2": 50.0, "prev_high": 112.0}
    return {**base, **kw}


def test_rsi2_buys_dip_only_in_uptrend():
    b = RSI2Brain()
    assert b.decide(snap(rsi_2=5), None, ACCOUNT).action == "buy"
    assert b.decide(snap(rsi_2=5, last_close=95), None, ACCOUNT).action == "hold"  # below 200-day
    assert b.decide(snap(rsi_2=30), None, ACCOUNT).action == "hold"
    assert b.decide(snap(rsi_2=5, sma_200=None), None, ACCOUNT).action == "hold"


def test_rsi2_exits_on_rsi_or_close_above_yesterdays_high():
    b, pos = RSI2Brain(), {"shares": 10, "pct_of_equity": 10.0}
    assert b.decide(snap(rsi_2=75), pos, ACCOUNT).action == "sell"
    assert b.decide(snap(last_close=113), pos, ACCOUNT).action == "sell"
    assert b.decide(snap(), pos, ACCOUNT).action == "hold"


def test_trend200_adds_to_the_limit_then_sells_below_average():
    b = Trend200Brain()
    assert b.decide(snap(), None, ACCOUNT).action == "buy"
    assert b.decide(snap(), {"pct_of_equity": 10.0}, ACCOUNT).action == "buy"
    assert b.decide(snap(), {"pct_of_equity": 20.0}, ACCOUNT).action == "hold"
    assert b.decide(snap(last_close=95), {"pct_of_equity": 20.0}, ACCOUNT).action == "sell"
    assert b.decide(snap(last_close=95), None, ACCOUNT).action == "hold"
