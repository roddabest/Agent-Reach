from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from paper_bot.brain import ClaudeBrain, Decision, RuleBrain
from paper_bot.broker import PaperBroker
from paper_bot.bot import run_cycle
from paper_bot.config import Settings
from paper_bot.data import snapshot
from paper_bot.risk import size_order, stop_loss_order


def make_bars(prices):
    idx = pd.date_range("2026-01-01", periods=len(prices), freq="B")
    p = np.array(prices, dtype=float)
    return pd.DataFrame({"Open": p, "High": p * 1.01, "Low": p * 0.99, "Close": p, "Volume": 1_000_000}, index=idx)


@pytest.fixture
def settings(tmp_path):
    s = Settings(symbols=["TEST"], slippage_pct=0)
    s.state_path = tmp_path / "portfolio.json"
    s.log_path = tmp_path / "decisions.jsonl"
    return s


class FixedBrain:
    def __init__(self, decision):
        self.decision = decision

    def decide(self, snap, position, account):
        return self.decision


def test_snapshot_fields():
    snap = snapshot("TEST", make_bars(range(100, 160)))
    assert snap["last_close"] == 159
    assert snap["sma_20"] > snap["sma_50"]
    assert snap["rsi_14"] == 100.0


def test_broker_buy_sell_and_persist(tmp_path):
    b = PaperBroker(tmp_path / "s.json", 10_000)
    b.buy("X", 10, 100)
    b.buy("X", 10, 120)
    assert b.portfolio.positions["X"].avg_price == pytest.approx(110)
    t = b.sell("X", 20, 130)
    assert t["realized_pnl"] == pytest.approx(400)
    b.save()
    assert PaperBroker(tmp_path / "s.json", 0).portfolio.cash == pytest.approx(10_400)
    with pytest.raises(ValueError):
        b.buy("X", 1000, 100)


def test_buy_is_capped_by_trade_limit(settings):
    d = Decision(action="buy", size_pct=100, confidence=0.9, reasoning="x")
    order, _ = size_order(settings, d, "TEST", 100, 0, 100_000, 100_000, 0)
    assert order.qty == 100  # 10% of 100k / $100


def test_buy_is_capped_by_position_limit(settings):
    d = Decision(action="buy", size_pct=100, confidence=0.9, reasoning="x")
    order, _ = size_order(settings, d, "TEST", 100, 150, 85_000, 100_000, 0)
    assert order.qty == 50  # 20k cap - 15k held


def test_low_confidence_and_short_are_blocked(settings):
    low = Decision(action="buy", size_pct=100, confidence=0.3, reasoning="x")
    assert size_order(settings, low, "TEST", 100, 0, 1e5, 1e5, 0)[0] is None
    short = Decision(action="sell", size_pct=100, confidence=0.9, reasoning="x")
    assert size_order(settings, short, "TEST", 100, 0, 1e5, 1e5, 0)[0] is None


def test_stop_loss_triggers(settings):
    assert stop_loss_order(settings, "TEST", 91, 10, 100) is not None
    assert stop_loss_order(settings, "TEST", 95, 10, 100) is None


def test_cycle_buys_then_stop_loss_overrides_ai(settings):
    buy = Decision(action="buy", size_pct=100, confidence=0.9, reasoning="up")
    broker = PaperBroker(settings.state_path, settings.starting_cash)
    res = run_cycle(settings, FixedBrain(buy), broker, lambda *_: make_bars([100] * 60))
    assert res[0]["status"] == "filled"

    # Price crashes 20%; the AI still says buy but the stop-loss sells everything.
    broker = PaperBroker(settings.state_path, settings.starting_cash)
    res = run_cycle(settings, FixedBrain(buy), broker, lambda *_: make_bars([100] * 59 + [80]))
    assert res[0]["decision"]["source"] == "stop_loss"
    assert "TEST" not in broker.portfolio.positions
    assert settings.log_path.read_text().count("\n") == 2


def test_rule_brain():
    up = snapshot("T", make_bars(range(100, 160)))
    assert RuleBrain().decide(up, None, {}).action == "buy"


def _fake_client(text=None, stop_reason="end_turn"):
    resp = SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)] if text else [])
    calls = []

    def create(**kw):
        calls.append(kw)
        return resp

    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create))), calls


def test_claude_brain_parses_and_degrades_to_hold():
    client, calls = _fake_client('{"action":"buy","size_pct":50,"confidence":0.8,"reasoning":"r"}')
    d = ClaudeBrain("claude-opus-5-5", client=client).decide({}, None, {})
    assert d.action == "buy" and d.size_pct == 50
    assert calls[0]["fallbacks"] == "default"

    client, _ = _fake_client(stop_reason="refusal")
    assert ClaudeBrain("m", client=client).decide({}, None, {}).action == "hold"

    client, _ = _fake_client("not json")
    assert ClaudeBrain("m", client=client).decide({}, None, {}).action == "hold"
