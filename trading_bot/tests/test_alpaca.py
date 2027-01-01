import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from paper_bot.alpaca import PAPER_URL, AlpacaBroker, AlpacaError
from paper_bot.bot import run_cycle
from paper_bot.brain import Decision
from paper_bot.config import Settings


class FakeAlpaca:
    """Stands in for requests.Session against Alpaca's paper API."""

    def __init__(self, cash=100_000.0, positions=(), open_orders=(), orders_today=0, status=200, blocked=False):
        self.cash, self.positions, self.open_orders = cash, list(positions), list(open_orders)
        self.orders_today, self.status, self.blocked = orders_today, status, blocked
        self.posted, self.urls = [], []

    def request(self, method, url, headers=None, params=None, json=None, timeout=None):
        self.urls.append(url)
        assert url.startswith(PAPER_URL) and headers["APCA-API-KEY-ID"] == "k"
        path = url[len(PAPER_URL):]
        if self.status != 200:
            return self._resp({"message": "unauthorized."}, self.status)
        if path == "/v2/account":
            return self._resp({"cash": str(self.cash), "equity": "100500", "last_equity": "100000",
                               "trading_blocked": self.blocked, "account_blocked": False})
        if path == "/v2/positions":
            return self._resp(self.positions)
        if path == "/v2/orders" and method == "GET":
            return self._resp(self.open_orders if params["status"] == "open" else [{}] * self.orders_today)
        if path == "/v2/orders" and method == "POST":
            self.posted.append(json)
            return self._resp({"id": f"ord{len(self.posted)}", "status": "accepted", **json})
        if path == "/v2/clock":
            return self._resp({"is_open": False})
        raise AssertionError(path)

    @staticmethod
    def _resp(body, code=200):
        raw = json.dumps(body).encode()
        return SimpleNamespace(status_code=code, content=raw, text=raw.decode(), json=lambda: body)


def pos(symbol, qty, avg, available=None):
    return {"symbol": symbol, "qty": str(qty), "avg_entry_price": str(avg),
            "qty_available": str(qty if available is None else available)}


def broker(fake):
    return AlpacaBroker("k", "s", session=fake)


def test_requires_keys(monkeypatch):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    with pytest.raises(AlpacaError, match="APCA_API_KEY_ID"):
        AlpacaBroker(session=FakeAlpaca())


def test_bad_keys_and_blocked_account():
    with pytest.raises(AlpacaError, match="401.*check your paper API keys"):
        broker(FakeAlpaca(status=401))
    with pytest.raises(AlpacaError, match="blocked"):
        broker(FakeAlpaca(blocked=True))


def test_only_ever_talks_to_paper_endpoint():
    fake = FakeAlpaca()
    b = broker(fake)
    b.buy("AAPL", 2, 100)
    b.market_open()
    assert fake.urls and all(u.startswith("https://paper-api.alpaca.markets/") for u in fake.urls)


def test_loads_positions_and_ignores_shorts():
    b = broker(FakeAlpaca(positions=[pos("AAPL", 10, 150), pos("TSLA", -5, 200)]))
    assert b.portfolio.positions["AAPL"].qty == 10 and "TSLA" not in b.portfolio.positions
    assert b.portfolio.cash == 100_000


def test_buy_submits_market_order_and_reserves_cash():
    fake = FakeAlpaca(cash=1_000)
    b = broker(fake)
    t = b.buy("AAPL", 3, 100, "AI: up")
    assert fake.posted[0] | {"client_order_id": None} == {"symbol": "AAPL", "qty": "3", "side": "buy", "type": "market",
                                                            "time_in_force": "day", "client_order_id": None}
    assert t["alpaca_order_id"] == "ord1" and b.portfolio.cash == 700 and b.portfolio.positions["AAPL"].qty == 3
    with pytest.raises(ValueError, match="Not enough cash"):
        b.buy("MSFT", 10, 100)


def test_no_second_order_while_one_is_open():
    b = broker(FakeAlpaca(open_orders=[{"symbol": "AAPL"}]))
    with pytest.raises(ValueError, match="already has an open order"):
        b.buy("AAPL", 1, 100)
    b.buy("MSFT", 1, 100)
    with pytest.raises(ValueError, match="already has an open order"):
        b.buy("MSFT", 1, 100)  # also blocks a repeat within the same run


def test_sell_limited_to_available_shares():
    fake = FakeAlpaca(positions=[pos("AAPL", 10, 150, available=4)])
    b = broker(fake)
    with pytest.raises(ValueError, match="4 available"):
        b.sell("AAPL", 10, 160)
    b.sell("AAPL", 4, 160)
    assert fake.posted[0]["side"] == "sell" and b.portfolio.positions["AAPL"].qty == 6


def test_trades_today_counts_existing_and_new_orders():
    b = broker(FakeAlpaca(orders_today=3))
    b.buy("AAPL", 1, 100)
    assert b.trades_today() == 4


def test_full_cycle_through_alpaca(tmp_path):
    idx = pd.date_range("2026-01-01", periods=60, freq="B")
    flat = pd.DataFrame({c: np.full(60, 100.0) for c in ["Open", "High", "Low", "Close"]} | {"Volume": 1e6}, index=idx)

    class Buy:
        def decide(self, *a):
            return Decision(action="buy", size_pct=100, confidence=0.9, reasoning="test")

    s = Settings(symbols=["AAPL", "MSFT"])
    s.state_path, s.log_path = tmp_path / "p.json", tmp_path / "d.jsonl"
    fake = FakeAlpaca(open_orders=[{"symbol": "MSFT"}])
    res = run_cycle(s, Buy(), broker(fake), lambda *_: flat)
    by = {r["symbol"]: r for r in res}
    assert by["AAPL"]["status"] == "submitted" and fake.posted[0]["qty"] == "99"  # 10% of 100k at ~$100.05
    assert by["MSFT"]["status"] == "rejected" and "open order" in by["MSFT"]["detail"]
    assert not s.state_path.exists()  # Alpaca holds the account; nothing saved locally
