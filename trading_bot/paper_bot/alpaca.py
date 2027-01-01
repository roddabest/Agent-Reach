"""Alpaca *paper* trading broker: same interface as PaperBroker, but orders go to Alpaca's paper API.

Paper only, by construction: the base URL is fixed to Alpaca's paper endpoint and can't be pointed at the
live one. Keys come from the APCA_API_KEY_ID and APCA_API_SECRET_KEY environment variables (create them in
the Alpaca dashboard while the "Paper" account is selected).

Timing: market orders sent while the market is closed are queued by Alpaca and fill at the next open, at
the opening price, which can differ from the last close used for sizing. Trades are recorded here as
"submitted"; Alpaca reports the real fill price.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from typing import Any

from .broker import Portfolio, Position

PAPER_URL = "https://paper-api.alpaca.markets"


class AlpacaError(RuntimeError):
    pass


class AlpacaBroker:
    def __init__(self, key_id: str | None = None, secret: str | None = None, session: Any = None):
        key_id = key_id or os.environ.get("APCA_API_KEY_ID")
        secret = secret or os.environ.get("APCA_API_SECRET_KEY")
        if not key_id or not secret:
            raise AlpacaError("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY (paper account keys from the Alpaca dashboard).")
        if session is None:
            import requests

            session = requests.Session()
        self.http = session
        self.headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
        self.refresh()

    # ---- HTTP ----------------------------------------------------------
    def _req(self, method: str, path: str, **kw) -> Any:
        resp = self.http.request(method, PAPER_URL + path, headers=self.headers, timeout=20, **kw)
        if resp.status_code >= 400:
            try:
                msg = resp.json().get("message", resp.text)
            except ValueError:
                msg = resp.text
            hint = " (check your paper API keys)" if resp.status_code in (401, 403) else ""
            raise AlpacaError(f"Alpaca {method} {path} -> {resp.status_code}: {msg}{hint}")
        return resp.json() if resp.content else None

    # ---- state ---------------------------------------------------------
    def refresh(self) -> None:
        """Load account, positions and open orders from Alpaca."""
        acct = self._req("GET", "/v2/account")
        if acct.get("trading_blocked") or acct.get("account_blocked"):
            raise AlpacaError("Alpaca says this account is blocked from trading.")
        self.account = acct
        positions = {}
        self.available: dict[str, int] = {}
        for p in self._req("GET", "/v2/positions"):
            qty = int(float(p["qty"]))
            if qty <= 0:
                continue  # the bot never shorts; ignore any short positions made by hand
            positions[p["symbol"]] = Position(qty=qty, avg_price=float(p["avg_entry_price"]))
            self.available[p["symbol"]] = int(float(p.get("qty_available", p["qty"])))
        # Cash, not buying power: the bot never borrows on margin.
        self.portfolio = Portfolio(cash=float(acct["cash"]), positions=positions, trades=[],
                                   starting_cash=float(acct.get("last_equity") or acct["equity"]))
        self.open_symbols = {o["symbol"] for o in self._req("GET", "/v2/orders", params={"status": "open", "limit": 500})}
        start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        self.orders_before_cycle = len(self._req("GET", "/v2/orders",
                                                 params={"status": "all", "after": start.isoformat(), "limit": 500}))

    def trades_today(self) -> int:
        return self.orders_before_cycle + len(self.portfolio.trades)

    def save(self) -> None:
        """Nothing to save locally: Alpaca holds the account."""

    def market_open(self) -> bool:
        return bool(self._req("GET", "/v2/clock").get("is_open"))

    # ---- orders --------------------------------------------------------
    def _submit(self, side: str, symbol: str, qty: int, est_price: float, reason: str) -> dict:
        if qty <= 0:
            raise ValueError("qty must be positive")
        if symbol in self.open_symbols:
            raise ValueError(f"{symbol} already has an open order at Alpaca; not sending another")
        order = self._req("POST", "/v2/orders", json={
            "symbol": symbol, "qty": str(qty), "side": side.lower(), "type": "market",
            "time_in_force": "day", "client_order_id": f"paperbot-{uuid.uuid4().hex[:20]}",
        })
        self.open_symbols.add(symbol)
        trade = {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "side": side, "symbol": symbol, "qty": qty, "price": round(est_price, 4),
            "price_note": "estimate (last close); Alpaca reports the real fill",
            "reason": reason, "alpaca_order_id": order.get("id"), "alpaca_status": order.get("status"),
        }
        self.portfolio.trades.append(trade)
        return trade

    def buy(self, symbol: str, qty: int, price: float, reason: str = "") -> dict:
        cost = qty * price
        if cost > self.portfolio.cash + 1e-9:
            raise ValueError(f"Not enough cash: need ~{cost:.2f}, have {self.portfolio.cash:.2f}")
        trade = self._submit("BUY", symbol, qty, price, reason)
        # Reserve the cash and count the shares locally, so later sizing in this cycle sees them.
        self.portfolio.cash -= cost
        pos = self.portfolio.positions.get(symbol)
        if pos:
            pos.avg_price = (pos.avg_price * pos.qty + cost) / (pos.qty + qty)
            pos.qty += qty
        else:
            self.portfolio.positions[symbol] = Position(qty=qty, avg_price=price)
        return trade

    def sell(self, symbol: str, qty: int, price: float, reason: str = "") -> dict:
        can_sell = self.available.get(symbol, 0)
        if qty > can_sell:
            raise ValueError(f"Cannot sell {qty} {symbol}: {can_sell} available at Alpaca")
        trade = self._submit("SELL", symbol, qty, price, reason)
        self.portfolio.cash += qty * price
        self.available[symbol] = can_sell - qty
        pos = self.portfolio.positions[symbol]
        pos.qty -= qty
        if pos.qty == 0:
            del self.portfolio.positions[symbol]
        return trade
