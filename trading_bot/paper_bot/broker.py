"""A local paper broker: fake cash, fake fills, state saved to a JSON file. No real money moves."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


@dataclass
class Position:
    qty: int
    avg_price: float


@dataclass
class Portfolio:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    trades: list[dict] = field(default_factory=list)
    starting_cash: float = 0.0

    def equity(self, prices: dict[str, float]) -> float:
        held = sum(p.qty * prices.get(sym, p.avg_price) for sym, p in self.positions.items())
        return self.cash + held


class PaperBroker:
    def __init__(
        self,
        state_path: Path,
        starting_cash: float,
        commission: float = 0.0,
        slippage_pct: float = 0.0,
        clock: Callable[[], datetime] | None = None,
    ):
        self.state_path = Path(state_path)
        # The backtester swaps in a simulated clock; live runs use real UTC time.
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.commission = commission
        self.slippage_pct = slippage_pct
        self.portfolio = self._load(starting_cash)

    # ---- persistence -------------------------------------------------
    def _load(self, starting_cash: float) -> Portfolio:
        if self.state_path.exists():
            raw = json.loads(self.state_path.read_text())
            return Portfolio(
                cash=raw["cash"],
                positions={s: Position(**p) for s, p in raw["positions"].items()},
                trades=raw.get("trades", []),
                starting_cash=raw.get("starting_cash", starting_cash),
            )
        return Portfolio(cash=starting_cash, starting_cash=starting_cash)

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "cash": self.portfolio.cash,
            "starting_cash": self.portfolio.starting_cash,
            "positions": {s: asdict(p) for s, p in self.portfolio.positions.items()},
            "trades": self.portfolio.trades,
        }
        self.state_path.write_text(json.dumps(data, indent=2))

    # ---- orders ------------------------------------------------------
    def trades_today(self) -> int:
        today = self.clock().date().isoformat()
        return sum(1 for t in self.portfolio.trades if t["time"].startswith(today))

    def buy(self, symbol: str, qty: int, price: float, reason: str = "") -> dict:
        if qty <= 0:
            raise ValueError("qty must be positive")
        fill = price * (1 + self.slippage_pct)
        cost = fill * qty + self.commission
        if cost > self.portfolio.cash + 1e-9:
            raise ValueError(f"Not enough cash: need {cost:.2f}, have {self.portfolio.cash:.2f}")
        self.portfolio.cash -= cost
        pos = self.portfolio.positions.get(symbol)
        if pos:
            total = pos.qty + qty
            pos.avg_price = (pos.avg_price * pos.qty + fill * qty) / total
            pos.qty = total
        else:
            self.portfolio.positions[symbol] = Position(qty=qty, avg_price=fill)
        return self._record("BUY", symbol, qty, fill, reason)

    def sell(self, symbol: str, qty: int, price: float, reason: str = "") -> dict:
        pos = self.portfolio.positions.get(symbol)
        if not pos or qty <= 0 or qty > pos.qty:
            raise ValueError(f"Cannot sell {qty} {symbol}: holding {pos.qty if pos else 0}")
        fill = price * (1 - self.slippage_pct)
        self.portfolio.cash += fill * qty - self.commission
        realized = (fill - pos.avg_price) * qty - self.commission
        pos.qty -= qty
        if pos.qty == 0:
            del self.portfolio.positions[symbol]
        return self._record("SELL", symbol, qty, fill, reason, realized_pnl=round(realized, 2))

    def _record(self, side: str, symbol: str, qty: int, fill: float, reason: str, **extra) -> dict:
        trade = {
            "time": self.clock().isoformat(timespec="seconds"),
            "side": side,
            "symbol": symbol,
            "qty": qty,
            "price": round(fill, 4),
            "reason": reason,
            **extra,
        }
        self.portfolio.trades.append(trade)
        return trade
