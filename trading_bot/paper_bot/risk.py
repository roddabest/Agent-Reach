"""Hard guardrails between the AI's idea and an order. The AI can't override these."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .brain import Decision
from .config import Settings


@dataclass
class Order:
    side: str  # "BUY" or "SELL"
    symbol: str
    qty: int
    reason: str


def stop_loss_order(settings: Settings, symbol: str, price: float, qty: int, avg_price: float) -> Order | None:
    if qty > 0 and price <= avg_price * (1 - settings.stop_loss_pct):
        drop = (1 - price / avg_price) * 100
        return Order("SELL", symbol, qty, f"Stop-loss: down {drop:.1f}% from cost {avg_price:.2f}")
    return None


def size_order(
    settings: Settings,
    decision: Decision,
    symbol: str,
    price: float,
    held_qty: int,
    cash: float,
    equity: float,
    trades_today: int,
) -> tuple[Order | None, str]:
    """Turn a Decision into an Order, or explain why not."""
    if decision.action == "hold":
        return None, "AI chose hold"
    if decision.confidence < settings.min_confidence:
        return None, f"Confidence {decision.confidence:.2f} below threshold {settings.min_confidence:.2f}"
    if trades_today >= settings.max_trades_per_day:
        return None, f"Daily trade cap reached ({settings.max_trades_per_day})"
    if price <= 0:
        return None, "Invalid price"

    fraction = decision.size_pct / 100

    if decision.action == "sell":
        if held_qty <= 0:
            return None, "Nothing to sell (shorting disabled)"
        qty = max(1, math.floor(held_qty * fraction))
        return Order("SELL", symbol, min(qty, held_qty), f"AI: {decision.reasoning}"), "ok"

    # Buy: cap by per-trade limit, per-position limit, and cash on hand.
    trade_budget = equity * settings.max_trade_pct * fraction
    position_room = equity * settings.max_position_pct - held_qty * price
    fill_price = price * (1 + settings.slippage_pct)
    budget = min(trade_budget, position_room, cash - settings.commission)
    qty = math.floor(budget / fill_price) if budget > 0 else 0
    if qty <= 0:
        if position_room <= 0:
            return None, f"Position already at max {settings.max_position_pct:.0%} of equity"
        return None, "Order size rounds to zero shares (budget or cash too small)"
    return Order("BUY", symbol, qty, f"AI: {decision.reasoning}"), "ok"
