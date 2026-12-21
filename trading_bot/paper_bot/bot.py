"""One trading cycle: fetch data -> stop-loss check -> ask the brain -> risk-check -> paper fill -> log."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable

import pandas as pd

from .brain import Brain
from .broker import PaperBroker
from .config import Settings
from .data import fetch_bars, snapshot
from .risk import size_order, stop_loss_order

BarsFn = Callable[[str, str, str], pd.DataFrame]
NewsFn = Callable[[str], list[dict[str, Any]]]


def run_cycle(
    settings: Settings,
    brain: Brain,
    broker: PaperBroker,
    bars_fn: BarsFn = fetch_bars,
    persist: bool = True,
    news_fn: NewsFn | None = None,
) -> list[dict[str, Any]]:
    """Run one cycle.

    persist=False (used by the backtester) skips saving state and the decision log.
    news_fn, when given, adds recent headlines to each snapshot; a news failure never blocks a decision.
    """
    results: list[dict[str, Any]] = []
    snaps: dict[str, dict[str, Any]] = {}

    for symbol in settings.symbols:
        try:
            snaps[symbol] = snapshot(symbol, bars_fn(symbol, settings.history_period, settings.bar_interval))
        except Exception as exc:  # one bad ticker shouldn't stop the cycle
            results.append({"symbol": symbol, "status": "error", "detail": f"data: {exc}"})
            continue
        if news_fn:
            try:
                snaps[symbol]["recent_headlines"] = news_fn(symbol)
            except Exception as exc:
                snaps[symbol]["recent_headlines"] = []
                snaps[symbol]["news_error"] = str(exc)[:200]

    prices = {s: snap["last_close"] for s, snap in snaps.items()}

    for symbol, snap in snaps.items():
        pf = broker.portfolio
        price = prices[symbol]
        pos = pf.positions.get(symbol)
        held = pos.qty if pos else 0
        record: dict[str, Any] = {"symbol": symbol, "price": price}
        if "recent_headlines" in snap:
            record["headlines"] = len(snap["recent_headlines"])

        # 1. Stop-loss runs before (and regardless of) the AI.
        order = stop_loss_order(settings, symbol, price, held, pos.avg_price) if pos else None
        if order:
            record["decision"] = {"action": "sell", "source": "stop_loss"}
        else:
            equity = pf.equity(prices)
            position_view = (
                {"shares": held, "avg_cost": round(pos.avg_price, 2), "market_value": round(held * price, 2),
                 "unrealized_pnl_pct": round((price / pos.avg_price - 1) * 100, 2),
                 "pct_of_equity": round(held * price / equity * 100, 2)}
                if pos else None
            )
            account = {"cash": round(pf.cash, 2), "equity": round(equity, 2),
                       "max_position_pct_of_equity": settings.max_position_pct * 100,
                       "max_trade_pct_of_equity": settings.max_trade_pct * 100}
            try:
                decision = brain.decide(snap, position_view, account)
            except Exception as exc:
                results.append({**record, "status": "error", "detail": f"brain: {exc}"})
                continue
            record["decision"] = decision.model_dump()
            order, why = size_order(settings, decision, symbol, price, held, pf.cash, equity, broker.trades_today())
            if not order:
                record.update(status="skipped", detail=why)
                results.append(record)
                continue

        # 2. Paper fill.
        try:
            fn = broker.buy if order.side == "BUY" else broker.sell
            trade = fn(order.symbol, order.qty, price, order.reason)
            # A real broker (Alpaca) accepts the order now and fills it later; the local one fills at once.
            record.update(status="submitted" if "alpaca_order_id" in trade else "filled", trade=trade)
        except ValueError as exc:
            record.update(status="rejected", detail=str(exc))
        results.append(record)

    if persist:
        broker.save()
        _log(settings, results, broker, prices)
    return results


def _log(settings: Settings, results: list[dict[str, Any]], broker: PaperBroker, prices: dict[str, float]) -> None:
    settings.log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "equity": round(broker.portfolio.equity(prices), 2),
        "cash": round(broker.portfolio.cash, 2),
        "results": results,
    }
    with settings.log_path.open("a") as f:
        f.write(json.dumps(entry, default=str) + "\n")
