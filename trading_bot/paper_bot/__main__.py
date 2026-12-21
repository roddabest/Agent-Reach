"""CLI: python -m paper_bot run | status | reset   (run from the trading_bot/ folder)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .brain import ClaudeBrain, RuleBrain
from .broker import PaperBroker
from .bot import run_cycle
from .config import Settings
from .data import fetch_bars


def _settings(args: argparse.Namespace) -> Settings:
    s = Settings()
    if args.symbols:
        s.symbols = [x.upper() for x in args.symbols]
    s.state_path = Path(args.state_dir) / "portfolio.json"
    s.log_path = Path(args.state_dir) / "decisions.jsonl"
    if getattr(args, "model", None):
        s.model = args.model
    return s


def _broker(s: Settings) -> PaperBroker:
    return PaperBroker(s.state_path, s.starting_cash, s.commission, s.slippage_pct)


def cmd_run(args: argparse.Namespace) -> None:
    s = _settings(args)
    brain = RuleBrain() if args.rules else ClaudeBrain(s.model, s.effort)
    while True:
        broker = _broker(s)
        for r in run_cycle(s, brain, broker):
            d = r.get("decision") or {}
            line = f"{r['symbol']:<6} {r.get('status', ''):<9} {d.get('action', '-'):<5}"
            if "confidence" in d:
                line += f" conf={d['confidence']:.2f}"
            if r.get("trade"):
                t = r["trade"]
                line += f"  -> {t['side']} {t['qty']} @ {t['price']:.2f}"
            elif r.get("detail"):
                line += f"  ({r['detail']})"
            print(line)
            if d.get("reasoning"):
                print(f"         {d['reasoning']}")
        _print_status(s, broker)
        if not args.loop:
            return
        print(f"\nSleeping {args.interval}s (Ctrl+C to stop)...\n")
        time.sleep(args.interval)


def _print_status(s: Settings, broker: PaperBroker) -> None:
    pf = broker.portfolio
    prices = {}
    for sym in pf.positions:
        try:
            prices[sym] = float(fetch_bars(sym, "5d", "1d")["Close"].iloc[-1])
        except Exception:
            pass
    eq = pf.equity(prices)
    pnl = eq - pf.starting_cash
    print(f"\nCash ${pf.cash:,.2f} | Equity ${eq:,.2f} | P&L ${pnl:+,.2f} ({pnl / pf.starting_cash * 100:+.2f}%)")
    for sym, p in pf.positions.items():
        px = prices.get(sym, p.avg_price)
        print(f"  {sym:<6} {p.qty:>6} sh  cost {p.avg_price:>9.2f}  last {px:>9.2f}  {(px / p.avg_price - 1) * 100:+.2f}%")


def cmd_status(args: argparse.Namespace) -> None:
    s = _settings(args)
    _print_status(s, _broker(s))


def cmd_reset(args: argparse.Namespace) -> None:
    s = _settings(args)
    for p in (s.state_path, s.log_path):
        p.unlink(missing_ok=True)
    print(f"Reset paper account to ${s.starting_cash:,.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="paper_bot", description="AI paper-trading bot (no real money)")
    ap.add_argument("--state-dir", default="state", help="where portfolio.json and decisions.jsonl live")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run one trading cycle (or loop)")
    r.add_argument("symbols", nargs="*", help="tickers, e.g. AAPL MSFT (default: config list)")
    r.add_argument("--rules", action="store_true", help="use the no-AI moving-average baseline")
    r.add_argument("--model", help="Claude model id (default: claude-opus-5-5)")
    r.add_argument("--loop", action="store_true", help="keep running every --interval seconds")
    r.add_argument("--interval", type=int, default=24 * 3600)
    r.set_defaults(func=cmd_run)

    st = sub.add_parser("status", help="show cash, equity and positions")
    st.add_argument("symbols", nargs="*")
    st.set_defaults(func=cmd_status)

    rs = sub.add_parser("reset", help="wipe the paper account")
    rs.add_argument("symbols", nargs="*")
    rs.set_defaults(func=cmd_reset)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
