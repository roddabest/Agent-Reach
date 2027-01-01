"""CLI: python -m paper_bot run | status | reset | backtest   (run from the trading_bot/ folder)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from .brain import ClaudeBrain, RSI2Brain, RuleBrain, Trend200Brain
from .broker import PaperBroker
from .bot import run_cycle
from .config import Settings
from .data import fetch_bars
from .news import fetch_news


def _settings(args: argparse.Namespace) -> Settings:
    s = Settings()
    if args.symbols:
        s.symbols = [x.upper() for x in args.symbols]
    s.state_path = Path(args.state_dir) / "portfolio.json"
    s.log_path = Path(args.state_dir) / "decisions.jsonl"
    if getattr(args, "model", None):
        s.model = args.model
    return s


def _broker(s: Settings, kind: str = "local"):
    if kind == "alpaca":
        from .alpaca import AlpacaBroker, AlpacaError

        try:
            return AlpacaBroker()
        except AlpacaError as exc:
            raise SystemExit(str(exc))
    return PaperBroker(s.state_path, s.starting_cash, s.commission, s.slippage_pct)


def cmd_run(args: argparse.Namespace) -> None:
    s = _settings(args)
    brain = RuleBrain() if args.rules else ClaudeBrain(s.model, s.effort)
    use_news = s.news_enabled and not args.no_news and not args.rules  # the rules baseline can't read news
    news_fn = (lambda sym: fetch_news(sym, s.news_limit, s.news_max_age_days)) if use_news else None
    while True:
        broker = _broker(s, args.broker)
        if args.broker == "alpaca" and not broker.market_open():
            print("Market is closed: Alpaca will queue these orders and fill them at the next open.\n")
        for r in run_cycle(s, brain, broker, news_fn=news_fn):
            d = r.get("decision") or {}
            line = f"{r['symbol']:<6} {r.get('status', ''):<10} {d.get('action', '-'):<5}"
            if "confidence" in d:
                line += f" conf={d['confidence']:.2f}"
            if "headlines" in r:
                line += f" news={r['headlines']}"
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


def _print_status(s: Settings, broker) -> None:
    pf = broker.portfolio
    if hasattr(broker, "account"):  # Alpaca: the broker's own numbers are the truth
        broker.refresh()
        pf, a = broker.portfolio, broker.account
        eq, last = float(a["equity"]), float(a.get("last_equity") or a["equity"])
        print(f"\nAlpaca paper | Cash ${float(a['cash']):,.2f} | Equity ${eq:,.2f} | "
              f"Today ${eq - last:+,.2f} ({(eq / last - 1) * 100 if last else 0:+.2f}%)")
        if broker.open_symbols:
            print(f"  Open orders waiting to fill: {', '.join(sorted(broker.open_symbols))}")
        for sym, p in pf.positions.items():
            print(f"  {sym:<6} {p.qty:>6} sh  cost {p.avg_price:>9.2f}")
        return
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
    _print_status(s, _broker(s, args.broker))


def cmd_reset(args: argparse.Namespace) -> None:
    s = _settings(args)
    for p in (s.state_path, s.log_path):
        p.unlink(missing_ok=True)
    print(f"Reset paper account to ${s.starting_cash:,.2f}")


def cmd_backtest(args: argparse.Namespace) -> None:
    from .backtest import (BlindBrain, CachingBrain, estimate_ai_calls, load_history,
                           run_backtest, trading_days)

    s = _settings(args)
    names = [n.strip() for n in args.strategies.split(",") if n.strip()]
    baselines = {"rules": RuleBrain, "rsi2": RSI2Brain, "trend200": Trend200Brain}
    unknown = set(names) - {"ai", "hold", *baselines}
    if unknown:
        raise SystemExit(f"Unknown strategies: {', '.join(sorted(unknown))} "
                         f"(choose from ai, {', '.join(baselines)}, hold)")

    print(f"Downloading history for {', '.join(s.symbols)} ...")
    history = load_history(s.symbols, args.start, args.end)
    days = trading_days(history, args.start, args.end)
    if len(days) < 2:
        raise SystemExit("Fewer than 2 trading days in that range.")
    print(f"{len(days)} trading days: {days[0].date()} to {days[-1].date()}, deciding every {args.every} day(s)")

    strategies = {}
    cache = None
    for n in names:
        if n == "hold":
            strategies[n] = None
        elif n in baselines:
            strategies[n] = baselines[n]()
        else:
            calls = estimate_ai_calls(len(days), len(s.symbols), args.every)
            print(f"AI strategy: up to {calls} Claude calls with {s.model} (rough guess ~$0.03 each, "
                  f"~${calls * 0.03:.2f} total; answers already cached are free)")
            if calls > 20 and not args.yes:
                raise SystemExit("Re-run with --yes to spend that, or use --every N / fewer days / fewer tickers.")
            tag = f"{s.model}|{s.effort}|{'blind' if args.blind else 'named'}"
            cache = CachingBrain(ClaudeBrain(s.model, s.effort), Path(args.state_dir) / "backtest_ai_cache.jsonl", tag)
            strategies[n] = BlindBrain(cache, s.symbols) if args.blind else cache

    try:
        table, results = run_backtest(s, history, days, strategies, args.every)
    except RuntimeError as exc:
        raise SystemExit(f"Backtest stopped: {exc}")
    print()
    print(table.to_string())
    if cache:
        print(f"\nClaude calls made: {cache.calls}, answered from cache: {cache.hits}")
        if not args.blind:
            print("Warning: --no-blind shows Claude real tickers and dates, which it may remember. Expect optimistic AI results.")

    out = Path(args.state_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({r.name: r.equity for r in results}).to_csv(out / "backtest_equity.csv", index_label="date")
    pd.DataFrame([{**t, "strategy": r.name} for r in results for t in r.trades]).to_csv(out / "backtest_trades.csv", index=False)
    print(f"Equity curves: {out / 'backtest_equity.csv'}\nTrades: {out / 'backtest_trades.csv'}")

    from .report import build_report

    notes = [
        "Fills happen at each day's close plus 5 bps of slippage; overnight gaps aren't modeled.",
        "Prices are dividend-adjusted. One stretch of history proves little: try a few date ranges.",
    ]
    if "ai" in names:
        notes.insert(0, "AI decisions were made blind (no ticker, date or price level shown)." if args.blind
                     else "AI saw real tickers and dates (--no-blind), so it may have recalled what happened next.")
    if args.every > 1:
        notes.append(f"Decisions and stop-loss checks ran every {args.every} trading days.")
    meta = {"symbols": s.symbols, "start": str(days[0].date()), "end": str(days[-1].date()), "days": len(days),
            "starting_cash": s.starting_cash, "every": args.every, "notes": notes}
    report = out / "backtest_report.html"
    report.write_text(build_report(table, results, meta))
    print(f"Report: {report.resolve()}  (open it in a browser)")


def main() -> None:
    ap = argparse.ArgumentParser(prog="paper_bot", description="AI paper-trading bot (no real money)")
    ap.add_argument("--state-dir", default="state", help="where portfolio.json and decisions.jsonl live")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run one trading cycle (or loop)")
    r.add_argument("symbols", nargs="*", help="tickers, e.g. AAPL MSFT (default: config list)")
    r.add_argument("--rules", action="store_true", help="use the no-AI moving-average baseline")
    r.add_argument("--model", help="Claude model id (default: claude-opus-5-5)")
    r.add_argument("--no-news", action="store_true", help="decide from prices only, without headlines")
    r.add_argument("--broker", choices=["local", "alpaca"], default="local",
                   help="local simulated account (default) or your Alpaca paper account")
    r.add_argument("--loop", action="store_true", help="keep running every --interval seconds")
    r.add_argument("--interval", type=int, default=24 * 3600)
    r.set_defaults(func=cmd_run)

    st = sub.add_parser("status", help="show cash, equity and positions")
    st.add_argument("symbols", nargs="*")
    st.add_argument("--broker", choices=["local", "alpaca"], default="local")
    st.set_defaults(func=cmd_status)

    rs = sub.add_parser("reset", help="wipe the paper account")
    rs.add_argument("symbols", nargs="*")
    rs.set_defaults(func=cmd_reset)

    bt = sub.add_parser("backtest", help="replay past days and compare strategies")
    bt.add_argument("symbols", nargs="*")
    bt.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    bt.add_argument("--end", default=pd.Timestamp.today().date().isoformat(), help="last day (default: today)")
    bt.add_argument("--strategies", default="rules,hold", help="comma list of ai, rules, rsi2, trend200, hold (default: rules,hold)")
    bt.add_argument("--every", type=int, default=1, help="decide every N trading days (5 = weekly) to cut AI cost")
    bt.add_argument("--model", help="Claude model id (default: claude-opus-5-5)")
    bt.add_argument("--no-blind", dest="blind", action="store_false",
                    help="show Claude real tickers and dates (it may remember them, which inflates results)")
    bt.add_argument("--yes", action="store_true", help="allow more than 20 Claude calls")
    bt.set_defaults(func=cmd_backtest)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
