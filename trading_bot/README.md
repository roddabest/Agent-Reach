# AI Paper-Trading Bot (stocks)

A stock-trading bot that uses Claude to make the buy/sell/hold calls and trades **only fake money**.
It is a standalone experiment and has nothing to do with the Agent Reach package around it.

> Not financial advice. This is a learning tool. Treat any paper results as unproven.

## How one cycle works

```
Yahoo Finance daily bars ─► indicator snapshot ─► stop-loss check ─► Claude decides ─► risk limits ─► paper fill ─► log
```

1. **Data** (`data.py`): about 6 months of daily bars per ticker, condensed into returns, SMA20/50, RSI, volatility and volume.
2. **Stop-loss** (`risk.py`): if a position is down 8% from cost, it gets sold before the AI is even asked.
3. **Brain** (`brain.py`): Claude (`claude-opus-5-5`) gets the snapshot, the current position and the account, then returns
   `{action, size_pct, confidence, reasoning}` as schema-checked JSON. Errors, refusals and bad output all become **hold**.
4. **Risk limits** (`risk.py`): enforced in code, so the AI can't get around them: confidence ≥ 0.60, at most 10% of equity
   per trade, at most 20% of equity in one stock, no shorting, a cash check, and a cap of 10 trades a day.
5. **Paper broker** (`broker.py`): fills at the last close plus 5 bps of slippage, and saves to `state/portfolio.json`.
6. **Log**: every decision, including skipped ones and the AI's reasoning, is appended to `state/decisions.jsonl`.

Every limit lives in `paper_bot/config.py`.

## Setup

```bash
cd trading_bot
pip install -r requirements.txt
ant auth login        # or: export ANTHROPIC_API_KEY=...
```

## Use

```bash
python -m paper_bot run                     # one AI cycle on the default list (AAPL MSFT NVDA SPY)
python -m paper_bot run TSLA AMD            # pick your own tickers
python -m paper_bot run --rules             # no-AI moving-average baseline (no API key needed)
python -m paper_bot run --loop              # repeat every 24h (--interval seconds to change)
python -m paper_bot status                  # cash, equity, P&L, positions
python -m paper_bot reset                   # start over at $100,000
```

Daily bars only change once a day, so run it once per trading day, after the 4pm ET close.
Use `--state-dir` to run the AI and the `--rules` baseline in separate accounts and compare them.

## Cost

Each cycle makes one Claude call per ticker. At `medium` effort that usually comes to a few cents per ticker.

## Tests

```bash
cd trading_bot && python -m pytest tests -q
```

## Next steps

- Backtest: replay past bars through the same `run_cycle` to compare AI against rules against buy-and-hold.
- News and sentiment input (for example via Claude's web search tool) so the AI isn't working from price alone.
- An Alpaca paper-account broker so orders go through a real paper API and real market hours.
