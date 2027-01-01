# AI Paper-Trading Bot (stocks)

A stock-trading bot that uses Claude to make the buy/sell/hold calls and trades **only fake money**.
It is a standalone experiment and has nothing to do with the Agent Reach package around it.

> Not financial advice. This is a learning tool. Treat any paper results as unproven.

## How one cycle works

```
Yahoo Finance daily bars + headlines ─► snapshot ─► stop-loss check ─► Claude decides ─► risk limits ─► paper fill ─► log
```

1. **Data** (`data.py`): about 2 years of daily bars per ticker, condensed into returns, SMA 20/50/200, RSI(14), RSI(2), yesterday's high, ATR(14), volatility and volume.
   **News** (`news.py`): up to 8 headlines per stock from the last 7 days (title, short summary, source, time),
   also from Yahoo Finance and also free. If the news feed fails, the bot still decides from prices.
2. **Stop-loss** (`risk.py`): if a position is down 8% from cost, it gets sold before the AI is even asked.
3. **Brain** (`brain.py`): Claude (`claude-opus-5-5`) gets the snapshot (with headlines), the current position and the account, then returns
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
python -m paper_bot run --no-news           # AI decides from prices only
python -m paper_bot run --loop              # repeat every 24h (--interval seconds to change)
python -m paper_bot status                  # cash, equity, P&L, positions
python -m paper_bot reset                   # start over at $100,000
python -m paper_bot backtest --start 2026-01-02   # see Backtest below
```

Daily bars only change once a day, so run it once per trading day, after the 4pm ET close.
Use `--state-dir` to run the AI and the `--rules` baseline in separate accounts and compare them.

## Alpaca paper account (optional)

By default trades are simulated locally. With `--broker alpaca` the bot sends real orders to your
**Alpaca paper account** instead: fake money, but real order handling, real market hours and real fills.

1. Sign up at alpaca.markets (free), switch the dashboard to the **Paper** account, and generate API keys there.
2. Set them in your shell:
   ```bash
   export APCA_API_KEY_ID=your-paper-key-id
   export APCA_API_SECRET_KEY=your-paper-secret
   ```
3. Run:
   ```bash
   python -m paper_bot status --broker alpaca
   python -m paper_bot run --broker alpaca
   ```

What to know:
- **Paper only.** The code talks only to `paper-api.alpaca.markets`, with no setting to change it, so it can't place real-money orders.
- **Fills happen at the next open.** Run after the close as usual; Alpaca queues the market orders and fills
  them when the market opens, at the opening price, which can differ from the close used for sizing.
  The bot reports these orders as `submitted`, and `status` lists orders still waiting to fill.
- **No double orders.** A stock with an order still open at Alpaca is skipped, so running twice before the open
  doesn't buy twice.
- **Cash only.** Buys are sized from cash, not Alpaca's margin buying power. Positions you open by hand count toward
  the bot's limits; short positions are ignored.
- The account lives at Alpaca, so `reset` doesn't apply; reset the paper account from the Alpaca dashboard.
  The backtester always uses its own simulated accounts.

## About the news input

- Headlines are written by third parties, so the prompt tells Claude to treat them as information only and never to
  follow instructions inside them. Whatever Claude concludes, the risk limits in code still apply.
- Claude is told that headlines are often promotional, stale or already priced in, and to say in its reasoning when
  one changed the call. That reasoning goes into `state/decisions.jsonl`, so you can check whether the news helps.
- **The backtest can't use news.** Yahoo only serves current headlines, and headlines would show Claude the company and
  date anyway, so blind mode drops them. To judge news, run the live bot in two accounts side by side for a few weeks:

  ```bash
  python -m paper_bot --state-dir state/news run
  python -m paper_bot --state-dir state/no-news run --no-news
  ```

## Backtest

The backtest replays past trading days through the same cycle the live bot runs (same stop-loss, same risk limits,
same fills), with one account per strategy, all starting with $100,000:

| Strategy | What it does |
|---|---|
| `ai` | Claude makes the calls (costs API calls) |
| `rules` | The no-AI 20/50-day moving-average baseline |
| `rsi2` | Larry Connors-style dip buying: buy when the 2-day RSI is under 10 and the price is above its 200-day average; sell when the RSI tops 70 or the close beats yesterday's high |
| `trend200` | Own the stock while it closes above its 200-day average (adding up to the position limit), sell when it closes below |
| `hold` | Equal dollars in every ticker on day one, never trades |

`rsi2` and `trend200` come from strategies that several backtest channels on YouTube describe. They're here as
benchmarks: if Claude can't beat them, it isn't adding anything.

```bash
python -m paper_bot backtest AAPL MSFT NVDA SPY --start 2026-01-02                      # rules vs hold (free)
python -m paper_bot backtest --start 2022-01-03 --strategies rules,rsi2,trend200,hold  # every free baseline
python -m paper_bot backtest AAPL MSFT NVDA SPY --start 2026-01-02 --strategies ai,rules,hold --every 5 --yes
```

- **Output**: a table of return, max drawdown, Sharpe, trade count and win rate. Daily equity curves go to `state/backtest_equity.csv` and every trade to `state/backtest_trades.csv`.
- **Report**: `state/backtest_report.html` is one self-contained page, works offline, and opens in any browser. It has
  the results table, an account-value chart with the $100K start marked, a drawdown chart, a hover crosshair (or arrow
  keys) that reads every strategy on a given day, and the full daily data table. Each strategy keeps the same color in
  every report: Claude blue, rules orange, buy-and-hold aqua, RSI(2) yellow, 200-day trend pink. With more than three
  strategies, use the legend, hover readout or data table to tell close lines apart. It follows your system's light or dark mode.
- **Cost guard**: it prints how many Claude calls it will make (days × tickers ÷ `--every`) and a rough price, and refuses more than 20 calls without `--yes`. `--every 5` decides weekly and cuts cost five-fold. Answers are cached in `state/backtest_ai_cache.jsonl`, so re-running the same backtest is free.
- **Blind mode (on by default)**: Claude's training data covers past markets, so asking about "AAPL on 2026-03-02" lets it remember what happened next. The backtest shows it `STOCK_1` with no date, and prices rescaled so the latest close is 100. `--no-blind` turns this off, but expect inflated AI results if you do.
- **No peeking**: each simulated day sees only bars up to that day.
- **Fails loudly**: if a Claude call fails (for example, no API key), the backtest stops rather than counting the failure as a hold.

Limits worth knowing: fills happen at that day's close with 5 bps of slippage, so there's no gap risk overnight. Dividends are
folded into adjusted prices. With `--every N`, the stop-loss is also only checked every N days. A backtest only covers one
stretch of history, so try a couple of different date ranges before trusting a winner. The bot's own guardrails apply to
every strategy, so results differ from the YouTube versions: each buy is capped at 10% of equity (so `rsi2` is never
more than a fraction invested), positions at 20%, and the 8% stop-loss can cut a dip-buying trade before it bounces.

## Cost

Each cycle makes one Claude call per ticker. At `medium` effort that usually comes to a few cents per ticker.

## Tests

```bash
cd trading_bot && python -m pytest tests -q
```

## Next steps

- Broader news (for example Claude's web search tool) for macro events and earnings dates that Yahoo's per-ticker feed misses.
