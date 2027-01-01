"""Settings for the paper-trading bot. Every limit here is enforced in code, not by the AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class Settings:
    symbols: list[str] = field(default_factory=lambda: ["AAPL", "MSFT", "NVDA", "SPY"])
    starting_cash: float = 100_000.0

    # Risk guardrails (fractions of total portfolio equity)
    max_position_pct: float = 0.20   # never hold more than 20% of equity in one stock
    max_trade_pct: float = 0.10      # a single order moves at most 10% of equity
    stop_loss_pct: float = 0.08      # force-sell a position down 8% from its average cost
    min_confidence: float = 0.60     # ignore AI trade ideas below this confidence
    max_trades_per_day: int = 10
    commission: float = 0.0          # flat fee per order
    slippage_pct: float = 0.0005     # 5 bps worse fill than the last close

    # AI
    model: str = DEFAULT_MODEL
    effort: str = "medium"

    # News (live runs only; the backtester never uses it, because past headlines aren't available)
    news_enabled: bool = True
    news_limit: int = 8
    news_max_age_days: int = 7

    # Data
    history_period: str = "2y"   # 200-day average needs ~10 months of bars
    bar_interval: str = "1d"

    # Files
    state_path: Path = Path("trading_bot/state/portfolio.json")
    log_path: Path = Path("trading_bot/state/decisions.jsonl")
