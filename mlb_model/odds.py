"""Moneyline math: implied probability, vig removal, expected value, Kelly."""

from __future__ import annotations


def implied_prob(american: float) -> float:
    """-150 -> 0.600, +130 -> 0.435 (includes the book's vig)."""
    a = float(american)
    return -a / (-a + 100) if a < 0 else 100 / (a + 100)


def decimal_odds(american: float) -> float:
    a = float(american)
    return 1 + (100 / -a if a < 0 else a / 100)


def no_vig(away_ml: float, home_ml: float) -> tuple[float, float]:
    """Fair (vig-free) away/home probabilities from a two-way market."""
    pa, ph = implied_prob(away_ml), implied_prob(home_ml)
    return pa / (pa + ph), ph / (pa + ph)


def expected_value(p: float, american: float) -> float:
    """Expected profit per 1 unit staked."""
    return p * (decimal_odds(american) - 1) - (1 - p)


def kelly(p: float, american: float, fraction: float = 0.25) -> float:
    """Fractional-Kelly stake as a share of bankroll (0 when there's no edge)."""
    b = decimal_odds(american) - 1
    return max(0.0, (b * p - (1 - p)) / b) * fraction
