"""Market data: daily bars from Yahoo Finance (no API key) and a compact indicator snapshot."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def fetch_bars(symbol: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Return OHLCV bars with flat columns: Open, High, Low, Close, Volume."""
    import yfinance as yf

    df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"No price data returned for {symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def _rsi(close: pd.Series, window: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    last_gain, last_loss = gain.iloc[-1], loss.iloc[-1]
    if pd.isna(last_gain) or pd.isna(last_loss):
        return float("nan")
    if last_loss == 0:
        return 100.0
    return float(100 - 100 / (1 + last_gain / last_loss))


def _rsi_wilder(close: pd.Series, window: int) -> float:
    """RSI with Wilder's smoothing, the standard form (and the one Connors' RSI(2) rules assume)."""
    delta = close.diff().dropna()
    if len(delta) < window:
        return float("nan")
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean().iloc[-1]
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean().iloc[-1]
    if loss == 0:
        return 100.0
    return float(100 - 100 / (1 + gain / loss))


def _atr(bars: pd.DataFrame, window: int = 14) -> float:
    """Average true range: the typical daily move in dollars, counting overnight gaps."""
    if len(bars) <= window:
        return float("nan")
    high, low, prev_close = bars["High"], bars["Low"], bars["Close"].shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return float(true_range.tail(window).mean())


def _pct(a: float, b: float) -> float:
    return float((a / b - 1) * 100) if b else float("nan")


def snapshot(symbol: str, bars: pd.DataFrame) -> dict[str, Any]:
    """Summarize recent price action into numbers the AI can reason about."""
    close = bars["Close"].astype(float)
    last = float(close.iloc[-1])

    def back(n: int) -> float:
        return float(close.iloc[-1 - n]) if len(close) > n else float("nan")

    daily_ret = close.pct_change().dropna()
    snap = {
        "symbol": symbol,
        "as_of": str(bars.index[-1].date()) if hasattr(bars.index[-1], "date") else str(bars.index[-1]),
        "last_close": round(last, 2),
        "return_1d_pct": round(_pct(last, back(1)), 2),
        "return_5d_pct": round(_pct(last, back(5)), 2),
        "return_20d_pct": round(_pct(last, back(20)), 2),
        "sma_20": round(float(close.tail(20).mean()), 2),
        "sma_50": round(float(close.tail(50).mean()), 2) if len(close) >= 50 else None,
        "sma_200": round(float(close.tail(200).mean()), 2) if len(close) >= 200 else None,
        "rsi_14": round(_rsi(close), 1),
        "rsi_2": round(_rsi_wilder(close, 2), 1),
        "prev_high": round(float(bars["High"].iloc[-2]), 2) if len(bars) > 1 else None,
        "atr_14": round(_atr(bars), 2),
        "volatility_20d_annualized_pct": round(float(daily_ret.tail(20).std() * math.sqrt(252) * 100), 1),
        "high_20d": round(float(bars["High"].tail(20).max()), 2),
        "low_20d": round(float(bars["Low"].tail(20).min()), 2),
        "volume_vs_20d_avg": round(float(bars["Volume"].iloc[-1] / bars["Volume"].tail(20).mean()), 2),
        "last_10_closes": [round(float(x), 2) for x in close.tail(10)],
    }
    # Replace NaN with None so it serializes cleanly to JSON
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in snap.items()}
