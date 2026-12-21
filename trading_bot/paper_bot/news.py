"""Recent headlines per ticker from Yahoo Finance (free, no API key).

Headlines are third-party text. They are passed to Claude as data only, and the risk limits in risk.py
apply whatever the AI concludes from them.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

MAX_SUMMARY_CHARS = 300


def _parse_time(value: Any) -> datetime | None:
    if isinstance(value, (int, float)):  # older yfinance: unix seconds
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def normalize(item: dict[str, Any]) -> dict[str, Any] | None:
    """Turn one raw yfinance news item (either layout) into {title, summary, source, published}."""
    c = item.get("content") or item  # newer yfinance nests fields under "content"
    title = (c.get("title") or "").strip()
    if not title:
        return None
    summary = (c.get("summary") or c.get("description") or "").strip()
    if len(summary) > MAX_SUMMARY_CHARS:
        summary = summary[: MAX_SUMMARY_CHARS - 1].rstrip() + "…"
    provider = c.get("provider")
    source = provider.get("displayName") if isinstance(provider, dict) else c.get("publisher")
    published = _parse_time(c.get("pubDate") or c.get("displayTime") or c.get("providerPublishTime"))
    return {
        "title": title,
        "summary": summary or None,
        "source": source,
        "published": published.isoformat(timespec="minutes") if published else None,
        "_dt": published,
    }


def select_headlines(raw: list[dict[str, Any]], limit: int = 8, max_age_days: int = 7,
                     now: datetime | None = None) -> list[dict[str, Any]]:
    """Newest first, deduplicated by title, no older than max_age_days, at most `limit`."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=max_age_days)
    seen, items = set(), []
    for r in raw:
        n = normalize(r)
        if not n or n["title"].lower() in seen:
            continue
        if n["_dt"] and n["_dt"] < cutoff:
            continue
        seen.add(n["title"].lower())
        items.append(n)
    items.sort(key=lambda n: n["_dt"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return [{k: v for k, v in n.items() if k != "_dt"} for n in items[:limit]]


def fetch_news(symbol: str, limit: int = 8, max_age_days: int = 7) -> list[dict[str, Any]]:
    import yfinance as yf

    return select_headlines(yf.Ticker(symbol).news or [], limit, max_age_days)
