"""Thin client for the public MLB Stats API (statsapi.mlb.com) with a disk cache.

Completed seasons are cached forever; the current season is refreshed when the
cache file is older than ``CURRENT_SEASON_TTL`` seconds.
"""

from __future__ import annotations

import datetime as dt
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://statsapi.mlb.com/api/v1"
CACHE_DIR = Path(__file__).resolve().parent / ".cache"
CURRENT_SEASON_TTL = 3 * 3600


def _get(path: str, params: dict | None = None, retries: int = 4) -> dict:
    query = urllib.parse.urlencode(params or {}, safe="[](),=")
    url = f"{BASE}/{path}" + (f"?{query}" if query else "")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return json.load(resp)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def _cached(name: str, season: int | None, fetch):
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{name}.json"
    current = season is None or season >= dt.date.today().year
    if path.exists():
        age = time.time() - path.stat().st_mtime
        if not current or age < CURRENT_SEASON_TTL:
            return json.loads(path.read_text())
    data = fetch()
    path.write_text(json.dumps(data))
    return data


def teams() -> dict[int, str]:
    """MLB team id -> abbreviation."""
    data = _cached("teams", 0, lambda: _get("teams", {"sportId": 1}))
    return {t["id"]: t["abbreviation"] for t in data["teams"]}


def schedule(start: str, end: str) -> list[dict]:
    """Regular-season games between two ISO dates (uncached), flattened."""
    data = _get(
        "schedule",
        {
            "sportId": 1,
            "gameType": "R",
            "startDate": start,
            "endDate": end,
            "hydrate": "probablePitcher",
        },
    )
    games = []
    for day in data.get("dates", []):
        for g in day["games"]:
            a, h = g["teams"]["away"], g["teams"]["home"]
            games.append(
                {
                    "game_pk": g["gamePk"],
                    "date": g["officialDate"],
                    "start_time": g.get("gameDate"),
                    "season": int(g["season"]),
                    "status": g["status"]["abstractGameState"],
                    "detailed_status": g["status"].get("detailedState", ""),
                    "away_id": a["team"]["id"],
                    "home_id": h["team"]["id"],
                    "away_score": a.get("score"),
                    "home_score": h.get("score"),
                    "away_sp": a.get("probablePitcher", {}).get("id"),
                    "home_sp": h.get("probablePitcher", {}).get("id"),
                    "away_sp_name": a.get("probablePitcher", {}).get("fullName"),
                    "home_sp_name": h.get("probablePitcher", {}).get("fullName"),
                }
            )
    return games


def season_schedule(season: int) -> list[dict]:
    return _cached(
        f"schedule_{season}",
        season,
        lambda: schedule(f"{season}-02-15", f"{season}-11-15"),
    )


def team_game_logs(season: int, group: str) -> list[dict]:
    """Per-game team stat lines for every team. group: 'hitting' | 'pitching'."""

    def fetch():
        def one(team_id: int) -> list[dict]:
            data = _get(
                f"teams/{team_id}/stats",
                {"stats": "gameLog", "group": group, "season": season, "gameType": "R"},
            )
            out = []
            for block in data.get("stats", []):
                for s in block["splits"]:
                    out.append({"game_pk": s["game"]["gamePk"], "team_id": team_id, **s["stat"]})
            return out

        with ThreadPoolExecutor(8) as pool:
            return [row for rows in pool.map(one, teams()) for row in rows]

    return _cached(f"team_{group}_{season}", season, fetch)


def pitcher_game_logs(season: int, pitcher_ids: list[int]) -> list[dict]:
    """Per-game pitching lines for the given pitchers in one season."""
    ids = sorted({int(p) for p in pitcher_ids if p})

    def fetch():
        batches = [ids[i : i + 40] for i in range(0, len(ids), 40)]

        def one(batch: list[int]) -> list[dict]:
            data = _get(
                "people",
                {
                    "personIds": ",".join(map(str, batch)),
                    "hydrate": f"stats(group=[pitching],type=[gameLog],season={season})",
                },
            )
            out = []
            for person in data.get("people", []):
                for block in person.get("stats", []):
                    for s in block["splits"]:
                        if s.get("gameType", "R") != "R":
                            continue
                        out.append(
                            {
                                "game_pk": s["game"]["gamePk"],
                                "pitcher_id": person["id"],
                                "team_id": s["team"]["id"],
                                **s["stat"],
                            }
                        )
            return out

        with ThreadPoolExecutor(6) as pool:
            return [row for rows in pool.map(one, batches) for row in rows]

    # Key the cache on the pitcher set so new call-ups trigger a refetch.
    key = f"pitchers_{season}_{len(ids)}_{hash(tuple(ids)) & 0xFFFFFFFF:08x}"
    return _cached(key, season, fetch)
