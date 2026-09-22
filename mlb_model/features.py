"""Point-in-time feature construction.

Games are replayed in date order. Every game's features are computed from the
state *before* its date (so doubleheaders never see each other), and only
completed games update that state afterwards. That makes the same code path
serve training, backtesting and live prediction without look-ahead leakage.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

import pandas as pd

from mlb_model import api

LEAGUE_WOBA = 0.315
LEAGUE_FIP = 4.15
UNKNOWN_SP_FIP = 4.60  # unannounced / debut starters are worse than average
LEAGUE_KBB = 0.13
LEAGUE_SP_IP = 5.2
FIP_CONST = 3.15
ELO_HFA = 24.0
ELO_K = 5.0

FEATURES = [
    "elo_diff",
    "rd_diff",
    "l10_diff",
    "woba_diff",
    "sp_fip_diff",
    "sp_kbb_diff",
    "sp_ip_diff",
    "pen_fip_diff",
    "staff_fip_diff",
]


def ip_to_outs(ip) -> int:
    """'5.2' innings pitched -> 17 outs."""
    whole, _, frac = str(ip).partition(".")
    return int(whole or 0) * 3 + int(frac or 0)


def fip(hr: float, bb: float, hbp: float, k: float, outs: float) -> float:
    ip = outs / 3
    return (13 * hr + 3 * (bb + hbp) - 2 * k) / ip + FIP_CONST if ip > 0 else LEAGUE_FIP


def woba(s: dict) -> float:
    singles = s["h"] - s["2b"] - s["3b"] - s["hr"]
    num = (
        0.69 * (s["bb"] - s["ibb"])
        + 0.72 * s["hbp"]
        + 0.88 * singles
        + 1.25 * s["2b"]
        + 1.58 * s["3b"]
        + 2.03 * s["hr"]
    )
    den = s["ab"] + s["bb"] - s["ibb"] + s["sf"] + s["hbp"]
    return num / den if den else LEAGUE_WOBA


def blend(value: float, weight: float, prior: float, prior_weight: float) -> float:
    total = weight + prior_weight
    return (value * weight + prior * prior_weight) / total if total else prior


def elo_win_prob(home_elo: float, away_elo: float) -> float:
    return 1 / (1 + 10 ** (-(home_elo + ELO_HFA - away_elo) / 400))


def elo_update(home_elo: float, away_elo: float, home_runs: int, away_runs: int):
    p = elo_win_prob(home_elo, away_elo)
    won = 1.0 if home_runs > away_runs else 0.0
    margin = abs(home_runs - away_runs)
    winner_diff = (home_elo + ELO_HFA - away_elo) * (1 if won else -1)
    mult = math.log(margin + 1) * 2.2 / (winner_diff * 0.001 + 2.2)
    delta = ELO_K * mult * (won - p)
    return home_elo + delta, away_elo - delta


def _counts() -> dict:
    return defaultdict(float)


@dataclass
class State:
    elo: dict = field(default_factory=lambda: defaultdict(lambda: 1500.0))
    team: dict = field(default_factory=lambda: defaultdict(_counts))  # (season, team) -> counts
    last10: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=10)))
    pitcher: dict = field(default_factory=lambda: defaultdict(_counts))  # (season, pid) -> counts
    season: int | None = None


def _add_pitching(c: dict, line: dict, sign: int = 1) -> None:
    c["outs"] += sign * ip_to_outs(line.get("inningsPitched", 0))
    for src, dst in [
        ("homeRuns", "hr"),
        ("baseOnBalls", "bb"),
        ("hitByPitch", "hbp"),
        ("strikeOuts", "k"),
        ("battersFaced", "bf"),
        ("earnedRuns", "er"),
    ]:
        c[dst] += sign * float(line.get(src, 0) or 0)


def _pitching_rate(c: dict) -> tuple[float, float]:
    """(FIP, K-BB%) for a pitching counts dict."""
    f = fip(c["hr"], c["bb"], c["hbp"], c["k"], c["outs"])
    kbb = (c["k"] - c["bb"]) / c["bf"] if c["bf"] else LEAGUE_KBB
    return f, kbb


class FeatureBuilder:
    def __init__(self, seasons: list[int]):
        self.seasons = sorted(seasons)
        self.abbr = api.teams()
        games = []
        for s in [self.seasons[0] - 1, *self.seasons]:
            games.extend(api.season_schedule(s))
        self.games = _clean_schedule(games)

        self.hit: dict = {}
        self.pit: dict = {}
        self.sp_lines: dict = {}  # (game_pk, pitcher_id) -> line
        self.starter_of: dict = {}  # (game_pk, team_id) -> starting pitcher line
        for s in [self.seasons[0] - 1, *self.seasons]:
            for r in api.team_game_logs(s, "hitting"):
                self.hit[(r["game_pk"], r["team_id"])] = r
            for r in api.team_game_logs(s, "pitching"):
                self.pit[(r["game_pk"], r["team_id"])] = r
            season_games = self.games[self.games.season == s]
            pids = pd.concat([season_games.away_sp, season_games.home_sp]).dropna().astype(int)
            for r in api.pitcher_game_logs(s, pids.tolist()):
                self.sp_lines[(r["game_pk"], r["pitcher_id"])] = r
                if int(r.get("gamesStarted", 0) or 0):
                    self.starter_of[(r["game_pk"], r["team_id"])] = r

    # ------------------------------------------------------------------ state

    def _new_season(self, st: State, season: int) -> None:
        for t in list(st.elo):
            st.elo[t] = 1500 + (st.elo[t] - 1500) * 2 / 3
        st.last10.clear()
        st.season = season

    def _team_features(self, st: State, season: int, team: int) -> dict:
        cur = st.team[(season, team)]
        prev = st.team.get((season - 1, team), _counts())

        prev_rd = (prev["rs"] - prev["ra"]) / prev["g"] if prev["g"] else 0.0
        rd = blend(
            (cur["rs"] - cur["ra"]) / cur["g"] if cur["g"] else 0.0,
            cur["g"],
            prev_rd * 0.5,
            25,
        )
        l10 = st.last10[team]
        cur_woba, prev_woba = woba(cur), woba(prev)
        wo = blend(cur_woba, cur["pa"], blend(prev_woba, prev["pa"] * 0.5, LEAGUE_WOBA, 600), 600)

        pen_cur = {k[4:]: v for k, v in cur.items() if k.startswith("pen_")}
        pen_prev = {k[4:]: v for k, v in prev.items() if k.startswith("pen_")}
        pen_prior = blend(_pitching_rate(defaultdict(float, pen_prev))[0],
                          pen_prev.get("outs", 0) / 3 * 0.3, LEAGUE_FIP, 60)
        pen = blend(_pitching_rate(defaultdict(float, pen_cur))[0],
                    pen_cur.get("outs", 0) / 3, pen_prior, 100)
        return {
            "elo": st.elo[team],
            "rd": rd,
            "l10": sum(l10) / len(l10) if l10 else 0.0,
            "woba": wo,
            "pen_fip": pen,
        }

    def _sp_features(self, st: State, season: int, pid) -> dict:
        if pid is None or (isinstance(pid, float) and math.isnan(pid)):
            return {"sp_fip": UNKNOWN_SP_FIP, "sp_kbb": LEAGUE_KBB - 0.02, "sp_ip": LEAGUE_SP_IP - 0.4}
        pid = int(pid)
        cur = st.pitcher[(season, pid)]
        prev = st.pitcher.get((season - 1, pid), _counts())
        cur_fip, cur_kbb = _pitching_rate(cur)
        prev_fip, prev_kbb = _pitching_rate(prev)
        known = cur["outs"] + prev["outs"] > 0
        base_fip = LEAGUE_FIP if known else UNKNOWN_SP_FIP

        prior_fip = blend(prev_fip, prev["outs"] / 3 * 0.6, base_fip, 40)
        sp_fip = blend(cur_fip, cur["outs"] / 3, prior_fip, 40)
        prior_kbb = blend(prev_kbb, prev["bf"] * 0.6, LEAGUE_KBB, 150)
        sp_kbb = blend(cur_kbb, cur["bf"], prior_kbb, 150)
        starts = cur["gs"] + prev["gs"] * 0.5
        sp_outs = cur["gs_outs"] + prev["gs_outs"] * 0.5
        sp_ip = blend(sp_outs / 3 / starts if starts else LEAGUE_SP_IP, starts, LEAGUE_SP_IP, 4)
        return {"sp_fip": sp_fip, "sp_kbb": sp_kbb, "sp_ip": sp_ip}

    def _update(self, st: State, g) -> None:
        season, h, a = g.season, g.home_id, g.away_id
        hs, as_ = int(g.home_score), int(g.away_score)
        st.elo[h], st.elo[a] = elo_update(st.elo[h], st.elo[a], hs, as_)
        for team, rs, ra in [(h, hs, as_), (a, as_, hs)]:
            c = st.team[(season, team)]
            c["g"] += 1
            c["rs"] += rs
            c["ra"] += ra
            st.last10[team].append(rs - ra)
            hit = self.hit.get((g.game_pk, team))
            if hit:
                for src, dst in [
                    ("atBats", "ab"), ("hits", "h"), ("doubles", "2b"), ("triples", "3b"),
                    ("homeRuns", "hr"), ("baseOnBalls", "bb"), ("intentionalWalks", "ibb"),
                    ("hitByPitch", "hbp"), ("sacFlies", "sf"), ("plateAppearances", "pa"),
                ]:
                    c[dst] += float(hit.get(src, 0) or 0)
            pit = self.pit.get((g.game_pk, team))
            sp = self.starter_of.get((g.game_pk, team))
            if pit and sp:
                pen = defaultdict(float)
                _add_pitching(pen, pit)
                _add_pitching(pen, sp, sign=-1)
                for k, v in pen.items():
                    c["pen_" + k] += max(v, 0.0)

    @staticmethod
    def _add_pitcher_line(st: State, season: int, pid: int, line: dict) -> None:
        c = st.pitcher[(season, pid)]
        _add_pitching(c, line)
        if int(line.get("gamesStarted", 0) or 0):
            c["gs"] += 1
            c["gs_outs"] += ip_to_outs(line.get("inningsPitched", 0))

    # ------------------------------------------------------------------ build

    def build(self) -> pd.DataFrame:
        st = State()
        rows = []
        # Pitcher lines keyed by date so relief/unlisted appearances still count.
        pk_date = dict(zip(self.games.game_pk, self.games.date))
        pk_season = dict(zip(self.games.game_pk, self.games.season))
        lines_by_date = defaultdict(list)
        for (pk, pid), line in self.sp_lines.items():
            if pk in pk_date:
                lines_by_date[pk_date[pk]].append((pk, pid, line))

        for date, day in self.games.groupby("date", sort=True):
            season = int(day.season.iloc[0])
            if st.season != season:
                self._new_season(st, season)
            for g in day.itertuples():
                if season not in self.seasons:
                    continue
                ht = self._team_features(st, season, g.home_id)
                at = self._team_features(st, season, g.away_id)
                hp = self._sp_features(st, season, g.home_sp)
                ap = self._sp_features(st, season, g.away_sp)
                h_staff = (hp["sp_ip"] * hp["sp_fip"] + (9 - hp["sp_ip"]) * ht["pen_fip"]) / 9
                a_staff = (ap["sp_ip"] * ap["sp_fip"] + (9 - ap["sp_ip"]) * at["pen_fip"]) / 9
                row = {
                    "game_pk": g.game_pk,
                    "date": date,
                    "season": season,
                    "start_time": g.start_time,
                    "status": g.status,
                    "away": self.abbr.get(g.away_id, str(g.away_id)),
                    "home": self.abbr.get(g.home_id, str(g.home_id)),
                    "away_sp_name": g.away_sp_name,
                    "home_sp_name": g.home_sp_name,
                    "away_score": g.away_score,
                    "home_score": g.home_score,
                    "elo_diff": ht["elo"] - at["elo"],
                    "rd_diff": ht["rd"] - at["rd"],
                    "l10_diff": ht["l10"] - at["l10"],
                    "woba_diff": (ht["woba"] - at["woba"]) * 100,
                    # Pitching diffs are away minus home so positive favors home.
                    "sp_fip_diff": ap["sp_fip"] - hp["sp_fip"],
                    "sp_kbb_diff": (hp["sp_kbb"] - ap["sp_kbb"]) * 100,
                    "sp_ip_diff": hp["sp_ip"] - ap["sp_ip"],
                    "pen_fip_diff": at["pen_fip"] - ht["pen_fip"],
                    "staff_fip_diff": a_staff - h_staff,
                }
                rows.append(row)

            finals = day[day.final]
            for g in finals.itertuples():
                self._update(st, g)
            # Every fetched pitcher line from a completed game (starts, relief
            # outings, openers) updates that pitcher.
            final_pks = set(finals.game_pk)
            for pk, pid, line in lines_by_date.get(date, []):
                if pk in final_pks:
                    self._add_pitcher_line(st, pk_season[pk], pid, line)

        df = pd.DataFrame(rows)
        done = df.home_score.notna() & (df.status == "Final")
        df["home_win"] = (df.home_score > df.away_score).where(done).astype("float")
        df["run_diff"] = (df.home_score - df.away_score).where(done)
        return df


def _clean_schedule(games: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(games)
    bad = df.detailed_status.str.contains("Postponed|Cancelled|Suspended", case=False, na=False)
    df["final"] = (df.status == "Final") & df.home_score.notna() & ~bad
    # A rescheduled game keeps its gamePk: keep the played (or latest) instance.
    df = df.sort_values(["game_pk", "final", "date"]).drop_duplicates("game_pk", keep="last")
    bad = df.detailed_status.str.contains("Postponed|Cancelled|Suspended", case=False, na=False)
    df = df[~bad | df.final]
    return df.sort_values(["date", "start_time"]).reset_index(drop=True)
