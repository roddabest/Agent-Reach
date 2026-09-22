"""Train / evaluate / predict.

Two models share the same point-in-time features:
  * logistic regression -> P(home team wins)
  * projected run differential (home - away) = k * logit(P(home)), with k
    fit by least squares, so the run projection always agrees with the pick
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlb_model.api import CACHE_DIR
from mlb_model.features import FEATURES, elo_win_prob

MODEL_PATH = CACHE_DIR / "model.pkl"
# Opening weeks are dominated by priors; drop them from training only.
MIN_GAMES_INTO_SEASON_DATE = "04-10"


def _trainable(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.home_win.notna()]
    return df[df.date.str[5:] >= MIN_GAMES_INTO_SEASON_DATE]


def fit(df: pd.DataFrame) -> dict:
    df = _trainable(df)
    X = df[FEATURES].to_numpy()
    win = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    win.fit(X, df.home_win.astype(int))
    logit = _logit(win.predict_proba(X)[:, 1])
    runs_per_logit = float((logit * df.run_diff).sum() / (logit**2).sum())
    return {"win": win, "runs_per_logit": runs_per_logit, "features": FEATURES, "n_train": len(df)}


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


def save(model: dict) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    MODEL_PATH.write_bytes(pickle.dumps(model))


def load() -> dict | None:
    return pickle.loads(MODEL_PATH.read_bytes()) if MODEL_PATH.exists() else None


def predict(model: dict, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    X = out[model["features"]].to_numpy()
    out["p_home"] = model["win"].predict_proba(X)[:, 1]
    out["p_away"] = 1 - out.p_home
    out["proj_run_diff"] = model["runs_per_logit"] * _logit(out.p_home.to_numpy())
    out["pick"] = np.where(out.p_home >= 0.5, out.home, out.away)
    out["pick_prob"] = out[["p_home", "p_away"]].max(axis=1)
    out["rank"] = out.groupby("date").pick_prob.rank(ascending=False, method="first").astype(int)
    return out


def evaluate(model: dict, df: pd.DataFrame) -> dict:
    df = predict(model, df[df.home_win.notna()])
    y = df.home_win.astype(int)
    correct = (df.p_home >= 0.5).astype(int) == y
    elo_p = df.elo_diff.map(lambda d: elo_win_prob(d, 0))

    by_conf = (
        df.assign(correct=correct, bucket=pd.cut(df.pick_prob, [0.5, 0.55, 0.6, 0.65, 1.0]))
        .groupby("bucket", observed=True)
        .agg(games=("correct", "size"), hit_rate=("correct", "mean"), avg_prob=("pick_prob", "mean"))
    )
    daily = df.assign(correct=correct).groupby("date").correct.agg(["size", "sum"])
    daily = daily[daily["size"] >= 10]
    return {
        "games": len(df),
        "accuracy": correct.mean(),
        "log_loss": log_loss(y, df.p_home),
        "brier": brier_score_loss(y, df.p_home),
        "baseline_home_acc": y.mean(),
        "elo_only_acc": ((elo_p >= 0.5).astype(int) == y).mean(),
        "elo_only_log_loss": log_loss(y, elo_p),
        "coin_log_loss": log_loss(y, np.full(len(y), 0.5)),
        "by_confidence": by_conf,
        "top3_acc": correct[df["rank"] <= 3].mean(),
        "days": len(daily),
        "perfect_days": int((daily["sum"] == daily["size"]).sum()),
        "best_day": _record(daily, best=True),
        "worst_day": _record(daily, best=False),
        "run_diff_mae": (df.proj_run_diff - df.run_diff).abs().mean(),
    }


def _record(daily: pd.DataFrame, best: bool) -> str:
    if daily.empty:
        return "n/a"
    ranked = daily.assign(pct=daily["sum"] / daily["size"]).sort_values(["pct", "size"])
    row = ranked.iloc[-1] if best else ranked.iloc[0]
    return f"{int(row['sum'])}-{int(row['size'] - row['sum'])} on {row.name}"
