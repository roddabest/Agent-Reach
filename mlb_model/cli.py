"""Command line: ``python -m mlb_model {train,predict}``."""

from __future__ import annotations

import argparse
import datetime as dt
import sys

import pandas as pd

from mlb_model import model as mdl
from mlb_model import odds as oddsmath
from mlb_model.features import FeatureBuilder


def _seasons(spec: str) -> list[int]:
    if "-" in spec:
        lo, hi = spec.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in spec.split(",")]


def cmd_train(args) -> int:
    train_seasons = _seasons(args.train)
    test_seasons = _seasons(args.test) if args.test else []
    print(f"Building features for {train_seasons + test_seasons} (first run downloads ~5 seasons)...")
    df = FeatureBuilder(train_seasons + test_seasons).build()

    model = mdl.fit(df[df.season.isin(train_seasons)])
    print(f"Trained on {model['n_train']} games from {train_seasons[0]}-{train_seasons[-1]}.")
    coefs = model["win"][-1].coef_[0]
    print("\nWin-model weights (standardized, + favors home):")
    for name, c in sorted(zip(model["features"], coefs), key=lambda x: -abs(x[1])):
        print(f"  {name:<16}{c:+.3f}")

    if test_seasons:
        rep = mdl.evaluate(model, df[df.season.isin(test_seasons)])
        print(f"\nOut-of-sample test on {test_seasons} ({rep['games']} games):")
        print(f"  Accuracy            {rep['accuracy']:.1%}")
        print(f"  Top-3 ranked picks  {rep['top3_acc']:.1%}")
        print(f"  Log loss            {rep['log_loss']:.4f}  (coin flip {rep['coin_log_loss']:.4f}, "
              f"Elo only {rep['elo_only_log_loss']:.4f})")
        print(f"  Brier               {rep['brier']:.4f}")
        print(f"  Always-home acc     {rep['baseline_home_acc']:.1%}   Elo-only acc {rep['elo_only_acc']:.1%}")
        print(f"  Run diff MAE        {rep['run_diff_mae']:.2f} runs")
        print(f"  Full slates (10+)   {rep['days']} days, {rep['perfect_days']} perfect; "
              f"best {rep['best_day']}, worst {rep['worst_day']}")
        print("\n  Calibration (picked side):")
        print(rep["by_confidence"].to_string(float_format=lambda x: f"{x:.3f}"))

    if args.final:
        model = mdl.fit(df)
        print(f"\nRefit on all {model['n_train']} games for live use.")
    mdl.save(model)
    print(f"Saved model to {mdl.MODEL_PATH}")
    return 0


def _load_odds(path: str) -> pd.DataFrame:
    """CSV with columns: away,home,away_ml,home_ml (team abbreviations as in output)."""
    o = pd.read_csv(path)
    o.columns = [c.strip().lower() for c in o.columns]
    o["away"] = o.away.str.strip().str.upper()
    o["home"] = o.home.str.strip().str.upper()
    return o[["away", "home", "away_ml", "home_ml"]]


def cmd_predict(args) -> int:
    model = mdl.load()
    if model is None:
        print("No trained model found. Run: python -m mlb_model train", file=sys.stderr)
        return 1
    date = args.date or dt.date.today().isoformat()
    season = int(date[:4])
    df = FeatureBuilder([season]).build()
    day = df[df.date == date]
    if day.empty:
        print(f"No regular-season games on {date}.")
        return 0
    pred = mdl.predict(model, day).sort_values("start_time")

    if args.odds:
        pred = pred.merge(_load_odds(args.odds), on=["away", "home"], how="left")

    cols = ["#", "Away", "SP", "Home", "SP", "P(away)", "P(home)", "RunDiff", "Pick", "Rank"]
    has_odds = "away_ml" in pred
    if has_odds:
        cols += ["Odds", "Mkt%", "Edge", "EV/u", "¼Kelly", "Value"]
    finals = pred.home_win.notna().any()
    if finals:
        cols += ["Final", "✓"]

    rows = []
    for i, g in enumerate(pred.itertuples(), 1):
        row = [
            i, g.away, (g.away_sp_name or "TBD")[:16], g.home, (g.home_sp_name or "TBD")[:16],
            f"{g.p_away:.1%}", f"{g.p_home:.1%}", f"{g.proj_run_diff:+.2f}", g.pick, g.rank,
        ]
        if has_odds:
            if pd.notna(g.away_ml):
                home_pick = g.pick == g.home
                ml = g.home_ml if home_pick else g.away_ml
                fair_a, fair_h = oddsmath.no_vig(g.away_ml, g.home_ml)
                mkt = fair_h if home_pick else fair_a
                ev = oddsmath.expected_value(g.pick_prob, ml)
                kel = oddsmath.kelly(g.pick_prob, ml)
                # Best positive-EV side, which can be the dog the model doesn't pick.
                sides = [(oddsmath.expected_value(g.p_away, g.away_ml), g.away),
                         (oddsmath.expected_value(g.p_home, g.home_ml), g.home)]
                best_ev, best_team = max(sides)
                value = f"{best_team} {best_ev:+.3f}" if best_ev > 0 else "-"
                row += [f"{int(ml):+d}", f"{mkt:.1%}", f"{g.pick_prob - mkt:+.1%}", f"{ev:+.3f}",
                        f"{kel:.1%}", value]
            else:
                row += ["-"] * 6
        if finals:
            if pd.notna(g.home_win):
                won = g.home if g.home_win else g.away
                row += [f"{int(g.away_score)}-{int(g.home_score)}", "✓" if won == g.pick else "✗"]
            else:
                row += ["", ""]
        rows.append(row)

    table = pd.DataFrame(rows, columns=cols)
    print(f"\nMLB model | {date} | {len(pred)} games\n")
    print(table.to_string(index=False))
    print("\nRunDiff = projected home minus away runs (negative favors the away team).")
    print("Rank 1 = most confident pick.")
    if has_odds:
        print("Mkt% = vig-free market probability for the pick; Edge = model - market;")
        print("EV/u = expected profit per unit on the pick; Value = any side with positive EV.")
    if finals:
        done = pred[pred.home_win.notna()]
        hits = int(((done.p_home >= 0.5) == (done.home_win == 1)).sum())
        print(f"Result: {hits}-{len(done) - hits}")
    if args.csv:
        pred.to_csv(args.csv, index=False)
        print(f"Wrote {args.csv}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mlb_model", description="Daily MLB win-probability model")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="build features, fit, and backtest")
    t.add_argument("--train", default="2022-2025", help="training seasons, e.g. 2022-2025")
    t.add_argument("--test", default=str(dt.date.today().year), help="held-out season(s); '' to skip")
    t.add_argument("--final", action="store_true", help="refit on train+test before saving")
    t.set_defaults(func=cmd_train)

    q = sub.add_parser("predict", help="predict a day's slate (grades it if games are final)")
    q.add_argument("--date", help="YYYY-MM-DD (default: today)")
    q.add_argument("--odds", help="CSV with away,home,away_ml,home_ml to compute edge/EV")
    q.add_argument("--csv", help="also write full predictions to this CSV")
    q.set_defaults(func=cmd_predict)

    args = p.parse_args(argv)
    return args.func(args)
