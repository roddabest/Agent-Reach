# MLB daily model

A daily MLB model. For each game it gives a win probability, a projected run
differential and a confidence rank. If you pass it odds, it also shows the edge,
expected value (EV) and Kelly stake against the betting market. All data comes from the free public MLB
Stats API (`statsapi.mlb.com`), so no API key is needed.

This is a standalone tool that lives in this repo. It is not part of the
`agent_reach` package.

## Quick start

```bash
pip install -r mlb_model/requirements.txt

# Downloads 2021-2026 (~45s the first time, cached after), trains on
# 2022-2025, backtests on 2026, saves the model.
python -m mlb_model train

# Optional: refit on everything including the current season before live use.
python -m mlb_model train --final

# Today's slate (or any date; past dates are graded against final scores).
python -m mlb_model predict
python -m mlb_model predict --date 2026-09-20

# Add sportsbook odds to get market edge, EV per unit, and quarter-Kelly stake.
python -m mlb_model predict --date 2026-09-20 --odds mlb_model/examples/odds_2026-09-20.csv
```

Odds CSV format: `away,home,away_ml,home_ml` using the team abbreviations the
model prints (e.g. `ATH`, `AZ`, `CWS`).

## What it uses

Features are computed only from games played **before** the game date, and are
all home minus away:

| Feature | Meaning |
|---|---|
| `elo_diff` | Margin-of-victory Elo, regressed ⅓ to the mean between seasons |
| `rd_diff` | Run differential per game, regressed toward half of last season's |
| `l10_diff` | Run differential over the last 10 games |
| `woba_diff` | Team offense (wOBA), regressed toward last season and league average |
| `sp_fip_diff` | Probable starter's FIP (this season, plus last season as a prior) |
| `sp_kbb_diff` | Probable starter's K-BB% |
| `sp_ip_diff` | Starter's average innings per start (how much bullpen gets used) |
| `pen_fip_diff` | Bullpen FIP (team pitching minus the starter's line) |
| `staff_fip_diff` | Starter and bullpen FIP combined, weighted by expected innings |

Win probability comes from a standardized logistic regression. The projected
run differential is `k · logit(P(home))`, with `k` fit on training data, so the
run projection always agrees with the pick.

## How good is it (2026 backtest, trained on 2022-2025)

| Metric | Value |
|---|---|
| Accuracy | 55.9% (always-home 53.1%, Elo-only 55.0%) |
| Top-3 ranked picks per day | 59.9% |
| Log loss | 0.6830 (coin flip 0.6931) |
| 65%+ confidence picks | hit 68.8% at 67.8% average predicted |
| Perfect days (10+ games) | 0 of 151; best 9-1 |

It's well calibrated but not magic. Moneyline favorites win about 57–59% of
the time, so a pick-every-game model doesn't beat that by much. The way to
make money is to bet only where the model's probability beats the vig-free
market price (the `Value` column), and to track closing-line value over
hundreds of bets rather than single-day records. A 15-0 day is roughly a
1-in-2,000 event even for a good model.

## Ideas to improve it

- Lineup-aware offense (confirmed lineups, platoon splits vs. starter handedness)
- Park factors and weather
- Bullpen fatigue (reliever pitch counts over the last 3 days)
- Historical closing odds, to measure closing-line value (CLV)
