"""Score the passing touchdown model.

python src/evaluate_qb.py          development seasons, trained on earlier seasons
python src/evaluate_qb.py --test   one-time test on 2025 and 2026, retrained before each week

Pass marks for the test, set in advance:
  1. Lower log loss than all three baselines
  2. Lower than the betting lines baseline in each season
  3. Average chances of 0, 1, 2 and 3+ each within 5 points of the actual rates
"""
import sys

import numpy as np
import pandas as pd

from build_player_games import regular_season
from config import PROCESSED, ROOT, TEST_SEASONS, VALIDATION_SEASONS
from models import TouchdownModel
from qb_models import MODELS, OUTCOMES

MODEL, RIVAL = "passing model", "betting lines"
OUT = ROOT / "output" / "qb_final_test_predictions.csv"


def predict(qbs, players, seasons, weekly):
    """Add each model's log loss, the passing model's odds and the rushing/receiving odds."""
    target = qbs[qbs.season.isin(seasons)]
    results = []
    for key, rows in target.groupby(["season", "week"] if weekly else ["season"]):
        def earlier(table):
            before = table.season < key[0]
            return table[before | ((table.season == key[0]) & (table.week < key[1]))
                         if weekly else before]
        rows = rows.copy()
        actual = rows.passing_tds.clip(upper=3).astype(int).to_numpy()
        for name, model in MODELS.items():
            fitted = model().fit(earlier(qbs))
            chances = fitted.predict(rows)
            rows[f"loss {name}"] = -np.log(chances[np.arange(len(rows)), actual])
        rows[OUTCOMES] = chances  # the passing model is last in MODELS
        rows["expected"] = fitted.expected(rows)

        touchdown = TouchdownModel().fit(earlier(players))
        same = players[(players.position == "QB") & players.game_id.isin(rows.game_id)].copy()
        same["run_or_catch"] = touchdown.predict(same)
        rows = rows.merge(same[["game_id", "player_id", "run_or_catch", "scored"]],
                          on=["game_id", "player_id"], how="left", validate="one_to_one")
        results.append(rows)
    p = pd.concat(results, ignore_index=True)
    # Treats throwing and running as independent, which the calibration check below tests.
    p["any_td"] = 1 - p["0"] * (1 - p.run_or_catch)
    p["had_any_td"] = ((p.passing_tds > 0) | (p.scored == 1)).astype(int)
    return p


def report(p):
    losses = p[[f"loss {n}" for n in MODELS]].rename(columns=lambda c: c[5:])
    table = losses.groupby(p.season).mean().T
    table.insert(0, "all", losses.mean())
    print(f"{len(p):,} quarterback starts\n\nLog loss\n{table.round(4)}\n")

    weeks = ((losses[RIVAL] - losses[MODEL]).groupby(p.season * 100 + p.week)
             .agg(["sum", "size"]).to_numpy())
    picks = np.random.default_rng(0).integers(0, len(weeks), (10000, len(weeks)))
    gains = weeks[picks, 0].sum(1) / weeks[picks, 1].sum(1)
    low, high = np.quantile(gains, [0.025, 0.975])
    print(f"Gain over betting lines: {(losses[RIVAL] - losses[MODEL]).mean():.4f} "
          f"(95% interval {low:.4f} to {high:.4f})\n")

    actual = p.passing_tds.clip(upper=3).value_counts(normalize=True).sort_index().to_numpy()
    print("Passing touchdowns\n", pd.DataFrame({"predicted": p[OUTCOMES].mean(), "actual": actual})
          .round(3), "\n", sep="")
    groups = pd.cut(p.expected, [0, 1, 1.25, 1.5, 1.75, 2, 5])
    print("By expected number\n", p.groupby(groups, observed=True).agg(
        starts=("expected", "size"), predicted=("expected", "mean"),
        actual=("passing_tds", "mean")).round(2), "\n", sep="")
    known = p.dropna(subset=["any_td"])
    groups = pd.cut(known.any_td, [0, .7, .8, .9, 1])
    print("Any touchdown, thrown, run or caught\n", known.groupby(groups, observed=True).agg(
        starts=("any_td", "size"), predicted=("any_td", "mean"),
        actual=("had_any_td", "mean")).round(3), sep="")


def main():
    test = "--test" in sys.argv
    qbs = pd.read_parquet(PROCESSED / "qb_features.parquet").dropna(subset=["passing_tds"])
    players = pd.read_parquet(PROCESSED / "features.parquet")
    qbs, players = regular_season(qbs), regular_season(players)
    if not test:
        qbs, players = (t[t.season < min(TEST_SEASONS)] for t in (qbs, players))
    p = predict(qbs, players, TEST_SEASONS if test else VALIDATION_SEASONS, weekly=test)
    report(p)
    if test:
        p.drop(columns=[c for c in p if c.startswith("loss ")]).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
