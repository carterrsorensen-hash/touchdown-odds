"""One-time test on 2025 and 2026. The design was frozen before this was run.

Before each week, every model retrains on all earlier games and predicts that week.
Pass marks, set in advance:
  1. Lower log loss than the workload baseline overall
  2. Lower in each season, with a 95% interval for the overall gain that excludes zero
  3. Each calibration group of 300+ player-games within 5 points of the actual rate
"""
import numpy as np
import pandas as pd

from build_player_games import regular_season
from config import PROCESSED, ROOT, TEST_SEASONS
from evaluate import calibration, score
from models import MODELS

OUT = ROOT / "output" / "final_test_predictions.csv"
MODEL, BASELINE = "touchdown model", "workload rate"


def predict_weekly(table):
    results = []
    test = table[table.season.isin(TEST_SEASONS)]
    for (season, week), rows in test.groupby(["season", "week"]):
        train = table[(table.season < season) | ((table.season == season) & (table.week < week))]
        rows = rows.copy()
        for name, model in MODELS.items():
            rows[name] = model().fit(train).predict(rows)
        results.append(rows)
    return pd.concat(results, ignore_index=True)


def gain_interval(p):
    """Average log loss gain over the baseline, with a 95% interval from resampling weeks."""
    def loss(name):
        return -np.log(np.where(p.scored == 1, p[name], 1 - p[name]))
    weeks = (pd.Series(loss(BASELINE) - loss(MODEL)).groupby(p.season * 100 + p.week)
             .agg(["sum", "size"]).to_numpy())
    picks = np.random.default_rng(0).integers(0, len(weeks), (10000, len(weeks)))
    gains = weeks[picks, 0].sum(1) / weeks[picks, 1].sum(1)
    return weeks[:, 0].sum() / weeks[:, 1].sum(), *np.quantile(gains, [0.025, 0.975])


def main():
    p = predict_weekly(regular_season(pd.read_parquet(PROCESSED / "features.parquet")))
    p.to_csv(OUT, index=False)
    names = list(MODELS)
    print(f"{len(p):,} player-games\n\n{score(p, names).round(4)}\n")
    for column in ("season", "position"):
        table = pd.DataFrame({k: score(g, names)["log loss"] for k, g in p.groupby(column)})
        print(f"Log loss by {column}\n{table.round(4)}\n")
    print("Gain over workload baseline: {:.4f} (95% interval {:.4f} to {:.4f})\n".format(
        *gain_interval(p)))
    print("Calibration\n", calibration(p, MODEL).round(3), "\n", sep="")
    for name in names:
        top = p.sort_values(name, ascending=False, kind="stable").groupby(["season", "week"]).head(20)
        print(f"Top 20 each week who scored, {name}: {top.scored.mean():.1%}")


if __name__ == "__main__":
    main()
