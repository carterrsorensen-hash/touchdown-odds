"""Compare ways of predicting how many touchdowns a player scores. --test runs the one-time check.

Set before any version was scored:
  Choice, on 2021-2024: keep the converted odds unless another version has a lower loss overall, in
  at least three of the four seasons, and by more than luck (95% interval above zero).
  Pass marks, on 2025-2026, retraining before each week:
    1. Lower loss than the workload average, with a 95% interval for the gain above zero
    2. Lower loss in each season
    3. Each group of 300+ player-games within 0.10 touchdowns of what happened
"""
import sys

import numpy as np
import pandas as pd

from build_player_games import regular_season
from config import TEST_SEASONS, VALIDATION_SEASONS
from count_models import BASELINES, VERSIONS, count_loss, load_counts

BASELINE, SIMPLEST, CHOSEN = "workload average", "converted odds", "converted, with shrinkage"
GROUPS = [0, .1, .2, .3, .5, .7, .9, 9]


def predict(table, models, seasons, weekly):
    """Train on everything before each season (or each week), then predict it."""
    time = table.season * 100 + (table.week if weekly else 0)
    results = []
    for now in sorted(time[table.season.isin(seasons)].unique()):
        rows = table[time == now].copy()
        for name, model in models.items():
            rows[name] = model().fit(table[time < now]).predict(table[time == now])
        results.append(rows)
    return pd.concat(results, ignore_index=True)


def gain(p, model, other):
    """How much lower the model's loss is, with a 95% interval from resampling weeks."""
    difference = pd.Series(count_loss(p.tds, p[other]) - count_loss(p.tds, p[model]))
    weeks = difference.groupby(p.season * 100 + p.week).agg(["sum", "size"]).to_numpy()
    picks = np.random.default_rng(0).integers(0, len(weeks), (10000, len(weeks)))
    gains = weeks[picks, 0].sum(1) / weeks[picks, 1].sum(1)
    return difference.mean(), *np.quantile(gains, [0.025, 0.975])


def report(p, names, compare):
    loss = pd.DataFrame({name: count_loss(p.tds, p[name]) for name in names})
    print(f"{len(p):,} player-games\n\nLoss (lower is better)")
    print(pd.concat([loss.mean().rename("overall"), loss.groupby(p.season).mean().T,
                     loss.groupby(p.position).mean().T], axis=1).round(4), "\n")
    for name in names:
        if name != compare:
            print("{} against {}: gain {:+.4f} (95% interval {:+.4f} to {:+.4f})".format(
                name, compare, *gain(p, name, compare)))
    print("\nTouchdowns per game by each week's top 3 at each position")
    top = {name: p.sort_values(name, ascending=False, kind="stable")
           .groupby(["season", "week", "position"]).head(3).groupby("position").tds.mean() for name in names}
    print(pd.DataFrame(top).T.round(3))


def groups(p, name):
    return p.groupby(pd.cut(p[name], GROUPS), observed=True).agg(
        player_games=("tds", "size"), predicted=(name, "mean"), actual=("tds", "mean")).round(3)


def main():
    pd.set_option("display.width", 200, "display.max_columns", 20)
    table = regular_season(load_counts()).reset_index(drop=True)
    if "--test" in sys.argv:
        shown = {name: VERSIONS[name] for name in (SIMPLEST, CHOSEN)}
        p = predict(table, {**BASELINES, **shown}, TEST_SEASONS, weekly=True)
        report(p, [*BASELINES, *shown], BASELINE)
        print("{} against {}: gain {:+.4f} (95% interval {:+.4f} to {:+.4f})".format(
            CHOSEN, SIMPLEST, *gain(p, CHOSEN, SIMPLEST)))
        print("\nGroups\n", groups(p, CHOSEN), sep="")
        return
    p = predict(table[table.season < min(TEST_SEASONS)], {**BASELINES, **VERSIONS}, VALIDATION_SEASONS, weekly=False)
    report(p, [*BASELINES, *VERSIONS], SIMPLEST)
    for name in VERSIONS:
        print(f"\nGroups, {name}\n", groups(p, name), sep="")


if __name__ == "__main__":
    main()
