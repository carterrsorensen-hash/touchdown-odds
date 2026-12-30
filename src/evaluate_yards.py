"""Compare ways of predicting the yardage lines and interceptions. --test runs the one-time check.

Loss is the log loss of every line added together, for each player-game.

Set before any version was scored:
  Choice, on 2021-2024: keep the simplest model unless another has a lower loss overall, in at least
  three of the four seasons, and by more than luck (95% interval above zero). For interceptions the
  simplest is the league rate.
  Pass marks, on 2025-2026, retraining before each week:
    1. Lower loss than the baseline, with a 95% interval for the gain above zero
    2. Lower loss in each season
    3. Main line (100+, 300+, one interception): each group within 5 points of what happened if it
       has 300+ player-games, within 10 points if it has 100 to 299
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_player_games import regular_season
from config import TEST_SEASONS, VALIDATION_SEASONS
from yards_models import (CHOSEN, INTERCEPTION_LINES, PASSER_LINES, RUNNER_LINES, VERSIONS, load_passers,
                          load_runners)

PARTS = {"runners": (load_runners, RUNNER_LINES, "direct"), "passers": (load_passers, PASSER_LINES, "direct"),
         "interceptions": (load_passers, INTERCEPTION_LINES, "league rate")}
GROUPS = [0, .02, .05, .1, .15, .2, .25, .3, .4, .5, .7, 1]


def line_loss(actual, chance):
    chance = np.clip(chance, 1e-4, 1 - 1e-4)  # no line is impossible
    return -(actual * np.log(chance) + (1 - actual) * np.log(1 - chance))


def predict_one(job):
    """Train on everything before one season (or week), then predict it."""
    part, names, now, weekly = job
    load, lines, _ = PARTS[part]
    table = regular_season(load()).reset_index(drop=True)
    time = table.season * 100 + (table.week if weekly else 0)
    rows = table[time == now].copy()
    for name in names:
        chances = VERSIONS[part][name]().fit(table[time < now]).predict(rows)
        for line in lines:
            rows[f"{name}|{line}"] = chances[line]
        rows[name] = sum(line_loss(rows[line], chances[line]) for line in lines)
    return rows


def predict(part, names, seasons, weekly, pool):
    table = regular_season(PARTS[part][0]())
    time = (table.season * 100 + (table.week if weekly else 0))[table.season.isin(seasons)]
    return pd.concat(pool.map(predict_one, [(part, names, now, weekly) for now in sorted(time.unique())]),
                     ignore_index=True)


def gain(p, model, other):
    """How much lower the model's loss is, with a 95% interval from resampling weeks."""
    difference = p[other] - p[model]
    weeks = difference.groupby(p.season * 100 + p.week).agg(["sum", "size"]).to_numpy()
    picks = np.random.default_rng(0).integers(0, len(weeks), (10000, len(weeks)))
    gains = weeks[picks, 0].sum(1) / weeks[picks, 1].sum(1)
    return difference.mean(), *np.quantile(gains, [0.025, 0.975])


def report(p, names, lines, compare):
    print(pd.concat([p[names].mean().rename("overall"), p.groupby("season")[names].mean().T], axis=1).round(4))
    for name in names:
        if name != compare:
            print("  {} against {}: gain {:+.4f} (95% interval {:+.4f} to {:+.4f})".format(
                name, compare, *gain(p, name, compare)))
    rows = [{"line": line, "happened": p[line].mean(), "times": p[line].sum(),
             **{f"{n}: said": p[f"{n}|{line}"].mean() for n in names[1:]},
             **{f"{n}: loss": line_loss(p[line], p[f"{n}|{line}"]).mean() for n in names}} for line in lines]
    print(pd.DataFrame(rows).set_index("line").round(4).T, "\n")


def groups(p, name, line):
    said = p[f"{name}|{line}"]
    return p.assign(said=said).groupby(pd.cut(said, GROUPS), observed=True).agg(
        player_games=("said", "size"), said=("said", "mean"), happened=(line, "mean")).round(3)


def main():
    pd.set_option("display.width", 220, "display.max_columns", 30)
    test = "--test" in sys.argv
    with ProcessPoolExecutor(6) as pool:
        for part, (_, lines, simplest) in PARTS.items():
            names = list(VERSIONS[part])
            if test:
                names = list(dict.fromkeys([names[0], simplest, CHOSEN[part]]))
            p = predict(part, names, TEST_SEASONS if test else VALIDATION_SEASONS, test, pool)
            print(f"=== {part}: {len(p):,} player-games")
            report(p, names, lines, names[0] if test else simplest)
            for name in ([CHOSEN[part]] if test else names[1:]):
                print(f"{name}, {lines[0]}\n{groups(p, name, lines[0])}\n")


if __name__ == "__main__":
    main()
