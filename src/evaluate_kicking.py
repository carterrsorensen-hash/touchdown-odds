"""Compare ways of predicting field goals, extra points and punts. --test runs the one-time check.

Loss is the Poisson log loss of the count, for each game a kicker or punter played.

Set before any version was scored:
  Choice, on 2021-2024: start with betting lines. Another version replaces it only with a lower loss
  overall, in at least three of the four seasons, and by more than luck (95% interval above zero). If
  several do, take the lowest loss, but keep weather only if it also beats the same version without it.
  Pass marks, on 2025-2026, retraining before each week:
    1. Lower loss than the league's recent average, with a 95% interval for the gain above zero
    2. Lower loss in each season
    3. Main chance (two field goals, two punts inside the 20): each group within 7 points of what
       happened if it has 150+ games, within 12 points if it has 50 to 149
  A stat that fails 1 or 2 uses the recent average instead.

Two departures from this, both explained in experiments.md: weather narrowly qualified for punts but was
left out, and CHOSEN now differs from what was tested because field goals and punts inside the 20 failed.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from build_player_games import regular_season
from config import TEST_SEASONS, VALIDATION_SEASONS
from evaluate_yards import gain
from kicking_models import (CHANCES, CHOSEN, LEAGUE_CHANCES, POSITION, STATS, VERSIONS, Kicking, add_goals, count_loss,
                            load_kicking)

BASELINE, SIMPLEST = list(VERSIONS)[:2]
GROUPS = [0, .1, .2, .3, .4, .5, .6, .7, 1]


def predict_one(job):
    """Train on everything before one season (or week), then predict it."""
    names, now, weekly = job
    table = regular_season(load_kicking()).reset_index(drop=True)
    time = table.season * 100 + (table.week if weekly else 0)
    past, rows = table[time < now], table[time == now].copy()
    for name in names:
        said = Kicking(CHOSEN if name == "chosen" else dict.fromkeys(STATS, name)).fit(past).predict(rows)
        rows = rows.join(said.add_prefix(f"{name}|"))
    return rows


def main():
    pd.set_option("display.width", 220, "display.max_columns", 30)
    test = "--test" in sys.argv
    names, compare = ([BASELINE, "chosen"], BASELINE) if test else ([*VERSIONS, "chosen"], SIMPLEST)
    table = regular_season(load_kicking())
    time = (table.season * 100 + (table.week if test else 0))[table.season.isin(TEST_SEASONS if test else VALIDATION_SEASONS)]
    with ProcessPoolExecutor(6) as pool:
        p = pd.concat(pool.map(predict_one, [(names, now, test) for now in sorted(time.unique())]), ignore_index=True)
    for stat in STATS:
        rows = p[p.position == POSITION[stat]]
        losses = rows[["season", "week"]].assign(**{n: count_loss(rows[stat], rows[f"{n}|expected_{stat}"]) for n in names})
        table = pd.concat([losses[names].mean().rename("overall"), losses.groupby("season")[names].mean().T], axis=1).round(4)
        table[f"gain on {compare}"] = ["{:+.4f} ({:+.4f} to {:+.4f})".format(*gain(losses, n, compare)) for n in names]
        table["average"] = [rows[f"{n}|expected_{stat}"].mean().round(3) for n in names]
        print(f"\n=== {stat}: {len(rows):,} games, {rows[stat].mean():.3f} happened\n{table}")
    p = add_goals(p)
    for line, answer, number in CHANCES + LEAGUE_CHANCES:
        said = p[f"chosen|{line}"].dropna()
        done = p[answer][said.index] >= number
        print(f"\n{line}\n", pd.DataFrame({"said": said, "happened": done}).groupby(pd.cut(said, GROUPS), observed=True).agg(
            games=("said", "size"), said=("said", "mean"), happened=("happened", "mean")).round(3).T.to_string())
    print("\npunt yards:", p[p.position == "P"][["chosen|expected_punt_yards", "punt_yards"]].mean().round(1).to_dict())


if __name__ == "__main__":
    main()
