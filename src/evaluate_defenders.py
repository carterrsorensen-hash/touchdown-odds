"""Compare ways of predicting defenders' tackles, sacks, interceptions and forced fumbles.
--test runs the one-time check.

Loss is the Poisson log loss of the count, for each defender-game. Each stat is judged on its own.

Set before any version was scored:
  Choice, on 2021-2024: keep Poisson regression unless another has a lower loss overall, in at least
  three of the four seasons, and by more than luck (95% interval above zero).
  Pass marks, on 2025-2026, retraining before each week:
    1. Lower loss than the baseline, with a 95% interval for the gain above zero
    2. Lower loss in each season
    3. Chance of at least one (five for tackles), and of any big play: each group within 5 points of
       what happened if it has 300+ defender-games, within 10 points if it has 100 to 299
  A stat that fails 1 or 2 uses the baseline instead.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from build_defender_features import ANSWERS
from build_player_games import regular_season
from config import TEST_SEASONS, VALIDATION_SEASONS
from defender_models import BIG_PLAYS, CHOSEN, MANY, VERSIONS, Defenders, count_loss, load_defenders
from evaluate_yards import gain, groups

BASELINE, SIMPLEST = list(VERSIONS)[:2]
CHANCES = ["tackles_5", *(f"{stat}_1" for stat in BIG_PLAYS), "big_play"]


def predict_one(job):
    """Train on everything before one season (or week), then predict it."""
    names, now, weekly = job
    table = regular_season(load_defenders()).reset_index(drop=True)
    table["done_tackles_5"], table["done_big_play"] = table.tackles >= MANY, table[BIG_PLAYS].sum(axis=1) > 0
    for stat in BIG_PLAYS:
        table[f"done_{stat}_1"] = table[stat] > 0
    time = table.season * 100 + (table.week if weekly else 0)
    past, rows = table[time < now], table[time == now].copy()
    for name in names:
        said = Defenders(CHOSEN if name == "chosen" else dict.fromkeys(ANSWERS, name)).fit(past).predict(rows)
        rows = rows.join(said.add_prefix(f"{name}|"))
    return rows


def main():
    pd.set_option("display.width", 220, "display.max_columns", 30)
    test = "--test" in sys.argv
    names = [BASELINE, "chosen"] if test else [*VERSIONS, "chosen"]
    table = regular_season(load_defenders())
    time = (table.season * 100 + (table.week if test else 0))[table.season.isin(TEST_SEASONS if test else VALIDATION_SEASONS)]
    with ProcessPoolExecutor(6) as pool:
        p = pd.concat(pool.map(predict_one, [(names, now, test) for now in sorted(time.unique())]), ignore_index=True)
    print(f"{len(p):,} defender-games")
    for stat in ANSWERS:
        losses = p[["season", "week"]].assign(**{n: count_loss(p[stat], p[f"{n}|expected_{stat}"]) for n in names})
        print(f"\n=== {stat}")
        print(pd.concat([losses[names].mean().rename("overall"), losses.groupby("season")[names].mean().T], axis=1).round(5))
        for name in names:
            for other in names[:1] if test else names[:2]:
                if name != other and name != BASELINE:
                    print("  {} against {}: gain {:+.5f} (95% interval {:+.5f} to {:+.5f})".format(
                        name, other, *gain(losses, name, other)))
        print("  average:", {n: round(p[f"{n}|expected_{stat}"].mean(), 4) for n in names}, "happened", round(p[stat].mean(), 4))
    for name in names[-1:]:
        for line in CHANCES:
            print(f"\n{name}, {line}\n{groups(p.assign(done=p['done_' + line].astype(int)).rename(columns={'done': line}), name, line)}")


if __name__ == "__main__":
    main()
