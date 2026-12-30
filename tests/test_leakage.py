"""Check that features never use the game being predicted, or any later one.

Method: scramble every result from a chosen week onward, randomly remove half the players
from later weeks, and rebuild everything. Features up to and
including that week must not change; later ones should, which proves the test can fail.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_availability import build as build_availability  # noqa: E402
from build_features import FEATURES, KEYS, YARDS_FEATURES, build, load_inputs  # noqa: E402

RESULTS = ["carries", "targets", "rushing_tds", "receiving_tds", "offense_snaps",
           "rushing_yards", "receiving_yards", "receiving_air_yards"]


def main():
    player_games, goal_line, games, availability = load_inputs()
    original = build(player_games, goal_line, games, availability)
    for season, week in [(2018, 9), (2021, 1), (2023, 14),  # and three playoff weeks
                         (2019, 19), (2023, 19), (2024, 21)]:
        fake = player_games.copy()
        future = (fake.season > season) | ((fake.season == season) & (fake.week >= week))
        rng = np.random.default_rng(0)
        fake[RESULTS] = fake[RESULTS].astype(float)
        fake.loc[future, RESULTS] = rng.integers(50, 100, (future.sum(), len(RESULTS)))
        later_weeks = (fake.season > season) | ((fake.season == season) & (fake.week > week))
        fake = fake[~(later_weeks & (rng.random(len(fake)) < 0.5))]
        fake_goal_line = goal_line.copy()
        fake_goal_line.loc[fake_goal_line.game_id.isin(player_games[future].game_id), "goal_line"] = 99
        rebuilt = build(fake, fake_goal_line, games, build_availability(fake))

        def split(table):
            known = (table.season < season) | ((table.season == season) & (table.week <= week))
            columns = KEYS + FEATURES + YARDS_FEATURES
            return (table.loc[known, columns].reset_index(drop=True),
                    table.loc[~known, columns].reset_index(drop=True))

        (known, later), (known_again, later_again) = split(original), split(rebuilt)
        pd.testing.assert_frame_equal(known, known_again)
        assert not later.equals(later_again)
        print(f"PASS  {season} week {week}: {len(known):,} rows unchanged by scrambled future")


if __name__ == "__main__":
    main()
