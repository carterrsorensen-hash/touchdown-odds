"""Check that a simulation run from an earlier date never uses anything that happened after it.

Method: scramble every later score and betting line, and simulate again. The chances must not change.
Scrambling scores it should know must change them, which proves the test can fail.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_playoffs import at  # noqa: E402
from simulate_playoffs import Odds, reached, simulate  # noqa: E402
from team_models import add_strength, load_games  # noqa: E402


def chances(games, season, playoffs):
    games = add_strength(games[games.season <= season], games)
    then = at(games, season, playoffs)
    return reached(*simulate(then, season, Odds(then, season), 1000))


def main():
    games = load_games()
    scores, lines = ["home_score", "away_score"], ["home_line", "away_line"]
    games[scores + lines] = games[scores + lines].astype(float)
    for season, playoffs in [(2014, False), (2019, True), (2023, False), (2024, True)]:
        regular = games[(games.season == season) & (games.game_type == "REG")]
        now = regular.time.max() + playoffs  # the week about to be played
        original = chances(games, season, playoffs)
        rng = np.random.default_rng(0)

        def scramble(columns, rows):
            fake = games.copy()
            fake.loc[rows, columns] = rng.integers(0, 60, (rows.sum(), 2)).astype(float)
            return fake

        fake = scramble(scores, games.time >= now)
        fake.loc[fake.time > now, lines] = rng.integers(0, 60, ((fake.time > now).sum(), 2)).astype(float)
        pd.testing.assert_frame_equal(original, chances(fake, season, playoffs))
        assert not original.equals(chances(scramble(scores, games.time == now - 1), season, playoffs))
        print(f"PASS  {season}, before the {'playoffs' if playoffs else 'last week'}: unchanged by scrambled future")


if __name__ == "__main__":
    main()
