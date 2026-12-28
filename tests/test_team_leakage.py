"""Check that team strength never uses the week being predicted, or any later one."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from team_models import SEASON_GAP, FIRST_GAME_SEASON, STRENGTH, add_strength, load_games  # noqa: E402


def main():
    games = load_games()
    columns = ["home_line", "away_line", "home_score", "away_score"]
    games[columns] = games[columns].astype(float)
    for season, week, ahead in [(2018, 9, 1), (2021, 1, 1), (2023, 19, 1), (2024, 22, 3)]:
        time = (season - FIRST_GAME_SEASON) * SEASON_GAP + week
        window = games[games.time.between(time - 12, time + 3)]
        original = add_strength(window, games, ahead)
        fake = games.copy()
        future = fake.time > time - ahead
        fake.loc[future, columns] = np.random.default_rng(0).integers(50, 100, (future.sum(), 4)).astype(float)
        rebuilt = add_strength(window, fake, ahead)
        known = original.time <= time
        pd.testing.assert_frame_equal(original.loc[known, STRENGTH], rebuilt.loc[known, STRENGTH])
        assert not original.loc[~known, STRENGTH].equals(rebuilt.loc[~known, STRENGTH]) or known.all()
        print(f"PASS  {season} week {week}, {ahead} week(s) ahead: {known.sum()} games unchanged")


if __name__ == "__main__":
    main()
