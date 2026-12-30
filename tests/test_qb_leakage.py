"""Check that quarterback clues never use the game being predicted, or any later one."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_qb_features import QB_FEATURES, QB_YARDS_FEATURES, build, load_passing, load_starters  # noqa: E402


def main():
    starters, passing = load_starters(), load_passing()
    original, clues = build(starters, passing), QB_FEATURES + QB_YARDS_FEATURES
    when = starters.drop_duplicates("game_id").set_index("game_id")
    for season, week in [(2018, 9), (2021, 1), (2023, 14),  # and three playoff weeks
                         (2019, 19), (2023, 19), (2024, 21)]:
        dates = when.reindex(passing.game_id)
        future = ((dates.season > season) | ((dates.season == season) & (dates.week >= week))).to_numpy()
        fake = passing.copy()
        columns = ["attempts", "passing_yards", "passing_tds", "interceptions", "near_goal"]
        fake[columns] = fake[columns].astype(float)
        fake.loc[future, columns] = np.random.default_rng(0).integers(50, 100, (future.sum(), 5))
        rebuilt = build(starters, fake)
        known = (original.season < season) | ((original.season == season) & (original.week <= week))
        pd.testing.assert_frame_equal(original.loc[known, clues], rebuilt.loc[known, clues])
        assert not original.loc[~known, clues].equals(rebuilt.loc[~known, clues])
        print(f"PASS  {season} week {week}: {known.sum():,} rows unchanged by scrambled future")


if __name__ == "__main__":
    main()
