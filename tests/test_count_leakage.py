"""Check that expected touchdowns never use the game being predicted, or any later one.

Method: scramble every touchdown count from a chosen week onward. Predictions up to and including
that week must not change; later ones should, which proves the test can fail.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_player_games import regular_season  # noqa: E402
from count_models import load_counts  # noqa: E402
from evaluate_counts import CHOSEN, VERSIONS  # noqa: E402


def main():
    table = regular_season(load_counts()).reset_index(drop=True)
    for season, week in [(2018, 9), (2022, 6), (2024, 12)]:
        past, now = table[table.season < season], table[table.season == season]
        fake, future = now.copy(), now.week >= week
        fake.loc[future, "tds"] = np.random.default_rng(0).integers(5, 9, future.sum())
        before, after = (VERSIONS[CHOSEN]().fit(past).predict(rows) for rows in (now, fake))
        known = (now.week <= week).to_numpy()
        np.testing.assert_allclose(before[known], after[known])
        assert not np.allclose(before[~known], after[~known])
        print(f"PASS  {season} week {week}: {known.sum():,} predictions unchanged by scrambled future")


if __name__ == "__main__":
    main()
