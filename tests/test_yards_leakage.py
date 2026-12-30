"""Check that yardage chances never use the game being predicted, or any later one.

Method: scramble every result from a chosen week onward. Chances up to and including that week must
not change; for the nudged model later ones should, which proves the test can fail.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_player_games import regular_season  # noqa: E402
from yards_models import CHOSEN, VERSIONS, load_passers, load_runners  # noqa: E402

PARTS = {"runners": (load_runners, ["rushing_yards", "receiving_yards", "yards_100", "yards_200", "combined_150"]),
         "passers": (load_passers, ["passing_yards", "pass_300", "pass_350", "pass_425"])}


def main():
    for part, (load, answers) in PARTS.items():
        table = regular_season(load()).reset_index(drop=True)
        for season, week in [(2018, 9), (2024, 12)]:
            past, now = table[table.season < season], table[table.season == season]
            fake, future = now.copy(), now.week >= week
            fake.loc[future, answers] = np.random.default_rng(0).integers(200, 400, (future.sum(), len(answers)))
            model = VERSIONS[part][CHOSEN[part]]().fit(past)
            before, after = model.predict(now), model.predict(fake)
            known = (now.week <= week).to_numpy()
            np.testing.assert_allclose(before[known], after[known])
            assert part == "passers" or not np.allclose(before[~known], after[~known])
            print(f"PASS  {part}, {season} week {week}: {known.sum():,} chances unchanged by scrambled future")


if __name__ == "__main__":
    main()
