"""Check that defenders' clues and predictions never use the game being predicted, or any later one.

Method: scramble every result from a chosen week onward, randomly remove half the defenders from later
weeks, and rebuild. Everything up to and including that week must not change; later weeks should, which
proves the test can fail.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from build_availability import load_schedule  # noqa: E402
from build_defender_features import (ANSWERS, DEFENDER_FEATURES, KEYS, build, load_defender_games,  # noqa: E402
                                     load_upcoming)
from build_player_games import load_games, regular_season  # noqa: E402
from defender_models import Defenders  # noqa: E402

RESULTS = [*ANSWERS, "defense_snaps", "assists", "sack_credit", "qb_hits", "passes_defended"]


def main():
    finished, games, schedule = load_defender_games(), load_games(), load_schedule()
    upcoming = load_upcoming(finished, schedule)
    original = build(finished, upcoming, games)
    for season, week in [(2018, 9), (2021, 1), (2023, 14), (2023, 19), (2024, 21)]:
        fake = finished.copy()
        future = (fake.season > season) | ((fake.season == season) & (fake.week >= week))
        rng = np.random.default_rng(0)
        fake[RESULTS] = fake[RESULTS].astype(float)
        fake.loc[future, RESULTS] = rng.integers(50, 100, (future.sum(), len(RESULTS)))
        later = (fake.season > season) | ((fake.season == season) & (fake.week > week))
        rebuilt = build(fake[~(later & (rng.random(len(fake)) < 0.5))], upcoming, games)

        def split(table):
            known = (table.season < season) | ((table.season == season) & (table.week <= week))
            columns = KEYS + DEFENDER_FEATURES
            return (table.loc[known, columns].reset_index(drop=True), table.loc[~known, columns].reset_index(drop=True))

        (known, after), (known_again, after_again) = split(original), split(rebuilt)
        pd.testing.assert_frame_equal(known, known_again)
        assert not after.equals(after_again)
        print(f"PASS  clues, {season} week {week}: {len(known):,} rows unchanged by scrambled future")

    table = regular_season(original[original.defense_snaps.notna()]).reset_index(drop=True)
    for season, week in [(2018, 9), (2024, 12)]:
        now = table[table.season == season]
        fake, future = now.copy(), now.week >= week
        fake.loc[future, ANSWERS] = np.random.default_rng(0).integers(5, 20, (future.sum(), len(ANSWERS)))
        model = Defenders().fit(table[table.season < season])
        before, after = model.predict(now), model.predict(fake)
        known = (now.week <= week).to_numpy()
        np.testing.assert_allclose(before[known], after[known])
        assert not np.allclose(before[~known], after[~known])
        print(f"PASS  predictions, {season} week {week}: {known.sum():,} rows unchanged by scrambled future")


if __name__ == "__main__":
    main()
