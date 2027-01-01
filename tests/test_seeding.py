"""Check the seeding rules against the real playoff bracket of every season since 2002.

The schedule does not list seeds, but the first two rounds reveal them: who rested, who hosted and whom
each host faced.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CURRENT_SEASON, MOVED_TEAMS, RAW  # noqa: E402
from seeding import CONFERENCE, INDEX, TEAMS, Season, results  # noqa: E402


def main():
    games = pd.read_csv(RAW / "games.csv")
    games[["home_team", "away_team"]] = games[["home_team", "away_team"]].replace({**MOVED_TEAMS, "STL": "LA"})
    wrong = 0
    for season in range(2002, CURRENT_SEASON):
        rows = games[games.season == season]
        won, played = results(rows[rows.game_type == "REG"])
        spots, byes = (7, 1) if season >= 2020 else (6, 2)
        # The coin toss stands in for the last tiebreakers, so see whether any toss matters.
        seeds = {tuple(map(tuple, Season(won, played, np.random.default_rng(i)).seeds(spots))) for i in range(20)}
        first, second = rows[rows.game_type == "WC"], rows[rows.game_type == "DIV"]
        actual = {(INDEX[g.home_team], INDEX[g.away_team]) for g in first.itertuples()}
        rested = {INDEX[t] for t in second.home_team} - {c for pair in actual for c in pair}
        right = []
        for option in seeds:
            pairs = {(s[k], s[spots + byes - 1 - k]) for s in option for k in range(byes, 4)}
            right.append(pairs == actual and {c for s in option for c in s[:byes]} == rested)
        note = "" if len(seeds) == 1 else f" ({len(seeds)} possible orders after coin tosses)"
        if all(right):
            print(f"PASS  {season}: all {spots * 2} seeds match")
        elif any(right):
            print(f"PASS  {season}: seeds match one of the coin tosses{note}")
        else:
            wrong += 1
            print(f"FAIL  {season}", [[TEAMS[c] for c in s] for s in next(iter(seeds))], [(TEAMS[a], TEAMS[b]) for a, b in actual])
    assert not wrong, f"{wrong} seasons are wrong"


if __name__ == "__main__":
    main()
