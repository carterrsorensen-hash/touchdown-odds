"""Simulate the rest of the season and save each team's chance of reaching each playoff round.

Saves output/playoff_predictions/<season>_<time made>.csv, and a .json of sample seasons for the dashboard's visual.
Each run adds new files and never changes an old one.
"""
import json
from datetime import datetime

import numpy as np

from config import CURRENT_SEASON, ROOT
from predict_week import EASTERN
from seeding import TEAMS
from simulate_playoffs import ROUNDS, RUNS, Odds, reached, simulate
from team_models import add_strength, load_games

PLAYOFF_PREDICTIONS = ROOT / "output" / "playoff_predictions"
STAGES = [*range(1, 11), 25, 50, 100, 250, 500, 1000, 2500, 5000, 10_000]  # the visual shows the count after this many seasons
SHOWN = 8  # teams in the visual's running count


def predict():
    games = load_games()
    games = add_strength(games, games)
    runs = simulate(games, CURRENT_SEASON, Odds(games, CURRENT_SEASON))
    return reached(*runs).round(4), samples(*runs)


def samples(seeds, opponent, champion):
    """At each stage: that season's bracket, and how many seasons so far each leading team has reached the Super Bowl."""
    final = opponent[:, ROUNDS.index("SB")] >= 0
    leaders = [club for club in np.argsort(-final.sum(0), kind="stable")[:SHOWN] if final[:, club].any()]
    stages = []
    for count in STAGES:
        run = count - 1
        bracket = [[[TEAMS[club] for club in conference if number == 0 or opponent[run, number, club] >= 0]
                    for conference in seeds[run]] for number in range(len(ROUNDS))]  # round, conference, teams (top seed first)
        stages.append({"seasons": count, "bracket": bracket, "champion": TEAMS[champion[run]],
                       "reached": [int(final[:count, club].sum()) for club in leaders]})
    return {"teams": [TEAMS[club] for club in leaders], "stages": stages}


def main(folder=PLAYOFF_PREDICTIONS):
    now = datetime.now(EASTERN)
    games = load_games()
    final = games[(games.season == CURRENT_SEASON) & (games.game_type == "SB")]
    if final.home_score.notna().any():
        print("The season is over")
        return
    table, seasons = predict()
    table = table.rename_axis("team").reset_index()
    table.insert(0, "made_at", now.isoformat(timespec="minutes"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{CURRENT_SEASON}_{now:%Y%m%d_%H%M}.csv"
    table.to_csv(path, index=False, mode="x")
    with open(path.with_suffix(".json"), "x") as file:
        json.dump(seasons, file, separators=(",", ":"))
    print(f"{path.name}: {RUNS:,} seasons, {(table.playoffs > 0).sum()} teams still in it")


if __name__ == "__main__":
    main()
