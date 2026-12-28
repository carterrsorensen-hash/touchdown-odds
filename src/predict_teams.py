"""Predict the winner and points of every game that has betting lines and has not kicked off yet.

Saves output/team_predictions/<season>_<time made>.csv. Each run adds a new file and never changes an old one.
"""
from datetime import datetime

import pandas as pd

from config import CURRENT_SEASON, ROOT
from predict_week import EASTERN
from team_models import LaterRounds, ThisWeek, add_strength, load_games

TEAM_PREDICTIONS = ROOT / "output" / "team_predictions"
KEEP = ["game_id", "season", "week", "game_type", "kickoff", "away_team", "home_team", "spread_line", "total_line"]


def predict(now):
    games = load_games()
    games["kickoff"] = pd.to_datetime(games.gameday + " " + games.gametime).dt.tz_localize(EASTERN)
    upcoming = (games.season == CURRENT_SEASON) & (games.kickoff > now) & games.home_line.notna()
    if not upcoming.any():
        return games[upcoming]
    games = add_strength(games, games)
    finished, rows = games[games.home_score.notna()], games[upcoming]
    saved = rows[KEEP].copy()
    # The ratings version is a second opinion for the page; ThisWeek is the prediction.
    for prefix, model in (("", ThisWeek()), ("ratings_", LaterRounds())):
        model.fit(finished)
        saved[f"{prefix}home_win"] = model.home_win(rows)
        saved[[f"{prefix}home_points", f"{prefix}away_points"]] = model.points(rows)
    saved.insert(0, "made_at", now.isoformat(timespec="minutes"))
    return saved.sort_values(["kickoff", "game_id"])


def main():
    now = datetime.now(EASTERN)
    rows = predict(now)
    TEAM_PREDICTIONS.mkdir(parents=True, exist_ok=True)
    if rows.empty:
        print("No games with betting lines to predict")
        return
    path = TEAM_PREDICTIONS / f"{CURRENT_SEASON}_{now:%Y%m%d_%H%M}.csv"
    rows.to_csv(path, index=False, mode="x")
    print(f"{path.name}: {len(rows)} games, weeks {sorted(rows.week.unique().tolist())}")


if __name__ == "__main__":
    main()
