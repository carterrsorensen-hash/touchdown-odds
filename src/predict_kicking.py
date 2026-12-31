"""Predict every team's kicker and punter in the next week's games that have not kicked off yet.

Saves output/kicking_predictions/<season>_week_<week>_<time made>.csv. Each run adds a new file and
never changes an old one.
"""
from datetime import datetime

import pandas as pd

from build_player_games import regular_season
from config import CURRENT_SEASON, PROCESSED, ROOT
from kicking_models import Kicking, load_kicking
from predict_week import EASTERN, upcoming_games

KICKING_PREDICTIONS = ROOT / "output" / "kicking_predictions"
DETAILS = ["game_id", "season", "week", "game_type", "player_id", "player", "position", "team", "opponent", "label",
           "practice", "play_chance", "team_points", "opponent_points", "team_punts", "against_punts", "games_before"]


def predict(games, now):
    table = pd.read_parquet(PROCESSED / "kicking_features.parquet")
    rows = table[table.game_id.isin(games.game_id) & table.st_snaps.isna()]
    model = Kicking().fit(regular_season(load_kicking()))
    kickers = rows[rows.position == "K"]
    record = model.models["extra_points"].record(kickers)[["before", "predicted_before"]].set_axis(
        ["why_made_before", "why_predicted_before"], axis=1)
    rows = rows[DETAILS].join(model.predict(rows)).join(model.why(rows).add_prefix("why_")).join(record)
    # Teams give final injury labels a day or two before the game.
    labelled = rows.label.isin(["Out", "Doubtful", "Questionable"])
    rows["report_final"] = labelled.groupby(rows.game_id).transform("any")
    rows = rows.merge(games[["game_id", "kickoff"]], on="game_id", validate="many_to_one")
    rows.insert(0, "made_at", now.isoformat(timespec="minutes"))
    return rows.sort_values(["position", "extra_3", "punts_4"], ascending=[True, False, False], ignore_index=True)


def main(folder=KICKING_PREDICTIONS):
    now = datetime.now(EASTERN)
    games = upcoming_games(now)
    folder.mkdir(parents=True, exist_ok=True)
    if games.empty:
        print("No games to predict")
        return
    rows = predict(games, now)
    path = folder / f"{CURRENT_SEASON}_week_{rows.week.iloc[0]:02d}_{now:%Y%m%d_%H%M}.csv"
    rows.to_csv(path, index=False, mode="x")
    print(f"{path.name}: {(rows.position == 'K').sum()} kickers, {(rows.position == 'P').sum()} punters")


if __name__ == "__main__":
    main()
