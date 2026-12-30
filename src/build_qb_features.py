"""Build data/processed/qb_features.parquet: one row per starting quarterback per game.

passing_tds, passing_yards and interceptions are the answers to predict (missing for games not
played yet). Every recent_*
and season_* column uses only earlier games.

The schedule file names the wrong starter in some past games, so for finished games the
starter is the quarterback who threw his team's first pass. Upcoming games use the schedule,
corrected by data/manual/starter_corrections.csv.
"""
import numpy as np
import pandas as pd

from build_player_games import load, load_games
from config import MANUAL, MOVED_TEAMS, PROCESSED, RAW, SEASONS, WINDOW

NEAR_GOAL = 10     # yards from the end zone
LONG_WINDOW = 16   # about a season of starts

QB_FEATURES = ["recent_attempts", "recent_passing_tds", "season_passing_tds", "recent_near_goal",
               "recent_yards", "starts_before", "team_points", "opponent_points",
               "defense_passing_tds"]
# Extra clues for the yards and interceptions models only.
QB_YARDS_FEATURES = ["season_yards", "season_attempts", "season_interceptions", "defense_yards",
                     "defense_interceptions"]
ANSWERS = ["passing_tds", "passing_yards", "interceptions"]


def first_passers():
    """The quarterback who made each team's first pass attempt or took its first sack."""
    plays = pd.concat([pd.read_parquet(RAW / f"play_by_play_{y}.parquet", columns=[
        "game_id", "play_id", "posteam", "passer_player_id"]) for y in SEASONS],
        ignore_index=True).dropna()
    stats = load("stats_player_week", ["game_id", "player_id", "position", "player_display_name"])
    quarterbacks = stats[stats.position == "QB"].drop(columns="position")
    plays = plays.rename(columns={"passer_player_id": "player_id", "posteam": "club"})
    plays = plays.merge(quarterbacks, on=["game_id", "player_id"])
    first = plays.sort_values("play_id", kind="stable").drop_duplicates(["game_id", "club"])
    return first[["game_id", "club", "player_id", "player_display_name"]].rename(
        columns={"player_id": "actual_id", "player_display_name": "actual_name"})


def add_corrections(starters):
    """Replace wrongly listed starters. Finished games are overruled by first_passers()."""
    fixes = pd.read_csv(MANUAL / "starter_corrections.csv")[
        ["season", "week", "team", "player_id", "player"]]
    starters = starters.merge(fixes, on=["season", "week", "team"], how="left",
                              suffixes=("", "_fix"), validate="one_to_one")
    for column in ("player_id", "player"):
        starters[column] = starters.pop(f"{column}_fix").fillna(starters[column])
    return starters


def load_starters():
    games = load_games()
    sides = []
    for side, other, sign in (("home", "away", 1), ("away", "home", -1)):
        part = games[["game_id", "season", "week", "game_type"]].copy()
        part["team"], part["opponent"] = games[f"{side}_team"], games[f"{other}_team"]
        part["player_id"], part["player"] = games[f"{side}_qb_id"], games[f"{side}_qb_name"]
        part["team_points"] = (games.total_line + sign * games.spread_line) / 2
        part["opponent_points"] = (games.total_line - sign * games.spread_line) / 2
        sides.append(part)
    starters = add_corrections(pd.concat(sides))
    starters["club"] = starters.team.replace(MOVED_TEAMS)
    starters = starters.merge(first_passers(), on=["game_id", "club"], how="left",
                              validate="one_to_one")
    starters["player_id"] = starters.actual_id.fillna(starters.player_id)
    starters["player"] = starters.actual_name.fillna(starters.player)
    # Later weeks may have no named starter yet.
    starters = (starters.drop(columns=["club", "actual_id", "actual_name"])
                .dropna(subset=["player_id"]))
    return starters.sort_values(["season", "week", "game_id", "team"], ignore_index=True)


def load_passing():
    """Passing stats per player per game, with throws near the goal line."""
    stats = load("stats_player_week", ["game_id", "player_id", "opponent_team", "attempts",
                                       "passing_yards", "passing_tds", "passing_interceptions"])
    stats = stats.rename(columns={"passing_interceptions": "interceptions"})
    plays = pd.concat([pd.read_parquet(RAW / f"play_by_play_{y}.parquet", columns=[
        "game_id", "passer_player_id", "pass_attempt", "sack", "two_point_attempt",
        "yardline_100"]) for y in SEASONS], ignore_index=True)
    near = plays[(plays.pass_attempt == 1) & (plays.sack != 1) & (plays.two_point_attempt != 1)
                 & (plays.yardline_100 <= NEAR_GOAL)]
    near = (near.groupby(["game_id", "passer_player_id"]).size().rename("near_goal").reset_index()
            .rename(columns={"passer_player_id": "player_id"}))
    return stats.merge(near, on=["game_id", "player_id"], how="left").fillna({"near_goal": 0})


def previous_average(table, group, column, window):
    """Average of earlier games only; shift(1) leaves out the current one."""
    return table.groupby(group)[column].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean())


def build(starters, passing):
    numbers = ["attempts", "passing_yards", "passing_tds", "interceptions", "near_goal"]
    rows = starters.merge(passing.drop(columns="opponent_team"), on=["game_id", "player_id"],
                          how="left", validate="one_to_one")
    finished = rows.game_id.isin(passing.game_id)
    rows.loc[finished, numbers] = rows.loc[finished, numbers].fillna(0)

    history = {"recent_attempts": ("attempts", WINDOW), "recent_yards": ("passing_yards", WINDOW),
               "recent_near_goal": ("near_goal", WINDOW),
               "recent_passing_tds": ("passing_tds", WINDOW),
               "season_passing_tds": ("passing_tds", LONG_WINDOW),
               "season_yards": ("passing_yards", LONG_WINDOW),
               "season_attempts": ("attempts", LONG_WINDOW),
               "season_interceptions": ("interceptions", LONG_WINDOW)}
    for new, (column, window) in history.items():
        rows[new] = previous_average(rows, "player_id", column, window)
    rows["starts_before"] = rows.groupby("player_id").cumcount()

    # Everything the opposing defense allowed or intercepted, against any passer.
    totals = passing.groupby(["game_id", "opponent_team"])[ANSWERS].sum().add_prefix("allowed_")
    rows["defense"] = rows.opponent.replace(MOVED_TEAMS)
    rows = rows.merge(totals.reset_index().rename(columns={"opponent_team": "defense"}),
                      on=["game_id", "defense"], how="left", validate="one_to_one")
    rows["defense_passing_tds"] = previous_average(rows, "defense", "allowed_passing_tds", WINDOW)
    rows["defense_yards"] = previous_average(rows, "defense", "allowed_passing_yards", LONG_WINDOW)
    rows["defense_interceptions"] = previous_average(rows, "defense", "allowed_interceptions", LONG_WINDOW)
    return rows[["game_id", "season", "week", "game_type", "player_id", "player", "team", "opponent",
                 *QB_FEATURES, *QB_YARDS_FEATURES, *ANSWERS]]


def main():
    table = build(load_starters(), load_passing())
    table.to_parquet(PROCESSED / "qb_features.parquet", index=False)
    print(f"qb_features.parquet: {len(table):,} rows, {table.passing_tds.notna().sum():,} finished")
    print("Missing:", table[QB_FEATURES].isna().mean().round(3).loc[lambda x: x > 0].to_dict())


if __name__ == "__main__":
    main()
