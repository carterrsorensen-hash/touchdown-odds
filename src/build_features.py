"""Build data/processed/features.parquet: what was known about each player before each game.

Every recent_* column averages a player's (or defense's) previous games and never
includes the game being predicted. projected_* adjusts recent work for teammates who are
likely to miss the game. season_* columns average about a season of games. Missing values mean
there were no earlier games.
"""
import numpy as np
import pandas as pd

from config import MOVED_TEAMS, PROCESSED, RAW, SEASONS, WINDOW

GOAL_LINE = 10     # yards from the end zone
LONG_WINDOW = 16   # about a season of games

FEATURES = ["position", "recent_carries", "recent_targets", "recent_goal_line",
            "recent_tds", "recent_snaps", "games_before", "team_points", "defense_tds",
            "projected_carries", "projected_targets"]
# Extra clues for the yards models only. The touchdown model does not see them.
YARDS_FEATURES = ["recent_rushing_yards", "recent_receiving_yards", "season_rushing_yards",
                  "season_receiving_yards", "recent_air_yards", "opponent_points",
                  "defense_rushing_yards", "defense_receiving_yards"]
KEYS = ["game_id", "season", "week", "game_type", "player_id", "player", "team", "opponent"]


def load_goal_line_chances():
    """Carries and targets near the end zone, per player per game."""
    columns = ["game_id", "two_point_attempt", "yardline_100", "rush_attempt", "pass_attempt",
               "rusher_player_id", "receiver_player_id"]
    plays = pd.concat([pd.read_parquet(RAW / f"play_by_play_{y}.parquet", columns=columns)
                       for y in SEASONS], ignore_index=True)
    plays = plays[(plays.two_point_attempt != 1) & (plays.yardline_100 <= GOAL_LINE)]
    carries = plays[plays.rush_attempt == 1].rename(columns={"rusher_player_id": "player_id"})
    targets = plays[plays.pass_attempt == 1].rename(columns={"receiver_player_id": "player_id"})
    both = pd.concat([carries[["game_id", "player_id"]], targets[["game_id", "player_id"]]])
    return both.dropna().groupby(["game_id", "player_id"]).size().rename("goal_line").reset_index()


def previous_average(table, group, column, window=WINDOW):
    """Average of the previous games. shift(1) is what leaves out the current game."""
    return table.groupby(group)[column].transform(
        lambda games: games.shift(1).rolling(window, min_periods=1).mean())


def add_player_history(rows):
    rows = rows.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    rows["tds"] = rows.rushing_tds + rows.receiving_tds
    for new, column in {"recent_carries": "carries", "recent_targets": "targets",
                        "recent_goal_line": "goal_line", "recent_tds": "tds",
                        "recent_snaps": "offense_snaps", "recent_rushing_yards": "rushing_yards",
                        "recent_receiving_yards": "receiving_yards",
                        "recent_air_yards": "receiving_air_yards"}.items():
        rows[new] = previous_average(rows, "player_id", column)
    for kind in ("rushing", "receiving"):
        rows[f"season_{kind}_yards"] = previous_average(rows, "player_id", f"{kind}_yards", LONG_WINDOW)
    rows["games_before"] = rows.groupby("player_id").cumcount()
    return rows


def add_team_points(rows, games):
    """Points the betting lines expect from the player's team (spread is from the home side)."""
    rows = rows.merge(games[["game_id", "home_team", "spread_line", "total_line"]],
                      on="game_id", how="left", validate="many_to_one")
    side = np.where(rows.team == rows.home_team, 1, -1)
    rows["team_points"] = (rows.total_line + side * rows.spread_line) / 2
    rows["opponent_points"] = rows.total_line - rows.team_points
    return rows


def add_defense(rows):
    """Touchdowns and yards the opposing defense earlier allowed to the player's position."""
    rows["defense"] = rows.opponent.replace(MOVED_TEAMS)
    allowed = (rows.groupby(["defense", "position", "season", "week"], as_index=False)
               [["tds", "rushing_yards", "receiving_yards"]].sum()
               .sort_values(["defense", "position", "season", "week"]))
    allowed["defense_tds"] = previous_average(allowed, ["defense", "position"], "tds")
    for kind in ("rushing", "receiving"):
        allowed[f"defense_{kind}_yards"] = previous_average(allowed, ["defense", "position"],
                                                            f"{kind}_yards", LONG_WINDOW)
    return rows.merge(allowed.drop(columns=["tds", "rushing_yards", "receiving_yards"]), how="left", validate="many_to_one",
                      on=["defense", "position", "season", "week"])


def add_projected_work(rows, availability):
    """Scale recent work up or down depending on which teammates are expected to play."""
    scales = availability[["game_id", "player_id", "carries_scale", "targets_scale"]]
    rows = rows.merge(scales, on=["game_id", "player_id"], how="left", validate="one_to_one")
    rows["projected_carries"] = rows.recent_carries * rows.carries_scale.fillna(1)
    rows["projected_targets"] = rows.recent_targets * rows.targets_scale.fillna(1)
    return rows


def build(player_games, goal_line, games, availability):
    rows = player_games.merge(goal_line, on=["game_id", "player_id"], how="left",
                              validate="one_to_one")
    rows["goal_line"] = rows.goal_line.fillna(0)
    rows = add_defense(add_team_points(add_player_history(rows), games))
    rows = add_projected_work(rows, availability)
    return (rows[KEYS + FEATURES + YARDS_FEATURES + ["scored"]]
            .sort_values(["season", "week", "game_id", "player_id"]).reset_index(drop=True))


def load_inputs():
    return (pd.read_parquet(PROCESSED / "player_games.parquet"), load_goal_line_chances(),
            pd.read_csv(RAW / "games.csv", low_memory=False),
            pd.read_parquet(PROCESSED / "availability.parquet"))


def main():
    table = build(*load_inputs())
    table.to_parquet(PROCESSED / "features.parquet", index=False)
    print(f"features.parquet: {len(table):,} rows, {len(FEATURES)} features")
    missing = table[FEATURES].isna().mean()
    print("Missing:", {k: f"{v:.1%}" for k, v in missing[missing > 0].items()})


if __name__ == "__main__":
    main()
