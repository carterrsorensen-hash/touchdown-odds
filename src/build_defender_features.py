"""Build data/processed/defender_features.parquet: one row per defender per game, playoffs included.

Finished games have every defender with a defensive snap. Games not played yet have every defender
on the roster, with his chance of playing, and no answers. ANSWERS describe the game itself; every
other clue uses earlier games only.
"""
import numpy as np
import pandas as pd

from build_availability import (add_injury_report, add_play_chance, add_recent_usage, load_roster,
                                load_schedule)
from build_features import LONG_WINDOW, add_team_points, previous_average
from build_player_games import load, load_games
from config import MOVED_TEAMS, PROCESSED, WINDOW

DEFENDERS = ["DL", "LB", "DB"]
STATS = {"def_tackles_solo": "tackles", "def_tackles_with_assist": "helped_tackles", "def_tackle_assists": "assists",
         "def_sacks": "sack_credit", "def_interceptions": "interceptions", "def_fumbles_forced": "forced_fumbles",
         "def_qb_hits": "qb_hits", "def_pass_defended": "passes_defended"}
ANSWERS = ["tackles", "sacks", "interceptions", "forced_fumbles"]
OUTSIDE = ["DE", "OLB", "FS", "SS", "S", "SAF"]  # edge rushers and safeties, not tackles, inside linebackers and corners

RECENT = ["tackles", "sacks", "qb_hits", "passes_defended"]
SEASON = [*ANSWERS, "qb_hits", "passes_defended"]
AGAINST = ["tackles", "sacks", "interceptions", "forced_fumbles"]
DEFENDER_FEATURES = ["recent_snaps", "outside", *(f"recent_{s}" for s in RECENT), *(f"season_{s}" for s in SEASON),
                     *(f"against_{s}" for s in AGAINST), "stadium_solo_share", "team_points", "opponent_points",
                     "games_before"]
KEYS = ["game_id", "season", "week", "game_type", "player_id", "player", "position", "team", "opponent"]


def load_defender_games():
    """Defenders with a defensive snap, and what each did."""
    snaps = load("snap_counts", ["game_id", "season", "week", "game_type", "player", "pfr_player_id", "team",
                                 "opponent", "defense_snaps"])
    roster = load("roster_weekly", ["season", "week", "pfr_id", "gsis_id", "position", "depth_chart_position"])
    ids = (roster[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
           .rename(columns={"pfr_id": "pfr_player_id", "gsis_id": "player_id"}))
    places = (roster.dropna(subset=["gsis_id"]).drop_duplicates(["season", "week", "gsis_id"])
              .rename(columns={"gsis_id": "player_id"}).drop(columns="pfr_id"))
    rows = (snaps[snaps.defense_snaps > 0].merge(ids, on="pfr_player_id", how="left", validate="many_to_one")
            .merge(places, on=["season", "week", "player_id"], how="left", validate="many_to_one"))
    rows = rows[rows.position.isin(DEFENDERS)].drop(columns="pfr_player_id")
    return add_answers(rows, load("stats_player_week", ["game_id", "player_id", *STATS]).rename(columns=STATS))


def add_answers(rows, stats):
    rows = rows.merge(stats, on=["game_id", "player_id"], how="left", validate="one_to_one")
    rows[list(STATS.values())] = rows[list(STATS.values())].fillna(0)  # no stats line means he had none
    # The official solo count includes tackles where a teammate got an assist. nflverse splits them out.
    rows["tackles"] += rows.pop("helped_tackles")
    # A shared sack counts as half. Counted here as sacks he had a hand in.
    rows["sacks"] = np.ceil(rows.sack_credit)
    return rows


def load_upcoming(finished, schedule):
    """Every rostered defender for games not played yet, with his chance of playing."""
    rows = add_injury_report(load_roster(schedule, DEFENDERS))
    rows = add_recent_usage(rows, finished, schedule, {"recent_snaps": "defense_snaps"})
    rows = add_play_chance(rows, finished)
    rows = rows[~rows.game_id.isin(finished.game_id)]
    opponents = schedule[["game_id", "team"]].rename(columns={"team": "opponent"})
    rows = rows.merge(opponents, on="game_id")
    return rows[rows.team != rows.opponent][[*KEYS, "depth_chart_position", "label", "practice", "play_chance"]]


def add_history(rows):
    rows = rows.sort_values(["player_id", "season", "week"], ignore_index=True)
    rows["recent_snaps"] = previous_average(rows, "player_id", "defense_snaps")
    for prefix, names, window in (("recent", RECENT, WINDOW), ("season", SEASON, LONG_WINDOW)):
        for name in names:
            rows[f"{prefix}_{name}"] = previous_average(rows, "player_id", name, window)
    rows["games_before"] = rows.groupby("player_id").cumcount()
    rows["outside"] = rows.depth_chart_position.isin(OUTSIDE).astype(float)
    return rows


def add_against(rows):
    """What the opposing offense gave up in earlier games: to his position for tackles, to anyone for the rest."""
    rows["offense"] = rows.opponent.replace(MOVED_TEAMS)
    finished = rows[rows.defense_snaps.notna()]
    when = ["season", "week"]
    for name in AGAINST:
        group = ["offense", "position"] if name == "tackles" else ["offense"]
        games = rows[group + when].drop_duplicates()
        games = games.merge(finished.groupby(group + when)[name].sum().reset_index(), how="left").sort_values(group + when)
        games[f"against_{name}"] = previous_average(games, group, name, LONG_WINDOW)
        rows = rows.merge(games.drop(columns=name), on=group + when, how="left", validate="many_to_one")
    return rows


def add_stadium(rows, games):
    """Share of tackles called solo in earlier games at this stadium. Each home team's scorers decide
    whether a tackle was solo or shared, and some are more generous than others.

    Two games can share a stadium in one week (Jets and Giants), so weeks are added up before averaging."""
    rows = rows.merge(games[["game_id", "stadium_id"]], on="game_id", validate="many_to_one")
    when = ["stadium_id", "season", "week"]
    calls = rows.groupby(when)[["tackles", "assists"]].sum(min_count=1).reset_index()
    calls["share"] = calls.tackles / (calls.tackles + calls.assists)
    calls["stadium_solo_share"] = previous_average(calls, "stadium_id", "share", LONG_WINDOW)
    return rows.merge(calls[[*when, "stadium_solo_share"]], on=when, validate="many_to_one")


def build(finished, upcoming, games):
    rows = pd.concat([finished, upcoming], ignore_index=True)
    rows = add_stadium(add_against(add_history(add_team_points(rows, games))), games)
    return (rows[[*KEYS, *DEFENDER_FEATURES, "label", "practice", "play_chance", "defense_snaps", "sack_credit", *ANSWERS]]
            .sort_values(["season", "week", "game_id", "player_id"], ignore_index=True))


def load_inputs():
    finished = load_defender_games()
    return finished, load_upcoming(finished, load_schedule()), load_games()


def main():
    table = build(*load_inputs())
    if table.duplicated(["game_id", "player_id"]).any():
        raise ValueError("Some defenders appear twice in one game")
    table.to_parquet(PROCESSED / "defender_features.parquet", index=False)
    done = table.defense_snaps.notna()
    print(f"defender_features.parquet: {done.sum():,} finished rows, {(~done).sum():,} upcoming")
    missing = table[DEFENDER_FEATURES].isna().mean()
    print("Missing:", {k: f"{v:.1%}" for k, v in missing[missing > 0].items()})


if __name__ == "__main__":
    main()
