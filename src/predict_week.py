"""Predict every game of the next week that has not kicked off yet.

Saves output/predictions/<season>_week_<week>_<time made>.csv. Each run adds a new file and
never changes an old one, so predictions can be scored fairly after the games.
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import build_features
import build_qb_features
from build_player_games import load_games, regular_season
from config import CURRENT_SEASON, PROCESSED, ROOT
from count_models import ShrunkOdds, load_counts
from qb_models import CHOSEN_MODEL, OUTCOMES, BettingLines
from yards_models import CHOSEN, VERSIONS, load_passers, load_runners

PREDICTIONS = ROOT / "output" / "predictions"
EASTERN = ZoneInfo("America/New_York")  # kickoff times in games.csv are Eastern
DETAILS = ["label", "practice", "play_chance"]


def upcoming_games(now):
    """Games not started in the first week with a kickoff ahead. Games need betting lines."""
    games = load_games()
    games = games[games.season == CURRENT_SEASON].copy()
    games["kickoff"] = pd.to_datetime(games.gameday + " " + games.gametime).dt.tz_localize(EASTERN)
    games = games[games.kickoff > now]
    games = games[games.week == games.week.min()]
    waiting = games[games.spread_line.isna() | games.total_line.isna()]
    if len(waiting):
        print("No betting lines yet, so not predicted:", ", ".join(waiting.game_id))
    return games.drop(waiting.index)


def upcoming_players(games, starters, availability):
    """One blank row per rostered player, plus any starting QB still on the practice squad."""
    rows = availability[availability.game_id.isin(games.game_id)]
    rows = rows[["game_id", "season", "week", "game_type", "player_id", "player", "position", "team"]]
    missing = starters[~starters.player_id.isin(rows.player_id)].assign(position="QB")
    rows = pd.concat([rows, missing[rows.columns]], ignore_index=True)
    teams = games.set_index("game_id")[["home_team", "away_team"]].loc[rows.game_id]
    rows["opponent"] = np.where(rows.team.to_numpy() == teams.home_team, teams.away_team,
                                teams.home_team)
    return rows


def predict_touchdowns(games, starters):
    """Chance of a rushing or receiving touchdown and of each yardage line, if the player plays."""
    player_games, goal_line, schedule, availability = build_features.load_inputs()
    blank = upcoming_players(games, starters, availability)
    table = build_features.build(pd.concat([player_games, blank], ignore_index=True),
                                 goal_line, schedule, availability)
    new = table.game_id.isin(games.game_id)
    finished, rows = table[~new].reset_index(drop=True), table[new].copy()
    saved = pd.read_parquet(PROCESSED / "features.parquet")
    pd.testing.assert_frame_equal(finished, saved, check_dtype=False)  # past rows must not change

    rows["tds"] = np.nan
    model = ShrunkOdds().fit(regular_season(load_counts()))
    rows["run_or_catch"] = model.odds(rows)
    rows = rows.join(model.why(rows)).join(model.record(rows)[["scored_before", "predicted_before"]])
    yards = VERSIONS["runners"][CHOSEN["runners"]]().fit(regular_season(load_runners()))
    rows = rows.join(yards.predict(rows)).join(yards.why(rows).add_prefix("why_yards_"))
    rows = rows.merge(availability[["game_id", "player_id", *DETAILS]],
                      on=["game_id", "player_id"], how="left", validate="one_to_one")
    # Teams give final injury labels a day or two before the game.
    labelled = rows.label.isin(["Out", "Doubtful", "Questionable"])
    rows["report_final"] = labelled.groupby(rows.game_id).transform("any")
    return rows.drop(columns=["scored", "tds"])


def predict_passing(games):
    """Chances of 0, 1, 2 and 3+ passing touchdowns, each passing yardage line and interceptions."""
    table = build_qb_features.build(build_qb_features.load_starters(),
                                    build_qb_features.load_passing())
    finished = regular_season(table[table.passing_tds.notna()])
    rows = table[table.game_id.isin(games.game_id)].copy()
    model = CHOSEN_MODEL().fit(finished)
    rows["expected_passing_tds"] = model.expected(rows)
    rows[[f"pass_{k}" for k in OUTCOMES]] = model.predict(rows)
    rows = rows.join(model.why(rows))
    rows["betting_lines_passing_tds"] = BettingLines().fit(finished).expected(rows)
    past, quarterbacks = regular_season(load_passers()), rows.assign(position="QB")
    yards, interceptions = (VERSIONS[part][CHOSEN[part]]().fit(past) for part in ("passers", "interceptions"))
    rows = rows.join(yards.predict(quarterbacks)).join(yards.why(quarterbacks).add_prefix("why_pass300_"))
    rows = rows.join(interceptions.predict(quarterbacks))
    return rows.drop(columns=["season", "week", "game_type", "player", "team", "opponent", "team_points",
                              "opponent_points", *build_qb_features.ANSWERS])


def predict(games, now):
    passing = predict_passing(games)
    starters = build_qb_features.load_starters()
    starters = starters[starters.game_id.isin(games.game_id)]
    rows = predict_touchdowns(games, starters).merge(
        passing, on=["game_id", "player_id"], how="left", validate="one_to_one")
    rows["starting_qb"] = rows.expected_passing_tds.notna()
    rows["any_touchdown"] = np.where(rows.starting_qb,
                                     1 - rows.pass_0 * (1 - rows.run_or_catch), np.nan)
    rows = rows.merge(games[["game_id", "kickoff", "home_team"]], on="game_id")
    rows.insert(0, "made_at", now.isoformat(timespec="minutes"))
    return rows.sort_values("run_or_catch", ascending=False, ignore_index=True)


def main():
    now = datetime.now(EASTERN)
    games = upcoming_games(now)
    if games.empty:
        print("No games to predict")
        return
    rows = predict(games, now)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    path = PREDICTIONS / f"{CURRENT_SEASON}_week_{rows.week.iloc[0]:02d}_{now:%Y%m%d_%H%M}.csv"
    rows.to_csv(path, index=False, mode="x")
    print(f"{path.name}: {len(rows)} players, {rows.game_id.nunique()} games, "
          f"{rows.starting_qb.sum()} starting quarterbacks")
    starters = rows[rows.starting_qb].sort_values("team")
    print("Starters used:", ", ".join(starters.team + " " + starters.player))


if __name__ == "__main__":
    main()
