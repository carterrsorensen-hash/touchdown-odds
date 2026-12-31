"""Build data/processed/kicking_features.parquet: one row per team's kicker and punter per game, playoffs included.

Finished games have the player who did most of the kicking or punting. Games not played yet have the
likeliest one on the roster, and no answers. ANSWERS describe the game itself; every other clue uses
earlier games or betting lines.
"""
import numpy as np
import pandas as pd

from build_availability import add_injury_report, add_play_chance, add_recent_usage, load_roster, load_schedule
from build_features import LONG_WINDOW, add_team_points, previous_average
from build_player_games import load, load_games
from config import MOVED_TEAMS, PROCESSED

KICKERS = ["K", "P"]
LONG = 50  # yards; field goals from here pay more
COLUMNS = ["fg_made", "fg_att", "fg_made_50_59", "fg_made_60_", "fg_missed_50_59", "fg_missed_60_", "pat_made", "pat_att",
           "pt_att", "pt_yards", "pt_inside_20", "pt_blocked"]
ANSWERS = {"K": ["short_goals", "long_goals", "extra_points"], "P": ["punts", "punts_inside_20"]}
RESULTS = [*ANSWERS["K"], *ANSWERS["P"], "punt_yards", "blocked", "short_tries", "long_tries", "extra_tries"]

TEAM = ["short_tries", "long_tries", "extra_tries", "punts"]
# A player's success rates start at the league's and move toward his own as he builds a record.
RATES = {"short_rate": ("short_goals", "short_tries"), "long_rate": ("long_goals", "long_tries"),
         "inside_rate": ("punts_inside_20", "punts"), "yards_rate": ("punt_yards", "punts")}
TRUST = 30     # tries
THIN_AIR = ["DEN00", "MEX00"]
LEAGUE = [f"league_{stat}" for stats in ANSWERS.values() for stat in stats]
KICKING_FEATURES = [*(f"team_{s}" for s in TEAM), *(f"against_{s}" for s in TEAM), *RATES, *LEAGUE,
                    "team_points", "opponent_points", "games_before", "thin_air"]
KEYS = ["game_id", "season", "week", "game_type", "player_id", "player", "position", "team", "opponent"]


def load_team_kicking():
    """Everything each team kicked and punted in each game, whoever did it, and by player."""
    stats = load("stats_player_week", ["game_id", "player_id", *COLUMNS])
    stats[COLUMNS] = stats[COLUMNS].fillna(0)
    long_made = stats.fg_made_50_59 + stats.fg_made_60_
    stats["long_goals"], stats["short_goals"] = long_made, stats.fg_made - long_made
    stats["long_tries"] = long_made + stats.fg_missed_50_59 + stats.fg_missed_60_
    stats["short_tries"] = stats.fg_att - stats.long_tries
    return stats.rename(columns={"pat_made": "extra_points", "pat_att": "extra_tries", "pt_att": "punts",
                                 "pt_yards": "punt_yards", "pt_inside_20": "punts_inside_20", "pt_blocked": "blocked"})[
        ["game_id", "player_id", *RESULTS]]


def load_finished():
    """Each team's kicker and punter in finished games."""
    snaps = load("snap_counts", ["game_id", "season", "week", "game_type", "player", "pfr_player_id", "team", "opponent",
                                 "position", "st_snaps"])
    roster = load("roster_weekly", ["pfr_id", "gsis_id"]).dropna().drop_duplicates("pfr_id")
    ids = roster.rename(columns={"pfr_id": "pfr_player_id", "gsis_id": "player_id"})
    rows = (snaps[(snaps.st_snaps > 0) & snaps.position.isin(KICKERS)]
            .merge(ids, on="pfr_player_id", how="left", validate="many_to_one").drop(columns="pfr_player_id")
            .merge(load_team_kicking(), on=["game_id", "player_id"], how="left", validate="one_to_one"))
    rows[RESULTS] = rows[RESULTS].fillna(0)
    kicks = np.where(rows.position == "K", rows.short_tries + rows.long_tries + rows.extra_tries, rows.punts)
    return (rows.assign(kicks=kicks).sort_values(["kicks", "st_snaps"], ascending=False)
            .drop_duplicates(["game_id", "team", "position"]).drop(columns="kicks"))


def load_upcoming(finished, schedule):
    """For games not played yet, the rostered player likeliest to do the job."""
    rows = add_injury_report(load_roster(schedule, KICKERS))
    rows = add_recent_usage(rows, finished, schedule, {"recent_snaps": "st_snaps"})
    rows = add_play_chance(rows, finished)
    rows = rows[~rows.game_id.isin(finished.game_id)]
    rows = (rows.assign(likely=rows.play_chance * (1 + rows.recent_snaps)).sort_values("likely", ascending=False)
            .drop_duplicates(["game_id", "team", "position"]))
    rows = rows.merge(schedule[["game_id", "team"]].rename(columns={"team": "opponent"}), on="game_id")
    return rows[rows.team != rows.opponent][[*KEYS, "label", "practice", "play_chance"]]


def add_team_history(rows):
    """Tries and punts in earlier games, by the player's team and against his opponent."""
    when = ["season", "week"]
    games = rows.groupby(["game_id", *when, "team", "opponent"])[TEAM].sum(min_count=1).reset_index()
    for prefix, side in (("team", "team"), ("against", "opponent")):
        games["club"] = games[side].replace(MOVED_TEAMS)
        games = games.sort_values(["club", *when])
        for name in TEAM:
            games[f"{prefix}_{name}"] = previous_average(games, "club", name, LONG_WINDOW)
    keep = ["game_id", "team", *(f"{p}_{s}" for p in ("team", "against") for s in TEAM)]
    return rows.merge(games[keep], on=["game_id", "team"], validate="many_to_one")


def add_rates(rows):
    """Success rates from the player's earlier games, and the league's averages over about the last season."""
    rows = rows.sort_values(["season", "week"], ignore_index=True)
    weekly = rows.groupby(["season", "week"])[[*RESULTS]].sum()
    before = weekly.shift(1).rolling(LONG_WINDOW + 5, min_periods=1).sum()  # about a season of weeks
    for position, stats in ANSWERS.items():
        games = rows[rows.position == position].groupby(["season", "week"])[stats].count()
        games = games.reindex(before.index, fill_value=0).shift(1).rolling(LONG_WINDOW + 5, min_periods=1).sum()
        before[[f"league_{s}" for s in stats]] = before[stats].to_numpy() / games.to_numpy()
    by_player = rows.fillna(dict.fromkeys(RESULTS, 0)).groupby("player_id")
    rows = rows.join(before[LEAGUE], on=["season", "week"])
    for name, (made, tried) in RATES.items():
        league = (before[made] / before[tried]).reindex(pd.MultiIndex.from_frame(rows[["season", "week"]])).to_numpy()
        earlier = {c: by_player[c].cumsum() - rows[c].fillna(0) for c in (made, tried)}
        rows[name] = (earlier[made] + TRUST * league) / (earlier[tried] + TRUST)
    rows["games_before"] = rows.groupby("player_id").cumcount()
    return rows


def add_altitude(rows, games):
    """Kicks carry farther in thin air."""
    rows = rows.merge(games[["game_id", "stadium_id"]], on="game_id", validate="many_to_one")
    return rows.assign(thin_air=rows.stadium_id.isin(THIN_AIR).astype(float))


def build(finished, upcoming, games):
    rows = pd.concat([finished, upcoming], ignore_index=True)
    rows = add_altitude(add_rates(add_team_history(add_team_points(rows, games))), games)
    return (rows[[*KEYS, *KICKING_FEATURES, "label", "practice", "play_chance", "st_snaps", *RESULTS]]
            .sort_values(["season", "week", "game_id", "team", "position"], ignore_index=True))


def load_inputs():
    finished = load_finished()
    return finished, load_upcoming(finished, load_schedule()), load_games()


def main():
    table = build(*load_inputs())
    table.to_parquet(PROCESSED / "kicking_features.parquet", index=False)
    done = table.st_snaps.notna()
    print(f"kicking_features.parquet: {done.sum():,} finished rows, {(~done).sum():,} upcoming")
    missing = table[done][KICKING_FEATURES].isna().mean()
    print("Missing:", {k: f"{v:.1%}" for k, v in missing[missing > 0].items()})


if __name__ == "__main__":
    main()
