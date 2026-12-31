"""Build data/processed/availability.parquet: each rostered player's chance of playing.

One row per QB, RB, WR and TE on a team's active roster each week, with his injury label,
recent usage and play_chance. carries_scale and targets_scale say how much his usual work
should grow or shrink given which teammates are likely to play. Each season's play_chance comes from a model trained only on
earlier seasons (2016 has none, so it is fitted on itself and only ever used for training).
"""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from build_player_games import load, load_games, regular_season
from config import MOVED_TEAMS, POSITIONS, PROCESSED, WINDOW

# INA (inactive) is announced about 90 minutes before kickoff and gives away the answer,
# so inactive players are kept and treated the same as active ones.
ON_TEAM = ["ACT", "INA"]
CATEGORIES = ["label", "practice", "position"]
NUMBERS = ["games_played_share", "recent_snaps"]
USAGE = {"recent_carries": "carries", "recent_targets": "targets", "recent_snaps": "offense_snaps"}


def time_key(table):
    return table.season * 100 + table.week


def load_schedule():
    """One row per team per game, including games not yet played."""
    games = load_games()
    sides = [games[["game_id", "season", "week", "game_type", f"{side}_team"]]
             .rename(columns={f"{side}_team": "team"}) for side in ("home", "away")]
    schedule = pd.concat(sides).sort_values(["season", "week"], ignore_index=True)
    schedule["club"] = schedule.team.replace(MOVED_TEAMS)
    schedule["game_number"] = schedule.groupby("club").cumcount()
    return schedule


def carry_roster_forward(roster, schedule):
    """Copy each team's newest roster into its later games, whose own rosters are posted later.

    A team has no roster in a week off, so its newest one can be older than other teams'.
    """
    now = roster[roster.season == roster.season.max()]
    newest = now[now.week == now.groupby("team").week.transform("max")]
    games = schedule[schedule.season == roster.season.max()][["team", "week"]]
    later = newest.merge(games.rename(columns={"week": "next_week"}), on="team")
    later = later[later.next_week > later.week].sort_values("week", kind="stable")
    later["week"] = later.pop("next_week").astype(roster.week.dtype)
    # A player who changed teams belongs to the one that listed him last.
    later = later.drop_duplicates(["season", "week", "player_id"], keep="last")
    return pd.concat([roster, later], ignore_index=True)


def load_roster(schedule, positions=POSITIONS):
    roster = load("roster_weekly", ["season", "week", "team", "gsis_id", "full_name",
                                    "position", "depth_chart_position", "status"])
    roster["position"] = roster.position.replace({"FB": "RB", "HB": "RB"})
    roster = roster[roster.position.isin(positions) & roster.status.isin(ON_TEAM)
                    & roster.gsis_id.notna()]
    roster = (roster.rename(columns={"gsis_id": "player_id", "full_name": "player"})
              .drop_duplicates(["season", "week", "player_id"]))
    roster = carry_roster_forward(roster, schedule)
    return roster.drop(columns="status").merge(
        schedule, on=["season", "week", "team"], validate="many_to_one")


def add_injury_report(rows):
    report = load("injuries", ["season", "week", "gsis_id", "report_status", "practice_status"])
    report = report.drop_duplicates(["season", "week", "gsis_id"], keep="last")
    report["label"] = report.report_status.where(
        report.report_status.isin(["Out", "Doubtful", "Questionable"]), "Listed, no label")
    report["practice"] = (report.practice_status.fillna("").str.extract(r"^(Full|Limited|Did Not)")[0]
                          .fillna("Unknown"))
    rows = rows.merge(report.rename(columns={"gsis_id": "player_id"})
                      [["season", "week", "player_id", "label", "practice"]],
                      on=["season", "week", "player_id"], how="left", validate="one_to_one")
    rows["label"] = rows.label.fillna("Not listed")
    rows["practice"] = rows.practice.fillna("Not listed")
    return rows


def add_recent_usage(rows, player_games, schedule, usage=USAGE):
    """Averages over the player's last games, and how many of his team's last games he played."""
    games = player_games.sort_values(["season", "week"]).assign(when=time_key)
    for new, column in usage.items():
        games[new] = games.groupby("player_id")[column].transform(
            lambda x: x.rolling(WINDOW, min_periods=1).mean())
    rows = pd.merge_asof(rows.assign(when=time_key).sort_values("when"),
                         games[["when", "player_id", *usage]], on="when", by="player_id",
                         allow_exact_matches=False)  # strictly earlier games only
    rows[list(usage)] = rows[list(usage)].fillna(0)

    played = player_games.merge(schedule[["game_id", "team", "club", "game_number"]],
                                on=["game_id", "team"])[["club", "game_number", "player_id"]]
    counts = pd.concat([played.assign(game_number=played.game_number + k)
                        for k in range(1, WINDOW + 1)])
    counts = counts.groupby(["club", "game_number", "player_id"]).size().rename("n").reset_index()
    rows = rows.merge(counts, on=["club", "game_number", "player_id"], how="left")
    possible = rows.game_number.clip(upper=WINDOW).replace(0, np.nan)
    rows["games_played_share"] = (rows.pop("n").fillna(0) / possible).fillna(0)
    return rows


def add_play_chance(rows, player_games):
    played = player_games[["game_id", "player_id"]].assign(played=1)
    rows = rows.merge(played, on=["game_id", "player_id"], how="left", validate="one_to_one")
    rows["played"] = rows.played.fillna(0).astype(int)
    finished = rows.game_id.isin(player_games.game_id)
    rows["play_chance"] = np.nan
    first = rows.season.min()
    for season in rows.season.unique():
        train = regular_season(rows[finished & (rows.season < max(season, first + 1))])
        model = make_pipeline(
            make_column_transformer((OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
                                    (StandardScaler(), NUMBERS)),
            LogisticRegression(max_iter=2000)).fit(train[CATEGORIES + NUMBERS], train.played)
        now = rows.season == season
        rows.loc[now, "play_chance"] = model.predict_proba(rows.loc[now, CATEGORIES + NUMBERS])[:, 1]
    rows.loc[~finished, "played"] = np.nan
    return rows


def add_work_scales(rows, player_games, schedule):
    """Compare the team's usual work with the usual work of the players expected to be there.

    If a team's RBs average 25 carries but its likely players account for only 12, those
    players are scaled up. Returning starters push the scale down. Applies to RB carries
    and to RB, WR and TE targets.
    """
    games = player_games.merge(schedule[["game_id", "team", "club", "game_number"]],
                               on=["game_id", "team"])
    pools = {"carries": (["RB"], 3), "targets": (["RB", "WR", "TE"], 5)}
    for work, (positions, floor) in pools.items():
        usual = (games[games.position.isin(positions)]
                 .groupby(["club", "game_number"])[work].sum().reset_index()
                 .sort_values(["club", "game_number"]))
        usual["usual"] = usual.groupby("club")[work].transform(
            lambda x: x.rolling(WINDOW, min_periods=1).mean())
        # Attach the team's latest finished game before this one.
        rows = pd.merge_asof(rows.sort_values("game_number"),
                             usual[["club", "game_number", "usual"]].sort_values("game_number"),
                             on="game_number", by="club", allow_exact_matches=False)
        in_pool = rows.position.isin(positions)
        recent = rows[f"recent_{work}"].where(in_pool, 0)
        expected = (recent * rows.play_chance).groupby([rows.game_id, rows.club]).transform("sum")
        # The odds are "if he plays", so count the player himself in full.
        expected = expected + (1 - rows.play_chance) * recent
        scale = (rows.pop("usual") / expected.clip(lower=floor)).clip(0.4, 2.5)
        rows[f"{work}_scale"] = scale.where(in_pool, 1).fillna(1)
    return rows


def build(player_games):
    schedule = load_schedule()
    rows = add_injury_report(load_roster(schedule))
    rows = add_recent_usage(rows, player_games, schedule)
    rows = add_play_chance(rows, player_games).drop(columns=["when", "depth_chart_position"])
    return (add_work_scales(rows, player_games, schedule)
            .sort_values(["season", "week", "game_id", "player_id"], ignore_index=True))


def main():
    table = build(pd.read_parquet(PROCESSED / "player_games.parquet"))
    table.to_parquet(PROCESSED / "availability.parquet", index=False)
    print(f"availability.parquet: {len(table):,} rows")


if __name__ == "__main__":
    main()
