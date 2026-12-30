"""Build data/processed/player_games.parquet.

One row per offensive player per game, playoffs included, with at least one offensive snap.
`scored` is 1 if he had a rushing or receiving touchdown, otherwise 0.

carries, targets, touchdowns, yards and offense_snaps describe the game itself, so they
must not be used to predict that same game.
"""
import pandas as pd

from config import FIRST_SEASON, POSITIONS, PROCESSED, RAW, SEASONS

STATS = ["carries", "targets", "rushing_tds", "receiving_tds", "rushing_yards", "receiving_yards",
         "receiving_air_yards"]


def load(name, columns):
    """Combine one file per season into a single table."""
    return pd.concat(
        [pd.read_parquet(RAW / f"{name}_{y}.parquet", columns=columns) for y in SEASONS],
        ignore_index=True,
    )


def load_games():
    """The schedule, playoffs included. Playoff games wait until both teams are known."""
    games = pd.read_csv(RAW / "games.csv", low_memory=False)
    games = games[games.season >= FIRST_SEASON]
    teams = games[games.game_type == "REG"].home_team.unique()
    return games[games.home_team.isin(teams) & games.away_team.isin(teams)]


def regular_season(table):
    """The models learn only from these games. Playoff games still count as recent form."""
    return table[table.game_type == "REG"]


def load_snaps():
    """Players with an offensive snap, including those with no carry or target."""
    snaps = load("snap_counts", ["game_id", "season", "week", "game_type", "player",
                                 "pfr_player_id", "position", "team", "opponent", "offense_snaps"])
    return snaps[snaps.offense_snaps > 0]


def add_ids_and_positions(snaps):
    """Add the player_id used by the stats files, and positions from weekly rosters.

    Snap count positions are inconsistent (some games list RB as "HB"), so they are
    only a fallback. Fullbacks count as RB.
    """
    roster = load("roster_weekly", ["season", "week", "pfr_id", "gsis_id", "position"])
    ids = (roster[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
           .rename(columns={"pfr_id": "pfr_player_id", "gsis_id": "player_id"}))
    positions = (roster.dropna(subset=["gsis_id"])
                 .drop_duplicates(["season", "week", "gsis_id"])
                 .rename(columns={"gsis_id": "player_id", "position": "roster_position"})
                 [["season", "week", "player_id", "roster_position"]])

    rows = (snaps.merge(ids, on="pfr_player_id", how="left", validate="many_to_one")
            .merge(positions, on=["season", "week", "player_id"], how="left",
                   validate="many_to_one"))
    rows["position"] = (rows.roster_position.fillna(rows.position)
                        .replace({"FB": "RB", "HB": "RB"}))
    return rows[rows.position.isin(POSITIONS)].drop(columns="roster_position")


def add_stats(rows):
    """Add game stats. No stats line means the player had none, so fill with zeros."""
    # Joined on game_id, not team: the stats files use later team codes for 2016-2019.
    stats = load("stats_player_week", ["game_id", "player_id"] + STATS)
    rows = rows.merge(stats, on=["game_id", "player_id"], how="left", validate="one_to_one")
    rows[STATS] = rows[STATS].fillna(0)
    return rows


def build():
    rows = add_stats(add_ids_and_positions(load_snaps()))
    rows["scored"] = ((rows.rushing_tds + rows.receiving_tds) > 0).astype(int)
    if rows.player_id.isna().any():
        raise ValueError("Some players have no ID match")
    if rows.duplicated(["game_id", "player_id"]).any():
        raise ValueError("Some players appear twice in one game")
    return rows


def main():
    rows = build()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "player_games.parquet"
    rows.to_parquet(out, index=False)
    print(f"{out.name}: {len(rows):,} rows, {rows.player_id.nunique():,} players, "
          f"{rows.game_id.nunique():,} games, {rows.scored.mean():.1%} scored")


if __name__ == "__main__":
    main()
