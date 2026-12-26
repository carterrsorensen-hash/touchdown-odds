"""Build output/dashboard.html from the files in output/predictions/ and finished games.

Each game shows its last odds saved before kickoff. After it finishes, the result is added
and the odds count toward the live record.
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, PROCESSED, RAW, ROOT, UPDATE_DAYS, UPDATE_HOUR
from final_test import MODEL, OUT
from predict_week import EASTERN, PREDICTIONS
from qb_models import OUTCOMES, count_chances

TEMPLATE = ROOT / "src" / "templates" / "dashboard.html"
PAGE = ROOT / "output" / "dashboard.html"
LIKELY = 0.5      # players less likely than this to play are left off the page
FEW_STARTS = 5    # quarterbacks with fewer starts get a warning
BANDS = [0, 0.1, 0.25, 0.5, 1]


def load_predictions(folder):
    """The newest prediction for every game. All were made before that game's kickoff."""
    files = sorted(folder.glob("*.csv"), key=lambda path: path.stem[-13:])
    rows = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    rows["made_at"] = pd.to_datetime(rows.made_at, utc=True).dt.tz_convert(EASTERN)
    rows["kickoff"] = pd.to_datetime(rows.kickoff, utc=True).dt.tz_convert(EASTERN)
    rows = rows[rows.made_at < rows.kickoff]
    return rows[rows.made_at == rows.groupby("game_id").made_at.transform("max")].copy()


def add_results(rows):
    """scored is missing until the game finishes, and stays missing if he did not play."""
    games = pd.read_parquet(PROCESSED / "player_games.parquet",
                            columns=["game_id", "player_id", "scored"])
    passing = pd.read_parquet(PROCESSED / "qb_features.parquet",
                              columns=["game_id", "player_id", "passing_tds"]).dropna()
    rows = rows.merge(games, on=["game_id", "player_id"], how="left", validate="one_to_one")
    rows = rows.merge(passing, on=["game_id", "player_id"], how="left", validate="one_to_one")
    rows["finished"] = rows.game_id.isin(games.game_id)
    return rows


def injury_status(row):
    if not row.report_started:
        return "No report yet"
    if row.report_final:
        return "Not listed" if row.label in ("Not listed", "Listed, no label") else row.label
    return {"Did Not": "Missed practice", "Limited": "Limited practice",
            "Full": "Full practice"}.get(row.practice, "Not listed")


def chance_to_play(row):
    if row.starting_qb:
        return "Starter"
    if not row.report_started or (not row.report_final and row.practice != "Not listed"):
        return "Pending"
    return f"{row.play_chance:.0%}"


def outcome(row):
    if not row.finished:
        return None
    return "Did not play" if pd.isna(row.scored) else "Scored" if row.scored else "No TD"


def describe(rows):
    # A starter called up from the practice squad has no roster entry, so no injury details.
    rows[["label", "practice"]] = rows[["label", "practice"]].fillna("Not listed")
    listed = rows.practice.fillna("Not listed").ne("Not listed") | rows.report_final
    rows["report_started"] = listed.groupby(rows.game_id).transform("any")
    rows["status"] = rows.apply(injury_status, axis=1)
    rows["chance"] = rows.apply(chance_to_play, axis=1)
    rows["result"] = rows.apply(outcome, axis=1)
    shown = rows.starting_qb | ((rows.position != "QB") & (rows.play_chance >= LIKELY))
    return rows[shown].sort_values("run_or_catch", ascending=False)


def game_list(season, weeks, rows):
    """Every game of the weeks shown, including any that have no saved odds."""
    games = pd.read_csv(RAW / "games.csv", low_memory=False)
    games = games[(games.season == season) & (games.game_type == "REG") & games.week.isin(weeks)]
    games = games.assign(kickoff=pd.to_datetime(games.gameday + " " + games.gametime)
                         .dt.tz_localize(EASTERN)).sort_values(["kickoff", "game_id"])
    saved = rows.drop_duplicates("game_id").set_index("game_id")
    listed = []
    for g in games.itertuples():
        known = g.game_id in saved.index
        listed.append({
            "id": g.game_id, "week": g.week, "away": g.away_team, "home": g.home_team,
            "kickoff": g.kickoff.isoformat(),
            "points": None if pd.isna(g.total_line + g.spread_line) else
            [(g.total_line - g.spread_line) / 2, (g.total_line + g.spread_line) / 2],
            "score": None if pd.isna(g.home_score) else [int(g.away_score), int(g.home_score)],
            "predicted": known, "final": known and bool(saved.report_final[g.game_id]),
            "finished": known and bool(saved.finished[g.game_id])})
    return listed


def live_record(rows):
    """How the saved odds did, for players who played."""
    done = rows[rows.scored.notna()]
    if done.empty:
        return None
    # Only weeks with every predicted game finished, so the top 20 is a fair list.
    complete = rows.groupby("week").finished.transform("all")
    top = (rows[complete & rows.scored.notna()].groupby("week").head(20))
    band = pd.cut(done.run_or_catch, BANDS, labels=["Under 10%", "10–25%", "25–50%", "Over 50%"])
    bands = done.groupby(band, observed=True).agg(n=("scored", "size"), said=("run_or_catch", "mean"),
                                                  actual=("scored", "mean"))
    record = {"players": len(done), "expected": done.run_or_catch.sum(),
              "scored": int(done.scored.sum()),
              "top": [int(top.scored.sum()), len(top)] if len(top) else None,
              "bands": [{"name": b.Index, "n": b.n, "said": b.said, "actual": b.actual}
                        for b in bands.itertuples()]}
    passers = rows[rows.passing_tds.notna() & rows.starting_qb]
    if len(passers):
        threw = passers.passing_tds.clip(upper=3).astype(int).to_numpy()
        pick = (np.arange(len(threw)), threw)
        lines = count_chances(passers.betting_lines_passing_tds.to_numpy())
        record["passing"] = {
            "n": len(passers), "expected": passers.expected_passing_tds.sum(),
            "actual": int(passers.passing_tds.sum()),
            "model": -np.log(passers[[f"pass_{k}" for k in OUTCOMES]].to_numpy()[pick]).mean(),
            "lines": -np.log(lines[pick]).mean()}
    return record


def make_data(folder, now):
    predictions = add_results(load_predictions(folder))
    season = CURRENT_SEASON
    predictions = predictions[predictions.season == season]
    rows = describe(predictions)
    weeks = sorted(int(w) for w in rows.week.unique())
    test = pd.read_csv(OUT)
    top = test.sort_values(MODEL, ascending=False, kind="stable").groupby(["season", "week"]).head(20)
    passers = rows[rows.starting_qb].sort_values("expected_passing_tds", ascending=False)
    number = lambda x: None if pd.isna(x) else x
    return {
        "season": season, "weeks": weeks, "updated": now.isoformat(timespec="minutes"),
        "schedule": {"days": UPDATE_DAYS, "hour": UPDATE_HOUR},
        "test_rate": top.scored.mean(), "record": live_record(rows),
        "games": game_list(season, weeks, rows),
        "players": [{"game": r.game_id, "player": r.player, "position": r.position, "team": r.team,
                     "status": r.status, "chance": r.chance, "points": r.team_points,
                     "work": np.nan_to_num(r.projected_carries + r.projected_targets),
                     "odds": round(r.run_or_catch, 4), "result": number(r.result)}
                    for r in rows.itertuples()],
        "passers": [{"game": r["game_id"], "player": r["player"], "team": r["team"],
                     "points": r["team_points"], "expected": round(r["expected_passing_tds"], 3),
                     "chances": [round(r[f"pass_{k}"], 4) for k in OUTCOMES],
                     "run": round(r["run_or_catch"], 4), "any": round(r["any_touchdown"], 4),
                     "starts": int(r["starts_before"]), "few": r["starts_before"] < FEW_STARTS,
                     "finished": bool(r["finished"]), "threw": number(r["passing_tds"])}
                    for r in passers.to_dict("records")]}


def main(folder=PREDICTIONS, page=PAGE, now=None):
    data = make_data(folder, now or datetime.now(EASTERN))
    text = json.dumps(data, default=lambda x: x.item(), allow_nan=False).replace("<", "\\u003c")
    page.write_text(TEMPLATE.read_text().replace("__DATA__", text))
    print(f"{page.name}: weeks {data['weeks']}, {page.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
