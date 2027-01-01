"""Build output/dashboard.html from saved player and team predictions and finished games.

Each game shows its last odds saved before kickoff. After it finishes, the result is added
and the odds count toward the live record.
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd

from build_player_games import load_games
from build_defender_features import ANSWERS as DEFENDER_ANSWERS
from config import CURRENT_SEASON, PROCESSED, ROOT, UPDATE_DAYS, UPDATE_HOUR
from defender_models import BIG_PLAYS, WHY_STEPS, load_defenders
from final_test import MODEL, OUT
from models import WHY
from kicking_models import LEAGUE_CHANCES, add_goals, load_kicking
from kicking_models import WHY_STEPS as KICKING_STEPS
from predict_defenders import DEFENDER_PREDICTIONS
from predict_kicking import KICKING_PREDICTIONS
from predict_playoffs import PLAYOFF_PREDICTIONS
from predict_teams import TEAM_PREDICTIONS
from predict_week import EASTERN, PREDICTIONS
from qb_models import CLUES, OUTCOMES, count_chances
from yards_models import INTERCEPTION_LINES, PASSER_LINES, RUNNER_LINES, load_passers, load_runners

TEMPLATE = ROOT / "src" / "templates" / "dashboard.html"
PAGE = ROOT / "output" / "dashboard.html"
LIKELY = 0.5      # players less likely than this to play are left off the page
PLAYS_ENOUGH = 20  # defenders averaging fewer snaps than this are left off the page
FEW_STARTS = 5    # quarterbacks with fewer starts get a warning
BANDS = [0, 0.1, 0.25, 0.5, 1]
WIN_BANDS = [0.5, 0.6, 0.7, 0.8, 1]
ROUNDS = {"WC": "Wild Card", "DIV": "Divisional", "CON": "Conference", "SB": "Super Bowl"}
WHY_ODDS = ["why_start", *(f"why_{name}" for name in WHY)]
WHY_RECORD = ["why_record", "scored_before", "predicted_before"]  # not in files before Dec 29
YARD_STEPS = ["start", "work", "form", "points", "defense", "experience", "record"]
PASS_STEPS = ["start", "form", "work", "points", "defense", "experience"]
WHY_PASSING = ["why_pass_start", *(f"why_pass_{clue}" for clue in CLUES)]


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


def count(number, one, many):
    text = f"{number:.0f}"
    return f"{text} {one if text == '1' else many}"


def two_or_more(expected):
    """Chance of at least two touchdowns, from the Poisson pattern: all but the chances of 0 and 1."""
    return 1 - np.exp(-expected) * (1 + expected)


def why_player(row):
    """The saved breakdown: his number for each clue, then the running totals.

    Predictions saved before breakdowns existed have none.
    """
    if pd.isna(row["why_start"]):
        return None
    work = (count(row["projected_carries"], "carry", "carries") + ", "
            + count(row["projected_targets"], "target", "targets"))
    recent = [work, f"{row['recent_tds']:.1f} a game", f"{row['recent_goal_line']:.1f} a game"]
    if pd.isna(row["recent_tds"]):
        recent = ["No earlier games"] * 3
    defense = ("Unknown" if pd.isna(row["defense_tds"]) else
               f"Allows {row['position']}s {row['defense_tds']:.1f} a game")
    numbers = [recent[0], row["team_points"], *recent[1:], defense,
               count(row["games_before"], "game", "games")]
    totals = [round(row[c], 4) for c in WHY_ODDS]
    if pd.notna(row["why_record"]):
        numbers.append(f"Scored {row['scored_before']:.0f}, predicted {row['predicted_before']:.0f}")
        totals.append(round(row["why_record"], 4))
    return {"numbers": numbers, "totals": totals}


def why_passer(row):
    if pd.isna(row["why_pass_start"]):
        return None
    recent = [f"{row['season_passing_tds']:.1f} a game", f"{row['recent_attempts']:.0f} a game"]
    if pd.isna(row["season_passing_tds"]):
        recent = ["No earlier starts"] * 2
    defense = ("Unknown" if pd.isna(row["defense_passing_tds"]) else
               f"Allows {row['defense_passing_tds']:.1f} a game")
    return {"numbers": [row["team_points"], *recent, defense],
            "totals": [round(row[c], 3) for c in WHY_PASSING]}


def why_yards(row):
    """His number for each clue, and his chance of 100+ after it."""
    unknown = "No earlier games"
    known = pd.notna(row["why_yards_recent"])
    work = (count(row["projected_carries"], "carry", "carries") + ", "
            + count(row["projected_targets"], "target", "targets")) if known else unknown
    allowed = ("Unknown" if pd.isna(row["why_yards_allowed"]) else
               f"Allows {row['position']}s {row['why_yards_allowed']:.0f} a game")
    numbers = [work, f"{row['why_yards_recent']:.0f} a game" if known else unknown, row["team_points"], allowed,
               count(row["games_before"], "game", "games"),
               f"Gained {row['why_yards_gained_before']:,.0f}, predicted {row['why_yards_predicted_before']:,.0f}"]
    return {"numbers": numbers, "totals": [round(row[f"why_yards_{s}"], 4) for s in YARD_STEPS]}


def why_pass_yards(row):
    known = pd.notna(row["season_yards"])
    numbers = [f"{row['season_yards']:.0f} a game" if known else "No earlier starts",
               f"{row['recent_attempts']:.0f} a game" if known else "No earlier starts", row["team_points"],
               "Unknown" if pd.isna(row["defense_yards"]) else f"Allows {row['defense_yards']:.0f} a game",
               count(row["starts_before"], "start", "starts")]
    return {"numbers": numbers, "totals": [round(row[f"why_pass300_{s}"], 4) for s in PASS_STEPS]}


def yards_record(rows, passers):
    """For each line: how many players the chances expected to reach it, and how many did."""
    parts = [(passers, PASSER_LINES + INTERCEPTION_LINES), (rows, RUNNER_LINES)]
    lines = [{"line": line, "n": len(part), "said": part[line].sum(), "actual": int(part[f"{line}_done"].sum())}
             for part, names in parts for line in names if len(part)]
    return lines or None


def yards_data(rows):
    """The yardage lines, from predictions that have them (made since December 30).

    Quarterbacks are shown for passing only: they rarely reach a rushing line.
    """
    rows = rows[rows.yards_100.notna()].copy()
    keys = ["game_id", "player_id"]
    for load, columns in ((load_runners, ["rushing_yards", "receiving_yards", *RUNNER_LINES]),
                          (load_passers, ["passing_yards", "interceptions", *PASSER_LINES, *INTERCEPTION_LINES])):
        done = load()[[*keys, *columns]].rename(columns={c: f"{c}_done" for c in columns})
        rows = rows.merge(done, on=keys, how="left", validate="one_to_one")
    number = lambda x: None if pd.isna(x) else int(x)
    chance = lambda r, lines: [round(r[line], 4) for line in lines]
    passers = rows[rows.starting_qb].sort_values("pass_300", ascending=False)
    rows = rows[rows.position != "QB"]
    return {
        "weeks": sorted(int(w) for w in rows.week.unique()),
        "interceptions": [round(passers[line].mean(), 4) for line in INTERCEPTION_LINES] if len(passers) else None,
        "record": yards_record(rows[rows.rushing_yards_done.notna()], passers[passers.passing_yards_done.notna()]),
        "players": [{"game": r["game_id"], "player": r["player"], "position": r["position"], "team": r["team"],
                     "chances": chance(r, RUNNER_LINES), "expected": round(r["why_yards_expected"]),
                     "kind": r["why_yards_kind"], "status": r["status"], "chance": r["chance"],
                     "finished": bool(r["finished"]),
                     "gained": [number(r["rushing_yards_done"]), number(r["receiving_yards_done"])],
                     "why": why_yards(r)}
                    for r in rows.sort_values("yards_100", ascending=False).to_dict("records")],
        "passers": [{"game": r["game_id"], "player": r["player"], "team": r["team"],
                     "chances": chance(r, PASSER_LINES), "starts": int(r["starts_before"]),
                     "few": r["starts_before"] < FEW_STARTS, "finished": bool(r["finished"]),
                     "threw": number(r["passing_yards_done"]), "picks": number(r["interceptions_done"]),
                     "why": why_pass_yards(r)}
                    for r in passers.to_dict("records")]}


DEFENDER_ROLES = {"DL": ("Edge rusher", "Interior lineman"), "LB": ("Outside linebacker", "Inside linebacker"),
                  "DB": ("Safety", "Cornerback")}


def why_defender(row):
    """His number for each clue, and his chance of a big play after it."""
    games = min(row["games_before"], 16)
    known = games > 0
    form = (f"{count(row['season_sacks'] * games, 'sack', 'sacks')}, "
            f"{count(row['season_interceptions'] * games, 'interception', 'interceptions')}") if known else "No earlier games"
    opponent = ("Unknown" if pd.isna(row["against_sacks"]) else
                f"Gives up {row['against_sacks']:.1f} sacks, {row['against_interceptions']:.1f} interceptions a game")
    numbers = [f"{row['recent_snaps']:.0f} snaps a game" if known else "No earlier games",
               DEFENDER_ROLES[row["position"]][0 if row["outside"] else 1], form, opponent,
               f"{row['opponent_points']:.1f} expected", count(row["games_before"], "game", "games"),
               f"Made {row['why_made_before']:.0f}, predicted {row['why_predicted_before']:.0f}"]
    return {"numbers": numbers, "totals": [round(row[f"why_{s}"], 4) for s in WHY_STEPS]}


def defender_data(folder):
    """Defenders who play enough to pick, with what they did once their game finishes."""
    if not any(folder.glob("*.csv")):
        return {"weeks": [], "players": [], "record": None}
    rows = load_predictions(folder)
    done = load_defenders()
    answers = done[["game_id", "player_id", *DEFENDER_ANSWERS]]
    rows = rows[rows.season == CURRENT_SEASON].merge(answers, on=["game_id", "player_id"], how="left", validate="one_to_one")
    rows["finished"] = rows.game_id.isin(done.game_id)
    rows = add_reports(rows.assign(starting_qb=False))
    rows = rows[(rows.play_chance >= LIKELY) & (rows.recent_snaps >= PLAYS_ENOUGH)]
    played = rows[rows.tackles.notna()]
    lines = [{"line": stat, "n": len(played), "said": played[f"expected_{stat}"].sum(), "actual": int(played[stat].sum())}
             for stat in DEFENDER_ANSWERS]
    lines.append({"line": "big_play", "n": len(played), "said": played.big_play.sum(),
                  "actual": int((played[BIG_PLAYS].sum(axis=1) > 0).sum())})
    return {
        "weeks": sorted(int(w) for w in rows.week.unique()), "record": lines if len(played) else None,
        "players": [{"game": r["game_id"], "player": r["player"], "position": r["position"], "team": r["team"],
                     "big": round(r["big_play"], 4), "chances": [round(r[f"{s}_1"], 4) for s in BIG_PLAYS],
                     "tackles": round(r["expected_tackles"], 2), "status": r["status"], "chance": r["chance"],
                     "finished": bool(r["finished"]),
                     "did": None if pd.isna(r["tackles"]) else [int(r[s]) for s in DEFENDER_ANSWERS],
                     "why": why_defender(r)}
                    for r in rows.sort_values("big_play", ascending=False).to_dict("records")]}


def why_kicking(row):
    """His number for each clue, and his chance of three extra points (four punts) after it."""
    numbers = [f"{row['team_points']:.1f} expected", f"{row['opponent_points']:.1f} expected"]
    if row["position"] == "K":
        numbers.append(f"Made {row['why_made_before']:.0f}, predicted {row['why_predicted_before']:.0f}")
    else:
        numbers += [f"{row['team_punts']:.1f} a game", f"{row['against_punts']:.1f} a game",
                    count(row["games_before"], "game", "games")]
    return {"numbers": numbers, "totals": [round(row[f"why_{s}"], 4) for s in KICKING_STEPS[row["position"]]]}


def kicking_data(folder):
    """Kickers and punters, with what they did once their game finishes."""
    if not any(folder.glob("*.csv")):
        return {"weeks": [], "kickers": [], "punters": [], "league": None, "record": []}
    rows = load_predictions(folder)
    done = add_goals(load_kicking())
    stats = ["goals", "long_goals", "extra_points", "punts", "punt_yards", "punts_inside_20"]
    rows = rows[rows.season == CURRENT_SEASON].merge(done[["game_id", "player_id", *stats]], on=["game_id", "player_id"],
                                                     how="left", validate="one_to_one")
    rows["finished"] = rows.game_id.isin(done.game_id)
    rows = add_reports(rows.assign(starting_qb=False, expected_goals=rows.expected_short_goals + rows.expected_long_goals))
    newest = rows[rows.made_at == rows.made_at.max()]
    played = rows[rows.goals.notna()]
    record = [{"line": stat, "position": position, "said": part[f"expected_{stat}"].sum(), "actual": int(part[stat].sum())}
              for position, names in (("K", ["extra_points", "goals", "long_goals"]), ("P", ["punts", "punts_inside_20"]))
              for part in [played[played.position == position]] if len(part) for stat in names]

    def listed(position, chance, expected, did):
        part = rows[rows.position == position].sort_values(chance, ascending=False)
        return [{"game": r["game_id"], "player": r["player"], "position": position, "team": r["team"],
                 "main": round(r[chance], 4), "expected": [round(r[f"expected_{s}"], 2) for s in expected],
                 "points": r["team_points"], "status": r["status"], "chance": r["chance"], "finished": bool(r["finished"]),
                 "did": None if pd.isna(r["goals"]) else [int(r[s]) for s in did], "why": why_kicking(r)}
                for r in part.to_dict("records")]
    return {"weeks": sorted(int(w) for w in rows.week.unique()), "record": record,
            "league": {name: round(newest[name].max(), 4) for name, *_ in LEAGUE_CHANCES},
            "kickers": listed("K", "extra_3", ["extra_points"], ["extra_points", "goals", "long_goals"]),
            "punters": listed("P", "punts_4", ["punts", "punt_yards"], ["punts", "punt_yards", "punts_inside_20"])}


def add_reports(rows):
    # A starter called up from the practice squad has no roster entry, so no injury details.
    rows[["label", "practice"]] = rows[["label", "practice"]].fillna("Not listed")
    listed = rows.practice.fillna("Not listed").ne("Not listed") | rows.report_final
    rows["report_started"] = listed.groupby(rows.game_id).transform("any")
    rows["status"] = rows.apply(injury_status, axis=1)
    rows["chance"] = rows.apply(chance_to_play, axis=1)
    return rows


def describe(rows):
    rows = add_reports(rows)
    rows["result"] = rows.apply(outcome, axis=1)
    shown = rows.starting_qb | ((rows.position != "QB") & (rows.play_chance >= LIKELY))
    return rows[shown].sort_values("run_or_catch", ascending=False)


def game_list(games, rows):
    """Every game of the weeks shown, including any that have no saved odds."""
    games = games.assign(kickoff=pd.to_datetime(games.gameday + " " + games.gametime)
                         .dt.tz_localize(EASTERN)).sort_values(["kickoff", "game_id"])
    saved = rows.drop_duplicates("game_id").set_index("game_id")
    listed = []
    for g in games.itertuples():
        known = g.game_id in saved.index
        listed.append({
            "id": g.game_id, "week": g.week, "away": g.away_team, "home": g.home_team,
            "kickoff": None if pd.isna(g.kickoff) else g.kickoff.isoformat(),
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
    # Playoff rounds have too few players for one.
    complete = rows.groupby("week").finished.transform("all") & (rows.game_type == "REG")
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


def team_data(folder, games):
    """Win chances saved before kickoff, with final scores once games finish."""
    if not any(folder.glob("*.csv")):
        return {"weeks": [], "games": [], "record": None}
    rows = load_predictions(folder)
    rows = rows[rows.season == CURRENT_SEASON].drop(columns=["season"])
    rows = rows.merge(games[["game_id", "home_score", "away_score"]], on="game_id", validate="one_to_one")
    pair = lambda r, name: [round(r[f"away_{name}"], 2), round(r[f"home_{name}"], 2)]
    listed = [{"id": r["game_id"], "week": r["week"], "away": r["away_team"], "home": r["home_team"],
               "kickoff": r["kickoff"].isoformat(), "spread": r["spread_line"], "total": r["total_line"],
               "win": round(r["home_win"], 4), "points": pair(r, "points"),
               "ratings": {"win": round(r["ratings_home_win"], 4),
                           "points": [round(r["ratings_away_points"], 2), round(r["ratings_home_points"], 2)]},
               "score": None if pd.isna(r["home_score"]) else [int(r["away_score"]), int(r["home_score"])]}
              for r in rows.sort_values(["kickoff", "game_id"]).to_dict("records")]
    done = rows[rows.home_score.notna()].copy()
    record = None
    if len(done):
        home = done.home_win >= 0.5
        done["said"] = done.home_win.where(home, 1 - done.home_win)
        margin = done.home_score - done.away_score
        done["won"] = margin.where(home, -margin) > 0  # a tie is not a win
        band = pd.cut(done.said, WIN_BANDS, include_lowest=True,
                      labels=["50–60%", "60–70%", "70–80%", "Over 80%"])
        bands = done.groupby(band, observed=True).agg(n=("won", "size"), said=("said", "mean"), actual=("won", "mean"))
        record = {"n": len(done), "won": int(done.won.sum()), "expected": done.said.sum(),
                  "bands": [{"name": b.Index, "n": b.n, "said": b.said, "actual": b.actual}
                            for b in bands.itertuples()]}
    return {"weeks": sorted(int(w) for w in rows.week.unique()), "games": listed, "record": record}


def playoff_data(folder):
    """The newest simulation, likeliest Super Bowl teams first. Teams that are out are left off."""
    files = sorted(folder.glob(f"{CURRENT_SEASON}_*.csv"))
    if not files:
        return []
    table = pd.read_csv(files[-1])
    table = table[table.playoffs > 0].sort_values(["super_bowl", "conference", "playoffs"], ascending=False)
    return table.drop(columns=["made_at", "wild_card"]).to_dict("records")


def sample_seasons(folder):
    """The sample seasons saved with the newest simulation, for the visual."""
    files = sorted(folder.glob(f"{CURRENT_SEASON}_*.csv"))
    path = files[-1].with_suffix(".json") if files else None
    return json.loads(path.read_text()) if path and path.exists() else None


def make_data(folder, team_folder, defender_folder, kicking_folder, playoff_folder, now):
    predictions = add_results(load_predictions(folder))
    season = CURRENT_SEASON
    predictions = predictions[predictions.season == season]
    games = load_games()
    games = games[games.season == season]
    playoffs = games[games.game_type != "REG"]
    teams = team_data(team_folder, games)
    games = games[games.week.isin(predictions.week)]
    # Older prediction files have no game_type or breakdown columns.
    predictions["game_type"] = predictions.game_id.map(games.set_index("game_id").game_type)
    predictions = predictions.reindex(columns=predictions.columns.union(WHY_ODDS + WHY_RECORD + WHY_PASSING + ["yards_100"]))
    rows = describe(predictions)
    rows["expected_tds"] = -np.log(1 - rows.run_or_catch)
    weeks = sorted(int(w) for w in rows.week.unique())
    test = pd.read_csv(OUT)
    top = test.sort_values(MODEL, ascending=False, kind="stable").groupby(["season", "week"]).head(20)
    passers = rows[rows.starting_qb].sort_values("expected_passing_tds", ascending=False)
    number = lambda x: None if pd.isna(x) else x
    return {
        "season": season, "weeks": weeks, "updated": now.isoformat(timespec="minutes"),
        "schedule": {"days": UPDATE_DAYS, "hour": UPDATE_HOUR},
        "rounds": {int(w): ROUNDS[kind] for w, kind in zip(playoffs.week, playoffs.game_type)},
        "test_rate": top.scored.mean(),
        "teams": teams, "yards": yards_data(rows), "defenders": defender_data(defender_folder),
        "kicking": kicking_data(kicking_folder),
        "playoffs": playoff_data(playoff_folder),
        "samples": sample_seasons(playoff_folder),
        "record": {"regular": live_record(rows[rows.game_type == "REG"]),
                   "playoffs": live_record(rows[rows.game_type != "REG"])},
        "games": game_list(games, rows),
        "players": [{"game": r["game_id"], "player": r["player"], "position": r["position"],
                     "team": r["team"], "status": r["status"], "chance": r["chance"],
                     "points": r["team_points"],
                     "work": np.nan_to_num(r["projected_carries"] + r["projected_targets"]),
                     "odds": round(r["run_or_catch"], 4),
                     "expected": round(r["expected_tds"], 3),
                     "two": round(two_or_more(r["expected_tds"]), 4), "result": number(r["result"]),
                     "why": why_player(r)}
                    for r in rows.to_dict("records")],
        "passers": [{"game": r["game_id"], "player": r["player"], "team": r["team"],
                     "points": r["team_points"], "expected": round(r["expected_passing_tds"], 3),
                     "chances": [round(r[f"pass_{k}"], 4) for k in OUTCOMES],
                     "run": round(r["run_or_catch"], 4), "any": round(r["any_touchdown"], 4),
                     "starts": int(r["starts_before"]), "few": r["starts_before"] < FEW_STARTS,
                     "finished": bool(r["finished"]), "threw": number(r["passing_tds"]),
                     "why": why_passer(r)}
                    for r in passers.to_dict("records")]}


def main(folder=PREDICTIONS, page=PAGE, now=None, team_folder=TEAM_PREDICTIONS,
         defender_folder=DEFENDER_PREDICTIONS, kicking_folder=KICKING_PREDICTIONS,
         playoff_folder=PLAYOFF_PREDICTIONS):
    data = make_data(folder, team_folder, defender_folder, kicking_folder, playoff_folder, now or datetime.now(EASTERN))
    text = json.dumps(data, default=lambda x: x.item(), allow_nan=False).replace("<", "\\u003c")
    page.write_text(TEMPLATE.read_text().replace("__DATA__", text))
    print(f"{page.name}: weeks {data['weeks']}, {page.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
