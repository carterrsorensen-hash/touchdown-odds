"""Build output/results.html, a self-contained page of the final test results."""
import json

import numpy as np
import pandas as pd

from build_features import FEATURES
from config import PROCESSED, ROOT
from evaluate import calibration
from final_test import MODEL, OUT

TEMPLATE = ROOT / "src" / "templates" / "results.html"
PAGE = ROOT / "output" / "results.html"
LABELS = {"recent_carries": "Recent carries", "recent_targets": "Recent targets",
          "recent_goal_line": "Goal-line chances", "recent_tds": "Recent touchdowns",
          "recent_snaps": "Recent snaps", "games_before": "Games played before",
          "team_points": "Team points expected", "defense_tds": "TDs allowed by defense",
          "scored": "Scored"}
METHODS = {MODEL: "Touchdown model", "workload rate": "Workload table",
           "position rate": "Position only"}


def top_20_rate(p, name):
    top = p.sort_values(name, ascending=False, kind="stable").groupby(["season", "week"]).head(20)
    return top.scored.mean()


def calibration_points(p):
    points = []
    for row in calibration(p, MODEL).itertuples():
        n, rate, z = row.player_games, row.actual, 1.96  # Wilson 95% interval
        center = (rate + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        points.append({"n": n, "said": row.predicted, "actual": rate,
                       "low": center - half, "high": center + half})
    return points


def correlations(p):
    groups = {"All": p, **{k: p[p.position == k] for k in ["RB", "WR", "TE", "QB"]}}
    return {"names": list(LABELS.values()),
            "values": {k: g[list(LABELS)].corr().round(4).values.tolist() for k, g in groups.items()}}


def example_week(p):
    season = p.season.max()
    week = p[p.season == season].week.max()
    rows = p[(p.season == season) & (p.week == week)]
    labels = pd.read_parquet(PROCESSED / "availability.parquet",
                             columns=["game_id", "player_id", "label"])
    rows = (rows.merge(labels, on=["game_id", "player_id"], how="left")
            .sort_values(MODEL, ascending=False))
    work = (rows.projected_carries + rows.projected_targets).fillna(0)
    table = pd.DataFrame({"player": rows.player, "position": rows.position, "team": rows.team,
                          "opponent": rows.opponent, "label": rows.label.fillna("Not listed"),
                          "work": work, "points": rows.team_points, "odds": rows[MODEL],
                          "scored": rows.scored})
    return {"label": f"Week {week}, {season}", "rows": table.to_dict("records")}


def main():
    assert set(LABELS) - {"scored"} <= set(FEATURES)
    p = pd.read_csv(OUT)
    last = p[p.season == p.season.max()].week.max()
    data = {
        "intro": f"Results from {len(p):,} player-games in 2025 and 2026 (through Week {last}), "
                 "seasons the model was not designed on. Before each week, it learned from "
                 "earlier games only.",
        "hits": [{"name": label, "rate": top_20_rate(p, name)} for name, label in METHODS.items()],
        "calibration": calibration_points(p), "matrix": correlations(p), "example": example_week(p)}
    text = json.dumps(data, default=float, allow_nan=False).replace("<", "\\u003c")
    PAGE.write_text(TEMPLATE.read_text().replace("__DATA__", text))
    print(f"{PAGE.name}: {PAGE.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
