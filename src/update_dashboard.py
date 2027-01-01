"""Refresh the data, predict the next games and rebuild the dashboard. Stops at the first error."""
import subprocess
import sys

from config import ROOT

STEPS = ["download", "build_player_games", "build_availability", "build_features",
         "build_qb_features", "build_defender_features", "build_kicking_features", "predict_week", "predict_teams",
         "predict_defenders", "predict_kicking", "predict_playoffs", "build_dashboard"]

for step in STEPS:
    print(f"--- {step}", flush=True)
    subprocess.run([sys.executable, ROOT / "src" / f"{step}.py"], check=True)
