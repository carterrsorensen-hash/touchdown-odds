"""Shared paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANUAL = ROOT / "data" / "manual"
PROCESSED = ROOT / "data" / "processed"

FIRST_SEASON = 2016
CURRENT_SEASON = 2026
SEASONS = range(FIRST_SEASON, CURRENT_SEASON + 1)

POSITIONS = ["QB", "RB", "WR", "TE"]
MOVED_TEAMS = {"OAK": "LV", "SD": "LAC"}  # old code: current code

# Dashboard updates: Tuesday, Thursday, Saturday and Sunday at 10 AM Eastern (Monday is 0).
UPDATE_DAYS = [1, 3, 5, 6]
UPDATE_HOUR = 10
WINDOW = 5  # number of previous games to average

# Development seasons are for design choices. Test seasons stay unseen until the design is frozen.
VALIDATION_SEASONS = [2021, 2022, 2023, 2024]
TEST_SEASONS = [2025, 2026]
