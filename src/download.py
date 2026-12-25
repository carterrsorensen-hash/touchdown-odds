"""Download nflverse data. Finished seasons are fetched once; the current season is refreshed.

Usage: python src/download.py [--all]   (--all re-downloads every file)
"""
import sys
import urllib.request

from config import CURRENT_SEASON, RAW, SEASONS

BASE = "https://github.com/nflverse/nflverse-data/releases/download"
SEASONAL = {
    "pbp": "play_by_play_{y}.parquet",
    "stats_player": "stats_player_week_{y}.parquet",
    "snap_counts": "snap_counts_{y}.parquet",
    "injuries": "injuries_{y}.parquet",
    "weekly_rosters": "roster_weekly_{y}.parquet",
}


def fetch(tag, name, refresh):
    out = RAW / name
    if out.exists() and not refresh:
        return
    tmp = out.with_suffix(".part")
    with urllib.request.urlopen(f"{BASE}/{tag}/{name}", timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(out)  # only replace the old copy once the new one is complete
    print(f"{name}: {out.stat().st_size / 1e6:.1f} MB")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    everything = "--all" in sys.argv
    fetch("schedules", "games.csv", True)
    for tag, pattern in SEASONAL.items():
        for y in SEASONS:
            fetch(tag, pattern.format(y=y), everything or y == CURRENT_SEASON)


if __name__ == "__main__":
    main()
