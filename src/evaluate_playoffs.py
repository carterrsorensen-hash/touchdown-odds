"""Check the playoff simulation on past seasons. --test runs the one-time check on 2025.

Each season is simulated from two points: before the last regular-season week, and before the first
playoff round. It knows only the scores by then and the betting lines for the coming week. Loss is the log
loss of reaching each round and winning the title, averaged over the clubs (only playoff clubs in the
second case).

Set before any version was scored:
  Choice, on 2012-2024: start with independent games. Letting a club's true strength differ from its
  rating for a whole run ("spread") replaces it only with a lower loss over both starting points together, in at
  least 8 of the 13 seasons, and by more than luck (95% interval from resampling seasons above zero).
  Pass marks:
    1. On 2012-2024, lower loss than a bracket where only home field matters, from both starting points, by
       more than luck
    2. On 2012-2024, each group of 50 or more chances within 8 points of what happened
    3. On 2025, lower loss than the same bracket, both starting points together. One season is mostly luck,
       so this can only catch a serious fault

The spread did not qualify and its code is gone; experiments.md has the scores.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from seeding import INDEX, TEAMS, Season, results
from simulate_playoffs import ROUNDS, Odds, log_odds, reached, simulate
from team_models import add_strength, load_games

EVENTS = ["playoffs", "divisional", "conference", "super_bowl", "champion"]
RUNS = 5_000


def at(games, season, playoffs):
    """The games as they stood then: no later scores, and lines only for the coming week."""
    regular = games[(games.season == season) & (games.game_type == "REG")]
    last = regular.time.max() - (0 if playoffs else 1)
    then = games[games.season <= season].copy()
    then.loc[then.time > last, ["home_score", "away_score"]] = np.nan
    lines = ["home_line", "away_line", "spread_line", "total_line"]
    then.loc[then.time > last + 1, lines] = np.nan
    return then[(then.time <= last + 1) | (then.game_type == "REG")]  # later matchups are not known yet


def happened(games, season):
    rows = games[games.season == season]
    won, played = results(rows[rows.game_type == "REG"])
    spots = 7 if season >= 2020 else 6
    table = pd.DataFrame(0, index=TEAMS, columns=EVENTS)
    seeds = Season(won, played, np.random.default_rng(0)).seeds(spots)
    table.loc[[TEAMS[c] for conference in seeds for c in conference], "playoffs"] = 1
    for name, event in zip(ROUNDS[1:], EVENTS[1:]):
        now = rows[rows.game_type == name]
        table.loc[[*now.home_team, *now.away_team], event] = 1
    final = rows[rows.game_type == "SB"].iloc[0]
    table.loc[final.home_team if final.home_score > final.away_score else final.away_team, "champion"] = 1
    return table


def one(job):
    season, playoffs = job
    games = load_games()
    games = add_strength(games[games.season <= season], games)
    then, answer = at(games, season, playoffs), happened(games, season)
    odds = Odds(then, season)
    past = games[games.season < season].dropna(subset=["home_score"])
    edge = log_odds((past.home_score > past.away_score).mean())
    flat = Odds(then, season)
    flat.regular_odds = np.full(len(flat.regular), edge)
    flat.rounds = {name: np.full((32, 32), 0 if name == "SB" else edge) for name in ROUNDS}
    rows = []
    for name, chances in (("simulation", odds), ("home field only", flat)):
        said = reached(*simulate(then, season, chances, RUNS))
        for event in EVENTS[playoffs:]:
            clubs = answer.index[answer.playoffs == 1] if playoffs else answer.index
            rows.append(pd.DataFrame({"season": season, "start": "playoffs" if playoffs else "last week", "version": name, "event": event,
                                      "club": clubs, "said": said.loc[clubs, event].to_numpy(), "happened": answer.loc[clubs, event].to_numpy()}))
    return pd.concat(rows)


def gain(losses, version, other):
    """Average season's gain, with a 95% interval from resampling seasons."""
    change = (losses[other] - losses[version]).to_numpy()
    picks = np.random.default_rng(0).integers(0, len(change), (10000, len(change)))
    return change.mean(), *np.quantile(change[picks].mean(1), [.025, .975]), (change > 0).sum()


def main():
    pd.set_option("display.width", 200, "display.max_columns", 30)
    test = "--test" in sys.argv
    jobs = [(s, p) for s in ([2025] if test else range(2012, 2025)) for p in (False, True)]
    with ProcessPoolExecutor(6) as pool:
        p = pd.concat(pool.map(one, jobs), ignore_index=True)
    said = p.said.clip(1 / (2 * RUNS), 1 - 1 / (2 * RUNS))
    p["loss"] = -np.log(np.where(p.happened == 1, said, 1 - said))
    print(p.groupby(["start", "version"]).loss.mean().unstack(0).assign(both=p.groupby(["version", "start"]).loss.mean().groupby("version").mean()).round(4))
    if test:
        print(p[p.version == "simulation"].pivot_table(index="club", columns=["start", "event"], values=["said"]).round(2).to_string())
        return
    for start in ("last week", "playoffs", "both"):
        part = p if start == "both" else p[p.start == start]
        losses = part.groupby(["season", "start", "version"]).loss.mean().groupby(["season", "version"]).mean().unstack()
        print(f"{start}: gain over home field only " + "{:+.4f} ({:+.4f} to {:+.4f}), better in {} of 13".format(
            *gain(losses, "simulation", "home field only")))
    q = p[p.version == "simulation"]
    for start, part in [*q.groupby("start"), ("both", q)]:
        bands = pd.cut(part.said, [-.01, .02, .1, .2, .35, .5, .65, .8, .98, 1])
        print(f"\nFrom the {start}\n", part.groupby(bands, observed=True).agg(n=("said", "size"), said=("said", "mean"), happened=("happened", "mean")).round(3).T)


if __name__ == "__main__":
    main()
