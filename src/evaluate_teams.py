"""Score the team models. Each season is predicted by models trained on earlier seasons.

python src/evaluate_teams.py          development seasons
python src/evaluate_teams.py --test   one-time test on 2025 and 2026

Pass marks for the test, set in advance:
  1. "this week" has lower log loss than the home win rate and scores-only baselines in each season
  2. "later rounds", using ratings three weeks old, beats both baselines over the two seasons together
  3. For both, every group of 50 or more games has an average win chance within 8 points of the actual rate
"""
import sys

import numpy as np
import pandas as pd

from config import TEST_SEASONS, VALIDATION_SEASONS
from team_models import MODELS, add_strength, load_games


def predict(games, seasons, weeks_ahead):
    games = add_strength(games, games, weeks_ahead)
    results = []
    for season in seasons:
        rows = games[(games.season == season) & games.home_score.notna() & games.home_line.notna()].copy()
        won = (rows.home_score > rows.away_score).to_numpy()
        for name, model in MODELS.items():
            fitted = model().fit(games[games.season < season])
            chance, points = fitted.home_win(rows), fitted.points(rows)
            rows[f"win {name}"] = chance
            rows[f"loss {name}"] = -np.log(np.where(won, chance, 1 - chance))
            rows[f"right {name}"] = (chance > 0.5) == won
            rows[f"miss {name}"] = np.abs(points - rows[["home_score", "away_score"]].to_numpy()).mean(1)
        results.append(rows.assign(won=won))
    return pd.concat(results)


def report(p, weeks_ahead):
    print(f"\n{len(p):,} games, team strength {weeks_ahead} week(s) old")
    table = pd.DataFrame({name: {
        "log loss": p[f"loss {name}"].mean(),
        **{str(s): x for s, x in p.groupby("season")[f"loss {name}"].mean().items()},
        "right": p[f"right {name}"].mean(), "points off": p[f"miss {name}"].mean()} for name in MODELS}).T
    print(table.round(4))
    for name in ("this week", "later rounds"):
        # Both sides of every game, so groups run from heavy underdog to heavy favorite.
        both = pd.DataFrame({"said": np.r_[p[f"win {name}"], 1 - p[f"win {name}"]],
                             "won": np.r_[p.won, ~p.won]})
        groups = both[both.said >= 0.5].groupby(pd.cut(both.said, [.5, .55, .6, .65, .7, .75, .8, 1]), observed=True)
        print(f"\n{name}: favorites\n", groups.agg(games=("said", "size"), said=("said", "mean"),
                                                   won=("won", "mean")).round(3), sep="")


def main():
    test = "--test" in sys.argv
    games = load_games()
    if not test:
        games = games[games.season < min(TEST_SEASONS)]
    for weeks_ahead in (1, 3):
        report(predict(games, TEST_SEASONS if test else VALIDATION_SEASONS, weeks_ahead), weeks_ahead)


if __name__ == "__main__":
    main()
