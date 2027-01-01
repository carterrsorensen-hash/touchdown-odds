"""Play out the rest of the season many times to see how often each team reaches each playoff round.

Every run plays the remaining regular-season games, seeds the playoffs by the league's rules, then plays
the bracket to the Super Bowl. Games with betting lines use ThisWeek; the rest use LaterRounds.
"""
import numpy as np
import pandas as pd

from seeding import INDEX, TEAMS, Season, results
from team_models import LaterRounds, ThisWeek, add_strength

RUNS = 10_000
ROUNDS = ["WC", "DIV", "CON", "SB"]
CERTAIN = 1e6


def log_odds(chance):
    return np.log(chance / (1 - chance))


class Odds:
    """Log odds that the home team wins: for each remaining regular-season game, and any playoff matchup.

    `games` needs strength clues, and no scores after the moment being simulated.
    """

    def __init__(self, games, season):
        finished = games[games.home_score.notna()]
        this_week, later = ThisWeek().fit(finished), LaterRounds().fit(finished)
        mine = games[games.season == season]
        known = mine[mine.home_score.notna() | mine.home_line.notna()]
        latest = known.time.max() if len(known) else mine.time.min() - 1

        pairs = pd.MultiIndex.from_product([TEAMS, TEAMS], names=["home_team", "away_team"]).to_frame(index=False)
        pairs["time"] = latest + 1
        home, neutral = (log_odds(later.home_win(add_strength(pairs.assign(home_field=field), games))).reshape(32, 32)
                         for field in (1.0, 0.0))
        # At a neutral site neither side is the home team, so average the two ways of listing the game.
        self.rounds = {name: home.copy() for name in ROUNDS[:3]} | {"SB": (neutral - neutral.T) / 2}

        self.regular = mine[(mine.game_type == "REG") & mine.home_score.isna()]
        sides = self.regular.home_team.map(INDEX).to_numpy(int), self.regular.away_team.map(INDEX).to_numpy(int)
        self.regular_odds = np.where(self.regular.home_field == 1, home[sides], neutral[sides])
        lines = self.regular.home_line.notna().to_numpy()
        if lines.any():
            self.regular_odds[lines] = log_odds(this_week.home_win(self.regular[lines]))

        for game in mine[mine.game_type.isin(ROUNDS)].itertuples():
            a, b = INDEX[game.home_team], INDEX[game.away_team]
            if pd.notna(game.home_score):
                odds = CERTAIN if game.home_score > game.away_score else -CERTAIN
            elif pd.notna(game.home_line):
                odds = log_odds(this_week.home_win(mine.loc[[game.Index]]))[0]
            else:
                continue
            self.rounds[game.game_type][a, b], self.rounds[game.game_type][b, a] = odds, -odds


def simulate(games, season, odds, runs=RUNS, seed=0):
    """Returns each run's seeds, each club's opponent in each round (-1 if it does not play), and the champion."""
    rng = np.random.default_rng(seed)
    spots, byes = (7, 1) if season >= 2020 else (6, 2)
    clubs, every = len(TEAMS), np.arange(runs)

    def home_wins(log_odds):
        """Each game is a weighted coin toss."""
        return rng.random(log_odds.shape) < 1 / (1 + np.exp(-np.clip(log_odds, -500, 500)))

    mine = games[(games.season == season) & (games.game_type == "REG")]
    won, played = results(mine[mine.home_score.notna()])
    home, away = (odds.regular[f"{side}_team"].map(INDEX).to_numpy(int) for side in ("home", "away"))
    wins = home_wins(np.tile(odds.regular_odds, (runs, 1)))
    np.add.at(played, (home, away), 1)
    np.add.at(played, (away, home), 1)
    seeds = np.empty((runs, 2, spots), int)
    for run in range(runs):
        table = won.copy()
        np.add.at(table, (np.where(wins[run], home, away), np.where(wins[run], away, home)), 1)
        seeds[run] = Season(table, played, rng).seeds(spots)

    opponent = np.full((runs, len(ROUNDS), clubs), -1)

    def play(number, home, away):
        """One round: home and away hold one column per game. Returns whether the home side won."""
        opponent[every[:, None], number, home], opponent[every[:, None], number, away] = away, home
        return home_wins(odds.rounds[ROUNDS[number]][home, away])

    champions = []
    for conference in range(2):
        alive = np.tile(np.arange(spots), (runs, 1))  # seed numbers, best first
        for number in range(3):
            rest = byes if number == 0 else 0
            half = rest + (alive.shape[1] - rest) // 2
            high, low = alive[:, rest:half], alive[:, half:][:, ::-1]  # best against worst
            club = seeds[:, conference]
            up = play(number, np.take_along_axis(club, high, 1), np.take_along_axis(club, low, 1))
            alive = np.sort(np.hstack([alive[:, :rest], np.where(up, high, low)]), 1)
        champions.append(np.take_along_axis(seeds[:, conference], alive, 1))
    first = play(3, champions[0], champions[1])
    return seeds, opponent, np.where(first, champions[0], champions[1])[:, 0]


def reached(seeds, opponent, champion):
    """Share of runs in which each club makes the playoffs, reaches each later round, and wins it all."""
    runs = len(seeds)
    count = lambda clubs: np.bincount(np.ravel(clubs), minlength=len(TEAMS)) / runs
    plays = (opponent >= 0).mean(0)
    table = pd.DataFrame({"playoffs": count(seeds), "top_seed": count(seeds[:, :, 0]), "wild_card": plays[0], "divisional": plays[1],
                          "conference": plays[2], "super_bowl": plays[3], "champion": count(champion)}, index=TEAMS)
    return table
