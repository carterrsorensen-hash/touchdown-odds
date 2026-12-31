"""How many field goals, extra points and punts to expect from each kicker and punter.

One model per stat. Each has fit(table) and predict(table) -> average count, if he plays.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import betainc

from build_kicking_features import ANSWERS
from config import PROCESSED
from defender_models import Counted, Nudged, count_loss  # noqa: F401
from models import running_totals

STATS = [stat for stats in ANSWERS.values() for stat in stats]
POSITION = {stat: position for position, stats in ANSWERS.items() for stat in stats}

# The clue groups for each stat, in the order the "why" breakdown adds them.
POINTS = {"team_points": ["team_points"], "opponent_points": ["opponent_points"]}
GROUPS = {
    "short_goals": {"team": ["team_short_tries", "team_extra_tries"], "opponent": ["against_short_tries", "against_extra_tries"],
                    "record": ["short_rate", "games_before"]},
    "long_goals": {"team": ["team_long_tries"], "opponent": ["against_long_tries"],
                   "record": ["long_rate", "games_before"], "altitude": ["thin_air"]},
    "extra_points": {"team": ["team_extra_tries"], "opponent": ["against_extra_tries"], "record": ["games_before"]},
    "punts": {"team": ["team_punts"], "opponent": ["against_punts"], "record": ["games_before"]},
    "punts_inside_20": {"team": ["team_punts"], "opponent": ["against_punts"], "record": ["inside_rate", "games_before"]}}


def load_kicking():
    """Finished games, which have answers."""
    table = pd.read_parquet(PROCESSED / "kicking_features.parquet")
    return table[table.st_snaps.notna()]


class RecentAverage:
    """Baseline: everyone gets the league's average over the last two seasons."""

    def __init__(self, stat):
        self.stat = stat

    def fit(self, table):
        self.average = table[table.season >= table.season.max() - 1][self.stat].mean()
        return self

    def predict(self, table):
        return np.full(len(table), self.average)


class BettingLines(Counted):
    """Poisson regression, given only the points each team is expected to score.

    It predicts each player relative to the league's average over about the last season, so it follows
    trends: 50-yard field goals have doubled since 2016, and punts have become rarer.
    """

    def __init__(self, stat):
        self.stat, self.groups, self.bend = stat, self._groups(stat), 1
        self.clues = [clue for group in self.groups.values() for clue in group]

    def _groups(self, stat):
        return POINTS

    def _league(self, table):
        return table[f"league_{self.stat}"]

    def fit(self, table):
        table = table[self._league(table) > 0]  # missing in the first week of data
        league = self._league(table)
        self.model = self._model().fit(table[self.clues], table[self.stat] / league, poissonregressor__sample_weight=league)
        return self

    def predict(self, table):
        return (self.model.predict(table[self.clues]) * self._league(table)).to_numpy()

    def why(self, table):
        """The league's average, then after each group of clues."""
        steps = np.exp(running_totals(self.model, table[self.clues], self.groups))
        return steps.mul(self._league(table), axis=0)


class AllClues(BettingLines):
    def _groups(self, stat):
        return POINTS | GROUPS[stat]


class NudgedLines(Nudged, BettingLines):
    """Betting lines, nudged by whether the player has beaten his earlier predictions."""

    def fit(self, table):
        return super().fit(table[self._league(table) > 0])


# The first is the baseline to beat, the second the simplest model.
VERSIONS = {"recent average": RecentAverage, "betting lines": BettingLines, "all clues": AllClues, "lines, nudged": NudgedLines}

# Use these for predictions. Field goals and punts inside the 20 did not beat the league's average beyond
# luck in the final test, so every kicker and punter gets it.
CHOSEN = {"short_goals": "recent average", "long_goals": "recent average", "extra_points": "lines, nudged",
          "punts": "all clues", "punts_inside_20": "recent average"}

# Chances to show: [column, stat, number to reach]. The first two differ by player, the rest are league rates.
CHANCES = [("extra_3", "extra_points", 3), ("punts_4", "punts", 4)]
LEAGUE_CHANCES = [("goals_1", "goals", 1), ("goals_2", "goals", 2), ("goals_3", "goals", 3), ("long_1", "long_goals", 1),
                  ("inside_1", "punts_inside_20", 1), ("inside_2", "punts_inside_20", 2)]
WHY_STEPS = {"K": ["start", "team_points", "opponent_points", "record"],
             "P": ["start", "team_points", "opponent_points", "team", "opponent", "record"]}


def at_least(number, average, tries):
    """Chance of reaching a number. Kicks per game vary less than the Poisson formula says, so this uses
    the binomial formula: a fixed number of tries, each with the same chance."""
    return betainc(number, tries - number + 1, np.clip(average / tries, 1e-6, 1 - 1e-6))


def fit_tries(actual, average, number):
    """The number of tries under which reaching the number, or one either side of it, matched past games best."""
    near = (number - 1, number, number + 1)
    reached = np.array([actual >= k for k in near])

    def loss(tries):
        chances = np.clip([at_least(k, average, tries) for k in near], 1e-6, 1 - 1e-6)
        return -np.where(reached, np.log(chances), np.log(1 - chances)).mean()
    return minimize_scalar(loss, bounds=(8, 300), method="bounded").x


def add_goals(table):
    return table.assign(goals=table.short_goals + table.long_goals)


class Kicking:
    """The chosen model for every stat, and the chances read off them."""

    def __init__(self, chosen=None):
        self.chosen = chosen or CHOSEN

    def fit(self, table):
        table = add_goals(table[table.league_punts.notna()])  # missing in the first week of data
        rows = {position: table[table.position == position] for position in ANSWERS}
        self.models = {stat: VERSIONS[self.chosen[stat]](stat).fit(rows[POSITION[stat]]) for stat in STATS}
        self.tries = {stat: fit_tries(rows[POSITION[stat]][stat], self.models[stat].predict(rows[POSITION[stat]]), number)
                      for _, stat, number in CHANCES}
        recent = table[table.season >= table.season.max() - 1]
        self.league = {name: (recent[recent.position == POSITION.get(stat, "K")][stat] >= number).mean()
                       for name, stat, number in LEAGUE_CHANCES}
        return self

    def predict(self, table):
        said = pd.DataFrame(index=table.index)
        for stat, model in self.models.items():
            who = table.position == POSITION[stat]
            said.loc[who, f"expected_{stat}"] = model.predict(table[who])
        for name, stat, number in CHANCES:
            said[name] = at_least(number, said[f"expected_{stat}"], self.tries[stat])
        for name, stat, _ in LEAGUE_CHANCES:
            said.loc[table.position == POSITION.get(stat, "K"), name] = self.league[name]
        # Yards are simply punts times the player's average so far, pulled toward the league's.
        said["expected_punt_yards"] = said.expected_punts * table.yards_rate
        return said

    def why(self, table):
        """Chance of three extra points (or four punts) on league average, then after each group of clues."""
        parts = [self.models[stat].why(table[table.position == POSITION[stat]])
                 .apply(lambda average: at_least(number, average, self.tries[stat])) for _, stat, number in CHANCES]
        return pd.concat(parts).loc[table.index]
