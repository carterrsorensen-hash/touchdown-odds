"""Passing touchdown models. predict() returns the chance of 0, 1, 2 and 3+ passing touchdowns."""
import numpy as np
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from models import running_totals

OUTCOMES = ["0", "1", "2", "3+"]
# Four clues scored as well as all nine in qb_features.parquet, so the simpler set is used.
CLUES = ["team_points", "season_passing_tds", "recent_attempts", "defense_passing_tds"]


def count_chances(average):
    """Turn an expected number of touchdowns into the chance of 0, 1, 2 and 3+."""
    exact = np.column_stack([poisson.pmf(k, average) for k in range(3)])
    return np.column_stack([exact, 1 - exact.sum(axis=1)])


class PassingModel:
    """Poisson regression: learns each quarterback's expected number of passing touchdowns.

    The model in use. It tied with BettingLines on 2025-2026, so keep comparing the two.
    """

    features = CLUES

    def fit(self, table):
        self.pipeline = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), FunctionTransformer(np.sqrt),
            StandardScaler(), PoissonRegressor(alpha=0.01, max_iter=2000))
        self.pipeline.fit(table[self.features], table.passing_tds)
        return self

    def expected(self, table):
        return self.pipeline.predict(table[self.features])

    def predict(self, table):
        return count_chances(self.expected(table))

    def why(self, table):
        """Expected touchdowns for a typical quarterback, then after each clue."""
        totals = running_totals(self.pipeline, table[self.features],
                                {clue: [clue] for clue in self.features})
        return np.exp(totals).add_prefix("why_pass_")


class LeagueAverage:
    """Baseline: every quarterback gets the past league average."""

    def fit(self, table):
        self.average = table.passing_tds.mean()
        return self

    def expected(self, table):
        return np.full(len(table), self.average)

    def predict(self, table):
        return count_chances(self.expected(table))


class RecentForm(PassingModel):
    """Baseline: only his touchdowns per start over his last 16 starts."""

    features = ["season_passing_tds"]


class BettingLines(PassingModel):
    """Baseline: only the points the betting lines expect from his team."""

    features = ["team_points"]


MODELS = {"league average": LeagueAverage, "recent form": RecentForm,
          "betting lines": BettingLines, "passing model": PassingModel}

# Use this one for predictions.
CHOSEN_MODEL = PassingModel
