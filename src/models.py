"""Touchdown models. Each has fit(table) and predict(table) -> probability of scoring."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from build_features import FEATURES

NUMERIC = [f for f in FEATURES if f != "position"]


class PositionRate:
    """Baseline: everyone gets the past scoring rate of his position."""

    def fit(self, table):
        self.rates = table.groupby("position").scored.mean()
        return self

    def predict(self, table):
        return table.position.map(self.rates).to_numpy()


class WorkloadRate:
    """Baseline: past scoring rate of players with the same position and similar recent workload."""

    BINS = [-np.inf, 1, 3, 5, 8, 12, 16, np.inf]

    def _group(self, table):
        workload = table.recent_carries + table.recent_targets
        bins = pd.cut(workload, self.BINS, right=False, labels=False).fillna(-1)
        return table.position + "_" + bins.astype(int).astype(str)

    def fit(self, table):
        group = self._group(table)
        counts = table.scored.groupby(group).agg(["sum", "count"])
        self.overall = table.scored.mean()
        # Pull small groups toward the overall rate (as if each had 20 extra average players).
        self.rates = (counts["sum"] + 20 * self.overall) / (counts["count"] + 20)
        return self

    def predict(self, table):
        return self._group(table).map(self.rates).fillna(self.overall).to_numpy()


class TouchdownModel:
    """Logistic regression with separate weights for each position.

    Square roots let effects level off: going from 2 to 4 carries matters more than 20 to 22.
    """

    def _pipeline(self):
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             FunctionTransformer(np.sqrt), StandardScaler(),
                             LogisticRegression(max_iter=2000))

    def fit(self, table):
        self.by_position = {position: self._pipeline().fit(rows[NUMERIC], rows.scored)
                            for position, rows in table.groupby("position")}
        return self

    def predict(self, table):
        odds = pd.Series(np.nan, index=table.index)
        for position, rows in table.groupby("position"):
            odds[rows.index] = self.by_position[position].predict_proba(rows[NUMERIC])[:, 1]
        return odds.to_numpy()


MODELS = {"position rate": PositionRate, "workload rate": WorkloadRate,
          "touchdown model": TouchdownModel}
