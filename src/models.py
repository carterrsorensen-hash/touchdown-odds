"""Touchdown models. Each has fit(table) and predict(table) -> probability of scoring."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from build_features import FEATURES

NUMERIC = [f for f in FEATURES if f != "position"]

# The "why" breakdown adds the clues in this order.
WHY = {"workload": ["recent_carries", "recent_targets", "recent_snaps", "projected_carries",
                    "projected_targets"],
       "team_points": ["team_points"], "recent_tds": ["recent_tds"],
       "goal_line": ["recent_goal_line"], "defense": ["defense_tds"],
       "experience": ["games_before"]}


def running_totals(pipeline, table, groups):
    """The model's sum for a typical player, then after adding each group of clues.

    A clue's push is its weight times its scaled value, so a typical player's pushes are zero.
    """
    names = [name.removeprefix("missingindicator_")
             for name in pipeline[0].get_feature_names_out()]
    pushes = pd.DataFrame(pipeline[:-1].transform(table) * pipeline[-1].coef_.ravel(),
                          index=table.index).T.groupby(names).sum().T
    totals = pd.DataFrame({"start": np.ravel(pipeline[-1].intercept_)[0]}, index=table.index)
    for name, clues in groups.items():
        totals[name] = totals.iloc[:, -1] + pushes[clues].sum(axis=1)
    return totals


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

    def why(self, table):
        """Odds for a typical player at his position, then after each group of clues."""
        parts = [running_totals(self.by_position[position], rows[NUMERIC], WHY)
                 for position, rows in table.groupby("position")]
        return (1 / (1 + np.exp(-pd.concat(parts)))).loc[table.index].add_prefix("why_")


MODELS = {"position rate": PositionRate, "workload rate": WorkloadRate,
          "touchdown model": TouchdownModel}
