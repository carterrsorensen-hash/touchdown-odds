"""Expected rushing and receiving touchdowns. Each has fit(table) and predict(table) -> average count.

The tables need a `tds` column: load_counts() adds it to the touchdown features.
"""
import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from config import PROCESSED
from models import NUMERIC, TouchdownModel, WorkloadRate


def load_counts():
    games = pd.read_parquet(PROCESSED / "player_games.parquet")
    games["tds"] = games.rushing_tds + games.receiving_tds
    table = pd.read_parquet(PROCESSED / "features.parquet")
    return table.merge(games[["game_id", "player_id", "tds"]], on=["game_id", "player_id"],
                       validate="one_to_one")


class PositionAverage:
    """Baseline: everyone gets the past average of his position."""

    def fit(self, table):
        self.averages = table.groupby("position").tds.mean()
        return self

    def predict(self, table):
        return table.position.map(self.averages).to_numpy()


class WorkloadAverage(WorkloadRate):
    """Baseline: past average of players with the same position and similar recent workload."""

    def fit(self, table):
        return super().fit(table.assign(scored=table.tds))


class Converted:
    """The touchdown model's odds, turned into an average with the Poisson formula. Nothing new is learned."""

    def fit(self, table):
        self.model = TouchdownModel().fit(table)
        return self

    def predict(self, table):
        return -np.log(1 - self.model.predict(table))


class Counted:
    """Poisson regression on the number of touchdowns, with the touchdown model's clues."""

    def fit(self, table):
        self.by_position = {
            position: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                    FunctionTransformer(np.sqrt), StandardScaler(),
                                    PoissonRegressor(alpha=1e-4, max_iter=2000)).fit(rows[NUMERIC], rows.tds)
            for position, rows in table.groupby("position")}
        return self

    def predict(self, table):
        average = pd.Series(np.nan, index=table.index)
        for position, rows in table.groupby("position"):
            average[rows.index] = self.by_position[position].predict(rows[NUMERIC])
        return average.to_numpy()


class Shrunk:
    """Another version, then nudged by whether the player has beaten his earlier predictions.

    A player with few games barely moves: the nudge is (trust + scored) / (trust + predicted).
    """

    base = Counted
    TRUST = [2, 5, 10, 20, 50, 100, 1000]

    def _history(self, table):
        """Each game's prediction, and the player's touchdowns scored and predicted before it."""
        rows = table.assign(average=self.model.predict(table), tds=table.tds.fillna(0))
        rows = rows.sort_values(["season", "week"], kind="stable")
        by_player = rows.groupby("player_id")
        # Subtracting the current game leaves earlier games only.
        rows["scored_before"] = by_player.tds.cumsum() - rows.tds
        rows["predicted_before"] = by_player.average.cumsum() - rows.average
        return rows.sort_index()

    def _nudge(self, rows, trust):
        return (rows.average * (trust + rows.scored_before) / (trust + rows.predicted_before)).to_numpy()

    def fit(self, table):
        self.model = self.base().fit(table)
        self.past = table.reset_index(drop=True)
        rows = self._history(self.past)
        self.trust = min(self.TRUST, key=lambda t: count_loss(rows.tds, self._nudge(rows, t)).mean())
        return self

    def record(self, table):
        """Touchdowns each player scored, and was predicted to score, before these games."""
        rows = self._history(pd.concat([self.past, table], ignore_index=True))
        return rows.iloc[len(self.past):].set_index(table.index)

    def predict(self, table):
        return self._nudge(self.record(table), self.trust)


class ShrunkOdds(Shrunk):
    """Converted, with the same nudge. This is the version in use."""

    base = Converted

    def odds(self, table):
        """Chance of at least one touchdown."""
        return 1 - np.exp(-self.predict(table))

    def why(self, table):
        """The touchdown model's breakdown, then the odds after the nudge."""
        return self.model.model.why(table).assign(why_record=self.odds(table))


class Shared(Counted):
    """The team's expected touchdowns, split among its players in proportion to Counted."""

    def fit(self, table):
        super().fit(table)
        teams = table.groupby(["game_id", "team"]).agg(tds=("tds", "sum"), points=("team_points", "first"))
        self.team = PoissonRegressor(alpha=0).fit(np.log(teams[["points"]].to_numpy()), teams.tds)
        return self

    def predict(self, table):
        average = pd.Series(super().predict(table), index=table.index)
        total = average.groupby([table.game_id, table.team]).transform("sum")
        return (self.team.predict(np.log(table[["team_points"]].to_numpy())) * average / total).to_numpy()


def count_loss(actual, average):
    """Poisson log loss per game: like log loss, but for counts. Lower is better."""
    actual, average = np.asarray(actual, float), np.asarray(average, float)
    return average - actual * np.log(average) + gammaln(actual + 1)


BASELINES = {"position average": PositionAverage, "workload average": WorkloadAverage}
VERSIONS = {"converted odds": Converted, "poisson regression": Counted, "with shrinkage": Shrunk,
            "converted, with shrinkage": ShrunkOdds, "team shares": Shared}
