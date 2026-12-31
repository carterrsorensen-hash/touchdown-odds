"""How many solo tackles, sacks, interceptions and forced fumbles to expect from each defender.

One model per stat. Each has fit(table) and predict(table) -> average count, if he plays.
The counts are whole numbers of separate events, so the Poisson formula turns an average into chances.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from build_defender_features import ANSWERS
from config import PROCESSED
from models import running_totals

BIG_PLAYS = ["sacks", "interceptions", "forced_fumbles"]
MANY = 5  # solo tackles that make a busy game

# The "why" breakdown adds the clues in this order.
BETTING = ["team_points", "opponent_points"]
WHY = {
    "tackles": {"work": ["recent_snaps"], "role": ["outside"], "form": ["recent_tackles", "season_tackles"],
                "opponent": ["against_tackles"], "points": BETTING, "stadium": ["stadium_solo_share"],
                "experience": ["games_before"]},
    "sacks": {"work": ["recent_snaps"], "role": ["outside"],
              "form": ["recent_sacks", "season_sacks", "recent_qb_hits", "season_qb_hits"],
              "opponent": ["against_sacks"], "points": BETTING, "experience": ["games_before"]},
    "interceptions": {"work": ["recent_snaps"], "role": ["outside"],
                      "form": ["season_interceptions", "recent_passes_defended", "season_passes_defended"],
                      "opponent": ["against_interceptions"], "points": BETTING, "experience": ["games_before"]},
    "forced_fumbles": {"work": ["recent_snaps"], "role": ["outside"],
                       "form": ["season_forced_fumbles", "season_sacks", "season_tackles"],
                       "opponent": ["against_forced_fumbles"], "points": BETTING, "experience": ["games_before"]}}
WHY_STEPS = ["start", "work", "role", "form", "opponent", "points", "experience", "record"]

# Clues go in as log(1 + bend * clue), so their effect levels off. Sacks per game are too small for a plain
# log to bend, which made the best rushers' chances run high.
BEND = {"tackles": 1, "sacks": 5, "interceptions": 1, "forced_fumbles": 1}
CLUES = {stat: [clue for group in groups.values() for clue in group] for stat, groups in WHY.items()}


def load_defenders():
    """Finished games, which have answers."""
    table = pd.read_parquet(PROCESSED / "defender_features.parquet")
    return table[table.defense_snaps.notna()]


def count_loss(actual, average):
    """Poisson log loss per game: like log loss, but for counts. Lower is better."""
    actual, average = np.asarray(actual, float), np.asarray(average, float)
    return average - actual * np.log(average) + gammaln(actual + 1)


class WorkloadAverage:
    """Baseline: past average of defenders with the same position and similar recent playing time."""

    BINS = [-np.inf, 10, 20, 30, 40, 50, 60, np.inf]

    def __init__(self, stat):
        self.stat = stat

    def _group(self, table):
        snaps = pd.cut(table.recent_snaps, self.BINS, labels=False).fillna(-1).astype(int)
        return table.position + "_" + snaps.astype(str)

    def fit(self, table):
        counts = table.groupby(self._group(table))[self.stat].agg(["sum", "count"])
        self.overall = table[self.stat].mean()
        self.averages = (counts["sum"] + 20 * self.overall) / (counts["count"] + 20)
        return self

    def predict(self, table):
        return self._group(table).map(self.averages).fillna(self.overall).to_numpy()


class Counted:
    """Poisson regression, with separate weights for each position."""

    def __init__(self, stat):
        self.stat, self.clues = stat, CLUES[stat]

    def _model(self):
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             FunctionTransformer(lambda x: np.log1p(BEND[self.stat] * np.clip(x, 0, None))),
                             StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=3000))

    def fit(self, table):
        self.by_position = {position: self._model().fit(rows[self.clues], rows[self.stat])
                            for position, rows in table.groupby("position")}
        return self

    def predict(self, table):
        average = pd.Series(np.nan, index=table.index)
        for position, rows in table.groupby("position"):
            average[rows.index] = self.by_position[position].predict(rows[self.clues])
        return average.clip(lower=1e-4).to_numpy()

    def why(self, table):
        """The average for a typical player at his position, then after each group of clues."""
        parts = [running_totals(self.by_position[position], rows[self.clues], WHY[self.stat])
                 for position, rows in table.groupby("position")]
        return np.exp(pd.concat(parts)).loc[table.index]


class Trees(Counted):
    """Boosted trees: hundreds of small yes/no question charts, each fixing the last one's mistakes."""

    def _model(self):
        return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=150, max_leaf_nodes=8,
                                             min_samples_leaf=200, random_state=0)


class Nudged(Counted):
    """Counted, then nudged by whether the player has beaten his earlier predictions.

    A player with little record barely moves: the nudge is (trust + actual) / (trust + predicted).
    """

    TRUST = [2, 5, 10, 20, 50, 100, 200, 500, 2000]

    def _history(self, rows):
        """What each player did, and was predicted to do, before each game."""
        rows = rows.sort_values(["season", "week"], kind="stable")
        by_player = rows.groupby("player_id")
        rows["before"] = by_player.actual.cumsum() - rows.actual
        rows["predicted_before"] = by_player.average.cumsum() - rows.average
        return rows.sort_index()

    def _rows(self, table):
        return table[["player_id", "season", "week"]].assign(average=super().predict(table),
                                                             actual=table[self.stat].fillna(0))

    def _nudge(self, rows, trust):
        return (rows.average * (trust + rows.before) / (trust + rows.predicted_before)).to_numpy()

    def fit(self, table):
        super().fit(table)
        self.past = self._rows(table)
        rows = self._history(self.past.reset_index(drop=True))
        self.trust = min(self.TRUST, key=lambda t: count_loss(rows.actual, self._nudge(rows, t)).mean())
        return self

    def record(self, table):
        rows = self._history(pd.concat([self.past, self._rows(table)], ignore_index=True))
        return rows.iloc[len(self.past):].set_index(table.index)

    def predict(self, table):
        return self._nudge(self.record(table), self.trust)

    def why(self, table):
        return super().why(table).assign(record=self.predict(table))


# The first is the baseline to beat, the second the simplest model.
VERSIONS = {"workload average": WorkloadAverage, "poisson": Counted, "nudged": Nudged, "boosted trees": Trees}

# Use these for predictions. The nudge did not help forced fumbles by more than luck.
CHOSEN = {"tackles": "nudged", "sacks": "nudged", "interceptions": "nudged", "forced_fumbles": "poisson"}


def at_least(number, average, spread):
    """Chance of reaching a number. Counts vary around the average like the Poisson formula, or more
    widely when spread is low (the negative binomial formula)."""
    return nbinom.sf(number - 1, spread, spread / (spread + average))


def fit_spread(actual, average):
    """The spread under which past counts were most likely."""
    def loss(log_spread):
        spread = np.exp(log_spread)
        return -nbinom.logpmf(actual, spread, spread / (spread + average)).mean()
    return np.exp(minimize_scalar(loss, bounds=(0, 10), method="bounded").x)


class Defenders:
    """The chosen model for every stat, and the chances read off them."""

    def __init__(self, chosen=None):
        self.chosen = chosen or CHOSEN

    def fit(self, table):
        self.models = {stat: VERSIONS[self.chosen[stat]](stat).fit(table) for stat in ANSWERS}
        averages = self.averages(table)
        self.spread = fit_spread(table.tackles, averages.tackles)
        # Sacks bunch together: some games hold two or three. So the chance of any is lower than the average
        # suggests, and is fitted to what happened. Then the same for how many forced fumbles are extra
        # plays, since many come on sacks.
        def loss(total, happened):
            return -np.where(happened, np.log(-np.expm1(-total)), -total).mean()
        self.bunching = minimize(lambda w: loss(self._sack_plays(averages, w), table.sacks > 0), [0, 1],
                                 method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8}).x
        any_play = table[BIG_PLAYS].sum(axis=1) > 0
        self.extra = minimize_scalar(lambda extra: loss(self._big_plays(averages, extra), any_play),
                                     bounds=(0, 1), method="bounded").x
        return self

    def averages(self, table):
        return pd.DataFrame({stat: model.predict(table) for stat, model in self.models.items()}, index=table.index)

    @staticmethod
    def _sack_plays(averages, bunching):
        size, power = bunching
        return np.exp(size) * averages.sacks ** power

    def _big_plays(self, averages, extra):
        return self._sack_plays(averages, self.bunching) + averages.interceptions + extra * averages.forced_fumbles

    def predict(self, table):
        averages = self.averages(table)
        return averages.add_prefix("expected_").assign(
            tackles_5=at_least(MANY, averages.tackles, self.spread),
            sacks_1=1 - np.exp(-self._sack_plays(averages, self.bunching)),
            interceptions_1=1 - np.exp(-averages.interceptions),
            forced_fumbles_1=1 - np.exp(-averages.forced_fumbles),
            big_play=1 - np.exp(-self._big_plays(averages, self.extra)))

    def why(self, table):
        """Chance of a big play for a typical player at his position, then after each group of clues."""
        steps = {stat: self.models[stat].why(table) for stat in BIG_PLAYS}
        totals = pd.DataFrame(index=table.index)
        for step in WHY_STEPS:
            now = pd.DataFrame({stat: steps[stat][step if step in steps[stat] else "experience"] for stat in BIG_PLAYS})
            totals[step] = 1 - np.exp(-self._big_plays(now, self.extra))
        records = [self.models[stat].record(table) for stat in BIG_PLAYS if hasattr(self.models[stat], "record")]
        return totals.assign(made_before=sum(r.before for r in records),
                             predicted_before=sum(r.predicted_before for r in records))
