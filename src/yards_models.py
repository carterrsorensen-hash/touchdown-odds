"""Chances of reaching each yardage line, and of throwing interceptions.

Each model has fit(table) and predict(table) -> one column of chances per line. The tables need the
answers as columns: load_runners() and load_passers() add them.

Two ways to get a chance are compared. Direct learns "did he reach 100, yes or no" for each line.
Spread learns his expected yards, then how widely results land around it, and reads every line
off that one curve.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaincc
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor, TweedieRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from config import PROCESSED
from models import running_totals

# The two yardage lines count rushing or receiving yards alone. The combined line counts
# only if neither reached 100.
RUNNER_LINES = ["yards_100", "yards_200", "combined_150"]
PASSER_LINES = ["pass_300", "pass_350", "pass_425"]
INTERCEPTION_LINES = ["int_1", "int_2"]

SHARED = ["recent_snaps", "games_before", "team_points", "opponent_points"]
CLUES = {
    "rushing": ["projected_carries", "recent_carries", "recent_rushing_yards", "season_rushing_yards",
                "defense_rushing_yards", *SHARED],
    "receiving": ["projected_targets", "recent_targets", "recent_receiving_yards", "season_receiving_yards",
                  "recent_air_yards", "defense_receiving_yards", *SHARED],
    "passing": ["season_yards", "recent_yards", "season_attempts", "recent_attempts", "defense_yards",
                "starts_before", "team_points", "opponent_points"],
    "interceptions": ["season_interceptions", "season_attempts", "defense_interceptions",
                      "team_points", "opponent_points"]}

# The "why" breakdown adds the clues in this order.
WHY = {
    "rushing": {"work": ["projected_carries", "recent_carries", "recent_snaps"],
                "form": ["recent_rushing_yards", "season_rushing_yards"], "points": ["team_points", "opponent_points"],
                "defense": ["defense_rushing_yards"], "experience": ["games_before"]},
    "receiving": {"work": ["projected_targets", "recent_targets", "recent_snaps"],
                  "form": ["recent_receiving_yards", "season_receiving_yards", "recent_air_yards"],
                  "points": ["team_points", "opponent_points"], "defense": ["defense_receiving_yards"],
                  "experience": ["games_before"]},
    "passing": {"form": ["season_yards", "recent_yards"], "work": ["season_attempts", "recent_attempts"],
                "points": ["team_points", "opponent_points"], "defense": ["defense_yards"],
                "experience": ["starts_before"]}}


def add_lines(rows):
    """Which lines were reached. Missing until the game is played."""
    if "passing_yards" in rows:
        for line in (300, 350, 425):
            rows[f"pass_{line}"] = (rows.passing_yards >= line).astype(int)
        for number in (1, 2):
            rows[f"int_{number}"] = (rows.interceptions >= number).astype(int)
        return rows
    best = rows[["rushing_yards", "receiving_yards"]].max(axis=1)
    rows["yards_100"], rows["yards_200"] = (best >= 100).astype(int), (best >= 200).astype(int)
    rows["combined_150"] = ((rows.rushing_yards + rows.receiving_yards >= 150) & (best < 100)).astype(int)
    return rows


def load_runners():
    games = pd.read_parquet(PROCESSED / "player_games.parquet",
                            columns=["game_id", "player_id", "rushing_yards", "receiving_yards"])
    table = pd.read_parquet(PROCESSED / "features.parquet")
    return add_lines(table.merge(games, on=["game_id", "player_id"], validate="one_to_one"))


def load_passers():
    table = pd.read_parquet(PROCESSED / "qb_features.parquet")
    return add_lines(table[table.passing_yards.notna()].assign(position="QB"))


def prepare():
    """Logs, because the clues work by multiplying: twice the carries, about twice the yards."""
    return [SimpleImputer(strategy="median", add_indicator=True),
            FunctionTransformer(lambda x: np.log1p(np.clip(x, 0, None))), StandardScaler()]


class LineRate:
    """Baseline: how often players with the same position and similar recent yards reached each line."""

    BINS = [-np.inf, 10, 20, 30, 40, 50, 60, 70, 80, 100, np.inf]
    lines = RUNNER_LINES

    def _group(self, table):
        recent = table[["recent_rushing_yards", "recent_receiving_yards"]].max(axis=1)
        return table.position + "_" + pd.cut(recent, self.BINS, labels=False).fillna(-1).astype(int).astype(str)

    def fit(self, table):
        counts = table.groupby(self._group(table))[self.lines].agg(["sum", "count"])
        self.overall = table[self.lines].mean()
        # Small groups are pulled toward the overall rate, as if each had 20 extra average players.
        self.rates = pd.DataFrame({line: (counts[line]["sum"] + 20 * self.overall[line])
                                   / (counts[line]["count"] + 20) for line in self.lines})
        return self

    def predict(self, table):
        rates = self.rates.reindex(self._group(table)).fillna(self.overall)
        return rates.set_index(table.index)


class PasserRate(LineRate):
    """Baseline: every quarterback gets the past league rate."""

    lines = PASSER_LINES

    def _group(self, table):
        return table.position


class InterceptionRate(PasserRate):
    lines = INTERCEPTION_LINES


class Direct:
    """One logistic regression per line and position."""

    lines = RUNNER_LINES
    clues = list(dict.fromkeys(CLUES["rushing"] + CLUES["receiving"]))
    FEW = 5  # with fewer past cases than this, use the plain rate

    def fit(self, table):
        self.models = {}
        for (position, rows) in table.groupby("position"):
            for line in self.lines:
                enough = rows[line].sum() >= self.FEW
                self.models[position, line] = (
                    make_pipeline(*prepare(), LogisticRegression(max_iter=3000)).fit(rows[self.clues], rows[line])
                    if enough else (rows[line].sum() + 0.5) / (len(rows) + 1))
        return self

    def predict(self, table):
        chances = pd.DataFrame(np.nan, index=table.index, columns=self.lines)
        for position, rows in table.groupby("position"):
            for line in self.lines:
                model = self.models[position, line]
                chances.loc[rows.index, line] = (model if isinstance(model, float) else
                                                 model.predict_proba(rows[self.clues])[:, 1])
        return chances


class DirectPassing(Direct):
    lines, clues = PASSER_LINES, CLUES["passing"]

    def why(self, table):
        """Chance of 300 for a typical quarterback, then after each group of clues."""
        totals = running_totals(self.models["QB", "pass_300"], table[self.clues], WHY["passing"])
        return 1 / (1 + np.exp(-totals))


class DirectLines(Direct):
    """Baseline: the same regression, given only the betting lines."""

    lines, clues = PASSER_LINES, ["team_points", "opponent_points"]


class YardsCurve:
    """Expected yards of one kind, and the chance of reaching any number of them.

    Step 1, a regression for expected yards. Tweedie suits totals that are often zero and
    sometimes huge. Step 2, a gamma curve around it, whose width depends on the expected yards.
    """

    EDGES = {"passing": [150, 200, 250, 300, 350, 425]}
    TRUST = [100, 300, 1000, 3000, 10000]

    def __init__(self, kind, nudged):
        self.kind, self.answer, self.nudged = kind, f"{kind}_yards", nudged
        self.edges = self.EDGES.get(kind, [50, 75, 100, 125, 150, 200])

    def _shape(self, average, weights):
        """The curve's mean and shape (a higher shape is a narrower curve)."""
        logs = np.log(average)
        return np.exp(weights[0] + weights[1] * logs), np.exp(weights[2] + weights[3] * logs)

    def _reach(self, average, weights, yards):
        mean, shape = self._shape(average, weights)
        return gammaincc(shape, shape * (yards - 0.5) / mean)  # yards are whole numbers

    def _fit_curve(self, average, actual):
        """Find the width under which the past results were most likely.

        Only the ranges between the edges are scored, so the fit cares about big games.
        """
        order = np.argsort(average, kind="stable")
        parts = np.array_split(order, min(300, len(order)))
        middle = np.array([average[p].mean() for p in parts])
        counts = np.array([np.histogram(actual[p], [-np.inf, *self.edges, np.inf])[0] for p in parts])

        def loss(weights):
            reach = np.column_stack([np.ones(len(middle)),
                                     *(self._reach(middle, weights, e) for e in self.edges), np.zeros(len(middle))])
            return -(counts * np.log(np.clip(-np.diff(reach), 1e-12, 1))).sum() / counts.sum()

        best = minimize(loss, [0, 1, 0, 0.3], method="Nelder-Mead", options={"maxiter": 2000, "fatol": 1e-9, "xatol": 1e-5})
        return best.x, best.fun

    def _history(self, rows):
        """Yards each player gained, and was predicted to gain, before each game."""
        rows = rows.sort_values(["season", "week"], kind="stable")
        by_player = rows.groupby("player_id")
        rows["before"] = by_player.actual.cumsum() - rows.actual
        rows["predicted_before"] = by_player.average.cumsum() - rows.average
        return rows.sort_index()

    def _rows(self, table):
        average = np.clip(self.model.predict(table[CLUES[self.kind]]), 0.01, None)
        actual = table[self.answer].fillna(0) if self.answer in table else 0
        return table[["player_id", "season", "week"]].assign(average=average, actual=actual)

    def _nudge(self, rows, trust):
        return (rows.average * (trust + rows.before.clip(0)) / (trust + rows.predicted_before)).to_numpy()

    def fit(self, table):
        actual = table[self.answer]
        self.model = make_pipeline(*prepare(), TweedieRegressor(power=1.5, link="log", alpha=0.01, max_iter=3000))
        self.model.fit(table[CLUES[self.kind]], actual.clip(0))
        self.past = self._rows(table)
        if not self.nudged:
            self.trust, self.weights = None, self._fit_curve(self.past.average.to_numpy(), actual.to_numpy())[0]
            return self
        rows, tried = self._history(self.past.reset_index(drop=True)), {}
        for trust in self.TRUST:
            tried[trust] = self._fit_curve(self._nudge(rows, trust), actual.to_numpy())
        self.trust = min(tried, key=lambda t: tried[t][1])
        self.weights = tried[self.trust][0]
        return self

    def record(self, table):
        """Yards each player gained, and was predicted to gain, before these games."""
        rows = self._history(pd.concat([self.past, self._rows(table)], ignore_index=True))
        return rows.iloc[len(self.past):].set_index(table.index)

    def average(self, table):
        """The regression's expected yards, after the nudge if there is one."""
        return self._nudge(self.record(table), self.trust) if self.nudged else self._rows(table).average.to_numpy()

    def why(self, table):
        """The regression's expected yards for a typical player, then after each group of clues and the nudge."""
        record = self.record(table)
        totals = np.exp(running_totals(self.model, table[CLUES[self.kind]], WHY[self.kind]))
        return totals.assign(record=self._nudge(record, self.trust)), record

    def expected(self, average):
        """Expected yards to show. On 2021-2024 the regression ran high above about 60 yards, where the
        curve was right, and the curve ran high below that, where the regression was right."""
        return np.minimum(average, self._shape(average, self.weights)[0])

    def reach(self, table, yards):
        average = self.average(table)
        return np.column_stack([self._reach(average, self.weights, y) for y in yards])


class Spread:
    """Reads the runner lines off a rushing curve and a receiving curve."""

    nudged = False
    # Quarterbacks, receivers and tight ends share one rushing curve. Alone, the last two almost
    # never run, and their curves gave a tight end who does (Taysom Hill) a 100% chance of 100 yards.
    CURVES = {"QB": ["other rushing"], "RB": ["RB rushing", "RB receiving"],
              "WR": ["other rushing", "WR receiving"], "TE": ["other rushing", "TE receiving"]}
    STEP = 5  # yards, for adding the two curves together

    def fit(self, table):
        self.curves = {name: YardsCurve(name.split()[1], self.nudged).fit(
            table[table.position.map(self.CURVES).map(lambda used: name in used)])
            for name in sorted({name for used in self.CURVES.values() for name in used})}
        return self

    def _combined(self, rushing, receiving):
        """Chance of 150 together with neither at 100: go through each slice of rushing yards from 50 to 100.

        Treats the two as independent.
        """
        edges, chance = np.arange(50, 101, self.STEP), 0
        rush = [self._at(rushing, e) for e in edges]
        for i, start in enumerate(edges[:-1]):
            needed = 150 - (start + self.STEP / 2)
            chance = chance + (rush[i] - rush[i + 1]) * (self._at(receiving, needed) - self._at(receiving, 100))
        return chance

    @staticmethod
    def _at(curve, yards):
        average, model = curve
        return model._reach(average, model.weights, yards)

    def predict(self, table):
        parts = []
        for position, rows in table.groupby("position"):
            curves = {name: (self.curves[name].average(rows), self.curves[name])
                      for name in self.CURVES[position]}
            miss = {line: np.prod([1 - self._at(c, line) for c in curves.values()], axis=0) for line in (100, 200)}
            both = self._combined(*curves.values()) if len(curves) == 2 else np.zeros(len(rows))
            parts.append(pd.DataFrame({"yards_100": 1 - miss[100], "yards_200": 1 - miss[200],
                                       "combined_150": both}, index=rows.index))
        return pd.concat(parts).loc[table.index]


class NudgedSpread(Spread):
    """Spread, with each player's expected yards nudged by whether he has beaten his predictions."""

    nudged = True

    def why(self, table):
        """Chance of 100 for a typical player, then after each clue, with details of his main kind of yards."""
        parts = []
        for position, rows in table.groupby("position"):
            miss, details = 1, []
            for name in self.CURVES[position]:
                curve = self.curves[name]
                steps, record = curve.why(rows)
                miss = miss * (1 - steps.apply(lambda average: curve._reach(average, curve.weights, 100)))
                details.append(pd.DataFrame({
                    "kind": curve.kind, "expected": curve.expected(steps.record),
                    "recent": rows[f"recent_{curve.kind}_yards"], "allowed": rows[f"defense_{curve.kind}_yards"],
                    "gained_before": record.before, "predicted_before": record.predicted_before}))
            main = details[0]
            for other in details[1:]:
                main = main.where(main.expected >= other.expected, other)
            parts.append((1 - miss).join(main))
        return pd.concat(parts).loc[table.index]


class PassingSpread:
    nudged = False

    def fit(self, table):
        self.curve = YardsCurve("passing", self.nudged).fit(table)
        return self

    def predict(self, table):
        return pd.DataFrame(self.curve.reach(table, [300, 350, 425]), index=table.index, columns=PASSER_LINES)


class NudgedPassing(PassingSpread):
    nudged = True


class Interceptions:
    """Poisson regression for the average number thrown, like the passing touchdowns model."""

    clues = CLUES["interceptions"]

    def fit(self, table):
        self.model = make_pipeline(*prepare(), PoissonRegressor(alpha=0.01, max_iter=2000))
        self.model.fit(table[self.clues], table.interceptions)
        return self

    def expected(self, table):
        return self.model.predict(table[self.clues])

    def predict(self, table):
        average = self.expected(table)
        return pd.DataFrame({"int_1": poisson.sf(0, average), "int_2": poisson.sf(1, average)}, index=table.index)


class InterceptionLines(Interceptions):
    """The same, given only the betting lines."""

    clues = ["team_points", "opponent_points"]


class InterceptionRecord(InterceptionLines):
    """The betting-lines version, nudged by whether he has thrown more than predicted in his career."""

    TRUST = [5, 10, 20, 50, 100]

    def _history(self, rows):
        rows = rows.sort_values(["season", "week"], kind="stable")
        by_player = rows.groupby("player_id")
        rows["before"] = by_player.actual.cumsum() - rows.actual
        rows["predicted_before"] = by_player.average.cumsum() - rows.average
        return rows.sort_index()

    def _rows(self, table):
        return table[["player_id", "season", "week"]].assign(
            average=self.model.predict(table[self.clues]), actual=table.interceptions.fillna(0))

    def _nudge(self, rows, trust):
        return (rows.average * (trust + rows.before) / (trust + rows.predicted_before)).to_numpy()

    def fit(self, table):
        super().fit(table)
        self.past = self._rows(table)
        rows = self._history(self.past.reset_index(drop=True))
        self.trust = min(self.TRUST, key=lambda t: -poisson.logpmf(rows.actual, self._nudge(rows, t)).mean())
        return self

    def expected(self, table):
        both = self._history(pd.concat([self.past, self._rows(table)], ignore_index=True))
        return self._nudge(both.iloc[len(self.past):], self.trust)


# The first entry of each is the baseline to beat, the second the simplest model.
VERSIONS = {
    "runners": {"recent yards table": LineRate, "direct": Direct, "spread": Spread, "nudged spread": NudgedSpread},
    "passers": {"league rate": PasserRate, "direct": DirectPassing, "betting lines only": DirectLines,
                "spread": PassingSpread, "nudged spread": NudgedPassing},
    "interceptions": {"league rate": InterceptionRate, "betting lines only": InterceptionLines,
                      "all clues": Interceptions, "career record": InterceptionRecord}}

# Use these for predictions. Nothing tested beat the league rate for interceptions by more than luck.
CHOSEN = {"runners": "nudged spread", "passers": "direct", "interceptions": "league rate"}
