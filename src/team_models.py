"""Win and points models for teams.

ThisWeek needs betting lines. LaterRounds uses team strength, for matchups that have no lines yet.
Both give the home team's chance of winning and each side's expected points.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from config import MOVED_TEAMS, RAW

FIRST_GAME_SEASON = 2006  # lines and scores go back further than the player data
SEASON_GAP = 30  # weeks from one season's week 1 to the next, so the offseason counts as time passing
MEMORY = 60  # weeks of games a strength rating can use
SOURCES = {"lines": (["home_line", "away_line"], 6), "scores": (["home_score", "away_score"], 12)}
STRENGTH = [f"{side}_{source}_strength" for source in SOURCES for side in ("home", "away")]


def load_games():
    games = pd.read_csv(RAW / "games.csv")
    games = games[games.season >= FIRST_GAME_SEASON].copy()
    teams = {**MOVED_TEAMS, "STL": "LA"}
    games[["home_team", "away_team"]] = games[["home_team", "away_team"]].replace(teams)
    games["home_field"] = (games.location == "Home").astype(float)
    games["home_line"] = (games.total_line + games.spread_line) / 2
    games["away_line"] = (games.total_line - games.spread_line) / 2
    games["time"] = (games.season - FIRST_GAME_SEASON) * SEASON_GAP + games.week
    return games.reset_index(drop=True)


class Strength:
    """Each team's attack and defense in points, from the games up to a given time.

    Weighted ridge regression: points = attack + opponent's defense + home field + average.
    A game's weight halves every `half_life` weeks.
    """

    def __init__(self, games, columns, half_life, until):
        past = games[(games.time <= until) & (games.time > until - MEMORY)].dropna(subset=columns)
        self.teams = {team: i for i, team in enumerate(sorted(set(games.home_team) | set(games.away_team)))}
        self.enough = len(past) >= 150
        if not self.enough:
            return
        design = np.vstack([self._rows(past.home_team, past.away_team, past.home_field),
                            self._rows(past.away_team, past.home_team, 0)])
        points = past[columns].to_numpy(float).T.ravel()
        weight = np.tile(0.5 ** ((until - past.time.to_numpy()) / half_life), 2)[:, None]
        penalty = np.eye(design.shape[1])
        penalty[-2:, -2:] *= 0.001  # home field and the average are not pulled toward zero
        self.values = np.linalg.solve((design * weight).T @ design + penalty, (design * weight).T @ points)

    def _rows(self, attack, defense, home_field):
        rows, count = np.arange(len(attack)), len(self.teams)
        design = np.zeros((len(attack), 2 * count + 2))
        design[rows, attack.map(self.teams)] = 1
        design[rows, count + defense.map(self.teams).to_numpy()] = 1
        design[:, -2], design[:, -1] = home_field, 1
        return design

    def points(self, matchups):
        """Expected points for the home and away sides of any matchups."""
        if not self.enough:
            return np.full((len(matchups), 2), np.nan)
        return np.column_stack([
            self._rows(matchups.home_team, matchups.away_team, matchups.home_field) @ self.values,
            self._rows(matchups.away_team, matchups.home_team, 0) @ self.values])


def add_strength(matchups, games, weeks_ahead=1):
    """Add strength clues using only games played at least `weeks_ahead` weeks earlier."""
    matchups = matchups.copy()
    for source, (columns, half_life) in SOURCES.items():
        names = [f"{side}_{source}_strength" for side in ("home", "away")]
        for time, rows in matchups.groupby("time"):
            rating = Strength(games, columns, half_life, time - weeks_ahead)
            matchups.loc[rows.index, names] = rating.points(rows)
    return matchups


class TeamModel:
    """Logistic regression for the winner, linear regression for the points."""

    def edges(self, games):
        """Each clue as home minus away, for the winner."""
        table = games[self.features].to_numpy(float)
        return table[:, ::2] - table[:, 1::2]

    def sides(self, games):
        """One row per team, home teams first, for the points."""
        table = games[self.features].to_numpy(float)
        return np.vstack([table[:, ::2], table[:, 1::2]])

    def fit(self, games):
        games = games.dropna(subset=[*self.features, "home_score"])
        self.winner = LogisticRegression().fit(self.edges(games), games.home_score > games.away_score)
        self.scoring = LinearRegression().fit(
            self.sides(games), np.r_[games.home_score, games.away_score])
        return self

    def home_win(self, games):
        return self.winner.predict_proba(self.edges(games))[:, 1]

    def points(self, games):
        """Expected home and away points."""
        return self.scoring.predict(self.sides(games)).reshape(2, -1).T


class ThisWeek(TeamModel):
    """Betting lines only. Strength, rest and boosted trees added nothing on 2021-2024."""

    features = ["home_line", "away_line"]


class LaterRounds(TeamModel):
    """Team strength from recent lines and scores, for games without lines."""

    features = STRENGTH


class ScoresOnly(TeamModel):
    """Baseline: team strength from scores, with no betting lines."""

    features = STRENGTH[2:]


class HomeRate:
    """Baseline: every home team gets the past home win rate."""

    def fit(self, games):
        games = games.dropna(subset=["home_score"])
        self.rate = (games.home_score > games.away_score).mean()
        self.average = games[["home_score", "away_score"]].mean().to_numpy()
        return self

    def home_win(self, games):
        return np.full(len(games), self.rate)

    def points(self, games):
        return np.tile(self.average, (len(games), 1))


MODELS = {"home win rate": HomeRate, "scores only": ScoresOnly,
          "later rounds": LaterRounds, "this week": ThisWeek}
