"""The NFL's playoff seeding rules: who gets in, and in what order.

Tiebreakers follow the league's list down to strength of schedule. The ones after that use points and
touchdowns, and are replaced by a coin toss.
"""
import numpy as np

CONFERENCES = {
    "AFC": {"East": ["BUF", "MIA", "NE", "NYJ"], "North": ["BAL", "CIN", "CLE", "PIT"],
            "South": ["HOU", "IND", "JAX", "TEN"], "West": ["DEN", "KC", "LAC", "LV"]},
    "NFC": {"East": ["DAL", "NYG", "PHI", "WAS"], "North": ["CHI", "DET", "GB", "MIN"],
            "South": ["ATL", "CAR", "NO", "TB"], "West": ["ARI", "LA", "SEA", "SF"]}}
DIVISIONS = [clubs for divisions in CONFERENCES.values() for clubs in divisions.values()]
TEAMS = [club for clubs in DIVISIONS for club in clubs]  # 4 clubs to a division, 16 to a conference
INDEX = {club: i for i, club in enumerate(TEAMS)}
CLUBS = range(len(TEAMS))
DIVISION = [i // 4 for i in CLUBS]
CONFERENCE = [i // 16 for i in CLUBS]
SAME_DIVISION = np.equal.outer(DIVISION, DIVISION)
SAME_CONFERENCE = np.equal.outer(CONFERENCE, CONFERENCE)


def share(won, played):
    return np.divide(won, played, out=np.zeros(np.shape(won), float), where=np.asarray(played) > 0).round(9)


class Season:
    """One finished (or simulated) regular season.

    won[i, j] is how often club i beat club j, with a tie as half; played[i, j] is how often they met.
    """

    def __init__(self, won, played, rng):
        record = share(won.sum(1), played.sum(1))
        self.record = record.tolist()
        self.division = share((won * SAME_DIVISION).sum(1), (played * SAME_DIVISION).sum(1)).tolist()
        self.conference = share((won * SAME_CONFERENCE).sum(1), (played * SAME_CONFERENCE).sum(1)).tolist()
        self.victory = share(won @ record, won.sum(1)).tolist()       # record of the clubs it beat
        self.schedule = share(played @ record, played.sum(1)).tolist()  # record of everyone it played
        self.won, self.played, self.coin = won, played, rng.random(len(TEAMS)).tolist()

    def _against(self, club, others):
        others = list(others)
        return float(share(self.won[club, others].sum(), self.played[club, others].sum()))

    def _common(self, group, fewest):
        """Record against opponents every club in the group has faced."""
        shared = np.flatnonzero((self.played[group] > 0).all(0))
        if not len(shared) or self.played[np.ix_(group, shared)].sum(1).min() < fewest:
            return [0] * len(group)
        return [self._against(club, shared) for club in group]

    def _sweep(self, group):
        """Head to head for clubs from different divisions. Three or more need a clean sweep."""
        if len(group) == 2:
            return [self._against(group[0], group[1:]), self._against(group[1], group[:1])]
        scores = []
        for club in group:
            others = [o for o in group if o != club]
            met = self.played[club, others]
            beat_all = (met > 0).all() and (self.won[club, others] == met).all()
            lost_all = (met > 0).all() and (self.won[club, others] == 0).all()
            scores.append(1 if beat_all else -1 if lost_all else 0)
        return scores

    def _break(self, group, steps):
        """Keep the clubs that lead at each step, starting over whenever one drops out."""
        if len(group) == 1:
            return group[0]
        for step in steps:
            scores = step(group)
            best = max(scores)
            left = [club for club, score in zip(group, scores) if score == best]
            if len(left) < len(group):
                return self._break(left, steps)
        raise AssertionError("the coin toss always decides")

    def _values(self, name):
        values = getattr(self, name)
        return lambda group: [values[club] for club in group]

    def best_in_division(self, clubs):
        group = self._tied(clubs)
        return self._break(group, [lambda g: [self._against(c, [o for o in g if o != c]) for c in g], self._values("division"),
                                   lambda g: self._common(g, 1), *map(self._values, ("conference", "victory", "schedule", "coin"))])

    def best_in_conference(self, clubs):
        group = self._tied(clubs)
        # Only the best club from each division is compared at a time.
        divisions = {}
        for club in group:
            divisions.setdefault(DIVISION[club], []).append(club)
        group = [self.best_in_division(part) for part in divisions.values()]
        return self._break(group, [self._sweep, self._values("conference"), lambda g: self._common(g, 4),
                                   *map(self._values, ("victory", "schedule", "coin"))])

    def _tied(self, clubs):
        best = max(self.record[club] for club in clubs)
        return [club for club in clubs if self.record[club] == best]

    def seeds(self, spots=7):
        """Seeds for both conferences, best first: four division winners, then the wild cards."""
        result = []
        for conference in (0, 16):
            winners = [self.best_in_division(range(conference + d, conference + d + 4)) for d in (0, 4, 8, 12)]
            others = [club for club in range(conference, conference + 16) if club not in winners]
            order = []
            for pool, count in ((winners, 4), (others, spots - 4)):
                for _ in range(count):
                    order.append(self.best_in_conference(pool))
                    pool.remove(order[-1])
            result.append(order)
        return result


def results(games):
    """The won and played tables from finished games."""
    won, played = np.zeros((32, 32)), np.zeros((32, 32))
    home, away = games.home_team.map(INDEX).to_numpy(), games.away_team.map(INDEX).to_numpy()
    margin = (games.home_score - games.away_score).to_numpy()
    points = np.where(margin > 0, 1, np.where(margin < 0, 0, 0.5))
    np.add.at(won, (home, away), points)
    np.add.at(won, (away, home), 1 - points)
    np.add.at(played, (home, away), 1)
    np.add.at(played, (away, home), 1)
    return won, played
