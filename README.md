# Fantasy Football Model

Predicts each NFL player's odds of scoring a touchdown in a given week.
A dashboard shows the odds, why the model gave them and how earlier ones turned out. It also shows each player's chance
of reaching the yardage lines, each defender's chance of a sack, interception or forced fumble, extra-point chances for kickers and punt chances for punters,
and each team's win chance, expected points and chance of reaching each playoff round.

## Layout

| Path | Contents |
| --- | --- |
| `src/config.py` | Shared paths, seasons and positions |
| `src/download.py` | Downloads nflverse data |
| `src/build_player_games.py` | Builds the player-per-game table |
| `src/build_availability.py` | Estimates each player's chance of playing and who inherits absent players' work |
| `src/build_features.py` | Builds pregame clues for each row of that table |
| `src/models.py` | Baselines and the touchdown model |
| `src/evaluate.py` | Compares models on 2021-2024; never uses 2025 or 2026 |
| `src/final_test.py` | One-time test on 2025 and 2026, already run |
| `src/build_results_page.py` | Builds `output/results.html` from the final test predictions |
| `src/templates/` | Page layouts |
| `src/build_qb_features.py` | Builds clues for each starting quarterback |
| `src/qb_models.py` | Passing touchdown models; `CHOSEN_MODEL` (four clues) is the one in use |
| `src/evaluate_qb.py` | Scores the passing model; `--test` was the one-time test, already run |
| `src/team_models.py` | Win chances and expected points: `ThisWeek` uses betting lines, `LaterRounds` uses team strength |
| `src/evaluate_teams.py` | Scores the team models; `--test` was the one-time test, already run |
| `src/count_models.py` | Expected touchdowns: the touchdown odds converted to an average, nudged by each player's record |
| `src/evaluate_counts.py` | Scores the expected touchdown models; `--test` was the one-time test, already run |
| `src/yards_models.py` | Chances of 100+, 200+ and 150 combined yards, 300+, 350+ and 425+ passing yards, and interceptions; `CHOSEN` names the ones in use |
| `src/evaluate_yards.py` | Scores the yards models; `--test` was the one-time test, already run |
| `src/build_defender_features.py` | Builds clues for each defender |
| `src/defender_models.py` | Expected solo tackles, sacks, interceptions and forced fumbles; `CHOSEN` names the ones in use |
| `src/evaluate_defenders.py` | Scores the defender models; `--test` was the one-time test, already run |
| `src/build_kicking_features.py` | Builds clues for each team's kicker and punter |
| `src/kicking_models.py` | Expected field goals, extra points and punts; `CHOSEN` names the ones in use |
| `src/evaluate_kicking.py` | Scores the kicking models; `--test` was the one-time test, already run |
| `src/seeding.py` | The NFL's playoff seeding and tiebreaker rules |
| `src/simulate_playoffs.py` | Plays out the rest of the season 10,000 times |
| `src/evaluate_playoffs.py` | Scores the simulation on past seasons; `--test` was the one-time test, already run |
| `src/predict_week.py` | Predicts this week's games that have not started; saves a new dated file each run |
| `src/predict_teams.py` | Predicts every game that has betting lines; saves a new dated file each run |
| `src/predict_defenders.py` | Predicts defenders in the games that have not started; saves a new dated file each run |
| `src/predict_kicking.py` | Predicts kickers and punters in the games that have not started; saves a new dated file each run |
| `src/predict_playoffs.py` | Saves each team's chance of reaching each playoff round, and sample seasons for the visual; new dated files each run |
| `src/build_dashboard.py` | Builds `output/dashboard.html` from saved predictions and finished games |
| `src/update_dashboard.py` | Runs every step from download to dashboard |
| `experiments.md` | Every model version tried, and the final test result |
| `tests/` | Check that no clue uses future games, and that the seeding rules match real brackets |
| `data/manual/` | Hand-made corrections to wrongly listed starting quarterbacks |
| `data/raw/` | Untouched downloads |
| `data/processed/` | Tables built from the raw data |
| `output/` | Predictions and dashboard |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python src/download.py            # refreshes the current season
.venv/bin/python src/build_player_games.py
.venv/bin/python src/build_availability.py
.venv/bin/python src/build_features.py
.venv/bin/python tests/test_leakage.py
.venv/bin/python src/evaluate.py
.venv/bin/python src/build_qb_features.py
.venv/bin/python tests/test_qb_leakage.py
.venv/bin/python src/evaluate_qb.py
```

## Playoffs

Playoff games count in each player's recent form and are predicted like any other week, once the matchup and betting
lines are known. The models learn from regular-season games only: adding playoff games made no difference in testing.

## The "why" breakdown

Each prediction file saves how the model reached its odds, in the `why_` columns. They start with a typical player at
that position, then add one group of clues at a time; the last one equals the odds. `why_pass_` columns do the same for
expected passing touchdowns. Selecting a player on the dashboard shows them. Files saved before December 26, 2026 have
no breakdown.

## Automatic updates

A job on cron-job.org starts `.github/workflows/update.yml` on Tuesday, Thursday, Saturday and Sunday at 10:10 AM and 12:10 PM
Eastern, just after the noon injury data arrives. It uses a GitHub key that can only manage this project's Actions and that
expires in late February 2027. GitHub's own timers often run hours late, so they are only a backup, and do nothing if the page
has been updated since 9 AM.

Each update refreshes the data, saves new predictions to the `predictions` folders in `output/`, and publishes the dashboard. It also runs when
the code or `data/manual/` changes, or by hand from the Actions tab.

The schedule file sometimes names the wrong starting quarterback. Add corrections to
`data/manual/starter_corrections.csv`; each covers one week.

To update on your own computer:

```bash
.venv/bin/python src/update_dashboard.py
```

Data comes from [nflverse](https://github.com/nflverse/nflverse-data).
