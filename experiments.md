# Experiments

Each version trains on earlier seasons and predicts 2021, 2022, 2023 and 2024 in turn.
Log loss: lower is better. 2025 and 2026 have not been used.

| Date | Version | Log loss | Decision |
| --- | --- | --- | --- |
| 2026-12-25 | Baseline: position rate | 0.4382 | Baseline |
| 2026-12-25 | Baseline: position and workload rate | 0.3952 | Baseline to beat |
| 2026-12-25 | Logistic regression, one set of weights | 0.3933 | Replaced |
| 2026-12-25 | + square roots | 0.3918 | Superseded |
| 2026-12-25 | + separate weights per position | 0.3920 | Superseded |
| 2026-12-25 | + both | 0.3902 | Superseded |
| 2026-12-25 | Separate weights + splines (flexible curves) | 0.3939 | Rejected: worse |
| 2026-12-25 | + work of teammates ruled out, as extra features | 0.3900 | Rejected: gain too small |
| 2026-12-25 | + same, weighted by chance of missing the game | 0.3900 | Rejected: gain too small |
| 2026-12-25 | + projected work, shared among likely players | 0.3884 | **Current model** |
| 2026-12-25 | Projected work + chance-weighted missing work | 0.3884 | Rejected: no gain over projected work |

## Final test, 2025 and 2026 (through week 15)

Run once on 2026-12-25 with `src/final_test.py`, retraining before each week. Design fingerprint: 5a891b59f89c.
12,106 player-games. These seasons are now used: any redesign can only be fairly tested on future games.

| Model | Overall | 2025 | 2026 |
| --- | --- | --- | --- |
| Position rate | 0.4477 | 0.4469 | 0.4486 |
| Position and workload rate | 0.4007 | 0.4000 | 0.4014 |
| **Touchdown model** | **0.3928** | **0.3920** | **0.3938** |

Pass marks set in advance, all met:

1. Beats the workload baseline overall: yes.
2. Beats it in each season, gain unlikely to be luck: yes, 0.0078 (95% interval 0.0056 to 0.0100).
3. Every calibration group of 300+ within 5 points: yes, largest miss 2.6 points.

# Passing touchdown model (quarterbacks)

Predicts the chance that a starting QB throws 0, 1, 2 or 3+ touchdowns. Log loss over those four outcomes, so scores
are not comparable with the touchdown model above. Run 2026-12-25.

Data fix: the schedule file named the wrong starter in 77 finished starts (2016-2026), so starters now come from the
first pass in play-by-play. Found and fixed before the test. Scores below use the corrected data.

| Version, 2021-2024 | Log loss | Decision |
| --- | --- | --- |
| Baseline: league average | 1.3539 | Baseline |
| Baseline: recent form | 1.3206 | Baseline |
| Baseline: betting lines only | 1.3072 | Baseline to beat |
| Poisson regression, all nine clues | 1.3001 | Rejected: no better than four clues |
| Poisson regression, four clues | 1.3004 | **Frozen for the test** |
| Four-outcome logistic regression, nine clues | 1.2986 | Rejected: more complex, gain within noise |

On the uncorrected data, a Poisson version without the 16-start average was also tried (tied with the others).

## Final test, 2025 and 2026 (through week 15): FAILED

Run once with `src/evaluate_qb.py --test`, 992 starts, retraining before each week. Design fingerprint: 061fd779aee1.

| Model | Overall | 2025 | 2026 |
| --- | --- | --- | --- |
| League average | 1.3661 | 1.3615 | 1.3716 |
| Recent form | 1.3513 | 1.3491 | 1.3540 |
| Betting lines only | **1.3215** | **1.3191** | 1.3245 |
| Passing model | 1.3225 | 1.3212 | **1.3242** |

1. Beats all three baselines: **no**, loses to betting lines. Gain -0.0010 (95% interval -0.0063 to 0.0044).
2. Beats betting lines in each season: **no**, worse in 2025, level in 2026.
3. Chances of 0, 1, 2 and 3+ within 5 points: yes, largest miss 2.1 points.

Do not retune against 2025 and 2026.

# Follow-up check: touchdown model vs. betting lines (2026-12-25)

Asked for after the final test, so not one of its pass marks. Same 12,106 player-games from 2025 and 2026, retrained
weekly. No model was changed as a result.

| Version | Log loss | Top 20 per week who scored |
| --- | --- | --- |
| Position + betting lines only | 0.4436 | 30.2% |
| Position and workload rate | 0.4007 | 47.6% |
| Touchdown model without betting lines | 0.3957 | 49.8% |
| Touchdown model | 0.3928 | 52.0% |

These are spread and total only. It has not been compared with bookmakers' odds on individual scorers.

# Decision: passing touchdowns use betting lines only (2026-12-25)

`CHOSEN_MODEL` in `src/qb_models.py` is the betting-lines version. It tied with the four-clue model on 2025-2026 and is
simpler. It has not been shown to be more accurate.

# Decision changed: passing touchdowns use the four-clue model (2026-12-25)

Replaces the decision above. `CHOSEN_MODEL` is now `PassingModel`. The two tied on 2025-2026, so this is a preference,
not an accuracy gain. Record both on future games to see whether either is better.

# Follow-up check: playoffs (2026-12-26)

Each playoff round from 2019 to 2025, trained on earlier regular-season games: 89 games, 2,131 player-games. The design
did not change.

| Model | Log loss |
| --- | --- |
| Position rate | 0.4771 |
| Workload rate | 0.4109 |
| Touchdown model | 0.4054 |
| Touchdown model, also trained on playoff games | 0.4054 |

Predicted 18.2%, actual 18.4%. Passing touchdowns: 1.6 expected and 1.6 actual per start.

Playoff games now count in recent form. Training still uses regular-season games only.

# Teams: win chances and expected points (2026-12-28)

Development on 2021-2024 (1,139 games, playoffs included), each season trained on earlier seasons back to 2006. Log loss:

| Model | 1 week ahead | 3 weeks ahead |
| --- | --- | --- |
| Home win rate | 0.6889 | 0.6889 |
| Team strength from scores | 0.6428 | 0.6434 |
| Later rounds: strength from lines and scores | 0.6363 | 0.6392 |
| This week: betting lines | 0.6109 | not applicable |

Adding strength and rest to the lines gave 0.6117 with regression and 0.6130 with boosted trees, so lines are used alone.

One-time test on 2025 and 2026 (513 games):

| Model | 1 week ahead | 3 weeks ahead |
| --- | --- | --- |
| Home win rate | 0.6942 | 0.6942 |
| Team strength from scores | 0.6286 | 0.6384 |
| Later rounds | 0.6293 | 0.6410 |
| This week | 0.6084 | not applicable |

Pass marks: 1 passed. 2 failed: later rounds beat the home win rate but not strength from scores. 3 passed for this week; for
later rounds it passed three weeks ahead and narrowly failed one week ahead (two groups 8.3 and 8.4 points off; limit 8).

Later rounds is kept because it was better on the larger development set and the test difference is within chance. It has not
been shown to beat strength from scores.

# Expected touchdowns (2026-12-29)

Predicts how many rushing and receiving touchdowns a player scores. Poisson log loss, not comparable with the tables above.
The choice rule and pass marks were set first; they are at the top of `src/evaluate_counts.py`.

| Version, 2021-2024 | Loss | Top 3 per position per week, touchdowns each | Decision |
| --- | --- | --- | --- |
| Baseline: position average | 0.5229 | | Baseline |
| Baseline: workload average | 0.4749 | | Baseline to beat |
| Touchdown odds converted with the Poisson formula | 0.4669 | 0.573 | Simplest |
| Poisson regression | 0.4675 | 0.583 | Rejected: worse |
| Poisson regression, with shrinkage | 0.4667 | 0.625 | Rejected: gain in loss within luck |
| Converted, with shrinkage | 0.4661 | 0.622 | **Frozen for the test** |
| Team shares | 0.4663 | 0.591 | Rejected: within luck, even though it knew who played |

"Converted, with shrinkage" was added after seeing the first four, because shrinkage improved the top picks. It passed the
same rule: gain 0.0008 (95% interval 0.0004 to 0.0013), better in 2021, 2023 and 2024.

## Final test, 2025 and 2026 (through week 16): passed

Run once with `src/evaluate_counts.py --test`, 12,495 player-games. Design fingerprint: 03fef13c2604. The touchdown odds
underneath had already been tested on these seasons.

| Model | Overall | 2025 | 2026 |
| --- | --- | --- | --- |
| Position average | 0.5358 | 0.5381 | 0.5333 |
| Workload average | 0.4818 | 0.4834 | 0.4801 |
| Converted | 0.4726 | 0.4746 | 0.4703 |
| **Converted, with shrinkage** | **0.4718** | **0.4741** | **0.4692** |

1. Beats the workload average beyond luck: yes, 0.0100 (95% interval 0.0068 to 0.0130).
2. Beats it in each season: yes.
3. Groups of 300+ within 0.10 touchdowns: yes, largest miss 0.07.

Shrinkage beat plain conversion by 0.0008 (95% interval 0.0001 to 0.0014). Expected touchdowns run slightly high at the top:
the 0.7 to 0.9 group said 0.79 and scored 0.70 (206 player-games).

The same nudge on the touchdown odds gives a log loss of 0.3876 instead of 0.3885 on 2021-2024. Used for both from
2026-12-29, so the odds and the expected count always agree. The odds' final test above was run without it.

Chance of two or more touchdowns (2026-12-29): from the expected count with the Poisson formula, checked after the test.

| Seasons | Said | Happened | Log loss | Position rate |
| --- | --- | --- | --- | --- |
| 2021-2024 | 2.6% | 2.6% | 0.1024 | 0.1184 |
| 2025-2026 | 2.7% | 2.8% | 0.1032 | 0.1224 |

Player-games given 10-30% happened slightly less often than said: 13.6% and 24.4% said, 11.2% and 20.7% happened, 2025-2026.

# Yards and interceptions (2026-12-30)

Predicts the chance of reaching each line. Loss is the log loss of every line added together per player-game, so it is not
comparable with the tables above. The choice rule and pass marks were set first; they are at the top of
`src/evaluate_yards.py`.

| Rushing and receiving (100+, 200+, 150 combined), 2021-2024 | Loss | Decision |
| --- | --- | --- |
| Baseline: table of recent yards | 0.1435 | Baseline to beat |
| Direct: one logistic regression per line | 0.1397 | Simplest |
| Spread: expected yards and a gamma curve around them | 0.1398 | Rejected: no gain |
| Spread, nudged by each player's record | 0.1383 | **Frozen for the test**: gain 0.0015 (0.0005 to 0.0024), better every year |

The first run of the spread versions gave Taysom Hill, a tight end who runs, a 100% chance of 100 yards, because rushing was
learned from tight ends alone. Quarterbacks, receivers and tight ends now share one rushing curve. The table shows the fix.

| Passing (300+, 350+, 425+), 2021-2024 | Loss | Decision |
| --- | --- | --- |
| Baseline: league rate | 0.7575 | Baseline to beat |
| Direct | 0.7020 | **Frozen for the test** |
| Direct, betting lines only | 0.7129 | Rejected: worse |
| Spread | 0.7050 | Rejected: worse |
| Spread, nudged | 0.7012 | Rejected: gain within luck (-0.0040 to 0.0056) |

| Interceptions (1+, 2+), 2021-2024 | Loss | Gain over the league rate |
| --- | --- | --- |
| League rate | 1.1549 | **Kept** |
| Betting lines only | 1.1515 | 0.0034 (-0.0031 to 0.0095) |
| All clues | 1.1509 | 0.0040 (-0.0033 to 0.0111) |
| Betting lines, nudged by career record (added after the first run) | 1.1516 | 0.0033 (-0.0069 to 0.0127) |

## Final test, 2025 and 2026 (through week 16): passed

Run once with `src/evaluate_yards.py --test`. Design fingerprint: a9ff45cb54d8.

| Model | Overall | 2025 | 2026 | Gain over baseline |
| --- | --- | --- | --- | --- |
| Rushing and receiving: baseline | 0.1339 | 0.1317 | 0.1364 | |
| Rushing and receiving: direct, for comparison | 0.1299 | 0.1279 | 0.1321 | 0.0040 (0.0022 to 0.0058) |
| **Rushing and receiving: nudged spread** | **0.1304** | **0.1269** | **0.1343** | 0.0035 (0.0015 to 0.0054) |
| Passing: baseline | 0.6551 | 0.6426 | 0.6693 | |
| **Passing: direct** | **0.6069** | **0.5945** | **0.6210** | 0.0482 (0.0273 to 0.0687) |

All three marks passed for both. Largest miss in a group of 300+ was 4.8 points (limit 5), and 3.8 points for passing.

1. The nudged spread did not beat the direct model here, so its advantage is not confirmed. It was kept, as frozen.
2. Passing chances ran high: 17.3% said and 14.4% happened for 300+, 6.0% and 4.4% for 350+.
3. 200+ happened 10 times and 150 combined 12 times, too few to judge those chances closely.
4. Interceptions, league rate: 50.7% said and 49.9% happened for one or more.

# Defenders (2026-12-30)

Predicts how many solo tackles, sacks, interceptions and forced fumbles to expect from each defender who plays. Loss is the
Poisson log loss of the count; each stat is judged on its own. The choice rule and pass marks were set first; they are at the
top of `src/evaluate_defenders.py`.

Official solo tackles are two nflverse columns added together (`def_tackles_solo` and `def_tackles_with_assist`), checked
against 2022 totals. A shared sack counts here as one for each player who had a hand in it.

| 2021-2024, 42,021 defender-games | Tackles | Sacks | Interceptions | Forced fumbles |
| --- | --- | --- | --- | --- |
| Baseline: position and recent playing time | 1.7846 | 0.3740 | 0.1481 | 0.1600 |
| Poisson regression | 1.7451 | 0.3544 | 0.1470 | **0.1578** |
| Poisson, nudged by each player's record | **1.7423** | **0.3540** | **0.1468** | 0.1577 |
| Boosted trees | 1.7438 | 0.3554 | 0.1476 | 0.1584 |

Bold is in use. The nudge's gain was beyond luck except for forced fumbles. The trees never beat Poisson by more than luck.

1. After the first run, sack clues were made to level off faster, because the best rushers' chances ran high. Better in all four
   seasons (0.3544 to 0.3540). It did not help the other stats.
2. The leak test caught the stadium clue using a Sunday game to predict a Monday game at the same stadium. Fixed before the test.

## Final test, 2025 and 2026 (through week 16): counts passed, two chances missed

Run once with `src/evaluate_defenders.py --test`, 19,902 defender-games. Design fingerprint: 4ad8d5643062.

| Stat | Baseline | Chosen | Gain (95% interval) | Expected | Happened |
| --- | --- | --- | --- | --- | --- |
| Tackles | 1.6778 | 1.6248 | 0.0530 (0.0486 to 0.0575) | 1.861 | 1.781 |
| Sacks | 0.3750 | 0.3582 | 0.0168 (0.0141 to 0.0196) | 0.139 | 0.136 |
| Interceptions | 0.1412 | 0.1395 | 0.0017 (0.0010 to 0.0024) | 0.040 | 0.037 |
| Forced fumbles | 0.1493 | 0.1474 | 0.0019 (0.0009 to 0.0029) | 0.038 | 0.035 |

Marks 1 and 2 passed for all four. Mark 3 passed for sacks, interceptions and forced fumbles, and failed for two chances:

- Five or more tackles: the 50-70% group said 55% and 41% happened (121 defender-games, limit 10 points). Not shown on the page.
  Scaling by the league's recent tackle total helped the count but made this chance worse on 2021-2024, so it was not used.
- Any big play: the 50-70% group said 57% and 51% happened (430, limit 5 points). Changed after the test.

The change: the chance of a sack is now fitted to how often sacks bunch in one game, and the big-play chance adds the other two to
it, so it can never be below the sack chance. On 2021-2024 the big-play chance improved in every season (gain 0.0003, 0.0001 to
0.0005). On 2025-2026 the 50-70% group now says 57% and 52% happened (384), but those seasons are no longer a fair test
of it; the live record will be. Fingerprint in use: 314755f568f5. (Now b6a3768f006e: rearranged so the
kicking models can share it. Every prediction and breakdown for week 17 came out identical.)

# Kicking (2026-12-31)

Predicts how many field goals (under 50 yards, and 50 or longer), extra points, punts and punts inside the 20 to expect from each
team's kicker and punter. Loss is the Poisson log loss of the count. The choice rule and pass marks were set first; they are at the
top of `src/evaluate_kicking.py`.

A first run, on 2021-2024, guessed 0.20 long field goals a game when 0.29 happened, and 4.36 punts when 3.92 did, because both have
changed since 2016. Every version was then rebuilt to predict relative to the league's average over about the last season.

| 2021-2024, about 2,150 games each | Goals under 50 | Goals 50+ | Extra points | Punts | Inside the 20 |
| --- | --- | --- | --- | --- | --- |
| Baseline: league average, last two seasons | 1.4633 | 0.6874 | 1.7454 | 2.0218 | 1.5191 |
| Betting lines only | **1.4617** | **0.6847** | 1.6844 | 1.9769 | **1.5105** |
| All clues | 1.4628 | 0.6831 | 1.6838 | **1.9747** | 1.5083 |
| Betting lines, nudged by each player's record | 1.4618 | 0.6793 | **1.6828** | 1.9753 | 1.5093 |
| All clues and weather | 1.4633 | 0.6783 | 1.6833 | 1.9720 | 1.5062 |

Bold is what the test used. The punts choice barely cleared the rule (gain 0.0023, 0.00003 to 0.0045).

Weather (wind, temperature and rain at kickoff, from Open-Meteo) clearly matters for a single kick: from 40-49 yards, 81% are made in
wind under 5 mph and 67% in wind over 15. It added little to predicting a whole game. By the rule it did narrowly qualify for punts
(gain over all clues 0.0026, 0.00002 to 0.0053), but it was left out: the trial used the weather that happened, a forecast can only do
worse, and every update would have relied on another service. The other four stats did not qualify.

## Final test, 2025 and 2026 (through week 16): extra points and punts passed, the rest failed

Run once with `src/evaluate_kicking.py --test`, about 1,020 games each. Design fingerprint: 8f4347625272.

| Stat | Baseline | Chosen | Gain (95% interval) | Expected | Happened |
| --- | --- | --- | --- | --- | --- |
| Goals under 50 | 1.4737 | 1.4727 | 0.0009 (-0.0045 to 0.0066) | 1.368 | 1.393 |
| Goals 50+ | 0.7617 | 0.7637 | -0.0020 (-0.0050 to 0.0010) | 0.352 | 0.348 |
| Extra points | 1.7447 | 1.6703 | 0.0743 (0.0581 to 0.0910) | 2.219 | 2.210 |
| Punts | 1.9968 | 1.9535 | 0.0433 (0.0264 to 0.0602) | 3.523 | 3.657 |
| Inside the 20 | 1.5044 | 1.4959 | 0.0085 (-0.0005 to 0.0181) | 1.455 | 1.450 |

Mark 3 passed for both main chances. As the marks required, field goals and punts inside the 20 now use the league's average for
everyone. That left nothing to rank players by, so the page leads with 3 or more extra points and 4 or more punts. Both were picked
after the test. They stay within the same limits on 2025-2026 (worst group: 3 or more extra points, 54% said and 63% happened, 134
games), but only the live record can test them fairly.

Punt yards are expected punts times the punter's average so far: 184.0 said and 184.0 happened on 2021-2024, 165.8 and 173.6 on
2025-2026. Fingerprint in use: ef8b08824e0d.

# Playoff simulation (2027-01-01)

Plays the remaining games 10,000 times as weighted coin tosses, seeds the playoffs by the league's rules and plays the bracket.
Games with betting lines use "this week"; the rest use "later rounds". The choice rule and pass marks were set first; they are at
the top of `src/evaluate_playoffs.py`. The seeding rules reproduce the bracket of all 24 seasons from 2002 to 2025.

Log loss of reaching each round and winning the title, 2012-2024, 5,000 runs a season:

| Version | Before the last week | Before the playoffs | Both |
| --- | --- | --- | --- |
| Baseline: only home field matters | 0.1697 | 0.3966 | 0.2832 |
| **Independent games** | 0.1526 | 0.3564 | 0.2545 |
| Each team better or worse than its rating all month: spread 0.2 | 0.1524 | 0.3565 | 0.2545 |
| Spread 0.4 | 0.1529 | 0.3584 | 0.2556 |
| Spread 0.6 | 0.1537 | 0.3604 | 0.2570 |

The spread did not help, so games are independent.

Pass marks: 1 passed (gain 0.0171, 0.0037 to 0.0286, before the last week; 0.0398, 0.0168 to 0.0633, before the playoffs). 2 is
borderline: one group, 35-50% before the playoffs, said 41% and 50% happened (56 chances, 9.4 points off, limit 8). A second set of
random draws gave 41% and 48% (60 chances, 7.8 points). Every other group passed both times. With both starting points together
the group said 42% and 43% happened. Chances within a season depend on each other, so the groups hold less evidence than their size
suggests.

3 passed. On 2025, run once: 0.1387 against 0.1634 before the last week, 0.3429 against 0.4079 before the playoffs. The likeliest
champion at both points, Seattle (22%, then 26%), won. Design fingerprint: 441ec9cc3fbc.

With 10,000 runs, eight repeats of the simulation moved a chance by about 2 points at most. Not included: teams resting
starters, injuries not yet in the betting lines, and the last tiebreakers (points and touchdowns), which are a coin toss.
