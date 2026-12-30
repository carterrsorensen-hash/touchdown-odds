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
