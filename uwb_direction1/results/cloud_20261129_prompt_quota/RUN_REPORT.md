# Two confirmation prompts per block of 40 X4 commands

Allocating slots by a source-calibrated expected future value returned 3.12 correct alternatives per 100 issued commands. Asking on the first two eligible disagreements returned 3.10. The paired gain was 0.02 per 100, below the prespecified 0.50, with 3/6 people improving. At identical prompt counts per block, the gain over evenly spaced eligible events was 0.17 per 100 (5/6 wins), below the 0.25 threshold. Both gates failed. The fixed reservation policy is closed.

The controller receives each original issued command and, when eligible, one archived alternative. A class-normalized centroid distance supplies its value. An empirical finite-horizon dynamic program estimates the cost of using a slot now under the cyclic validation user's score distribution. It can ask only on a disagreement admitted by the original X4 prompt rule. The first, paced, static and reservation rules process one event at a time. The final partial block starts with two slots and no knowledge of the endpoint. The bound is two prompts per **aligned block**, not per arbitrary sliding window. [Preregistration](../../research/cloud_20261129_prompt_quota/PROTOCOL.md) · [Online controller](../../research/cloud_20261129_prompt_quota/quota.py) · [Original command proposals](../cloud_20261128_command_alternative/RUN_REPORT.md)

## Corrections and cost on the primary replay order

| Rule | Prompts / 100 issued | Correct alternatives / 100 | Correct among prompted (%) | Unknown active prompts / 100 | Prompts (count) | Correct (count) |
|---|---|---|---|---|---|---|
| reserve | 3.62 | 3.12 | 84.80 | 0.40 | 642 | 546 |
| first | 3.82 | 3.10 | 80.41 | 0.66 | 674 | 538 |
| paced | 3.66 | 2.98 | 80.88 | 0.63 | 643 | 515 |
| static | 2.77 | 2.46 | 87.98 | 0.20 | 507 | 447 |
| matched_spacing | 3.62 | 2.96 | 80.27 | 0.60 | 642 | 519 |
| matched_top | 3.62 | 3.24 | 87.28 | 0.33 | 642 | 568 |
| unrestricted | 9.90 | 7.54 | 80.85 | 2.19 | 1722 | 1304 |
| none | 0.00 | 0.00 | — | 0.00 | 0 | 0 |

A correct alternative matches recorded intent. This precedes any assumption about a human response. The precision column gives each case, then each person, equal weight. Pooled counts summarize the 17,742 issued case-recording pairs from four vocabularies on 6,900 unique recordings. The column denominators differ. On the primary order, reservation spent 642 prompts and proposed 546 correct commands. Exact-count spacing spent 642 and proposed 519. Among the 642 reservation prompts, 75 came from unknown active gestures. The 1,722 unrestricted prompts contained no correctly issued original command in this reused development set. Thus none of the prompt policies put an originally correct command at risk on these recordings and observed net correct yield equals correct proposal yield. Applicability to a new user with correctly issued disagreements remains unverified.

The capped static cutoff produced the highest online conditional precision and left more slots unused. Reservation gained 0.66 correct suggestions per 100 over static, while asking 0.85 additional times per 100. Equal-count spacing and ranked offline each know the number of prompts the candidate spent and all eligible locations in that block. They are workload-matched diagnostics. Ranked offline orders candidates by the same surrogate value; intent labels are absent from that ranking. Unrestricted and none are reference points for maximum and zero prompting.

## Robustness to ordering and people

Correct alternatives per 100 issued events under the three registered label-blind orders.

| Order | Reservation | First | Paced | Static | Equal-count spacing | Ranked offline | Reservation minus first | Strict wins / 6 vs first |
|---|---|---|---|---|---|---|---|---|
| hash | 3.12 | 3.10 | 2.98 | 2.46 | 2.96 | 3.24 | 0.02 | 3 |
| reverse | 3.20 | 3.14 | 3.04 | 2.48 | 2.98 | 3.23 | 0.06 | 3 |
| native_bursts | 2.37 | 2.32 | 2.22 | 1.89 | 2.20 | 2.41 | 0.05 | 3 |

| Held person | Reservation / 100 | First / 100 | Equal-count spacing / 100 | Reservation minus first | Reservation prompts / 100 |
|---|---|---|---|---|---|
| 1 | 4.24 | 3.67 | 3.34 | 0.57 | 4.73 |
| 2 | 2.60 | 2.44 | 2.45 | 0.16 | 3.50 |
| 3 | 3.65 | 3.83 | 3.86 | -0.19 | 4.46 |
| 4 | 1.36 | 1.61 | 1.31 | -0.26 | 1.89 |
| 5 | 4.33 | 4.30 | 4.30 | 0.03 | 4.48 |
| 6 | 2.57 | 2.76 | 2.49 | -0.19 | 2.66 |

The primary order is a hash of each sample ID. The second reverses it and the third groups native predicted commands into bursts. These orders reuse recorded events. They cannot estimate live interruption patterns or natural burst frequency. Strict paired comparisons use six development people. Users 7–8 were excluded, and prior eight-person results are exploratory.

## Modeled action outcomes

With perfect confirmation a correct proposal issues the alternative and an incorrect one produces silence. The sensitivity retains every correct yes and assumes 10% false yes on incorrect proposals. Original commands pass when no prompt is asked. Rates use all recorded known active, unknown active, or idle inputs in the corresponding denominator. Missing idle data are excluded only for that rate.

| Rule | Correct known (%) | Wrong known (%) | Unknown false (%) | Idle false (%) | Wrong known at 10% false yes (%) | Unknown false at 10% false yes (%) |
|---|---|---|---|---|---|---|
| reserve | 67.54 | 20.20 | 50.93 | 5.70 | 20.22 | 50.98 |
| first | 67.48 | 20.32 | 50.56 | 5.70 | 20.32 | 50.65 |
| paced | 67.29 | 20.53 | 50.61 | 5.70 | 20.54 | 50.70 |
| static | 66.73 | 21.01 | 51.20 | 5.70 | 21.03 | 51.23 |
| matched_spacing | 67.34 | 20.46 | 50.65 | 5.70 | 20.47 | 50.74 |
| matched_top | 67.72 | 20.10 | 51.02 | 5.70 | 20.10 | 51.07 |
| unrestricted | 73.74 | 13.88 | 48.71 | 5.70 | 13.91 | 48.99 |
| none | 63.08 | 24.82 | 51.48 | 5.70 | 24.82 | 51.48 |

Targeting known-gesture alternatives also gives unknown inputs fewer opportunities to be suppressed. Under perfect confirmation the unknown false-command rate was 50.93% for reservation and 50.56% for first eligible. User behavior and interaction time were not recorded. [Per-case rates, counts, order effects and paired outcomes](SUMMARY.json)

## Evidence and reproducibility

Preregistration 5c4e32d and implementation 33e3141 preceded scoring. The previous classifier outputs, recorded sample IDs, cyclic validation users and train/test separation were hash-verified. The real first-cell pilot used 380 issued validation events, with 38 eligible. It took 0.113 s wall. Production took 0.580 s wall / 0.563 s CPU, fresh process replay 0.487 / 0.483 s and one joint release 0.134 / 0.133 s. Every policy array, table and cutoff matched on replay. An independent block-wise checker verified each reservation decision, cap and matched count in every order. Costs are incremental to the archived recognizer. [Frozen hashes and parameters](FREEZE.json) · [Verified private archive receipt](PRIVATE_READBACK.json)

Hard-budget online selection has established precedents. This experiment measures which suggestions are retained at a fixed X4 operating constraint. Improved prompt precision alone did not satisfy the registered gain in correct suggestions per issued event. [Online multiple-choice selection](https://www.cs.cornell.edu/~rdk/papers/MultSec.pdf)

## Next question

Screen single-view amplitude clipping in the restored X4 range–time arrays. On source clips, verify the simulated rail occupancy and clean false alarms. Freeze a label-blind per-channel fault decision and compare retaining versus masking the flagged channel, clean operation and matched non-targeted masking; measure both intended releases and unknown triggers under full six-person LOSO. A simulated clip of the recorded, clutter-removed signal is an input stress test. Hardware ADC saturation prevalence and its upstream response are unmeasured. [Radar receiver saturation precedent](https://www.sciencedirect.com/science/article/abs/pii/S0165168402005078)
