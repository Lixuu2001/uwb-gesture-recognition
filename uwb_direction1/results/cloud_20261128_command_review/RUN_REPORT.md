# Finding errors in issued UWB commands with a fixed review budget

Reviewing 394 of 3,971 issued commands in the primary vocabulary found **394 errors by centroid disagreement alone**, 373 with the preregistered three-score fusion, 358 with acceptance margin plus softmax and 342 by acceptance margin alone. The backlog contained 1,893 errors. The 394 found by disagreement represent 20.81% of them. Across the three further vocabularies the same respective lists yielded 1,368, 1,349, 1,292 and 1,302 errors in 1,369 reviews out of 13,771 issued decisions, which included 8,151 errors. Outcomes come from archived intent annotations. This measures retrospective discovery, with no intervention or measured reviewer labor.

The audit attaches to the issued active command of the frozen Inspector + JEDAN open-set recognizer. Compute the JEDAN distance to the centroid of the *issued* gesture minus its smallest distance to any other known gesture centroid. Large positive values mark a command for which another class has stronger detector support. This uses only the original command and existing detector outputs. The adapter accepts batches and the actual class-column order, returning one score per issued command. Sort descending within each backlog. Threshold selection for live intervention is outside this experiment. [Adapter](../../research/cloud_20261128_command_review/command_audit.py) · [Frozen ranking and tie-break implementation](../../research/cloud_20261128_command_review/review.py)

## Review precision at 10% of each backlog

| Ranking | Primary vocabulary | Three further vocabularies |
|---|---:|---:|
| Uniform random, exact expectation | 44.28% | 56.67% |
| Uniform random, fixed draw | 45.61% | 58.66% |
| Acceptance margin (A) | 81.96% | 93.09% |
| Host softmax (B) | 64.77% | 78.34% |
| DeepGini | 68.10% | 78.31% |
| Centroid disagreement (C) | 100.00% | 99.90% |
| A+B | 88.27% | 92.55% |
| A+B+C, primary candidate | 93.14% | 97.93% |

Precision is the proportion of reviewed commands that were wrong. We first average vocabulary-level proportions within each person, then average people equally. Raw totals weight larger queues more heavily. Each person contributed a held fold using four other training people and the cyclic next person for validation. The four vocabularies reuse the same 6,900 recordings from the same six development people. Subjects 7 and 8 were excluded. Historical eight-person results are exploratory.

The three-score candidate passed the prespecified practical and incremental criteria on both vocabulary groups. Adding C to A+B raised user-equal precision by 4.87 percentage points on the primary vocabulary (5 wins, 1 tie) and 5.38 points on the remaining vocabularies (6 wins). It beat both A and B on 6/6 and 5/6 people respectively. Compared with C alone, the fusion *lost* 6.86 and 1.97 points. C was a prespecified control. Selecting it as the preferred attachment on these observations would need independent confirmation.

| Held person | Reviews in primary | A+B errors found | A+B+C errors found | C errors found | A+B+C minus A+B, other vocabularies (pp) |
|---|---:|---:|---:|---:|---:|
| 1 | 40 | 29 | 35 | 40 | +8.01 |
| 2 | 60 | 57 | 60 | 60 | +0.39 |
| 3 | 83 | 82 | 83 | 83 | +3.14 |
| 4 | 75 | 67 | 70 | 75 | +4.56 |
| 5 | 86 | 86 | 86 | 86 | +1.45 |
| 6 | 50 | 37 | 39 | 50 | +14.73 |

The rankings found different kinds of errors under the same budget. A wrong known gesture means an active, trained gesture was assigned the wrong command. A false command on an unknown gesture means an out-of-vocabulary movement was issued as an active command. An idle recording that triggered an active command is counted separately.

| Ranker | Primary wrong known / unknown / idle | Other vocabularies wrong known / unknown / idle |
|---|---:|---:|
| A+B | 81 / 277 / 0 | 348 / 944 / 0 |
| A+B+C | 147 / 226 / 0 | 593 / 756 / 0 |
| C | 308 / 86 / 0 | 1,081 / 287 / 0 |

The simpler C queue preferentially exposes wrong names for known movements here. For unknown-triggered commands alone, A+B found more under the same total budget. These breakdowns describe the scored experiment. They did not select weights or a new queue policy.

## Twelve inspections for different confusions

Each distinct pair of actual gesture and erroneous issued command counts once. The two facility-location arms use the same high-risk pool and greedy selection. The table shows user-equal means of distinct pairs / distinct unknown intents caught / errors found per 12 inspections.

| Selection | Primary vocabulary | Three further vocabularies |
|---|---:|---:|
| Uniform fixed draw | 5.00 / 2.83 / 5.67 | 5.00 / 2.67 / 6.94 |
| Top A+B risk | 7.17 / 3.17 / 11.33 | 8.33 / 3.28 / 11.22 |
| Round robin by issued class | 7.17 / 3.33 / 9.67 | 8.94 / 3.44 / 10.83 |
| Coverage in probability space | 4.83 / 2.83 / 6.83 | 7.94 / 3.44 / 9.67 |
| Coverage in radar echo space | 6.83 / 3.50 / 8.00 | 8.89 / 4.06 / 9.56 |

Echo coverage missed its preregistered gate on both groups. It found 0.33 fewer directed error types than risk order in the primary case (2/6 people improved) and 0.56 more across the others (3/6 improved). Close this configuration. All queue-level results, available error types, budgets, share of errors found, paired differences and decision criteria are archived. [Detailed results](SUMMARY.json) · [Coverage protocol](../../research/cloud_20261128_command_review/COVERAGE.md)

## Reproduction and scope

The source-only pilot ran 96 clips in 2.46 s wall / 2.44 s process CPU. Producing the 24 queues, including fresh frozen host inference for cases 3–5, took 225.85 / 224.80 s. Coverage selection took 0.71 / 0.70 s. Historical model fitting and feature preparation were separate. The frozen private bundle was read back and matched byte-for-byte before releasing outcomes. An independent implementation checked the primary ordering and secondary greedy selections before joining labels. The single release then scored all 24 queues.

After scoring, a check rebuilt detector maps from all 6,900 raw clips and ran the 24 saved detector checkpoints. All six distance columns, the assigned-class differences, and the full centroid ordering exactly matched on 17,742 issued decisions, without loading true gesture labels. This took 27.32 s wall / 27.20 s CPU. The adapter also reproduced all archived scores with both native and reversed class-column order. [Raw replay](REPLAY.json) · [Private receipt](PRIVATE_READBACK.json) · [Production manifest](FREEZE.json) · [Primary preregistration](../../research/cloud_20261128_command_review/PROTOCOL.md)

The supported contribution is empirical: the distance of the **particular class named by the host**, relative to competing detector classes, adds review value in this cross-person deployment simulation. Disagreement ranking, prototype distances and risk prioritization have prior art. The full ranking requires a backlog for its budget; the per-event C score is available immediately. The high error prevalence, six repeatedly studied people, and reused recordings limit extrapolation to a live deployment. Future work should test a distinct operational decision: when branches disagree, use validation-only calibration to choose whether to issue the existing command, offer the alternative for confirmation or defer. Compare directly with simple deferral at matched confirmation workload, and separate wrong-known corrections from additional commands on unknown gestures. [TestRank](https://proceedings.neurips.cc/paper/2021/hash/ae78510109d46b0a6eef9820a4ca95d6-Abstract.html) · [JEDAN](https://doi.org/10.1109/ACCESS.2024.3520810)
