# Estimating unfamiliar active gestures in batches of 80 recordings

The joint histogram estimated the unknown active proportion with 17.35 pp mean absolute error across six held development people. Counting native rejections gave 22.42 pp and binary rate correction gave 26.38 pp. On batches containing only known active gestures, the joint estimator reported 16.88% unknown on average. The practical gate failed. The incremental gate failed.

The monitoring module takes the original receiver's signed acceptance margin and largest class softmax probability for each input. It fits an unlabeled batch histogram as a convex combination of known active, idle and proxy unknown reference histograms. The unknown coefficient estimates the fraction of all incoming recordings that are active gestures outside the vocabulary. Recognizer decisions and human labels are unnecessary at the estimator interface. [Protocol](../../research/cloud_20261129_open_prevalence/PROTOCOL.md) · [Estimator](../../research/cloud_20261129_open_prevalence/mixture.py) · [Benchmark and estimator boundary](../../research/cloud_20261129_open_prevalence/release.py)

## Paired comparisons

| Estimator | Mean absolute error (pp) | Signed error (pp) | RMSE (pp) | Worst person MAE (pp) | Pure known active MAE (pp) |
|---|---|---|---|---|---|
| joint | 17.35 | 2.38 | 22.83 | 22.35 | 16.88 |
| margin | 18.38 | 2.45 | 25.26 | 25.55 | 15.76 |
| stacked | 18.36 | 3.38 | 24.43 | 24.89 | 17.29 |
| adjusted | 26.38 | 9.25 | 36.72 | 31.02 | 23.59 |
| raw | 22.42 | -11.62 | 31.00 | 29.36 | 12.11 |
| constant | 32.00 | 12.00 | 35.21 | 32.00 | 50.00 |

Raw is the proportion below the acceptance margin, including any rejected idle inputs. Adjusted is a source-rate-corrected rejection count. The margin and stacked controls fit three-component mixtures under exactly the same data and quantile cuts. The constant is a descriptive reference.

| Comparator | MAE reduction for joint (pp) | Strict person wins / 6 |
|---|---|---|
| margin | 1.03 | 4 |
| stacked | 1.00 | 4 |
| adjusted | 9.03 | 6 |
| raw | 5.07 | 5 |
| constant | 14.65 | 6 |

Practical criteria require a 5 pp MAE reduction against raw counting, at least four strict person wins and at most 10 pp mean error on pure known-active batches. The incremental comparison requires at least 2 pp MAE reduction and four strict person wins against each of adjusted, margin-only and stacked.

## Development users and mixtures

Per-person MAE in percentage points.

| Person | joint | margin | stacked | adjusted | raw | constant |
|---|---|---|---|---|---|---|
| 1 | 13.96 | 14.07 | 16.22 | 15.09 | 14.29 | 32.00 |
| 2 | 14.77 | 13.97 | 13.45 | 24.10 | 21.74 | 32.00 |
| 3 | 16.44 | 19.24 | 19.33 | 27.66 | 25.41 | 32.00 |
| 4 | 22.35 | 25.55 | 24.89 | 31.02 | 25.31 | 32.00 |
| 5 | 15.00 | 14.38 | 15.54 | 29.76 | 29.36 | 32.00 |
| 6 | 21.60 | 23.06 | 20.71 | 30.63 | 18.43 | 32.00 |

Mean estimated unknown share (%) by true share. Each supported idle setting receives equal weight within its fraction.

| True unknown (%) | joint | margin | stacked | adjusted | raw | constant |
|---|---|---|---|---|---|---|
| 0 | 14.69 | 14.47 | 15.24 | 22.69 | 12.54 | 50.00 |
| 10 | 19.83 | 19.74 | 20.52 | 28.15 | 16.37 | 50.00 |
| 30 | 33.09 | 33.06 | 33.79 | 45.07 | 23.76 | 50.00 |
| 60 | 56.63 | 56.69 | 57.81 | 63.60 | 34.18 | 50.00 |
| 90 | 77.67 | 78.28 | 79.53 | 76.72 | 45.04 | 50.00 |

There were 3,520 scored batches of 3,840 scheduled, with eight repeats per scenario. Person 2 had no idle recordings. This excluded all 320 scheduled batches for that person with a positive idle share. The scenario generator used labels only after frozen score arrays, reference models and scoring code had been archived and read back. It sampled 80 distinct recordings per batch. Repetitions, vocabulary definitions and the two unknown-family assignments reuse recordings. The six people are the units for paired comparisons. These are controlled prevalences in development data. Natural deployment prevalence and generalization to independent users remain unmeasured. People 7 and 8 were excluded.

## Reproduction

Preregistration commit 8bd5823 and implementation 06f6494 preceded held release. For each held person the cyclic validation person supplied known-active references. The remaining four supplied up to 12 examples per person per proxy or idle gesture. Within each role, proxy and evaluation unknown classes were disjoint. Validation outputs from six evenly spaced rows per cell were checked natively against the pinned upstream scores and logits. Three simplex projections per cell and role were compared with an independent constrained optimizer on validation data. A fresh production-code replay reproduced all saved arrays exactly before raw private archive verification. Each phase used a 900 CPU-second limit.

Real six-clip validation pilot (wall / CPU seconds) 0.49 / 0.46. Full preparation 78.43 / 77.11. Independent process replay 80.48 / 80.31. Unified scoring including integrity checks 1.29 / 1.29. The preset benchmark regenerates sample memberships from fixed seeds, held ID order and pinned manifests. The released estimate tensor contains aggregate batch outputs and uses axes person, vocabulary, role, prevalence, idle setting, repetition, estimator. Unsupported combinations contain NaN. A separate reducer checked all reported per-person MAEs. [Freeze and code hashes](FREEZE.json) · [Private archive receipt](PRIVATE_READBACK.json) · [Scenarios and outcomes](SUMMARY.json) · [Private batch estimates and verified checksum](SCORED_READBACK.json)

Black-box shift estimation and open-set class-prior estimation have published precedents. The joint estimator improved on raw counting in five of six people, with a pronounced difference in the high-prevalence scenarios. At 90% unknown it estimated 77.67% on average, versus 45.04% from raw rejection. At 0% unknown it overestimated prevalence even when idle was absent. The improvement over a single margin histogram was 1.03 pp. These results support a transfer finding on controlled batches. The prespecified evidence for the added joint-distribution mechanism fell below threshold. [Lipton et al., ICML 2018](https://proceedings.mlr.press/v80/lipton18a.html) · [Garg et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/8d5f526a31d3731a30eb58d5874cf5b1-Paper-Conference.pdf)

## Next question

Screen a rehearsal checklist attached to the receiver: can it tell which configured active command was missing from a short practice session? Compare native command counts, maximum class confidence and multiple-instance pooling on batches with true omissions and repeated distractors. Freeze false-completion and unnecessary-repeat criteria before evaluation. Compare the chance of marking an omitted command complete with the frequency of prompting a person to repeat a command they already performed. [Multiple-instance pooling precedent](https://ieeexplore.ieee.org/abstract/document/8682847)
