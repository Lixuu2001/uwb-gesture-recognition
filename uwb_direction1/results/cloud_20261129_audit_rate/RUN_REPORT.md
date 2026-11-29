# Measuring the error fraction of a new user’s issued commands with 24 reviews

For the same 24 randomly reviewed commands, the source-trained audit module reduced the exact root mean squared error (RMSE) of the estimated queue error rate from **9.57 to 5.13 percentage points** in the primary vocabulary. Transferring the same tables to three other vocabularies reduced RMSE from **9.67 to 5.40 points**. All six development users improved in both comparisons. The approximate 95% interval covered the true fraction on **78.66%** of draws for case 4, held person 1, below the preregistered 80% minimum. We close the registered point-estimate-and-interval package. The point-estimation gain stands. [Protocol](../../research/cloud_20261129_audit_rate/PROTOCOL.md) · [Same-budget stratified control](../../research/cloud_20261129_audit_rate/STRATIFIED_CONTROL.md)

The estimand is the fraction of **all issued active commands** in a person’s finite backlog that differ from the archived true intent. A wrong name for a known gesture and a command issued on an unknown or idle movement each count as one error. The probability of issuing a command conditional on an unknown gesture has a different denominator. These experiments estimate the former quantity.

The module assigns a risk to each issued command using its rejection margin and whether another gesture centroid is closer than the issued class. Eight probabilities were fitted once per fold using case-2 source people. At review time, it averages predictions over the full backlog, then adds the average observed error minus predicted risk on the 24 reviewed commands. This correction is design-unbiased under uniform sampling without replacement. The module exposes a batch interface accepting only sampled labels. [Adapter](../../research/cloud_20261129_audit_rate/estimator.py)

## Results at the same review workload

| Estimator | Reviews per queue | Primary RMSE (pp) | Transfer RMSE (pp) | Primary / transfer interval coverage |
|---|---:|---:|---:|---:|
| Random audit only | 24 | 9.57 | 9.67 | 94.44% / 94.59% |
| Margin with random residual correction | 24 | 7.31 | 8.09 | 94.12% / 94.51% |
| Margin and centroid with random residual correction | 24 | 5.13 | 5.40 | 91.02% / 91.39% |
| Four risk strata, six random reviews each | 24 | 5.69 | 5.47 | — |
| Source predictor only | 0 | 4.29 | 7.29 | — |

Primary / transfer average absolute errors across simulated audits were 4.07 / 4.28 pp with the full module and 7.64 / 7.71 pp with simple random audit. The full module reduced exact RMSE by 46.37% / 44.16% versus random and 29.79% / 33.22% versus margin alone. The margin ablation lost to the full module for all six people in each group. The source predictor alone had lower error in the primary vocabulary (4.29 pp) and higher transfer error (7.29 pp); its average transfer bias was −6.17 pp. It has no design-based uncertainty estimate.

Risk-stratified sampling also performed well. The full correction had 9.78% lower mean RMSE and five user wins in the primary vocabulary. In transfer it had only 1.29% lower mean RMSE and two user wins. The preregistered separate superiority criterion versus stratification failed. The incremental centroid precision criterion was met numerically but the compound centroid gate required the practical coverage gate as well.

Mean 95% interval widths were 19.99 / 21.22 pp for full correction and 39.45 / 39.91 pp for random audit. Exact point-estimate variances use all possible uniform audits and the finite-population correction. Coverage, mean absolute errors and widths use 2,048 fixed simulated draws per queue. Repeated draws approximate sampling behavior for these particular queues. They do not increase the number of independent users.

| Held person | Case 2 RMSE, random / full (pp) | Transfer RMSE, random / full (pp) | Case 2 full coverage | Worst transfer queue coverage |
|---|---:|---:|---:|---:|
| 1 | 8.38 / 4.65 | 9.61 / 5.10 | 87.16% | 78.66% |
| 2 | 9.85 / 5.50 | 9.82 / 5.65 | 91.41% | 83.35% |
| 3 | 10.00 / 3.66 | 9.65 / 5.91 | 89.89% | 91.21% |
| 4 | 10.05 / 5.64 | 9.46 / 6.05 | 94.58% | 89.55% |
| 5 | 9.74 / 4.46 | 9.64 / 3.63 | 90.82% | 86.62% |
| 6 | 9.42 / 6.89 | 9.84 / 6.07 | 92.24% | 91.11% |

## Population and reproducibility

| Vocabulary | Issued commands | Errors | Wrong known names | Unknown activations (excluding idle) | Idle activations |
|---|---:|---:|---:|---:|---:|
| 2 | 3971 | 1893 | 557 | 1336 | 0 |
| 3 | 4271 | 2521 | 796 | 1725 | 0 |
| 4 | 4277 | 2479 | 727 | 1750 | 2 |
| 5 | 5223 | 3151 | 1006 | 2033 | 112 |

Every cell had at least 24 issued commands; all 24 backlogs were scored. Source probabilities used 256 hash-selected clips per source person and the subset on which the frozen host issued commands. The held person and cyclic validation person contributed no fitting samples. The native source recognizer had already trained on the source users, making transport calibration relevant. Each user has a separate untouched held backlog for each of four frozen vocabularies. Reported means weight the transfer cases within each person first, then each person equally. The vocabularies reuse the same six development people and underlying clips. Subjects 7–8 were excluded. Historical eight-person findings are exploratory. Offline adjudication used archived intents; the workload counts labels requested, without measured reviewer time or human disagreement.

Source replay, fitting, draw construction and per-queue writes used 70.62 s wall / 70.29 s CPU across folds. Frozen-input audit took 0.23 s wall and scoring took 0.16 s. These exclude Drive transfer, initial hashing and the historical cost of the cached base predictions. All 30 source/queue payloads, including sample IDs, source errors and draw indices, were privately archived and byte-verified before the held join. Independent sampling-inclusion calculations agreed with the variance formula. The descriptive unknown/idle counts were made mutually exclusive from frozen totals after scoring; case 5 treats idle as outside its vocabulary. This affected no errors, estimates or gates. [All counts, per-class support and queue statistics](SUMMARY.json) · [Freeze manifest](FREEZE.json) · [Readback receipt](PRIVATE_READBACK.json)

The finite-population difference estimator and prediction-powered bias correction have established precedents. The demonstrated contribution here is evidence about which existing radar diagnostics improve point estimation on this corpus. Independent deployment evidence and a reliably calibrated small-sample interval are still missing. [Angelopoulos et al.](https://pubmed.ncbi.nlm.nih.gov/37943906/)

## Next question

Move from prevalence estimation to comparing two dispatch policies before rollout. A command on which both policies take the same action contributes exactly zero to their paired loss difference. Screen whether spending reviews on changed commands can identify a better policy or correctly report an inconclusive comparison at a fixed label budget. Use two pinned dispatch policies with explicit loss for silence, wrong names and unknown triggers; compare with uniform paired review and a simple uniform-disagreement audit. Freeze the decision rule, interval coverage and review costs before using outcomes. Active model comparison already has methodological precedent. [Sawade et al.](https://proceedings.neurips.cc/paper/2012/hash/92fb0c6d1758261f10d052e6e2c1123c-Abstract.html)
