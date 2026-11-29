# Choosing between two open-set dispatchers with 24 reviewed recordings

With 24 reviewed recordings per queue, sampling only actions on which two frozen dispatchers disagreed correctly identified the lower-loss dispatcher in **48.71%** of simulated audits in case 2 and **53.46%** in cases 3–5. Uniform whole-queue review achieved **0.00%** and **0.14%** under the registered confidence rule. The remaining disagreement-only audits were inconclusive. No incorrect directional decisions were observed in these draws. Every user improved in both groups. Giving extra reviews to the least-separated radar centroids reduced correct decisions to **31.10%** and **14.46%**. The disagreement sampling gate passed; the ambiguity allocation gate failed. [Frozen protocol](../../research/cloud_20261129_policy_comparison/PROTOCOL.md) · [Audit module](../../research/cloud_20261129_policy_comparison/comparison.py)

The baseline issues the native Inspector + JEDAN command. The challenger keeps a silent input silent and replaces every active command with the nearest known centroid’s class, suppressing it if that class is idle. Each recording has one desired action: its true class if active in the vocabulary, silence otherwise. We assigned cost one to a wrong action, including a missed active command, and zero to a correct action. Equal costs are a study assumption. The comparison asks if the sign of the full-recording mean loss difference can be certified from a small random audit. [Original dispatchers](../cloud_20261128_command_alternative/RUN_REPORT.md)

## Auditing the full queue versus the changed actions

| Sampling design | Correct decision, primary / transfer (%) | Inconclusive (%) | Gain-estimation RMSE (pp) | Mean 95% interval width (pp) | Empirical coverage (%) |
|---|---:|---:|---:|---:|---:|
| All recordings, uniform | 0.00 / 0.14 | 100.00 / 99.86 | 5.19 / 6.37 | 31.01 / 39.48 | 100.00 / 100.00 |
| Changed actions, uniform | 48.71 / 53.46 | 51.29 / 46.54 | 1.67 / 2.74 | 10.47 / 16.97 | 99.47 / 99.51 |
| Changed actions, half to ambiguous third | 31.10 / 14.46 | 68.90 / 85.54 | 1.68 / 2.71 | 16.11 / 25.82 | 100.00 / 100.00 |
| Same strata, proportional allocation | 32.76 / 17.80 | 67.24 / 82.20 | 1.53 / 2.47 | 15.87 / 25.34 | 99.99 / 100.00 |

All four designs used 24 reviews in every queue. Estimated gain weights each sampled stratum by its share of **all** recordings. The stratified designs invert exact hypergeometric tails for gains and losses in each stratum, then combine simultaneous count bounds. These intervals control errors for one queue under random sampling without replacement. Dividing the error budget across more strata gives wider intervals here. Proportional allocation had the smallest gain-estimation RMSE but certified fewer winners than uniform changed-action review. The extra allocation to ambiguous centroids failed to beat either control on average. This result concerns the registered designs and intervals.

| Held person | Primary true gain (pp) | Primary audit correct (%), all / changes / ambiguity | Transfer true gain (pp) | Transfer audit correct (%), all / changes / ambiguity |
|---|---:|---:|---:|---:|
| 1 | 5.67 | 0.00 / 100.00 / 100.00 | 10.19 | 0.05 / 84.08 / 34.59 |
| 2 | 3.50 | 0.00 / 4.69 / 0.00 | 11.23 | 0.11 / 50.26 / 10.38 |
| 3 | 8.83 | 0.00 / 21.92 / 0.05 | 9.22 | 0.00 / 43.05 / 0.72 |
| 4 | 4.58 | 0.00 / 12.11 / 0.00 | 11.28 | 0.21 / 34.88 / 2.03 |
| 5 | 11.00 | 0.00 / 53.66 / 0.39 | 12.78 | 0.44 / 41.75 / 0.57 |
| 6 | 8.45 | 0.00 / 99.90 / 86.13 | 7.76 | 0.00 / 66.72 / 38.48 |

## Recorded policy effects

| Vocabulary | Recordings | Changed actions | Corrected by challenger | Broken by challenger | Native wrong actions | Challenger wrong actions |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 6900 | 1311 | 500 | 11 | 2158 | 1669 |
| 3 | 6900 | 2187 | 743 | 31 | 2975 | 2263 |
| 4 | 6900 | 1649 | 684 | 13 | 2854 | 2183 |
| 5 | 6900 | 2159 | 820 | 45 | 3573 | 2798 |

In case 2 the challenger corrected 500 baseline errors and introduced 11 errors. Of 1,311 differences in actions, 800 changed one wrong action into another. The remaining 5,589 recordings had identical actions; their loss differences were known to be zero before review. On this equal-cost endpoint the challenger had lower full-queue loss in all 24 queues. Thus the study did not test recognition of a truly worse challenger. Zero observed wrong comparisons does not establish zero probability in future audits. The finite-population intervals provide a per-queue coverage guarantee under the specified sampling design.

## Reproducibility and scope

The 24 queues span six held development users and four frozen vocabularies sharing the same 6,900 recordings. Original folds have four source people and the cyclic next person for validation. Users 7–8 were excluded. User means in transfer first average across vocabularies within person. Archived labels simulate adjudication. The 2,048 draws per queue and design estimate audit decision probabilities conditional on that fixed queue, without adding independent people, field sessions or real reviewer time. Model comparison on a fixed labeling budget has established prior art. This study supports the simpler audit on these recordings; the radar-specific allocation supplied no incremental evidence. [Sawade et al., Active Comparison of Prediction Models](https://proceedings.neurips.cc/paper/2012/hash/92fb0c6d1758261f10d052e6e2c1123c-Abstract.html)

Validated cached detector and host outputs were reused. Freeze including draw generation took 5.42 s wall / 5.41 s CPU, the independent archive, interval and sample replay audit 2.58 / 2.58 s, and scoring 0.40 / 0.40 s. These exclude initial model training, historical host inference, archive compression and Drive transfer. A private raw readback verified all 7,462,031 bytes before the single annotation join. Integer combinatorial inversions for small populations and exhaustive enumerations of two-stratum audits checked the interval and variance implementation. [Per-queue outcomes, supports and costs](SUMMARY.json) · [Freeze hashes](FREEZE.json) · [Readback receipt](PRIVATE_READBACK.json)

## Next experiment

Return to dispatch behavior. Test an application that explicitly enables only a subset of known commands. Attach the externally supplied enabled set to the frozen dispatcher, and compare suppression of disabled proposals with reassigning to an enabled candidate supported by the radar detector. Construct all subsets of a single preregistered size independently of the recorded intent, including cases where the intended gesture is disabled. Score enabled correct releases, disabled-gesture false release, idle and unknown triggers separately. This tests a simulated application state; its production frequency and consequences are unmeasured. Avoid review-budget or centroid-ambiguity variants of the closed audit.
