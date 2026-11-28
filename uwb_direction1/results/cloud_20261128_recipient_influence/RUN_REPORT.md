# Exact training-record deletion effects across people

Removing 10% of each training person's recordings per gesture using validation loss produced **93.8407%** user-equal six-person accuracy. Keeping the complete training set for the same GAP64 readout produced **93.8432%**. The observed difference was −0.0025 percentage points, with two wins, three ties and one loss. The registered recognition spending gate failed, closing the exact configuration. The source mechanism result remains positive.

## Source-person mechanism test

From 880 real clips, all six two-person training combinations predicted the loss change caused by deleting each training record. The two remaining people supplied independent recipient losses conditional on the shared fitted model. The six combinations overlap in participants. They are descriptive comparisons, without an independence-based significance claim. The correlation after adjusting within person/gesture for the training loss and leverage averaged 0.1389, positive in 6/6 pairs. Direct record-removal refits reproduced the formula to a maximum absolute difference of 4.97e-15. An actual 10% refit selected by one recipient lowered squared loss on the other recipient. Values below are reductions in mean sum-of-squares over one-hot output coordinates, averaged over the three assignments in which the person was the final evaluator.

| Selector evaluation recipient | Benefit over keeping all | Benefit over high-loss deletion | Benefit over random deletion |
|---|---|---|---|
| 3 | +0.02285 | +0.00386 | +0.01899 |
| 4 | +0.01721 | +0.01983 | +0.01079 |
| 5 | +0.02521 | +0.03191 | +0.02400 |
| 6 | +0.01412 | -0.00506 | +0.01101 |

Across people these reductions were 0.01985, 0.01264 and 0.01620. The mechanism and action gates passed. This finding is specific to the fixed raw-feature ridge and squared loss. [Source protocol](../../research/cloud_20261128_recipient_influence/SCREEN.md) · [Per-pair results and both recipient directions](SOURCE_CHECK.json)

## Complete development recognition

Each person tested once. The next person in cyclic order supplied validation labels for ranking the deletion benefits. Four other people supplied the training clips. The frozen backbone had originally trained using that full four-person source pool. The deletion applied to the downstream readout. No user 7–8 entered the study. All 6,900 predictions were frozen and raw-read back before the one joint classification release. The matching GAP controls used the same encoder, ridge implementation, penalty and per-cell deletion budget where applicable. The native column uses the originally saved GAP64 outputs. The last two columns give descriptive accuracy for the raw selector's own classifier. [Recognition protocol](../../research/cloud_20261128_recipient_influence/RECOGNITION.md)

| Person | Clips | Absent class (0-based) | influence | all | loss | random | permuted | native | raw_all | raw_selected |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1200 | none | 98.4167 | 98.4167 | 98.4167 | 98.4167 | 98.4167 | 98.4167 | 89.2500 | 90.5000 |
| 2 | 1000 | 10,11 | 98.4000 | 98.4000 | 98.4000 | 98.4000 | 98.4000 | 98.7000 | 93.6000 | 93.7000 |
| 3 | 1200 | none | 90.5000 | 90.4167 | 90.5000 | 90.3333 | 90.4167 | 90.0000 | 82.7500 | 81.0833 |
| 4 | 1200 | none | 94.9167 | 94.8333 | 94.5833 | 94.8333 | 94.9167 | 94.2500 | 80.0000 | 81.6667 |
| 5 | 1200 | none | 96.0833 | 96.0833 | 96.0833 | 96.0833 | 96.0833 | 96.0000 | 91.4167 | 90.2500 |
| 6 | 1100 | 3 | 84.7273 | 84.9091 | 84.6364 | 84.8182 | 84.6364 | 84.6364 | 75.7273 | 75.7273 |
| mean |  |  | 93.8407 | 93.8432 | 93.7699 | 93.8141 | 93.8116 | 93.6672 | 85.4573 | 85.4879 |
| worst |  |  | 84.7273 | 84.9091 | 84.6364 | 84.8182 | 84.6364 | 84.6364 | 75.7273 | 75.7273 |

Every present class had 100 clips. Accuracy counts correct predictions across all records for the person. Present-class macro recall averages class recalls only over classes present for that person. Their numerical values coincide in these folds. Mean weights all six people equally. Each arm's worst value is the minimum per-person accuracy. [Per-class support, recalls and per-person paired deltas](SUMMARY.json)

| Comparator | Mean delta (pp) | Worst delta (pp) | Wins / ties / losses |
|---|---|---|---|
| all | -0.0025 | -0.1818 | 2 / 3 / 1 |
| loss | +0.0707 | +0.0000 | 2 / 4 / 0 |
| random | +0.0265 | -0.0909 | 2 / 3 / 1 |
| permuted | +0.0290 | +0.0000 | 2 / 4 / 0 |
| native | +0.1735 | -0.3000 | 4 / 1 / 1 |

The rule required a mean gain of ≥0.5 pp, ≥4/6 strict gains and a worst paired change of ≥−2 pp against each matched and native comparator. Reusing the loss-based selector yielded little change in held recognition. The native comparison (+0.1735 pp) includes the effect of changing readout. The untouched historical eight-user study remains exploratory. Influence measurement and validation-based reweighting have established precedents. The present findings do not validate an original accuracy contribution. [Koh and Liang](https://proceedings.mlr.press/v70/koh17a.html) · [Ren et al.](https://proceedings.mlr.press/v80/ren18a.html)

## Cost and reproducibility

The source pilot, production and fresh replay took 6.20, 3.78 and 3.43 wall seconds including input hashing and numeric checks. Recognition production took 13.37 wall / 13.27 CPU s, with 9.15 CPU s for the selector, 0.38 s for fitting the shared set of readouts and 1.59 s for inference across the arms. Recognition replay took 13.38 wall / 13.37 CPU s. Independent recognition audit used 2.14 wall / 2.13 CPU s. Exact IDs, folds, selectors, coefficients, native outputs and blind predictions are archived. Both runs reproduced every numerical archive byte-for-byte. All 12 recognition model and score files passed hash checks before the held-label release. Source and recognition archives were restored privately and compared byte-for-byte (3,661,764 and 6,429,258 bytes). Network time and prior backbone training are separate. Existing GAP feature extraction took 99.03 CPU s. The historical cost record provides no isolated training cost for the native GAP-only model. [Timing and admission](COST.json) · [Audit](AUDIT.json) · [Source archive](SOURCE_READBACK.json) · [Recognition archive](PRIVATE_READBACK.json) · [Cached features](../cloud_20261128_bit_error_dependence/COST.json) · [Historical costs](../cloud_20261106_mmd_loso6_result/COST_REPORT.json)

The score launcher first attempted to start a missing external time executable. No scorer process or lock was created by that attempt. A Python child-resource timer then launched the single successful scoring invocation.

## Next method

Investigate transfer from a time-series encoder trained on synthetic data. The Mantis author repository identifies the MantisPlus checkpoint and the CauKer synthetic pretraining set. Compare the fixed pretrained representation with the same architecture initialized randomly on identical radar signals, and with the frozen supervised readout. The author repository resolves to commit 23ecfe493830db177546ef159947de7d79a573bd. The current environment's direct HTTP and Git requests to the checkpoint host returned HTTP 403. No weights were loaded and no transfer runs were launched. An accessible author distribution or a separately specified, bounded synthetic-training comparison is required before empirical claims. A locally trained small encoder would constitute a separate experiment. [Mantis paper](https://proceedings.mlr.press/v306/feofanov26a.html) · [Author implementation](https://github.com/vfeofanov/mantis/tree/23ecfe493830db177546ef159947de7d79a573bd) · [CauKer generator](https://github.com/ShifengXIE/CauKer)
