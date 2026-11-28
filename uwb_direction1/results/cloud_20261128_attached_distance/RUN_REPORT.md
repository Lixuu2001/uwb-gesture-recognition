# An optional echo-distance gate on the existing host classifier

Adding the distance signal to the original three-view Inspector raised equal-user OSCR from 46.74% to 49.29% in a short-training, six-person LOSO experiment. Five of six users improved. At the known-validation operating point, unknown false acceptance fell by 6.34 percentage points while correct-known acceptance fell by 0.41 points. Distance alone reached 47.46% OSCR and accepted fewer unknown gestures than the combined gate, at a further cost to correctly accepted known gestures. The host reached 55.58% known top-1 before rejection, so this experiment does not estimate the effect for a fully trained Inspector.

The five-partition OSNN host gained 4.23 OSCR points, with gains in all six users after averaging partitions. The stronger twelve-class fixed-tail host showed no operating-point benefit on error rejection. Its area under risk–coverage worsened from 1.225% to 1.348% (lower is better). The demonstrated gains concern open-set rejection, and are developmental. Replication on the paper-budget original Inspector is the next research question.

The existing classifier supplies the gesture ID. Its original confidence and the negative distance to the nearest known training echo are scaled using the median and IQR of a separate known validation person, then summed with fixed equal weight. Every arm uses its own threshold calibrated to accept at least 95% of known validation clips. Test people contribute no threshold information and can have different achieved coverage. Three-way comparisons hold all pre-rejection class IDs constant. The distance-only arm also uses the original host's class labels. [Gate and inference usage](../../research/cloud_20261128_attached_distance/README.md) · [Prospective registration](../../research/cloud_20261128_attached_distance/PROTOCOL.md)

## Original three-view classifier and deep inspectors

Case 1 has six known and six unknown gestures. Six new person-disjoint hosts use the original MultiViewOSRNet, per-class/view inspectors and native anomaly score. This CPU integration run used default mean pooling, eight examples per available training-person/known-class cell and three epochs at each stage. It does not reproduce the 150/40-epoch paper-budget model. Both arms operate on the very same six checkpoints and known-only training supports. Native known top-1 before rejection was 55.58%. All table entries below are percentages.

| Rule | OSCR ↑ | Known AUROC ↑ | Unknown false accept ↓ | Known coverage | Correct known accepted ↑ |
|---|---|---|---|---|---|
| host | 46.74 | 68.42 | 81.12 | 92.43 | 54.87 |
| attached | 49.28 | 79.48 | 74.77 | 93.28 | 54.46 |
| distance | 47.46 | 81.85 | 71.86 | 93.01 | 53.33 |

Paired change by held person for OSCR ↑, in percentage points.

| Held user | Original | Attached | Change (pp) |
|---|---|---|---|
| 1 | 37.49 | 40.70 | +3.21 |
| 2 | 59.95 | 66.36 | +6.41 |
| 3 | 42.07 | 43.59 | +1.51 |
| 4 | 49.20 | 48.80 | -0.40 |
| 5 | 45.21 | 47.15 | +1.95 |
| 6 | 46.52 | 49.10 | +2.58 |

## Archived development fixed-tail classifier

All twelve gestures belong to the original vocabulary. The test concerns withholding errors on a held-out person. Twelve validation/test logit files were recovered against the canonical member hashes from six private development-fold archives. The historical eight-person evaluator was never invoked. Host-only confidence is the largest softmax probability from those original logits. Native known top-1 before rejection was 94.26%. All table entries below are percentages.

| Rule | Known coverage | Wrong accepted / all ↓ | Correct known accepted ↑ | Errors / accepted ↓ | Error AUROC ↑ | Area under risk–coverage ↓ |
|---|---|---|---|---|---|---|
| host | 91.06 | 2.47 | 88.59 | 2.63 | 91.35 | 1.23 |
| attached | 91.06 | 2.47 | 88.59 | 2.63 | 89.43 | 1.35 |
| distance | 91.32 | 3.95 | 87.36 | 4.28 | 65.37 | 2.87 |

Paired change by held person for Area under risk–coverage ↓, in percentage points.

| Held user | Original | Attached | Change (pp) |
|---|---|---|---|
| 1 | 0.09 | 0.09 | -0.00 |
| 2 | 0.02 | 0.02 | +0.00 |
| 3 | 4.31 | 4.54 | +0.24 |
| 4 | 0.53 | 0.54 | +0.01 |
| 5 | 0.18 | 0.68 | +0.50 |
| 6 | 2.22 | 2.21 | -0.01 |

## Prior five-partition OSNN classifier

The previous open-set study froze five six-known/six-unknown partitions × six people. We used its exact original predictions, distance ratio and absolute distances, with a new frozen fusion rule. The immediately preceding analysis of these same people motivated the fusion, which limits independent evidential weight. Native known top-1 before rejection was 88.83%. All table entries below are percentages.

| Rule | OSCR ↑ | Known AUROC ↑ | Unknown false accept ↓ | Known coverage | Correct known accepted ↑ |
|---|---|---|---|---|---|
| host | 77.09 | 82.56 | 69.37 | 92.32 | 84.92 |
| attached | 81.33 | 88.35 | 45.39 | 90.98 | 84.04 |
| distance | 79.09 | 86.52 | 48.60 | 90.73 | 83.11 |

Paired change by held person for OSCR ↑, in percentage points.

| Held user | Original | Attached | Change (pp) |
|---|---|---|---|
| 1 | 84.31 | 87.27 | +2.96 |
| 2 | 80.29 | 87.90 | +7.61 |
| 3 | 72.74 | 78.19 | +5.45 |
| 4 | 70.19 | 72.34 | +2.14 |
| 5 | 86.09 | 88.57 | +2.47 |
| 6 | 68.95 | 73.70 | +4.75 |

Each person has equal weight. For OSNN the five reused class partitions have equal weight within that person. Missing classes, correct/accepted denominators and every fold's metrics are in the score file. OSCR counts a known–unknown ranking as successful only when the known example also has the right class. FAR divides unknown gestures accepted as known by all unknown gestures. Correct-known acceptance divides correctly classified and accepted known gestures by all known gestures. Fixed-tail accepted risk divides accepted errors by accepted clips; wrong accepted/all uses all clips. For the always-predict fixed-tail baseline, coverage is 100% and accepted risk equals 100% minus its native top-1. Development involved users 1–6 only. Earlier eight-person results remain exploratory.

All 42 fold files matched fresh replay byte for byte. Each deep Inspector checkpoint was reloaded and the deployed off/on raw-pulse adapter tested in every fold. The private archive includes fitted gate states, all six Inspector networks and banks, cached original tail outputs, and blinded paired predictions. Private raw readback preceded a new, joint score release. The original source snapshot is intact. [All fold results](SUMMARY.json) · [Audit](AUDIT.json) · [Cost by fold](COST.json) · [Private readback](PRIVATE_READBACK.json)

Native short-training and batched inference took 246.0 s wall and 427.5 s CPU across six folds. Reloaded inference and gate recomputation took 89.6 s wall and 160.4 s CPU. The initial audit required every calibration person to have all six known gestures; user 2 lacks one. The corrected audit verifies the exact expected IDs including missing classes and passed on the same frozen outputs before scoring.
