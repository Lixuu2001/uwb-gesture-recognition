# Detecting a wrong demonstration during five-shot UWB enrollment

The competitor check removed the injected example in 73 of 108 contaminated class groups (67.59%). It also removed a valid example from 82 of 108 class groups in the intact banks (75.93%), affecting 35 of 36 intact registrations. In corrupted banks the paired utility difference versus ordinary enrollment was +2.21 percentage points with 6/6 strict person wins. On intact banks the difference was +1.59 points. The localization/false-deletion gate failed, the practical gate passed and the specificity gate failed.

The enrollment adapter inspects fifteen frozen embeddings, five for each of three proposed gestures. For each demonstration it compares its distance to the other four nominal peers with its distance to the five demonstrations of each competing gesture. The check favors deletion when a competing class is closer in at least two radar views. It can remove one example per nominal group. Subsequent nearest-prototype registration uses the original validation threshold and spread rule. The original base receiver gets first choice on each held input. The candidate sees the nominal group labels and their feature vectors. [Protocol](../../research/cloud_20261129_support_quality/PROTOCOL.md) · [Enrollment adapter](../../research/cloud_20261129_support_quality/enrollment.py) · [Native registration](../cloud_20261128_registration_transport/RUN_REPORT.md)

## Recognition and diagnosis

The same six development people occur in three vocabularies, each with two native registration assignments. Each triple was tested intact and with one wrong example in each of its three classes in separate runs. All donor recordings are distinct from the original demonstrations and belong to the same person as the replaced demonstration. We chose cases 2–4 before scoring because all keep idle in the base vocabulary. Utility equally weights correct base classification, correct new-gesture registration and rejection of residual unknown gestures. Class-macro new recall uses only present classes. The contaminated recipient groups, registration assignments and vocabularies are averaged within each person, then the six people receive equal weight. The 108 corrupted banks share 6,900 held recordings across folds.

| Policy | Corrupt U (%) | Base correct (%) | New correct (%) | New macro (%) | Unknown false accept (%) | Clean U (%) | Injected shot removed (%) | Intact groups with a false deletion (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ordinary | 40.97 | 69.50 | 32.15 | 32.15 | 78.72 | 42.59 | 0.00 | 0.00 |
| competitor | 43.19 | 69.50 | 26.21 | 26.21 | 66.15 | 44.19 | 67.59 | 75.93 |
| blind | 41.76 | 69.50 | 29.82 | 29.82 | 74.04 | 43.42 | 16.67 | 75.93 |
| within | 43.60 | 69.50 | 22.66 | 22.66 | 61.35 | 43.97 | 52.78 | 75.93 |
| medoid | 39.16 | 69.50 | 33.13 | 33.13 | 85.16 | 39.84 | 0.00 | 0.00 |
| oracle | 42.44 | 69.50 | 30.87 | 30.87 | 73.06 | 42.59 | 100.00 | 0.00 |

Blind and within-only choose one example in each group flagged by the candidate. They match deletion counts exactly at each enrollment. The robust medoid retains all five examples and sets a center independently for each view. The oracle deletes exactly the known injected example on corruption and preserves the intact bank. This evaluates the cost of deleting it and supplies no replacement demonstration.

| Corrupt comparator | Check minus comparator (pp) | Strict person wins | Worst paired change (pp) |
| --- | --- | --- | --- |
| ordinary | +2.21 | 6 | +0.72 |
| blind | +1.43 | 5 | -0.67 |
| within | -0.42 | 3 | -2.33 |
| medoid | +4.03 | 6 | +1.46 |
| oracle | +0.75 | 4 | -1.75 |

| Held | Corrupt native U | Corrupt check U | Check − native (pp) | Check − robust medoid (pp) | Clean check − native (pp) | Located (%) | Intact false deletion (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 52.64 | 56.82 | +4.18 | +8.02 | +2.22 | 66.67 | 77.78 |
| 2 | 44.14 | 44.86 | +0.72 | +1.91 | -2.29 | 77.78 | 83.33 |
| 3 | 33.11 | 34.34 | +1.23 | +1.46 | +3.04 | 72.22 | 61.11 |
| 4 | 37.40 | 40.06 | +2.66 | +5.23 | +3.50 | 66.67 | 77.78 |
| 5 | 30.34 | 32.73 | +2.40 | +3.30 | +3.70 | 61.11 | 77.78 |
| 6 | 48.22 | 50.31 | +2.10 | +4.27 | -0.62 | 61.11 | 77.78 |

The paired utility change from the injected error under ordinary enrollment was -1.62 points (corrupted minus intact). Reaching a wrong new prototype is possible only after native rejection, so improvements in locating support errors may have a limited effect on the full receiver. Among uncontaminated neighboring groups within damaged banks the competitor check flagged 76.39%. [Per-vocabulary, sample support, per-condition metrics](SUMMARY.json)

The gain reflects a change in which commands are accepted. With a wrong demonstration, unknown false accepts fell from 78.72% to 66.15%, while correct recognition of newly registered gestures fell from 32.15% to 26.21%. Deleting the within-group outlier on the same flagged groups gave 43.60% utility, exceeding the cross-gesture check's 43.19%. A descriptive read of the archived prototypes after scoring found that the mean per-view radius among 269 flagged group occurrences in corrupted banks had a median ratio of 0.897 to its ordinary value. Center and radius changed together. Their individual effects on decisions remain unresolved. The exact competitor-based deletion rule is closed as a label-error detector.

## Scope and reproducibility

The receiver uses measured UWB gesture recordings. The experiment models a specific enrollment mistake by substitution and does not measure how often people make it. All support comes from four training people in each fold, all query recordings from the held person, and the cyclic validation person supplies the native threshold. Users 7–8 were excluded. Development users have been evaluated repeatedly. Robust few-shot learning under support-label noise has prior art. The evidence here is the measured transfer, including recognition cost on intact enrollment. [Liang et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Liang_Few-Shot_Learning_With_Noisy_Labels_CVPR_2022_paper.pdf)

Native clean predictions matched the archived original for every held recording and both assignments in all 18 cells. Source-only pilot time was 2.56 CPU seconds. The full production cells used 237.02 CPU seconds and 238.08 summed wall seconds. This includes encoder inference, enrollment, downstream decisions and saving artifacts. Checkpoint training cost was zero. Independent replay re-encoded the demonstrations and eight held recordings per cell, verified centers, radii and slot selections, and reproduced 6,912 decisions in 13.37 CPU seconds. Initial input hashing, startup and transfer are outside these worker times. The 757,241-byte private archive was byte-verified before one joint scoring release. [Code and input hashes](FREEZE.json) · [Replay](replay.json) · [Private readback](PRIVATE_READBACK.json)
