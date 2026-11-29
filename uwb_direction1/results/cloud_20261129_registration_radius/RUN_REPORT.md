# Which part of five-shot registration changed open-set utility?

On enrollment banks containing one deliberately wrong demonstration, the previously observed +2.21 percentage-point difference in utility decomposed into +1.46 points from the class radii and +0.76 points from the class centers. Interaction was -0.44 points before allocating half to each component. The radius-dominance criterion passed with a paired radius-minus-center contrast of +0.70 points, positive for 5/6 people. These are decision-level component swaps on a reused development set.

The source-only control retained all five enrollment examples and their original center. It multiplied all new-class spreads by one factor per host, estimated without any received enrollment examples. Factors ranged from 0.914 to 0.980 across 18 hosts. On corrupted enrollment utility changed by +0.94 points (6/6 wins, worst +0.31). New-gesture recall changed by -2.13 points and unknown false acceptance by -4.94 points. The prespecified minimum utility gain was 1 pp and the maximum permitted loss of new-gesture recall was 2 pp. Both limits were missed. The fixed global scaling configuration is closed.

All arms use the frozen original receiver first, followed by three registered gestures on native rejection. Cases 2–4 keep idle among the base classes. All cases share the same six development people and 6,900 recordings. The 36 intact and 108 simulated-error banks preserve the previous five-shot support IDs, donor substitutions and validation cutoff. After a trim, both the mean feature location and the within-class feature spread can change. The four crossed arms exchange those quantities independently using the two archived banks. The radius-only arm keeps the five-shot center, but obtains its class-specific spread from the trimmed bank. The uniform source-scale control uses all five examples in each group for both its center and its spread. The fixed-name arm freezes the ordinary nearest registered class before applying its modified radius. The source-scale arm measures contraction in 30 training-side pseudo-enrollment groups built from base gestures, then applies their mean ratio to every class equally. This uniform contraction implements a global cutoff change up to the native numerical floor. [Preregistration](../../research/cloud_20261129_registration_radius/PROTOCOL.md) · [Routing module](../../research/cloud_20261129_registration_radius/radius.py) · [Preceding enrollment result](../cloud_20261129_support_quality/RUN_REPORT.md)

## Corrupted enrollment

| Bank policy | Utility (%) | Base correct (%) | New correct (%) | New macro recall (%) | Unknown false accept (%) | Changed nearest name on fallback (%) | Issued → reject (%) | Reject → issued (%) | Issued → different class (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ordinary | 40.97 | 69.50 | 32.15 | 32.15 | 78.72 | 0.00 | 0.00 | 0.00 | 0.00 |
| center | 41.95 | 69.50 | 31.80 | 31.80 | 75.45 | 10.03 | 2.15 | 0.47 | 1.52 |
| radius | 42.65 | 69.50 | 26.57 | 26.57 | 68.12 | 19.86 | 6.24 | 0.14 | 2.02 |
| both | 43.19 | 69.50 | 26.21 | 26.21 | 66.15 | 22.69 | 7.28 | 0.16 | 2.12 |
| fixed_name | 42.65 | 69.50 | 25.50 | 25.50 | 67.06 | 0.00 | 7.04 | 0.13 | 0.00 |
| source_scale | 41.91 | 69.50 | 30.02 | 30.02 | 73.78 | 0.00 | 2.68 | 0.00 | 0.00 |

Utility equally weights base accuracy, new-gesture accuracy and rejection of residual unknown gestures. Macro recall averages over present new classes. The nearest-name column is conditional on entering fallback. The final three columns count final action transitions versus ordinary enrollment among all recordings. Registration assignment, vocabulary and then person receive equal weight; the three possible corrupted recipient classes also receive equal weight within assignment.

Class-specific radii changed the proposed nearest gesture on 19.86% of native rejections. Holding the ordinary name fixed produced nearly the same rounded utility (42.65%), but new-gesture recall and unknown false acceptance were both about one point lower. Uniform scaling changed no proposed names.

## Intact enrollment

| Bank policy | Utility (%) | Base correct (%) | New correct (%) | New macro recall (%) | Unknown false accept (%) | Changed nearest name on fallback (%) | Issued → reject (%) | Reject → issued (%) | Issued → different class (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ordinary | 42.59 | 69.50 | 32.12 | 32.12 | 73.84 | 0.00 | 0.00 | 0.00 | 0.00 |
| center | 43.04 | 69.50 | 31.25 | 31.25 | 71.63 | 8.40 | 1.79 | 0.46 | 1.02 |
| radius | 44.35 | 69.50 | 27.27 | 27.27 | 63.71 | 18.34 | 5.58 | 0.11 | 1.38 |
| both | 44.19 | 69.50 | 26.61 | 26.61 | 63.55 | 22.12 | 6.21 | 0.12 | 1.46 |
| fixed_name | 44.21 | 69.50 | 26.46 | 26.46 | 63.33 | 0.00 | 6.12 | 0.10 | 0.00 |
| source_scale | 43.33 | 69.50 | 29.51 | 29.51 | 69.03 | 0.00 | 2.75 | 0.00 | 0.00 |

## Attribution and person variation

| State | Metric | Center contribution (pp) | Radius contribution (pp) | Both − ordinary (pp) | Interaction (pp) |
| --- | --- | --- | --- | --- | --- |
| clean | utility | +0.14 | +1.45 | +1.59 | -0.61 |
| clean | new_correct | -0.77 | -4.75 | -5.52 | +0.21 |
| clean | unknown_false | -1.19 | -9.11 | -10.30 | +2.04 |
| corrupt | utility | +0.76 | +1.46 | +2.21 | -0.44 |
| corrupt | new_correct | -0.35 | -5.58 | -5.93 | -0.01 |
| corrupt | unknown_false | -2.62 | -9.95 | -12.57 | +1.31 |

| Held | Ordinary U (%) | Center U (%) | Radius U (%) | Both U (%) | Source-scale U (%) | Source-scale Δ (pp) | Radius − center contribution (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 52.64 | 55.10 | 55.88 | 56.82 | 54.14 | +1.49 | +0.78 |
| 2 | 44.14 | 45.21 | 44.28 | 44.86 | 44.54 | +0.40 | -0.93 |
| 3 | 33.11 | 33.70 | 34.04 | 34.34 | 33.60 | +0.49 | +0.34 |
| 4 | 37.40 | 37.70 | 39.57 | 40.06 | 39.49 | +2.10 | +1.87 |
| 5 | 30.34 | 30.34 | 32.36 | 32.73 | 30.65 | +0.31 | +2.02 |
| 6 | 48.22 | 49.65 | 49.76 | 50.31 | 49.05 | +0.83 | +0.10 |

Each component contribution averages the change when that component is swapped first and when it is swapped second. The contributions sum to the joint gain. Interaction is the joint change minus the two single swaps from the ordinary bank. Positive contributions to unknown false acceptance indicate increased false releases. Each group's paired outcomes, label supports and thresholds are traceable to the frozen bank and prediction records. [Per-condition metrics and paired effects](SUMMARY.json)

## Reproducibility and scope

The real-data source pilot used 2.25 CPU seconds. Production used 259.69 CPU seconds and 261.01 summed wall seconds inside the workers, including feature extraction and writing results. All checkpoints were reused. The two historical corner policies matched on every held query. Independent replay rebuilt calibration on all 18 hosts, re-encoded a deterministic eight-query subset per host and verified all 6,912 actions and nominations. Replay took 7.46 CPU seconds. Startup, initial input hashing and private transfer are outside the reported worker times. Private archive size was 160,688 bytes, verified by download before the single joint scoring release. [Freeze](FREEZE.json) · [Private archive receipt](PRIVATE_READBACK.json) · [Replay](replay.json)

The demonstrations were captured on UWB hardware. Substitution of one wrong gesture is a controlled scenario and its deployment prevalence is unknown. The original enrollment study used the same development subjects. Users 7–8 were excluded and the historical eight-user results are exploratory. Nearest-class acceptance thresholds have prior art; these results quantify a routing mechanism under the stated receiver and vocabulary. [Bendale and Boult, CVPR 2015](https://openaccess.thecvf.com/content_cvpr_2015/html/Bendale_Towards_Open_World_2015_CVPR_paper.html)
