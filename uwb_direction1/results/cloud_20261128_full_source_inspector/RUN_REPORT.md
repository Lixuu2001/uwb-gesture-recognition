# Echo-distance rejection on an original Inspector trained on all available known source gestures

On the full-source, case-1 Inspector, the echo gate moved the equal-person area under the open-set classification rate curve (OSCR) from 67.21% to 69.23% (+2.02 percentage points, 5/6 people improved). Unknown false acceptance moved from 65.34% to 54.81%. Correctly accepted known gestures moved from 72.69% to 72.54%. The configuration met the preregistered spending rule.

Before rejection, the retrained original host correctly named 73.94% of known gestures, compared with 55.58% under the previous short training schedule. Each arm in the present trial uses identical gesture predictions, weights, source data and held people. The paired comparisons measure the incremental value of the rejection rule. [Previous trial](../cloud_20261128_attached_distance/RUN_REPORT.md)

## Paired results

All entries in the first table are percentages averaged equally over people. Each arm has its own cutoff accepting at least 95% of the separate known validation person. The six held sets contain 6,900 recordings in total. The held person’s actual coverage is measured. False acceptance is the proportion of unknown gestures released as known. Correct-known acceptance has all held known clips in its denominator. OSCR is the probability that a random known clip is correctly classified and outranks a random unknown clip, counting ties at half credit.

| Score on the same original class IDs | OSCR ↑ | Known AUROC ↑ | Unknown false acceptance ↓ | Known acceptance | Correct known acceptance ↑ | Worst-person OSCR |
|---|---:|---:|---:|---:|---:|---:|
| Original Inspector | 67.21 | 81.70 | 65.34 | 92.42 | 72.69 | 55.94 |
| Inspector + echo distance | 69.23 | 85.81 | 54.81 | 92.07 | 72.54 | 57.58 |
| Echo distance only | 65.23 | 84.87 | 50.81 | 90.82 | 69.54 | 54.67 |
| NNGuide on learned features | 49.72 | 60.90 | 89.84 | 94.19 | 71.32 | 40.71 |
| Inspector + learned distance | 66.03 | 80.23 | 65.07 | 92.11 | 72.63 | 53.77 |

| Person | Known / unknown clips | Native known top-1 | Original OSCR | Attached OSCR | Change (pp) | Unknown FAR change (pp) | Correct-known acceptance change (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 600 / 600 | 75.83 | 66.30 | 68.66 | +2.37 | -5.67 | -0.33 |
| 2 | 500 / 500 | 87.80 | 79.94 | 85.49 | +5.55 | -25.60 | -0.20 |
| 3 | 600 / 600 | 72.33 | 64.51 | 66.99 | +2.49 | +2.67 | +0.00 |
| 4 | 600 / 600 | 72.00 | 65.26 | 63.34 | -1.92 | -5.50 | +0.00 |
| 5 | 600 / 600 | 76.17 | 71.29 | 73.31 | +2.02 | +1.67 | +0.00 |
| 6 | 600 / 500 | 59.50 | 55.94 | 57.58 | +1.64 | -30.80 | -0.33 |

| Spending condition | Observed | Met |
|---|---:|---|
| Mean OSCR gain vs native ≥1 pp | +2.02 pp | yes |
| Mean OSCR gain vs distance alone >0 | +4.00 pp | yes |
| Native OSCR strictly improved for ≥4 of 6 people | 5/6 | yes |
| Mean unknown false acceptance decreased | -10.54 pp | yes |
| Mean correct-known acceptance declined by at most 1 pp | -0.14 pp | yes |

The attached gate’s mean OSCR difference was +3.20 pp against the same fusion formula with neural features and +19.51 pp against NNGuide. On this host and vocabulary the echo gate exceeded both learned alternatives in mean OSCR. The difference supports use of these echo descriptors for the registered case-1 comparison. Descriptor dimensions differ between the two representations. NNGuide already uses neighbor evidence to guide an existing model's confidence. The results test this UWB implementation and do not establish originality of that general idea. [Published algorithm, pinned author implementation and control registration](../../research/cloud_20261128_full_source_inspector/COMPARATORS.md)

## Inputs, training and reproduction

Case 1 fixes gesture IDs 1, 4, 5, 7, 8 and 11 as known. Each fold trains on four people, calibrates on the next person cyclically, and evaluates on the remaining person. Only known training and validation gestures enter fitting and calibration. The echo bank contains 2,300–2,400 source examples per fold. The original Stage-1 checkpoint for that fold supplies initialization. One complete further end-to-end pass uses the original cross-entropy and Adam. Each of the 18 per-view/class Inspector heads is newly fit for 12 epochs. The calibration data and held clips are disjoint by person and recording. Users 7 and 8 played no role. The same development cohort has supported repeated research and only one vocabulary was tested here.

The side module extracts relative echo energy and lag-one correlation from 21 time–range tiles on each of three radars, producing 126 descriptors. It measures Euclidean distance to the nearest standardized source echo, then fuses its negation with the original confidence after known-validation median/IQR scaling. Each accepted clip retains the original class ID. [Runnable host adapter](../../research/cloud_20261128_attached_distance/README.md)

| Held person | Class support in ID order 0–11 | Absent IDs |
|---|---|---|
| 1 | 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100 | none |
| 2 | 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 0, 0 | 10, 11 |
| 3 | 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100 | none |
| 4 | 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100 | none |
| 5 | 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100 | none |
| 6 | 100, 100, 100, 0, 100, 100, 100, 100, 100, 100, 100, 100 | 3 |

The measured paper-scale pilot projected 33.22 wall hours and 58.13 CPU hours just for training. The frozen fallback used original mean pooling. Six-fold encoder training including setup took 733.8 wall seconds, inspector training 232.7 s, and fresh checkpoint inference with gate replay 88.1 s. Learned-feature control extraction and scoring took 323.7 s summed across folds and overlapped with production. The measured tasks consumed 2310.7 process CPU seconds collectively. These counts exclude earlier source-checkpoint training and shared acquisition/preprocessing. [Cost records](COST.json) · [Pilot](PILOT.json)

On 32 single-clip source queries from the first fold, the deployed CPU adapter took a median 8.92 ms with the gate disabled and 9.61 ms with it enabled. The median paired increment was +0.94 ms, including raw descriptor construction and search over 2400 source clips. These local timings exclude acquisition and model loading. [Latency records](LATENCY.json)

Fresh inference from the six saved hosts and gates reproduced the complete primary output archives byte for byte. A separate audit recomputed the calibration distances and thresholds and checked the cutoff decisions, identifiers and derived controls. The weights, gate states, blind predictions, traces, code and split bindings were archived as 58 members in 9 owner-private chunks (109,635,526 bytes). All chunks passed raw readback before a single joint release of held metrics. Replay measures inference reproducibility. [Audit](AUDIT.json) · [Readback manifest](PRIVATE_READBACK.json) · [Complete results and counts](SUMMARY.json) · [Frozen protocol](../../research/cloud_20261128_full_source_inspector/PROTOCOL.md)

## Research decision

Lock the existing gate and test its transport to the other four published known/unknown class partitions using identical original hosts per comparison. Treat any repeated-person evidence as developmental.
