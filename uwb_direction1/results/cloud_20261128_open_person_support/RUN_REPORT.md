# Open-set recognition when both the user and gesture can be unseen

A simple prespecified comparator using absolute nearest-known distance had 79.09% OSCR against 77.09% for the OSNN distance ratio. Its unknown false acceptance fell from 69.37% to 48.60%, while correctly accepted known gestures fell from 84.92% to 83.11%. These thresholds were calibrated separately to accept at least 95% of known validation gestures. The held users experienced different known acceptance. OSCR integrates across thresholds and also requires correct identification. The absolute-distance finding is a secondary development result on this fixed representation. It motivates a replication using stronger known-class-only features.

The preregistered main candidate required evidence from two different training people. It gave 75.99% OSCR, a 1.10-point reduction relative to OSNN, and improved this contrast in only one of six people. It failed its prospective criterion. Unknown false accepts increased with this rule. Requiring agreement across source people did not improve rejection here. The labels predicted before rejection are identical in all arms. [Preregistered design](../../research/cloud_20261128_open_person_support/PROTOCOL.md) · [OSNN reference](https://doi.org/10.1007/s10994-016-5610-8)

6,900 distinct clips from six repeatedly studied development subjects. Five established six-known/six-unknown vocabulary splits, six held people in each, four people for training and a separate cyclic validation person for thresholds. Only known classes enter the training bank, feature standardization or calibration. Each single-clip descriptor uses three radar views and no trainable encoder. Each case uses the same held clips; the 30 cells share users, recordings and some class assignments. Classes missing from a given user have zero support in the machine-readable results. Users 7–8 supplied no data. Gestures designated unknown within a partition are drawn from this dataset's recorded vocabulary. [Actual ID and class partition logic](../../research/cloud_20261128_open_person_support/experiment.py)

| Confidence rule | OSCR % | AUROC % | Unknown false accept % | Known accepted % | Known correctly accepted % | Known top-1 % |
|---|---:|---:|---:|---:|---:|---:|
| osnn | 77.09 | 82.56 | 69.37 | 92.32 | 84.92 | 88.83 |
| person | 75.99 | 79.88 | 78.12 | 91.68 | 85.23 | 88.83 |
| second_sample | 77.33 | 81.67 | 75.66 | 92.08 | 85.64 | 88.83 |
| shuffle | 77.03 | 81.30 | 75.85 | 91.83 | 85.50 | 88.83 |
| absolute | 79.09 | 86.52 | 48.60 | 90.73 | 83.11 | 88.83 |

OSNN compares nearest same-class distance to nearest rival-class distance. Person replaces the numerator with the distance to a second distinct training person of that predicted class. Second_sample permits both neighbors to be from one person. Shuffle preserves the number of training examples per class and person, but permutes the person labels inside each class. Absolute uses only the distance to the nearest known example. Threshold metrics use the predeclared single validation operating point. AUROC assesses known/unknown separation, and known top-1 excludes rejection.

| Held user | OSNN OSCR % | Two-person OSCR % | Absolute OSCR % | Two-person minus OSNN (pp) | Absolute minus OSNN (pp) |
|---|---:|---:|---:|---:|---:|
| 1 | 84.31 | 85.67 | 84.51 | +1.36 | +0.20 |
| 2 | 80.29 | 78.18 | 86.93 | -2.10 | +6.65 |
| 3 | 72.74 | 72.22 | 78.72 | -0.51 | +5.99 |
| 4 | 70.19 | 70.06 | 68.26 | -0.13 | -1.93 |
| 5 | 86.09 | 83.37 | 84.18 | -2.72 | -1.92 |
| 6 | 68.95 | 66.43 | 71.95 | -2.52 | +3.00 |

Each user summary weights the five class partitions equally. Each overall summary weights the six users equally. The paired secondary absolute-distance gain occurred in four of six users. The absolute rule still accepted almost half of unseen gestures at this operating point, which limits practical use. Source-only nearest-neighbor evidence does not establish an original scoring method or independent external-user generalization. The published same-corpus graph-prototype method has a different protocol; a direct performance ranking would require matching splits and training conditions. [Prior-art review](../cloud_20261011_open_set_subject_generalization_prior_art/RUN_REPORT.md) · [All 30 support counts, case/user metrics and comparisons](SUMMARY.json)

Independent replay reproduced every fold file byte for byte. Direct Euclidean-distance checks independently reconstructed all five scores for 90 held queries without labels. All 30 train/calibration/test ID splits were audited. A private archive of 1,834,832 bytes passed full raw readback before one joint scoring. Computing the 30 folds from the archived per-clip descriptors took 2.82 wall seconds (2.79 CPU); replay took 2.75 wall seconds (2.74 CPU). The earlier feature extraction cost is separate. [Costs](COST.json) · [Feature stage](../cloud_20261128_centered_inverse/COST.json) · [Audit](AUDIT.json) · [Archive index](PRIVATE_READBACK.json)

Next question: does absolute support distance still improve OSCR and reduce false accepts on a stronger encoder trained solely on the known gestures of each fold and class split? Predeclare the encoder, controls (including maximum softmax probability), and known-coverage operating point. Retain the per-user tradeoff and withhold broader claims until replicated.
