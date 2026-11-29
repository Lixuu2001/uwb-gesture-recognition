# Can three mislabeled radar streams be put back in order?

Across six development users, the seven-band receiver changed correct known-command release by **+36.36 pp** and unknown false release by **+2.29 pp** versus leaving the five simulated faulty orders as received. With clean wiring, correct release changed by **-8.17 pp** on average and **-17.70 pp** for the worst person. The practical gate and the added-value gate against energy alone both failed.

The module compares the range-energy distribution of each incoming stream against three source templates. It applies the lowest-cost one-to-one assignment once at startup. The scalar control uses total energy. The oracle knows the original wiring. We freeze the existing case-2 Inspector + JEDAN decisions and acceptance thresholds. [Implementation](../../research/cloud_20261129_radar_order/receiver.py) · [Preregistration](../../research/cloud_20261129_radar_order/PROTOCOL.md)

## Mean outcomes per user

| Wiring | Receiver | Correct known (%) | Present-class macro recall (%) | Wrong known (%) | Unknown false release (%) | Idle false release (%) | Original decision retained (%) | Exact order (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| miswired | forward | 26.06 | 27.02 | 11.97 | 31.30 | 0.00 | 59.05 | 0.00 |
| miswired | energy | 63.81 | 64.70 | 20.87 | 32.98 | 0.00 | 91.98 | 79.17 |
| miswired | profile | 62.41 | 63.12 | 20.61 | 33.59 | 0.00 | 91.68 | 75.00 |
| miswired | oracle | 70.59 | 71.31 | 20.91 | 37.96 | 0.00 | 100.00 | 100.00 |
| clean | forward | 70.59 | 71.31 | 20.91 | 37.96 | 0.00 | 100.00 | 100.00 |
| clean | energy | 63.81 | 64.70 | 20.87 | 32.98 | 0.00 | 91.98 | 79.17 |
| clean | profile | 62.41 | 63.12 | 20.61 | 33.59 | 0.00 | 91.68 | 75.00 |
| clean | oracle | 70.59 | 71.31 | 20.91 | 37.96 | 0.00 | 100.00 | 100.00 |

Known release uses all known active commands in the denominator, including rejected recordings. Macro recall first averages the fraction released correctly within each present active class. Unknown and idle false release use their respective clip counts. Within a person, startup batches and applicable wiring states receive equal weight. The final average weights each person with support equally. For idle false release the denominator includes five people. Person 2 had no idle clips.

## What happened to each person?

| Held person | Faulty wiring correct known, forward / energy / profile (%) | Profile minus forward (pp) | Profile minus energy (pp) | Faulty wiring unknown, forward / profile (%) | Clean correct known, forward / profile (%) | Profile exact order on clean startups |
|---|---|---:|---:|---|---|---:|
| 1 | 3.19 / 48.74 / 48.74 | +45.55 | +0.00 | 1.02 / 5.08 | 63.03 / 48.74 | 3/4 |
| 2 | 21.12 / 85.98 / 85.98 | +64.86 | +0.00 | 32.08 / 30.20 | 85.98 / 85.98 | 4/4 |
| 3 | 32.15 / 61.21 / 69.16 | +37.01 | +7.94 | 48.98 / 57.48 | 69.16 / 69.16 | 4/4 |
| 4 | 43.54 / 71.68 / 53.98 | +10.44 | -17.70 | 37.83 / 39.58 | 71.68 / 53.98 | 2/4 |
| 5 | 38.73 / 44.32 / 45.68 | +6.95 | +1.36 | 48.73 / 55.75 | 62.73 / 45.68 | 1/4 |
| 6 | 17.61 / 70.94 / 70.94 | +53.33 | +0.00 | 19.16 / 13.45 | 70.94 / 70.94 | 4/4 |

Strict correct-release wins were 6/6 against forwarding and 2/6 against energy alone. Against energy alone the profile changed correct known release by -1.40 pp and unknown false release by +0.62 pp in the five faulty orders. The preregistered thresholds are in the protocol. The 24 startup batches provide four repeated assessments per person; the wiring permutations share startup and evaluation clips.

## Evaluation population and cost

The input manifest contained people 1–6. Four source people supplied 64 unlabeled clips each for each fold. The cyclic validation person supplied no template or startup examples. The held person supplied four disjoint 16-clip unlabeled startup batches and 256 further hash-selected evaluation clips. Across folds, 1,536 distinct recordings supplied downstream outcomes. The sorted hash simulates startup sampling across the available recordings; actual field chronology and device restarts are unobserved. Subjects 7–8 were excluded. The original host uses previously frozen checkpoints. These repeatedly studied development people do not constitute an independent deployment cohort.

| Person | Support by native class ID 0–11 | Absent active IDs |
|---|---|---|
| 1 | 25, 20, 19, 18, 26, 24, 22, 23, 18, 16, 26, 19 | none |
| 2 | 26, 24, 21, 28, 34, 20, 31, 29, 26, 17, 0, 0 | 10 |
| 3 | 19, 22, 23, 23, 16, 22, 17, 27, 20, 25, 20, 22 | none |
| 4 | 18, 18, 20, 17, 30, 19, 18, 24, 25, 22, 22, 23 | none |
| 5 | 24, 24, 19, 24, 20, 23, 26, 17, 15, 18, 26, 20 | none |
| 6 | 24, 29, 22, 0, 17, 26, 25, 27, 28, 20, 18, 20 | none |

Calibration including descriptors, template fitting and assignment checks took 0.43 s wall / 0.42 s CPU across all folds. Checkpoint construction and hash verification took 1.08 / 0.71 s. All six orders of downstream inference plus native-decision comparison took 88.56 / 88.41 s. The independent input and assignment audit took 0.45 / 0.45 s. Shared one-time input checks and Drive transfer are outside these timings. Clean native decisions matched archived checkpoint decisions on all 1,536 query IDs before score release. No neural training was required. [Full outcomes, timings and supports](SUMMARY.json) · [Frozen code and output hashes](FREEZE.json) · [Private raw-readback receipt](PRIVATE_READBACK.json)

The corpus documents left, top and right X4 sensors. Signal-based position identification has earlier precedent in accelerometry. This test measures software stream reordering at a fixed acquisition geometry. It cannot establish resilience to actual sensor relocation, real cabling fault frequency, or method priority. [UWB-Gestures acquisition](https://www.nature.com/articles/s41597-021-00876-0) · [Kunze et al.](https://www.dfki.de/en/web/research/projects-and-publications/publication/6534)

The corrected rows coincide across the faulty and clean conditions because reindexing the incoming streams reindexes the same matching costs. For an untied optimum, the matcher delivers the same physical order to the host regardless of the presented port labels. Thus the key source of failure here is a startup batch assigned the wrong physical identities. Six of the 24 clean startup batches were reassigned incorrectly. With correct wiring the profile receiver lost 17.70 points on person 4 and 17.05 on person 5. Even under faulty wiring the simpler energy receiver recovered the original order on 19/24 startup batches, compared with 18/24 for the profile. Close this fixed configuration.

The first score-release process stopped at person 2 before it emitted any score table because it assumed every person had idle recordings. The repaired release represents that secondary rate as missing, retained the original lock and resumed from the same verified archive. The preregistered known and unknown metrics, candidate, sample IDs and predictions were unchanged. [Release correction](https://github.com/Lixuu2001/uwb-gesture-recognition/commit/40408b2)

## Next question

Can a fixed budget of reviewed commands estimate the fraction of all issued commands that were wrong for a new user? The earlier top-risk queue measured how many errors it could find, which does not measure error prevalence in the whole queue. Screen a module that combines a source-fitted error predictor with a probability sample of audited commands. Compare its estimation error and interval coverage with simple random audit and an estimate from the predictor alone. Freeze the review budget, cases, draws and missing-stratum rule before using held outcomes. Bias correction with labeled residuals has a published precedent. [Earlier error discovery study](../cloud_20261128_command_review/RUN_REPORT.md) · [Angelopoulos et al., Prediction-powered inference](https://pubmed.ncbi.nlm.nih.gov/37943906/)
