# Cross-person five-shot registration on four additional vocabularies

Across four further gesture vocabularies, registration after rejection changed three-group utility by -3.62 percentage points versus joint prototypes. The paired change was positive for 2/6 development people and 1/4 vocabularies. Correct base and new release were 67.00% and 30.18%. Residual unknown false acceptance was 74.24%, versus 82.42% with joint registration and 49.72% with registration off.

Each row below averages the two original register/unknown assignments within a vocabulary, the four vocabulary means within a person, and then the six people equally. The three-group utility equally weights correct release of old gestures, correct release of newly enrolled gestures and rejection of residual unknowns. Each rate uses every query in the relevant group. The earlier positive case was excluded. These 48 paired evaluations reuse 6,900 distinct clips and six development people. Neither the 48 settings nor their 55,200 assignment-level decisions constitute independent samples.

| Decision rule | Correct base ↑ (%) | Correct new ↑ (%) | Residual false acceptance ↓ (%) | Three-group utility ↑ (%) | Base labeled new (%) |
|---|---:|---:|---:|---:|---:|
| Frozen Inspector + JEDAN, registration off | 67.00 | 0.00 | 49.72 | 39.09 | 0.00 |
| Joint base and registered prototypes | 70.68 | 45.56 | 82.42 | 44.61 | 9.37 |
| Frozen base first, then registration | 67.00 | 30.18 | 74.24 | 40.98 | 5.76 |
| Registered classes first, then frozen base | 34.58 | 62.77 | 74.24 | 41.04 | 53.09 |
| Base prototypes first, then registration | 75.01 | 11.91 | 82.42 | 34.83 | 1.04 |

| Vocabulary | Joint utility (%) | Base-first utility (%) | Difference (pp) | Correct new, base-first (%) | Residual false acceptance, base-first (%) |
|---|---:|---:|---:|---:|---:|
| 2 | 44.58 | 47.66 | +3.08 | 33.39 | 66.86 |
| 3 | 41.08 | 40.95 | -0.13 | 30.68 | 72.33 |
| 4 | 46.36 | 39.18 | -7.19 | 32.31 | 82.33 |
| 5 | 46.40 | 36.15 | -10.25 | 24.36 | 75.42 |

| Held person | Joint utility (%) | Base-first utility (%) | Difference (pp) | Correct new, base-first (%) | Residual false acceptance, base-first (%) |
|---|---:|---:|---:|---:|---:|
| 1 | 44.88 | 52.51 | +7.64 | 42.58 | 53.21 |
| 2 | 60.61 | 46.72 | -13.90 | 33.54 | 69.27 |
| 3 | 34.59 | 32.18 | -2.41 | 31.42 | 98.46 |
| 4 | 37.90 | 34.06 | -3.84 | 26.50 | 90.21 |
| 5 | 47.65 | 30.17 | -17.49 | 15.83 | 95.29 |
| 6 | 42.01 | 50.26 | +8.26 | 31.23 | 38.98 |

Correct base release changed by -3.68 pp, correct registered release by -15.37 pp and residual false acceptance by -8.18 pp versus joint prototypes. Opening registration increased residual false acceptance by 24.52 pp versus the frozen base alone. Under the two priority orders identical inputs are accepted; the order determines the output class when both detectors accept.

The old host passed 50.28% of enrolled-gesture queries to the new module. All 48 rows, including original class IDs/counts, register/unknown swaps, native prediction-set coverage and size, and the numbers reaching and passing registration, are in [SUMMARY.json](SUMMARY.json).

Frozen criteria mean_gain missed, people missed, cases missed, new_recall passed, base_retention passed, residual_far passed.

Four source people supplied known training clips and five subject-balanced enrollment clips per registered class. The cyclic next person supplied known-only calibration and checkpoint selection. Twenty-four new X4 JEDAN detectors were trained against the respective known vocabularies. We reused all 24 archived Inspector models. Each detector ran 18–53 epochs with the original 53-epoch ceiling. The source-only pilot measured 0.038 CPU seconds per batch of 32. Total worker computation was 5898.2 CPU seconds, including 4296.9 through fitting. Campaign wall time was 26.1 minutes. Historical model and feature preparation costs are separate.

The original joint comparator uses method B with the nearest class in its calibrated prediction set. The repository also contains a trained per-class Inspector registration method A, outside this paired comparison. Both detector runs from the saved weights produced identical outputs in each cell. Native prototype distances and decisions were checked by an independent distance computation. A separate audit reconstructed the fusion, thresholds and all decision priorities. Each archive chunk was read back from owner-only Drive storage and the reassembled hash verified before one joint score release. Users 7 and 8 were excluded. The historical eight-person results are exploratory.

Radar gesture enrollment and few-shot open-world classification have established precedents. The transport result quantifies this frozen ordering with its stated comparator and error costs. It cannot establish methodological priority or transfer to new users, other hardware, or continuous non-gesture activity. [Doppler radar enrollment](https://ieeexplore.ieee.org/document/9522128/) · [Variable few-shot open-world learning](https://openaccess.thecvf.com/content/CVPR2022W/CLVision/papers/Ahmad_Variable_Few_Shot_Class_Incremental_and_Open_World_Learning_CVPRW_2022_paper.pdf)

Close this exact multi-vocabulary configuration under its preregistered criteria. Retain the measured routing tradeoff. Move to registration-time feedback: can source-only examples forecast which requested gesture will be confused with a base gesture on another person? Compare to simple enrollment collision counts and reject-all/accept-all controls; include the cost of turning away usable registrations. Review gesture-design conflict feedback first. [Gesture-design conflict-checking precedent](https://onlinelibrary.wiley.com/doi/full/10.1002/spe.3024)

[Preregistration](../../research/cloud_20261128_registration_transport/PROTOCOL.md) · [Private archive receipt](PRIVATE_READBACK.json) · [Earlier vocabulary](../cloud_20261128_registration_route/RUN_REPORT.md)

The source-only onboarding feedback pilot is executable. Across three proposed gestures in the first fixed enrollment task, the old recognizer accepted 0/5 examples for each, so the observed collision count tied for all three. The pilot took 0.75 seconds and supplies no cross-person predictive evidence. [Source pilot](../cloud_20261128_enrollment_feedback/SOURCE_PILOT.json)
