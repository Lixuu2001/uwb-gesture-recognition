# Range-bin covariance in six-person X4 gesture recognition

Adding 36 common spatial pattern (CSP) features to the frozen GAP64 readout reached **94.1359%** user-equal accuracy on 6,900 development clips. The matched power-only control reached **94.1828%**. The intact covariance failed its registered recognition gate. A separate source-only control found that preserving powers and average correlation at each range separation was sufficient to reproduce the initial variance-ratio advantage. This closes the fixed configuration. No evidence here establishes an original recognition method.

## Blind recognition

Each person 1–6 tested once. The next person cyclically supplied the validation role of the frozen backbone. The other four supplied all covariance filters, feature standardization and ridge coefficients. Users 7–8 were excluded. All three radars and 189 bins per radar contributed. Each feature measured log projected slow-time variance for one gesture and receiver. The first three columns of model results use the same frozen features plus the indicated 36 features. Pooled uses frozen features alone with the same ridge. Native uses original GAP64 scores. CSP-only omits GAP features. All fits were fixed in advance. The archived fixed-tail eight-person result remains exploratory. [Six-fold registration](../../research/cloud_20261128_range_covariance/RECOGNITION.md)

| Person | Clips | Missing class (0-based) | intact | diagonal | shifted | pooled | native | csp_only |
|---|---|---|---|---|---|---|---|---|
| 1 | 1200 | none | 98.5833 | 98.5000 | 98.5833 | 98.4167 | 98.4167 | 58.3333 |
| 2 | 1000 | 10, 11 | 98.3000 | 98.4000 | 98.4000 | 98.4000 | 98.7000 | 49.9000 |
| 3 | 1200 | none | 90.5000 | 90.5000 | 90.4167 | 90.4167 | 90.0000 | 47.4167 |
| 4 | 1200 | none | 94.3333 | 94.5000 | 94.3333 | 94.8333 | 94.2500 | 37.5000 |
| 5 | 1200 | none | 95.9167 | 95.8333 | 95.7500 | 96.0833 | 96.0000 | 52.1667 |
| 6 | 1100 | 3 | 87.1818 | 87.3636 | 87.1818 | 84.9091 | 84.6364 | 52.3636 |
| mean |  |  | 94.1359 | 94.1828 | 94.1109 | 93.8432 | 93.6672 | 49.6134 |
| worst |  |  | 87.1818 | 87.3636 | 87.1818 | 84.9091 | 84.6364 | 37.5000 |

Accuracy divides the total correct by the person's clip count. Present-class macro recall averages per-class recall over classes with observed clips. Every present class had 100 clips, so both measures coincide in each displayed cell. The mean gives each person equal weight. The worst is the minimum person accuracy for each arm. Per-person paired differences, support vectors and recall by class are in the [once-released summary](SUMMARY.json).

| Comparator | Mean difference (pp) | Worst difference (pp) | Wins / ties / losses |
|---|---:|---:|---|
| diagonal | -0.0470 | -0.1818 | 2 / 1 / 3 |
| shifted | +0.0250 | -0.1000 | 2 / 3 / 1 |
| pooled | +0.2927 | -0.5000 | 3 / 0 / 3 |
| native | +0.4687 | -0.4000 | 4 / 0 / 2 |

The spending criterion required at least +0.5 pp on average, four strict wins and a worst paired loss no greater than 2 pp against each of the four comparators. Person 6 improved 2.27 pp over the pooled ridge, but the power-only arm scored higher on that person as well. The positive comparison with native GAP64 does not isolate the off-diagonal covariance contribution. The control-arm result was reported under its registered role.

## What generalized across the four source people

On 880 real clips from training people 3–6, two disjoint repetition halves of three people supplied class-versus-rest filters. Both sets of filters were evaluated on the fourth person. Entries are log2 variance ratios in bits, equally averaged over gestures, receivers and halves. [Source registration](../../research/cloud_20261128_range_covariance/SCREEN.md)

| Source person | Intact | Per-bin power | Time-shifted | Lag-only |
|---|---:|---:|---:|---:|
| 3 | 1.2157 | 1.1751 | 1.3227 | 1.2289 |
| 4 | 1.4542 | 1.2413 | 1.2877 | 1.5047 |
| 5 | 1.7900 | 1.5295 | 1.4762 | 1.7595 |
| 6 | 1.4018 | 1.3331 | 1.2636 | 1.5352 |

Intact exceeded per-bin power by 0.1457 bits (4/4) and independent per-bin circular time shifts by 0.1279 bits (3/4), passing the first screen. Largest relative discrepancy in the shift invariants was 1.57e-15. Between repetition halves, median squared subspace overlaps were intact 0.401, diagonal 0.000, shifted 0.037. There were 0 numerically tied top eigenspaces across 792 fits. [Source effects](SOURCE_CHECK.json) · [Per-filter diagnostics](SOURCE_DIAGNOSTICS.json)

The stronger control kept each clip's measured power at each bin. It replaced the correlation for each specific pair with the clip's average correlation at that separation, using a biased spatial autocorrelation estimate. It refitted and evaluated the filters on this replacement. Intact minus lag-only averaged **−0.0416 bits**, positive for 1/4 people. The registered mechanism criterion was ≥+0.10 bits and at least 3/4 positive. The largest diagonal error was 5.55e-17, and the smallest checked eigenvalue was 5.96e-11. The data support the simpler explanation that the power profile and correlation by separation carry the source effect. They do not distinguish sensor response from gesture-dependent returns. This control was preregistered before the joint recognition release. [Preregistration](../../research/cloud_20261128_range_covariance/LAG_CONTROL.md) · [Results](LAG_CONTROL.json) · [Radar range correlation precedent](https://journals.ametsoc.org/view/journals/atot/23/2/jtech1841_1.xml)

## Reproduction and costs

A real source-only pilot projected about 404 s under the 1,800 s recognition cap. Single-thread recognition cost 46.86/46.73 s wall/CPU for production, 49.08/49.07 s for fresh replay, and 2.27/2.24 s for audit. Production phase sums across the six folds (wall/CPU s) were source cov and filters 12.16/12.15, source features 25.40/25.30, head fit 0.35/0.34, inference 6.56/6.55. Shared operations cover all arms. Source production and replay cost 7.78 and 7.68 s wall. The lag control took 6.79 and 5.98 s wall. Pilot, audit, scoring and per-fold phase timings have separate entries. The cost excludes network transfer and the original frozen backbone training. Historical native inference used 17.16 CPU s across 6,900 clips. The historical cost record does not disaggregate original GAP-only training. [Detailed costs](COST.json) · [Pilot admission](PILOT.json) · [Historical costs](../cloud_20261106_mmd_loso6_result/COST_REPORT.json) · [Frozen feature extraction](../cloud_20261128_bit_error_dependence/COST.json)

Independent replay reproduced the numerical artifacts. The recognition audit checked hashes for 24 arrays, eigensolver residuals, projected held features and affine scores. Each bundle was read back from owner-private Drive and verified byte-for-byte. The recognition archive was verified before the single joint score. The source archive comprised 10 chunks (137,607,750 bytes), the recognition archive one chunk (10,184,626 bytes) and the lag-control archive one chunk (8,063,085 bytes). Private data stay outside Git. [Numerical audit](AUDIT.json) · [Source archive](SOURCE_READBACK.json) · [Recognition archive](PRIVATE_READBACK.json) · [Lag-control archive](LAG_READBACK.json)

## Next research question

Can a sparse combination of source waveforms fitted in one observed range band predict the echo of the same movement in a separated band on another person? Sparse radar gesture classification already has published precedents. Check the original implementations and prior project range-masking work before registering any new fit. A source-only diagnostic would compare multi-atom prediction with a single template, a matched low-rank linear predictor, and same-gesture exchanges of the target waveform between repetitions. Sensor range resolution and the available aperture must support a genuine separation. This question has no current experimental outcome. [Radar gesture sparsity precedent](https://discovery.ucl.ac.uk/id/eprint/10051768/) · [Multiview matching pursuit](https://doi.org/10.1049/iet-rsn.2018.5206)
