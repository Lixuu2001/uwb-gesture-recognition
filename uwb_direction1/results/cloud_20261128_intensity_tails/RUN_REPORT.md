# Empirical intensity tails beyond a moment-matched reference

The primary tail features reached 94.7679% six-person equal-mean accuracy. The matched moment-based Gamma survival arm reached 94.6030% and the unextended GAP ridge reached 93.8432%. The prespecified gate failed. The complete descriptor improved on both GAP-only controls in all six people. Adding empirical tails to the matched Gamma features gained only 0.1649 percentage points, with three wins, two ties and one loss. Preserving the time and range positions of the residuals gained 0.1010 points over their shuffled control. These contrasts limit how much of the recognition gain can be attributed to the proposed tail features.

## Six-person experiment

Intensity was the squared magnitude of a fast-time analytic signal. Within each 30-frame interval we measured how often a bin exceeded 0.5, 1, 2 and 4 times its own mean intensity. A Gamma reference curve used its observed squared coefficient of variation. Residuals were the measured fractions minus the reference probabilities, averaged within adjacent range bands. The primary arm had access to both reference and residual, and thus also to empirical exceedance rates by addition. No Gamma-distributed or independent scattering assumption is required to compute the descriptor. Temporal counts have finite support with only 30 frames. [Prospective protocol](../../research/cloud_20261128_intensity_tails/PROTOCOL.md) · [Radar fading precedent](https://doi.org/10.1049/iet-rsn.2013.0168)

Each of six development people was held out once, with the next person cyclically reserved for validation of the original frozen backbone. The other four supplied the new readouts. All 6,900 test IDs were included, and people 7–8 supplied no data. The tail, gamma, moments and shuffled arms include the same frozen GAP features. Shuffled preserves the four residual components jointly in each cell and scrambles the time/range cell assignment within a receiver. Pooled uses only GAP features and the matched balanced ridge. Native uses unchanged supervised GAP64 logits. Standalone uses the entire primary intensity descriptor alone. All folds and arms were frozen and read back privately before a single joint score. The historical eight-person evaluation remains exploratory.

| Held person | Clips | Absent class | tail | gamma | moments | shuffled | pooled | native | standalone |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1200 | none | 98.6667 | 98.6667 | 98.6667 | 98.6667 | 98.4167 | 98.4167 | 89.2500 |
| 2 | 1000 | 10,11 | 99.1000 | 98.8000 | 99.1000 | 99.1000 | 98.4000 | 98.7000 | 97.0000 |
| 3 | 1200 | none | 90.5000 | 90.5000 | 90.5000 | 90.5000 | 90.4167 | 90.0000 | 82.1667 |
| 4 | 1200 | none | 95.8333 | 95.3333 | 95.3333 | 95.5000 | 94.8333 | 94.2500 | 80.6667 |
| 5 | 1200 | none | 96.4167 | 96.5000 | 96.4167 | 96.4167 | 96.0833 | 96.0000 | 92.0000 |
| 6 | 1100 | 3 | 88.0909 | 87.8182 | 87.2727 | 87.8182 | 84.9091 | 84.6364 | 73.6364 |
| mean |  |  | 94.7679 | 94.6030 | 94.5482 | 94.6669 | 93.8432 | 93.6672 | 85.7866 |
| worst |  |  | 88.0909 | 87.8182 | 87.2727 | 87.8182 | 84.9091 | 84.6364 | 73.6364 |

Accuracy divides all correct predictions by clip count for a person. Present-class macro recall averages per-class recall over classes with support. All present classes had exactly 100 clips, so these measures coincide in this table. Class IDs are zero-based. The mean weights people equally, and worst is each model's minimum person-level accuracy. [Per-class support, recall and all per-person paired contrasts](SUMMARY.json)

| Comparator | Mean difference (pp) | Worst paired difference (pp) | Wins / ties / losses |
|---|---|---|---|
| gamma | +0.1649 | -0.0833 | 3 / 2 / 1 |
| moments | +0.2197 | +0.0000 | 2 / 4 / 0 |
| shuffled | +0.1010 | +0.0000 | 2 / 4 / 0 |
| pooled | +0.9247 | +0.0833 | 6 / 0 / 0 |
| native | +1.1008 | +0.2500 | 6 / 0 / 0 |

The fixed spending criterion required a mean gain of 0.5 pp, four strict wins and no paired loss larger than 2 pp relative to every main comparator. No other arm is promoted on the basis of these test scores. Empirical exceedance counts and Gamma models have established precedents. This comparison alone cannot establish an original recognition mechanism.

## Cost, replay and storage

The real source-only pilot took 4.23 s wall. It projected 261.51 s wall and 262.13 s CPU under the 900 s ceilings. Production took 74.13/74.02 s wall/CPU. Feature extraction and shuffle cost 67.29 CPU s, all ridge fits 2.96 CPU s and all cached-feature inferences 0.10 CPU s. Fresh replay cost 72.15/72.02 s wall/CPU. The historical supervised encoder and backbone feature generation costs are separate (99.03 CPU s for historical extraction). A direct Fourier construction and independent Gamma survival implementation reproduced a source example's checked cell. All 13 model, feature-bank and prediction files replayed byte-for-byte. Direct affine scores and argmax, native outputs, IDs and shuffles passed audit. The owner-private archive was verified after materializing all 4 chunks, totaling 39,137,144 bytes. [Costs and all fold timings](COST.json) · [Numerical audit](AUDIT.json) · [Archive proof](PRIVATE_READBACK.json) · [Historical extraction](../cloud_20261128_bit_error_dependence/COST.json)

## Other results from this continuation

A source person's fast-time coloration predicted 38.34% of their gesture-centered shape variation across disjoint gestures. Removing training-person directions also removed 28.51% of gesture-mean variation, above the 10% ceiling. A separate test of distance attenuation found 9.54% lower squared error using inverse-square amplitude on eligible repeat groups. Coverage for people 5 and 6 was 66.7% and 50.0%, below the required 75%. Neither source-screen model was used to select or score these tail features. [Spectral coloration](../cloud_20261128_spectral_color/RUN_REPORT.md) · [Range attenuation](../cloud_20261128_distance_decay/RUN_REPORT.md)

## Next question

Investigate whether source-trained regularized canonical correlation can retrieve the same recording from a second radar among repetitions of the same gesture on another person. Compare true pairs against different recordings matched on gesture, person, signal energy and activity duration. Check comparability of repetition IDs and nearby trials before inference; avoid an exchangeability or frame-synchrony claim. The earlier perturbation study measured how a frozen classifier changed after exchanging views. Cross-modal retrieval directly tests whether within-gesture event information generalizes to a different person. The proposed use of canonical correlation follows established multiview methods and requires a source-only test before a recognition claim. [Previous exchange test](../cloud_20261003_pairing/RUN_REPORT.md) · [Multiview representation precedent](https://proceedings.mlr.press/v37/wangb15.pdf)
