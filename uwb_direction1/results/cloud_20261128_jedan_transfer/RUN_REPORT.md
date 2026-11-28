# A trained reconstruction-and-centroid comparator for the attached rejection module

With the original case-1 Inspector fixed, OSCR averaged 69.23% with the echo-distance attachment and 71.96% with the trained X4 transfer of JEDAN (-2.73 pp for echo, 0/6 people). Echo minus JEDAN attachment was +15.95 pp in unknown false acceptance and +1.25 pp in correctly accepted known gestures. The echo module missed its registered comparative criteria.

The six held development people contribute equally. Their 6,900 distinct clips use the first published six-known/six-unknown class partition. Every score releases the same original Inspector gesture ID when it accepts. Known acceptance and correct-known acceptance use all known clips as the denominator. False acceptance uses all unknown clips. OSCR measures both correct identification and ranking against unknown gestures. All thresholds target 95% acceptance on the separate known validation person.

| Score | OSCR ↑ | Known AUROC ↑ | Unknown false accept ↓ | Known coverage | Correct-known accept ↑ | Worst user OSCR |
|---|---:|---:|---:|---:|---:|---:|
| Original Inspector | 67.21 | 81.70 | 65.34 | 92.42 | 72.69 | 55.94 |
| Inspector + echo distance | 69.23 | 85.81 | 54.81 | 92.07 | 72.54 | 57.58 |
| Inspector + transferred joint score | 71.96 | 91.19 | 38.86 | 89.96 | 71.29 | 58.38 |
| Transferred joint score alone | 71.41 | 93.83 | 30.90 | 87.36 | 68.13 | 57.83 |
| Centroid component alone | 70.40 | 92.91 | 31.02 | 87.89 | 68.31 | 57.45 |
| Reconstruction component alone | 67.97 | 87.67 | 55.72 | 92.24 | 71.56 | 55.01 |
| Echo distance alone | 65.23 | 84.87 | 50.81 | 90.82 | 69.54 | 54.67 |

## Person-level comparisons

| User | Known / unknown clips | Native OSCR | Echo attachment OSCR | Joint attachment OSCR | Echo minus joint (pp) | FAR change (pp) | Correct-known change (pp) | Best / trained epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 600 / 600 | 66.29 | 68.66 | 73.01 | -4.35 | +22.17 | +1.17 | 38 / 48 |
| 2 | 500 / 500 | 79.94 | 85.49 | 86.16 | -0.67 | +4.80 | +0.00 | 28 / 38 |
| 3 | 600 / 600 | 64.51 | 66.99 | 69.82 | -2.83 | +1.83 | +0.00 | 14 / 24 |
| 4 | 600 / 600 | 65.26 | 63.34 | 68.68 | -5.34 | +51.50 | +6.00 | 40 / 50 |
| 5 | 600 / 600 | 71.29 | 73.31 | 75.68 | -2.37 | +6.00 | +0.00 | 15 / 25 |
| 6 | 600 / 500 | 55.94 | 57.58 | 58.38 | -0.80 | +9.40 | +0.33 | 31 / 41 |

| Registered comparative condition | Satisfied |
|---|---:|
| At least +1 pp average OSCR | no |
| At least four people improved | no |
| Lower average unknown false acceptance | no |
| At most 1 pp loss in correct known acceptance | yes |

## What was transferred

The full paper specifies a four-block convolutional encoder, learnable class centroids and reconstruction decoder. Its best combined result used a 128-dimensional code. Training here used MSE plus Euclidean distance to the correct centroid plus the sum of inverse distances to other centroids. Inference combined softmax-weighted centroid distances (T=0.7, weight 0.2) and reconstruction MSE (weight 0.8). The same fixed validation median/IQR rule attached each side score to the native Inspector. All arms used known-only cyclic validation and unknown classes were excluded from detector training. The detector could additionally use known validation labels for checkpoint selection. [Prospective protocol and source equations](../../research/cloud_20261128_jedan_transfer/PROTOCOL.md)

The original study had coherent FMCW range, Doppler, azimuth and elevation spectrograms. X4 has three separate real-valued time–range views. This implementation uses three 16×24 RMS energy maps and reports the effect of the two scores on fixed Inspector predictions. Its operating point uses known validation data; the paper reports false positives at 95% unknown detection. The published 5% and the false-acceptance values above measure different events. This comparison cannot rank the original FMCW implementations at paper budget. [Janjua et al., IEEE Access](https://doi.org/10.1109/ACCESS.2024.3520810)

## Resources and reproducibility

The source-only B32 pilot estimated 16.75 CPU seconds per epoch across six folds. The prospective budget rule selected a common maximum of 53 epochs. Each fold used Adam at 0.001 and ten-epoch validation patience. The transferred model has 388,467 parameters. 0/6 fits reached the budget ceiling. Model fitting and double inference consumed 934.3 measured process CPU seconds across six workers, excluding earlier host fitting and input preparation. [Pilot](PILOT.json) · [Full counts, costs and results](SUMMARY.json)

Fresh checkpoint inference reproduced each of the six score archives byte-for-byte. The audit checked source/validation/test IDs against the original private archive, verified the frozen class IDs and native/echo scores, and recomputed centroid weighting, score fusion and cutoffs in NumPy. 30 payload files, 9,358,751 bytes across 2 private chunks, passed raw byte readback before one joint score release. Users 7–8 were excluded. The development cohort and vocabulary have been used in earlier experiments. [Audit](AUDIT.json) · [Archive index](PRIVATE_READBACK.json) · [Implementation](../../research/cloud_20261128_jedan_transfer/experiment.py)

## Research decision

Retain this comparison at its tested scope. Move the next experiment to a different capability of the original host: small-sample registration after an unknown decision. Check joint prototype routing and conformal registration already in the repository; compare specifically against the existing routing rule with separate old-class, newly registered and residual-unknown outcomes. Do not tune these thresholds on case 1.
