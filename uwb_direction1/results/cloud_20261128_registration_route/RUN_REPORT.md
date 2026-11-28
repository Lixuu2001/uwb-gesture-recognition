# Five-shot gesture registration after a frozen open-set decision

The five-shot module recovered 39.07% of the newly registered clips. Correct base release was 71.29%. Residual-unknown false acceptance was 70.94%, compared with 84.56% under native joint prototypes and 38.62% with registration off. Three-group utility changed by +3.07 percentage points versus joint prototypes, with 4/6 participant means improved. The frozen criteria passed.

Each development participant was held out once. The next cyclic participant calibrated the global distance cutoff on base examples. The other four supplied the base prototypes and five subject-balanced registration examples per new gesture. Assignment A enrolled 0, 2, 3 and left 6, 9, 10 unknown. B swapped their roles. Both shared the original base vocabulary and the same 6,900 distinct held recordings. No parameters were fitted to either assignment’s held outputs. The host and prior detector were previously developed on this population. This measures transfer from other people's enrollment examples. Same-person onboarding and the prior exploratory eight-person results supply no independent validation for this experiment.

| Decision rule | Correct base ↑ | Correct new ↑ | Residual unknown falsely accepted ↓ | Three-group utility ↑ | Base labeled new ↓ |
|---|---:|---:|---:|---:|---:|
| Frozen base alone | 71.29 | 0.00 | 38.62 | 44.22 | 0.00 |
| Native joint prototypes | 70.66 | 44.10 | 84.56 | 43.40 | 10.42 |
| Frozen base first (candidate) | 71.29 | 39.07 | 70.94 | 46.47 | 6.35 |
| New classes first | 39.00 | 66.85 | 70.94 | 44.97 | 53.04 |
| Base prototypes first | 74.94 | 11.79 | 84.56 | 34.06 | 0.31 |

Percentages average the two assignments within each person and then weight people equally. Correct-release denominators include all clips in that group. Utility gives equal weight to the fractions of base clips correctly named, registered clips correctly named, and residual unknowns rejected. Native joint uses the nearest member of the native global conformal set when nonempty. The unmodified set outcomes are also reported below. All arms share the same five supports per gesture. All registration arms share one threshold per fold. The order ablation reverses precedence between the very same two decisions.

| Held user | Utility change vs joint (pp) | New correct A / B (%) | Residual false acceptance A / B (%) |
|---|---:|---:|---:|
| 1 | +11.61 | 25.67 / 91.00 | 31.00 / 62.33 |
| 2 | +3.23 | 30.67 / 47.50 | 43.00 / 49.00 |
| 3 | -3.42 | 21.33 / 5.00 | 100.00 / 93.33 |
| 4 | +4.86 | 72.00 / 48.00 | 94.33 / 65.67 |
| 5 | -7.69 | 51.67 / 30.67 | 100.00 / 97.33 |
| 6 | +9.83 | 33.00 / 12.33 | 79.33 / 36.00 |

The frozen host passed 61.37% of newly registered examples to the extension (the maximum recoverable fraction). Among the examples that reached it, 63.59% were correctly assigned, averaging the person/assignment conditional rates. The other new examples had already received a base label. The two priority orders have identical residual acceptance because they accept the same union of inputs.

The native method-B global prediction sets contained the true base class on 93.39% of base clips and the true new class on 76.62% of registered clips. Singleton rates were 29.31% and 12.38% respectively. On residual unknown clips, 15.44% of the sets were empty. See the machine-readable results for class support, zero-support classes and each assignment separately.

The real source-only pilot took 2.76 s for 128 clips. Per-fold production took 46.7–52.1 s wall, including feature extraction, prototype construction and both decision replays. The six folds plus measured pilot forward used 303.1 CPU s. The cost of the previously trained encoder and detector is documented in their original reports. All query distances were checked against an independent NumPy calculation and all decisions matched. The single private archive was downloaded and verified byte-for-byte before scoring. Code, prototype and model bindings and per-fold test IDs permit replay.

Few-shot enrollment has precedent in Doppler radar and expertise routing has precedent in generalized zero-shot learning. The evidence here concerns this priority rule attached to the frozen UWB model. [Radar enrollment](https://ieeexplore.ieee.org/document/9522128/) · [Atzmon and Chechik, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Atzmon_Adaptive_Confidence_Smoothing_for_Generalized_Zero-Shot_Learning_CVPR_2019_paper.pdf)

The 24 Inspector hosts for the other four original base vocabularies already exist. The JEDAN archive covers only the six case-1 folds. A matched transport run needs separately trained source-only detectors for those four vocabularies. Reusing the case-1 detector would expose some future unknown classes to training. The fixed comparison is eligible for transport; none of those 24 new registration evaluations has started.

[Preregistration](../../research/cloud_20261128_registration_route/PROTOCOL.md) · [Detailed paired results](SUMMARY.json) · [Private archive receipt](PRIVATE_READBACK.json)
