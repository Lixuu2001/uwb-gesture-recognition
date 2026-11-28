# Does inversion of the published clutter filter improve recognition?

Centered inversion reached 93.8823% equal-person accuracy across 6,900 clips. Its gain over the matched GAP ridge was 0.0391 percentage points (three wins, three losses). The anti-causal control reached 93.9030%. The inverse beat the native supervised GAP64 head in all six people by 0.2152 points on average. The registered cutoff required at least 0.5 points against every primary control. This feature configuration is closed. [Protocol and implementation](../../research/cloud_20261128_centered_inverse/PROTOCOL.md)

The causal inverse accumulates the recorded echo forward in time using the published filter coefficient 0.9. Time centering removes the unknown time-constant range profile. Seven training-person clips agreed with an independent increment-based calculation, and a simulated filter with arbitrary initial state and static offsets round-tripped. Corresponding unfiltered human waveforms were unavailable for a direct fidelity check. The classifier test uses the actual recorded, clutter-removed data. [Acquisition paper](https://doi.org/10.1038/s41597-021-00876-0) · [Verification code](../../research/cloud_20261128_centered_inverse/verify.py)

Inverse, center, reverse and projected each append 126 features to the same original frozen GAP. Center uses ordinary time centering, reverse accumulates backward, and projected removes the exponential startup component before centering. GAP fits the same ridge without new features. Native uses the original supervised classifier. Standalone uses only inverse features. For each test person h, the next person cyclically supplied encoder validation and the remaining four supplied training. Users 7–8 were excluded. Existing eight-person results are exploratory.

| Held person | Clips | Missing class (zero-based) | Inverse | Center | Reverse | Projected | GAP | Native | Standalone |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1200 | none | 98.6667 | 98.6667 | 98.6667 | 98.7500 | 98.4167 | 98.4167 | 88.8333 |
| 2 | 1000 | 10,11 | 98.9000 | 98.6000 | 98.6000 | 98.7000 | 98.4000 | 98.7000 | 92.9000 |
| 3 | 1200 | none | 90.3333 | 90.4167 | 90.5000 | 90.4167 | 90.4167 | 90.0000 | 77.7500 |
| 4 | 1200 | none | 94.3333 | 94.2500 | 94.4167 | 94.2500 | 94.8333 | 94.2500 | 83.8333 |
| 5 | 1200 | none | 96.3333 | 96.3333 | 96.4167 | 96.3333 | 96.0833 | 96.0000 | 87.8333 |
| 6 | 1100 | 3 | 84.7273 | 84.0909 | 84.8182 | 84.2727 | 84.9091 | 84.6364 | 75.8182 |
| mean | | | 93.8823 | 93.7263 | 93.9030 | 93.7871 | 93.8432 | 93.6672 | 84.4947 |
| worst | | | 84.7273 | 84.0909 | 84.8182 | 84.2727 | 84.9091 | 84.6364 | 75.8182 |

Accuracy is correct clips divided by that person's sample count. Present-class macro recall averages recall across their represented classes. They coincide numerically here because every represented class has 100 clips. The mean weights each user equally. Full class supports, recalls and paired per-person changes are retained. [Scores](SUMMARY.json)

| Inverse versus | Mean gain (pp) | Worst paired change (pp) | Wins / ties / losses |
|---|---:|---:|---|
| center | +0.1561 | -0.0833 | 3 / 2 / 1 |
| reverse | -0.0207 | -0.1667 | 1 / 1 / 4 |
| projected | +0.0952 | -0.0833 | 3 / 1 / 2 |
| gap | +0.0391 | -0.5000 | 3 / 0 / 3 |
| native | +0.2152 | +0.0833 | 6 / 0 / 0 |

Pilot, production and fresh replay took 3.730/3.637, 16.338/16.322 and 16.507/16.480 s wall/CPU. Production extraction took 12.111 CPU s. Fitting all six folds' heads used 0.745 CPU s and inference from cached features used 0.044 CPU s. Original backbone training and feature extraction are separate historical costs. All 13 production feature, model and prediction files matched the independent replay byte for byte. The first audit invocation stopped on a Python name collision. Renaming the verifier helper allowed the audit to finish on the same frozen files. All 36 fitted-head score arrays were independently reconstructed. Three private archive parts totaling 31,587,316 bytes passed raw readback before the one joint score. [Costs](COST.json) · [Audit](AUDIT.json) · [Private readback](PRIVATE_READBACK.json) · [Scores](SUMMARY.json) · [Earlier backbone feature costs](../cloud_20261128_bit_error_dependence/COST.json)

The parallel two-link experiment closed after its spread control. A separate source check found a known limitation of per-clip low-rank plus sparse separation at the nominal sensor widths. The proposed next test uses injected moving and dwelling returns with known ground truth on training-person empty clips. [Articulation results](../cloud_20261128_articulation/RUN_REPORT.md) · [Separation evidence and continuation](../../research/cloud_20261128_sparse_separation/LEAD.md)
