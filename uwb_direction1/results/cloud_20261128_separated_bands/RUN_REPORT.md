# Separated range-band waveform transfer on unseen source people

A three-exemplar sparse fit in one observed band failed to predict the signed waveform in the other band. The mean normalized squared error was **35.8145**, compared with **1.0000** for always predicting zero. Each of the four people had higher error with the sparse model. The registered exit condition closes this configuration at the source screen. There is no new recognition accuracy or eight-person evaluation.

## Setup

The real timing pilot and two complete runs used the existing X4 clutter-removed archive and the hash-bound source manifest. Only people 3–6 supplied data, with 20 repetitions per shared gesture per person, totaling 880 clips and 11 gestures. Each of four cross-person fits used 660 dictionary pairs and evaluated on the remaining 220 clips. Two distance bands of 40 bins had a guard of 45 unused bins, about 28.6 cm. Each prediction used all 90 slow-time samples from one receiver. Both directions and all three receivers counted equally. Neither query normalization nor atom selection had access to the query target. For each group of person, gesture, receiver and direction we divided total squared prediction error by the group's target energy and averaged the ratios equally. Lower values are better. [Registration](../../research/cloud_20261128_separated_bands/PROTOCOL.md) · [Implementation](../../research/cloud_20261128_separated_bands/screen.py)

| Source evaluation person | Three exemplars | One exemplar | Three-component regression | Exchanged pairings | Zero |
|---|---:|---:|---:|---:|---:|
| 3 | 60.9210 | 23.1349 | 1.7541 | 54.5183 | 1.0000 |
| 4 | 51.6974 | 21.3119 | 1.7649 | 58.0771 | 1.0000 |
| 5 | 10.6181 | 4.4665 | 1.6200 | 11.2965 | 1.0000 |
| 6 | 20.0214 | 11.2547 | 1.4879 | 25.2763 | 1.0000 |
| Equal mean | 35.8145 | 15.0420 | 1.6567 | 37.2921 | 1.0000 |

The real pairing beat the same-gesture exchanged-pair control by 1.4776 error units on average, improving 3/4 people. Three exemplars lost to one exemplar, the matched linear predictor and zero on all four people. The registered gate required a 0.01 reduction and three wins against every control. The paired comparison alone did not qualify the candidate for six-person gesture recognition. [All paired results](RESULT.json)

## Why the average error is large

An independent check recomputed target energies from the original waveforms and recovered all four person-level results from 264 cell ratios. Only 2/264 cells beat zero with three exemplars. The median cell error was 1.637 and the 95th percentile was 115.869. The largest was 2476.241. The target-to-visible norm ratio ranged from 0.034 to 29.657. Such variation makes observed-band normalization sensitive to relative amplitudes. These post hoc diagnostics describe the error distribution. They do not establish the physical source of the error. The frozen normalization, metric and thresholds were retained. [Diagnostics](DIAGNOSTICS.json)

## Reproduction and scope

Registration c78c132 preceded implementation d6710f4 and the pilot. The pilot cost 0.219 s of compute and projected about 96 s wall and CPU for two complete runs under a 600 s cap. Production took 5.63/5.63 s wall/CPU inclusive of input verification. Fresh replay took 5.71/5.70 s. The first query in each of 24 fits passed an independent direct residual and least-squares check. Per-clip errors and original target energies, record IDs, selected atoms, coefficients, regression eigensystems, exchange indices and all aggregate results replayed byte-for-byte. A single 859,010-byte archive was verified by owner-private raw readback. Users 7–8 supplied no data for method selection. [Costs](COST.json) · [Archive proof](PRIVATE_READBACK.json)

Sparse radar gesture coding and the transfer of coefficients between paired dictionaries have published precedents. This result limits one concrete application across separated X4 bands. It gives no recognition or originality claim. [Radar gesture OMP](https://discovery.ucl.ac.uk/id/eprint/10051768/) · [Paired sparse reconstruction](https://doi.org/10.1109/TIP.2010.2050625)

## Next distinct question

Does the change in validation loss caused by removing a training recording recur on a second person? Exact deletion in a small fixed ridge classifier can test this on four source people, using two to train and two as separate evaluation recipients. A source-only screen should check implementation history, compare deletion effects after accounting for class, leverage and per-example loss, and use fixed raw features independent of both recipients. The earlier confidence-variability experiment measured an example's own margin, a different outcome. Example influence and validation-based reweighting are established methods. This is an untested lead. [Earlier confidence screen](../cloud_20261128_example_transfer/RUN_REPORT.md) · [Koh and Liang](https://proceedings.mlr.press/v70/koh17a.html) · [Ren et al.](https://proceedings.mlr.press/v80/ren18a.html)
