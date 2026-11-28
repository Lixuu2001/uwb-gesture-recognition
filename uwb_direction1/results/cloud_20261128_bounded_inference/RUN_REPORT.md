# Computing the same open-set gesture command with conditional host execution

The detector-first bound skipped 535 of 6,900 Inspector evaluations on the six held development people. Single-clip process CPU time decreased 3.86% on average versus the faster of eager and idle-first evaluation per person. It was faster for 3/6 people. The preregistered criteria were at least 5% mean saving, four faster folds and at least 10% avoided host calls on a user-equal basis. The observed user-equal skip rate was 7.70%. Both passes yielded 0 final-command differences from the frozen endpoint.

The original system calculates both JEDAN and Inspector on every clip. The attached module calculates JEDAN first. When even the best possible Inspector contribution cannot make the combined score reach the original acceptance threshold, the module immediately emits the original no-command result. Otherwise it evaluates Inspector and completes the original decision. It reuses both frozen models, their original class IDs and calibration.

## Why the early rejection is exact

Write the full decision margin as m = (H − cₕ)/sₕ + (J − cⱼ)/sⱼ − t. H is the negative Inspector anomaly, formed from nonnegative distances and a nonnegative variance penalty with positive scale. Therefore H ≤ 0. The validation IQR scales are positive. Substituting H = 0 gives an upper bound U on m, even when the clip is from a new person or class. For U < −10⁻⁸ the original rule must reject. All other samples take the full path, including ties. The proof applies to the final issue/reject decision on valid finite inputs. Clients needing the original numerical Inspector score must evaluate it. [Combined score](../../research/cloud_20261128_attached_distance/gate.py) · [Original anomaly calculation](../../original/project/uwb_osr/inspector.py) · [Callable implementation](../../research/cloud_20261128_bounded_inference/screen.py)

## Measured six-person cross-validation

The fixed case-2 command vocabulary has five active known IDs, plus idle. Each archived host used four source people, the cyclic next person for validation, and the held person for evaluation. The full workload includes all retained clips, known and unknown. Primary checks and timing order were committed before benchmarking. Each row reports the median of two complete single-thread, batch-one runs of each policy, with reversed order and rotation across people. Mean savings weight people equally. [Preregistration](../../research/cloud_20261128_bounded_inference/PROTOCOL.md)

| Held person | Clips | Host calls skipped | Full CPU ms/clip | Idle-first CPU ms/clip | Bound CPU ms/clip | Saving vs faster control |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1200 | 341 (28.4%) | 11.549 | 11.046 | 8.571 | 22.40% |
| 2 | 1000 | 13 (1.3%) | 11.005 | 11.765 | 11.569 | -5.13% |
| 3 | 1200 | 0 (0.0%) | 10.847 | 11.683 | 11.383 | -4.94% |
| 4 | 1200 | 0 (0.0%) | 12.147 | 12.075 | 12.012 | 0.53% |
| 5 | 1200 | 0 (0.0%) | 10.842 | 11.609 | 11.258 | -3.84% |
| 6 | 1100 | 181 (16.5%) | 12.212 | 12.107 | 10.396 | 14.13% |

User-equal CPU time was 11.434, 11.714 and 10.865 ms per clip for eager, idle-first and detector-first execution. Mean wall-time saving versus the faster wall-time control was 3.78%. The least favorable person's CPU saving was -5.13%. The idle-first control avoids the two anomaly calculations when the original top ID is idle. Detector-first still computes JEDAN for every clip. The reported measurements include preprocessing and model evaluation on in-memory input. They exclude disk, sensor acquisition and startup.

| Workload group | Clips | Host calls skipped | Skip fraction (pooled) |
|---|---:|---:|---:|
| Active known | 2,900 | 7 | 0.24% |
| Unknown | 3,500 | 527 | 15.06% |
| Idle | 500 | 1 | 0.20% |

Calibrations and model weights stayed frozen. Intent labels were joined by ID only for the workload breakdown. The skip rate and runtime depend on the mix of accepted and rejected samples. These CPU averages apply to INTEL(R) XEON(R) PLATINUM 8573C with PyTorch 2.15.0+cpu, NumPy 2.3.5, one software thread and one clip per call. They do not measure energy, per-query tail latency or deployment performance on another device. The benchmark took 477.4 CPU seconds and 478.0 seconds of wall time for its entire campaign. Historical all-eight-person experiments were exploratory. This study excluded users 7–8.

## Independent check across archived vocabularies

After the private raw readback a fresh process reconstructed scores using the stored reconstruction errors, centroid distances, native Inspector scores, calibration and thresholds. Cases 2–5 reuse the same 6,900 clips. Only case 2 was timed on new raw inference. The reverse-order column counts occasions where observing Inspector alone could rule out acceptance even if JEDAN returned its maximum score. It is a count of possible detector skips, with no reverse-order timing claim. [Replication design](../../research/cloud_20261128_bounded_inference/REPLICATION.md)

| Gesture vocabulary | Host/user cells | Clip evaluations | Detector-first possible host skips | Reverse-order possible detector skips | Certified skips that were accepted by full system |
|---|---:|---:|---:|---:|---:|
| 2 | 6 | 6,900 | 535 | 821 | 0 |
| 3 | 6 | 6,900 | 470 | 664 | 0 |
| 4 | 6 | 6,900 | 826 | 222 | 0 |
| 5 | 6 | 6,900 | 0 | 795 | 0 |

Across the 24 archived host/user cells, there were 0 reconstructed full-decision mismatches and 0 upper-bound violations. Case-2 skip masks in single-query execution and archived batch reconstruction differed on 0 clips. The first archive reader expected a stored weighted distance. The original registration archive stored its per-class distances and reconstruction errors. The audit reconstructed the original temperature-0.7 softmax weighting from those distances in a fresh process, retaining the already released primary results and lock. The private receipts identify the underlying frozen outputs. [Full timing and software versions](TIMING_AND_FREEZE.json) · [Case-2 results](SUMMARY.json) · [Archive replication](REPLICATION.json) · [Raw-readback receipt](PRIVATE_READBACK.json)

## Contribution and remaining uncertainty

The applied contribution tested here is an implementable upper bound for the fixed UWB open-set score, with measured cross-person computation cost at the original decisions. JEDAN provides the published radar anomaly components. Cost-aware cascades, exact early abandoning in time-series search, and residual-output bounds for additive ensembles all have direct precedents. The present comparison does not establish priority for the general principle. The targeted literature review did not verify an identical Inspector/JEDAN UWB implementation and is not exhaustive. [Janjua et al., JEDAN](https://doi.org/10.1109/ACCESS.2024.3520810) · [Chen et al., cost-aware cascades](https://proceedings.mlr.press/v22/chen12c.html) · [Exact early abandoning](https://pmc.ncbi.nlm.nih.gov/articles/PMC6790126/) · [Residual-capacity certificates for tree ensembles](https://doi.org/10.3390/math14132343)

Close the tested case-2 evaluation order. The conditional raw case-3 timing study did not activate. A distinct next endpoint is retrospective review of issued commands under a fixed human audit budget: compare a candidate error ranking against random sampling and the native acceptance margin, using only source/calibration people for selection.

The separate event-level motion reset reduced duplicates but missed real second gestures in the constructed sequences and lost to the simpler abstention reset. That configuration is closed. [Event-level ablation](../cloud_20261128_event_rearm/RUN_REPORT.md)
