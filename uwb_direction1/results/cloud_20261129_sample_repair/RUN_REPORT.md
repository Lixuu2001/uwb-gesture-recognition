# Restoring clipped samples before open-set X4 gesture recognition

Repairing the flagged radar with the aligned rank-eight range–time model reduced pooled waveform squared error by 12.55% across the six held users. On the downstream recognizer the paired utility change versus leaving the input clipped was +0.80 pp, 5/6 strict wins. The worst paired change was -0.30 points. The comparison against scalar replacement yielded -1.82 pp, 0/6 strict wins. The time-shifted equal-computation control yielded an aligned advantage of +0.69 pp, 5/6 strict wins. The registered practical gate failed and the mechanism-specific gate failed.

The fixed source-calibrated scalar control yielded the largest observed gain. Its utility rose from 63.76% to 66.38% (+2.62 pp), improving for 5/6 people. Known correct release increased to 71.78% and unknown false release fell to 39.01%. It required about 0.56 ms of source CPU preprocessing per recording. The scalar rule used the same simulated rail setting for source calibration and evaluation. Its benefit is a descriptive result for a prespecified control. Transfer to another rail or receiver remains unmeasured. The fixed rank-eight configuration is closed.

The inference entry point is `repaired, flag = repair_recording(observed)`. It accepts one floating-point array of shape (3, 90, 189), and its output can go directly to the original classifier. A fixed detector identifies the affected radar using the fraction of samples at its absolute peak. The aligned repair uses the joint slow-time and range structure of that one recording to estimate the clipped amplitudes. Each iteration projects onto rank eight and restores the original values away from the rails. Signed rail constraints protect the observed clipping direction. The scalar control learns the mean beyond each signed rail from the four source users in the fold. The shifted control preserves each range trace but rolls its time origin, applies the same six rank projections, then reverses the rolls. Every sample away from the rails and every unflagged view were preserved. All 6,900 clean inputs bypassed repair. The clipping assignments, detector threshold, rails and original case-2 Inspector + JEDAN weights come from the preceding experiment. [Preregistration](../../research/cloud_20261129_sample_repair/PROTOCOL.md) · [Implementation](../../research/cloud_20261129_sample_repair/repair.py) · [Fault and original host](../cloud_20261129_clipped_view/RUN_REPORT.md)

## Held-person open-set outcomes

Utility averages correct release of a known active gesture and rejection of an unknown active gesture. Each held person has equal weight. Wrong known counts a wrong active command on a known active recording. Idle rates average over users with idle examples. The healthy reference uses the original native decisions. All other rows use identical software-clipped inputs.

| Input | Utility (%) | Correct known (%) | Present-class macro known (%) | False unknown (%) | Wrong known (%) | False idle (%) |
| --- | --- | --- | --- | --- | --- | --- |
| clean | 67.36 | 72.25 | 72.25 | 37.52 | 18.89 | 0.00 |
| retain | 63.76 | 69.23 | 69.23 | 41.71 | 21.32 | 0.00 |
| scalar | 66.38 | 71.78 | 71.78 | 39.01 | 19.56 | 0.00 |
| shifted | 63.88 | 69.37 | 69.37 | 41.62 | 21.08 | 0.00 |
| aligned | 64.56 | 70.17 | 70.17 | 41.04 | 20.84 | 0.00 |

| Held | N | Clean U | Retain U | Scalar U | Shifted U | Aligned U | Aligned − retain (pp) | Aligned − scalar (pp) | Aligned − shifted (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1200 | 78.83 | 76.75 | 77.97 | 76.67 | 77.40 | +0.65 | -0.57 | +0.73 |
| 2 | 1000 | 77.25 | 73.00 | 76.62 | 73.08 | 73.83 | +0.83 | -2.79 | +0.75 |
| 3 | 1200 | 58.70 | 55.35 | 59.03 | 55.33 | 55.65 | +0.30 | -3.38 | +0.32 |
| 4 | 1200 | 65.23 | 55.15 | 61.00 | 55.33 | 57.55 | +2.40 | -3.45 | +2.22 |
| 5 | 1200 | 48.07 | 48.03 | 47.87 | 48.13 | 47.73 | -0.30 | -0.13 | -0.40 |
| 6 | 1100 | 76.10 | 74.30 | 75.80 | 74.70 | 75.20 | +0.90 | -0.60 | +0.50 |

## Paired waveform evidence

The source feasibility test used 32 recordings from each of four original training users, disjoint from all 128 rail-calibration recordings. Relative squared errors for scalar, shifted and aligned repair were 0.7346, 0.9921 and 0.8779. This cleared the prespecified aligned-versus-passthrough gate. The next table uses every held recording including those without a flag. Each ratio divides total squared error versus its clean counterpart by the same fold's error without repair. The pooled row weights folds by baseline signal error.

| Held | Scalar / retain | Shifted / retain | Aligned / retain |
| --- | --- | --- | --- |
| 1 | 0.6775 | 0.9886 | 0.7977 |
| 2 | 0.7573 | 0.9962 | 0.8755 |
| 3 | 0.7187 | 0.9859 | 0.7901 |
| 4 | 0.7638 | 0.9952 | 0.8901 |
| 5 | 0.7615 | 0.9953 | 0.8915 |
| 6 | 0.7793 | 0.9961 | 0.8988 |
| Person mean | 0.7430 | 0.9929 | 0.8573 |
| Pooled | 0.7544 | 0.9943 | 0.8745 |

## Scope and reproducibility

Both signal and command outcomes concern a symmetric digital fault imposed after clutter removal. The clean held trace is used to construct and evaluate the artificial fault. The adapter sees only the observed input. The six people and this command vocabulary have been used in development. Users 7–8 contributed no data, and the historical eight-person result remains exploratory. Structured low-rank declipping and recovery from censored matrix entries have published precedents. Low-rank recovery has also been applied to IR-UWB clutter rejection. This study contributes a paired transfer experiment on native gesture routing. Physical receiver saturation and independent-person generalization require new measurements. [IR-UWB low-rank clutter rejection](https://www.mdpi.com/1424-8220/16/9/1409) · [Structured matrix-rank declipping](https://eurasip.org/Proceedings/Eusipco/Eusipco2013/papers/1569740973.pdf) · [Clipped matrix completion](https://arxiv.org/abs/1809.04997)

The source pilot used 5.53 CPU seconds. Production, covering all three new policies, used 284.12 CPU seconds and 285.10 summed wall seconds within the six workers. This includes native inference and per-ID file writes. Checkpoint training cost was zero. File pin verification outside the workers and private transfer are excluded. The replay independently used direct singular-value decompositions and explicit column rolls on eight systematically spaced recordings per fold. All 192 decisions agreed. Replay including the source timing benchmark used 7.44 CPU seconds. Source timing below covers detection and optional repair on one event at a time and excludes host inference. The retain row times the detector alone. The 829,602-byte private archive was downloaded and byte-verified before the single joint release. [Input and code hashes](FREEZE.json) · [Private readback](PRIVATE_READBACK.json) · [Per-fold and per-class results](SUMMARY.json) · [Source pilot](pilot.json) · [Replay](replay.json)

| Source preprocessor | Single-event CPU ms |
| --- | --- |
| retain | 0.094 |
| scalar | 0.562 |
| shifted | 5.344 |
| aligned | 4.873 |

## Label support by held person

Known active IDs are 1, 4, 5, 7 and 10. Class 11 denotes idle.

| Held | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| 2 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 0 | 0 |
| 3 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| 4 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| 5 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| 6 | 100 | 100 | 100 | 0 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
