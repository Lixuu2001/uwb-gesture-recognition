# Identifying and masking a clipped radar before open-set gesture recognition

The clipping detector located the affected radar on 98.65% of modified recordings, averaged equally across six held people. It flagged 0 of 6,900 clean recordings. Masking the flagged view changed open-set utility by -11.80 percentage points versus passing the clipped input through, with 1/6 strict wins. Its paired difference versus masking a hash-selected view at the same events was +0.40 points (2/6 wins). Localization met its prespecified criterion. Practical repair and targeting specificity both fell below their criteria. The whole-view masking policy is closed.

The case-2 Inspector + JEDAN recognizes five active commands. Its native rejection and idle prediction both produce silence. A preprocessor checks each of the three range–time arrays for a pile-up at its absolute maximum, then optionally zeros a view before native inference. Blind masking uses the same flags, with an independently hash-selected view. Each held recording has paired clean and software-clipped copies. The simulated clipping rails come from four source people per fold. The detector uses the fixed 0.5% occupancy threshold. The original model retains its cyclic validation person. Only the six development users contributed. [Protocol](../../research/cloud_20261129_clipped_view/PROTOCOL.md) · [Implementation](../../research/cloud_20261129_clipped_view/worker.py)

## Recognition and command release

All values are percentages, with people weighted equally. Utility averages correct release on known active gestures and silence on unknown active gestures. Wrong known release counts an incorrect active command among all known active gestures. Macro known averages recall over present known active classes within a person. Idle false release averages over people with idle support.

| Input | Policy | Utility | Correct known | Macro known | False unknown | Wrong known | False idle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean | retain | 67.36 | 72.25 | 72.25 | 37.52 | 18.89 | 0.00 |
| clean | targeted | 67.36 | 72.25 | 72.25 | 37.52 | 18.89 | 0.00 |
| clean | blind | 67.36 | 72.25 | 72.25 | 37.52 | 18.89 | 0.00 |
| clipped | retain | 63.76 | 69.23 | 69.23 | 41.71 | 21.32 | 0.00 |
| clipped | targeted | 51.96 | 13.73 | 13.73 | 9.81 | 9.52 | 0.00 |
| clipped | blind | 51.56 | 12.43 | 12.43 | 9.31 | 9.87 | 0.00 |

## Paired results per held person

| Held | Recordings | Modified | Located (%) | Retain U | Targeted U | Blind U | Target − retain (pp) | Target − blind (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1200 | 1103 | 99.55 | 76.75 | 50.00 | 50.10 | -26.75 | -0.10 |
| 2 | 1000 | 1000 | 100.00 | 73.00 | 59.50 | 56.62 | -13.50 | +2.87 |
| 3 | 1200 | 1103 | 96.65 | 55.35 | 54.23 | 52.25 | -1.12 | +1.98 |
| 4 | 1200 | 1102 | 99.82 | 55.15 | 47.80 | 49.48 | -7.35 | -1.68 |
| 5 | 1200 | 1102 | 99.55 | 48.03 | 51.75 | 52.20 | +3.72 | -0.45 |
| 6 | 1100 | 1009 | 96.33 | 74.30 | 48.50 | 48.70 | -25.80 | -0.20 |

## Fault assignment and support

Of 6,900 assigned faults, 6,419 changed at least one sample on the selected view. The detector located 6,333 of those and raised 0 wrong-view alarms across assigned faults. Including zero-change assignments, clipping replaced 5.37% of the samples in the assigned view, averaged equally across people. Results below use all assigned recordings for utility and modified recordings for localization.

| Assigned radar | Assigned | Modified | Located (%) | Retain U | Targeted U | Blind U |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2301 | 2135 | 97.46 | 65.86 | 53.26 | 50.86 |
| 2 | 2300 | 2144 | 99.16 | 62.60 | 48.84 | 52.01 |
| 3 | 2299 | 2140 | 99.32 | 62.92 | 53.50 | 51.83 |

Class IDs are the original dataset labels. A zero entry denotes an absent class for that person. Known active classes are 1, 4, 5, 7 and 10. Class 11 is idle.

| Held | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| 2 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 0 | 0 |
| 3 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| 4 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| 5 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| 6 | 100 | 100 | 100 | 0 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

## Evidence and scope

The fixed software rail creates identical floating-point amplitudes after clutter removal. This makes localization easier than detecting saturation upstream of filtering or quantization. Both intact and clipped portions of a view are removed by whole-view masking. The benchmark measures that replacement policy on recorded gestures. Real ADC saturation and generalization to new participants require separate measurements. The eight-person historical study was exploratory. The receiver-saturation and sensor-clipping literature motivates the fault model. Peak occupancy itself is established signal processing. [Farina and Ortenzi, 2003](https://doi.org/10.1016/S0165-1684(02)00507-8) · [Ting and Sayed, 2013](https://asl.epfl.ch/wp-content/uploads/publications/conferences/icassp_2013c.pdf)

The source-only pilot covered 128 clips and took 5.04 CPU seconds. The six production folds took 162.08 CPU seconds and 162.75 summed wall seconds inside the workers. These costs include condition construction and native inference for changed inputs and reuse the pinned native clean predictions. Separate re-inference reconstructed all six conditions on eight systematically spaced recordings per person. All 288 decisions matched. Replay cost 4.78 CPU seconds. Process startup, initial raw-file hashing and archive transfer are outside these timings. All checkpoints were reused. The private 969,613-byte archive contains per-ID predictions, rails, source IDs, assignments, flags and timings, with byte-for-byte raw readback before the single scoring release. [Freeze](FREEZE.json) · [Receipt](PRIVATE_READBACK.json) · [All fold and per-view metrics](SUMMARY.json) · [Replay](../../research/cloud_20261129_clipped_view/replay.py) · [Scorer](../../research/cloud_20261129_clipped_view/release.py)
