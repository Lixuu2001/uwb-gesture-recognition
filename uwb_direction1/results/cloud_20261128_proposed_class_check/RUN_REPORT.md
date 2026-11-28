# Verifying the proposed UWB command with its own class head

The extra gate queries the original Inspector heads for the class named by the detector and combines their confidence with nearest-centroid distance. Unknown false-command rate changed by -9.98 pp, -3.44 pp vs host-head fusion and distance alone in the primary vocabulary, and by -13.88 pp, -3.83 pp in the other vocabularies. The full criterion failed in each group. In case 2, three people had a strictly lower unknown false-command rate than both controls, below the required four. On the remaining vocabularies the gate lost 2.33 pp of correct known commands relative to the host-head fusion, above the 1 pp loss limit. Close this exact configuration.

Against the original unmodified command output, the combined change of naming and verification increased correctly issued known commands from 72.25% to 83.79% in case 2 and from 60.02% to 75.64% across cases 3–5. Unknown false commands fell from 37.52% to 19.29% and from 56.14% to 31.48%, respectively. Only the matched-head controls below isolate the verification step. [Paired original-system comparison](NATIVE_COMPARISON.json)

The native acceptance and idle decisions precede this check. For every eligible active clip, all compared arms use the same name, the class with the nearest JEDAN centroid. Only the criterion for issuing that name varies. Every additional gate retained at least 95% of the eligible known validation commands. Extra gating can trade lost hand gestures for fewer unknown-triggered commands. The no-extra-gate row reproduces the blanket-centroid control from the preceding experiment. [Preregistration](../../research/cloud_20261128_proposed_class_check/PROTOCOL.md) · [Original confirmation and automatic naming experiment](../cloud_20261128_command_alternative/RUN_REPORT.md)

| Additional gate | Case 2 correct known (%) | Wrong known (%) | Unknown false (%) | Cases 3–5 correct known (%) | Wrong known (%) | Unknown false (%) |
|---|---:|---:|---:|---:|---:|---:|
| None | 88.84 | 2.30 | 37.52 | 83.09 | 3.72 | 56.14 |
| Host-named head alone | 85.42 | 2.27 | 35.76 | 79.52 | 3.47 | 53.50 |
| Proposed-class head alone | 84.23 | 1.73 | 22.13 | 78.26 | 3.15 | 37.91 |
| Nearest distance alone | 81.19 | 0.66 | 22.73 | 74.29 | 1.76 | 35.31 |
| Host-named head + distance | 83.96 | 1.09 | 29.27 | 77.97 | 2.67 | 45.36 |
| Proposed-class head + distance | 83.79 | 1.02 | 19.29 | 75.64 | 1.90 | 31.48 |

| Additional gate vs matched controls | Case 2 | Cases 3–5 |
|---|---:|---:|
| Change in unknown false commands vs Host-named head + distance (pp) | -9.98 | -13.88 |
| Change in correct known commands vs Host-named head + distance (pp) | -0.17 | -2.33 |
| Change in unknown false commands vs Nearest distance alone (pp) | -3.44 | -3.83 |
| Change in correct known commands vs Nearest distance alone (pp) | +2.60 | +1.35 |
| People with fewer unknown false commands than both | 3/6 | 4/6 |

| Held person | Case 2 unknown false change vs host fusion (pp) | Case 2 vs distance (pp) | Further vocabularies vs host fusion (pp) | Further vocabularies vs distance (pp) |
|---:|---:|---:|---:|---:|
| 1 | +0.00 | +0.17 | -8.58 | -4.38 |
| 2 | -2.00 | -6.00 | -24.77 | -7.46 |
| 3 | -19.83 | +0.00 | -5.67 | +0.26 |
| 4 | -7.17 | -5.17 | -33.40 | -5.01 |
| 5 | -26.67 | -9.83 | -8.18 | -11.43 |
| 6 | -4.20 | +0.20 | -2.72 | +5.03 |

The six development people contribute equally. For transport, average the three vocabularies within each person first. A known correct/wrong rate includes all known active recordings in its denominator. An unknown false-command rate includes all unknown active recordings. The same 6,900 source recordings appear across all four vocabularies. Users 7 and 8 were excluded. This is a comparison on reused development data. Calibration used the separate cyclic known validation person for each fold; the native source model was previously trained on four other people.

In case 2, 1,311 of 3,971 eligible commands named another head. Swapping heads in the calibrated fusion changed 562 final issue/defer decisions.

Across cases 3–5, 5,994 of 13,770 eligible commands named another head. Swapping heads in the calibrated fusion changed 2,631 final issue/defer decisions.

Real 96-clip source pilot took 2.52 s wall / 2.52 s process CPU. Preparing 24 person/vocabulary combinations including frozen host inference took 442.48 s wall / 441.45 s process CPU. Independent decision replay and joint score release took 0.16 s wall / 0.15 s process CPU. Original host and detector training costs are historical. All frozen predictions, score components and thresholds were independently reconstructed into decisions after a private byte-for-byte readback and before a single held-label join. No user interaction was simulated in this verification experiment. [Full results and counts](SUMMARY.json) · [Private archive receipt](PRIVATE_READBACK.json) · [Gate implementation](../../research/cloud_20261128_proposed_class_check/verify_class.py)

Move to a different engineering endpoint: test transmitted bytes against open-set decision preservation using a causal radar echo codec and a matched-rate frame quantizer. Verify actual packet bytes and codec cost on source clips before any held scoring. Hardware power or latency requires separate measurements. Radar-cube block compression has prior implementations on different FMCW data. [TI radar compression](https://www.ti.com/lit/an/swra663/swra663.pdf)
