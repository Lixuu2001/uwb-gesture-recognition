# Recovering enabled commands in a two-command application state

When the host proposed a command disabled by the simulated application, a calibrated radar check recovered **9.88 percentage points** of enabled correct releases over simple suppression in the primary vocabulary, and **13.40 points** in three transfer vocabularies. All six held people improved in both groups. Unknown-gesture false release rose **2.30 and 2.67 points**, respectively, above the preregistered 2-point allowance. The configuration closed despite the measured enabled-command gain. [Preregistration](../../research/cloud_20261129_enabled_commands/PROTOCOL.md) · [Dispatcher](../../research/cloud_20261129_enabled_commands/dispatch.py)

The original Inspector + JEDAN host can issue an active command or remain silent. The application supplies two currently enabled commands. When the host issues a disabled command, the candidate finds the closest enabled centroid. It releases that alternative if it beats the closest forbidden centroid by a calibrated distance gap and lies within its own class radius. The radius is the 90th percentile of the validation class distances on native-active validation recordings with that true class. The gap-only and radius-assisted arms each fit their own cutoff under the same 1% additional disabled-gesture release allowance on validation. Native silence and every enabled native action pass through under all arms. There is no fallback from native rejection.

## Action rates by policy

Cells show user-equal percentages for the primary vocabulary / the three transfer vocabularies. Enabled correct and wrong-name rates use all truly enabled opportunities. Disabled-known false release means issuing any enabled command on a known gesture that the application disabled. The unknown-gesture denominator excludes idle. All-action accuracy gives credit for correct enabled names and for silence on other gestures. It reflects the study menu and clip distribution.

| Dispatch rule | Correct enabled | Wrong name on enabled | Disabled known false release | Unknown false release | Idle false release | All-action accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Suppress disabled native | 72.25 / 60.02 | 4.72 / 6.22 | 9.45 / 12.44 | 15.01 / 20.92 | 0.00 / 2.54 | 85.22 / 79.50 |
| Always use enabled host logit winner | 83.62 / 76.37 | 7.52 / 10.44 | 91.14 / 86.81 | 37.52 / 56.14 | 0.00 / 7.60 | 55.04 / 44.12 |
| Always use nearest enabled centroid | 85.90 / 79.79 | 5.24 / 7.02 | 91.14 / 86.81 | 37.52 / 56.14 | 0.00 / 7.60 | 55.43 / 44.71 |
| Calibrated centroid gap | 84.98 / 77.63 | 4.81 / 6.54 | 9.75 / 13.25 | 21.28 / 28.97 | 0.00 / 2.56 | 84.07 / 78.40 |
| Calibrated gap and class radius | 82.13 / 73.42 | 4.73 / 6.38 | 9.51 / 12.69 | 17.31 / 23.59 | 0.00 / 2.54 | 85.68 / 80.38 |

Compared with suppression the candidate changed disabled-known false release by +0.06 / +0.25 points, and idle false release by 0.00 / 0.00. It increased all-action accuracy by +0.46 / +0.88 points (4/6 and 5/6 user wins). Relative to the separately calibrated gap-only arm, adding the radius raised all-action accuracy by +1.61 / +1.98 points (4/6 and 6/6 wins), while reducing enabled correct release by 2.85 / 4.21 points. Its incremental accuracy criterion was met numerically, but the overall gate also required the unknown false-release cap. Present-active-class macro recall for each arm coincides with its enabled correct-release percentage here because each person’s present active classes contribute equally. Counts and separate calculations are retained.

| Held person | Enabled correct gain (pp), primary / transfer | Unknown false-release change (pp), primary / transfer | Disabled-known false-release change (pp), primary / transfer | All-action accuracy change (pp), primary / transfer |
|---|---:|---:|---:|---:|
| 1 | +8.85 / +12.08 | +0.25 / +0.86 | +0.00 / +0.00 | +1.35 / +1.60 |
| 2 | +3.94 / +15.97 | +2.60 / +1.65 | +0.00 / +0.04 | -0.93 / +1.83 |
| 3 | +13.65 / +12.27 | +7.15 / +4.28 | +0.27 / +1.39 | -1.37 / -0.40 |
| 4 | +4.80 / +12.16 | +0.00 / +2.06 | +0.00 / +0.00 | +0.80 / +1.03 |
| 5 | +19.50 / +21.38 | +3.80 / +6.76 | +0.00 / +0.02 | +1.35 / +0.22 |
| 6 | +8.55 / +6.51 | +0.00 / +0.41 | +0.10 / +0.04 | +1.53 / +1.01 |

## Absolute counts and evaluation population

| Case | Menus per clip | Enabled / disabled-known / unknown / idle opportunities | Additional enabled hits | Additional unknown false releases |
|---|---:|---|---:|---:|
| 2 | 10 | 11600 / 17400 / 35000 / 5000 | 1170 | 828 |
| 3 | 10 | 12000 / 18000 / 34000 / 5000 | 1788 | 1131 |
| 4 | 10 | 11600 / 17400 / 35000 / 5000 | 1503 | 1188 |
| 5 | 15 | 17500 / 35000 / 43500 / 7500 | 2112 | 668 |

Each of the 6,900 distinct recordings appears in every menu of its vocabulary and the same recordings appear in four vocabularies. Each menu is fixed independently of intent. The additional counts above are clip/menu opportunities. The rates average cases within person first for transfer and weight people equally. Idle has five contributing people because person 2 has no idle examples. Every held person contributes to the enabled, disabled and unknown endpoints. All fits used the cyclic validation person within the archived fold; the original models used four disjoint source people. Users 7–8 were excluded. Historical eight-user evidence remains exploratory.

Archived classifier and detector outputs were reused. Fold calibration, dispatch, checks and per-fold writes took 0.67 s wall / 0.66 s CPU in total. An independent scalar replay and archive audit took 1.33 / 1.33 s and the single held score release 0.07 / 0.07 s. Historical backbone costs, archive compression and Drive transfer are separate. All 24 fold/vocabulary artifacts, including source/validation/held IDs, fitted parameters, menus and predictions, were privately read back before scoring. [Exact counts, class supports and paired endpoints](SUMMARY.json) · [Freeze manifest](FREEZE.json) · [Private readback](PRIVATE_READBACK.json)

Distance-based rejection has prior art. These observations measure a downstream open-set gain and its cost on repeatedly studied development users, under externally simulated menus. They do not establish real application usage, independent deployment performance or priority for a new algorithm. No radius or threshold was adjusted following release. [Mendes Júnior et al.](https://doi.org/10.1007/s10994-016-5610-8)

## Next experiment

Move to interruption of the radar transmission. The old codec studies quantified command preservation at fixed payload size; this question is how much command behavior survives missing packets. Screen an encoder that protects coarse amplitudes across the full gesture and leaves refinements less protected. Freeze the packet size, protection budget, recovery deadline and erasure pattern distribution in advance. Compare with conventional parity and fixed interleaving at the same total wire bytes and latency, plus clean reception. Separate correct commands retained from new false releases on unknown movements. Test faults beyond the ordinary code’s exact-recovery range and report all regimes without assuming a field packet-loss rate. Unequal protection and XOR parity have established precedent. [RFC 5109](https://www.rfc-editor.org/info/rfc5109/) · [Earlier clean-packet refinement](../cloud_20261129_packet_refinement/RUN_REPORT.md)
