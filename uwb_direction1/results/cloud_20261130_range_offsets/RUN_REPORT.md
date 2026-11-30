# Can one cross-person range offset transfer between gestures?

A constant offset fitted separately for each radar increased range-profile mismatch by **0.96%** on average when transferred to different gestures and repetitions of the same people. Two of six person pairs improved. The preregistration required a 10% reduction and improvement in at least four pairs. We closed this configuration before recognition training. [Preregistration](../../research/cloud_20261130_range_offsets/SCREEN.md)

## Source data and controls

We used 880 recorded clips from people 3–6, with 20 clips for each of 11 gestures per person. Each clip supplied all three radars, 90 frames and 189 range bins. We normalized temporal variance across range bins for each radar, averaged the profiles within person, gesture and repeat group, then compared their square roots. Gesture groups alternated through sorted class IDs. Repeat groups alternated through sorted recording IDs within person and class. Each of four splits fitted an integer offset per radar on one gesture and repeat group, then evaluated it on the complementary groups. Alignment minimized bidirectional squared error over bins 12–176. The zero-offset and sign-reversed controls used identical evaluation data and bins.

| Source pair | Zero offset | Fitted offset | Reversed offset | Error reduction vs zero |
|---|---:|---:|---:|---:|
| 3–4 | 0.21804 | 0.20661 | 0.29959 | +5.24% |
| 3–5 | 0.20329 | 0.18708 | 0.33303 | +7.97% |
| 3–6 | 0.25539 | 0.25996 | 0.31285 | -1.79% |
| 4–5 | 0.16280 | 0.17485 | 0.17251 | -7.40% |
| 4–6 | 0.24555 | 0.25308 | 0.31307 | -3.06% |
| 5–6 | 0.17649 | 0.18831 | 0.20776 | -6.70% |

The table averages error over the three radars and four splits. The primary statistic weights each pair's relative error reduction equally. Compared with reversing the fitted signs, retaining them reduced error by 28.19% of the zero-offset error, exceeding the 5% sign-control threshold. Four pairs still did better with zero offset. The six pairs reuse four people. Per-view results, all fitted offset triplets and split IDs are in the [released summary](SUMMARY.json).

As a diagnostic, choosing offsets directly on the evaluation data reduced mismatch by 11.22% when gestures shared an offset per radar and by 43.09% when each gesture had its own offset. These values describe in-sample fits. Two of the 72 fitted offsets reached the search boundary. The recordings provide no independent hand-distance measurement. The evidence concerns transfer of a fixed range-bin translation across gestures. Users 1, 2, 7 and 8 were outside this panel. This run provides no new recognition accuracy or originality claim. The preregistration links prior FMCW augmentation and distance-robust IR-UWB recognition.

## Cost and reproducibility

The 88-clip pilot took 6.04 s wall and 5.88 s CPU including input integrity checks. Production on all 880 clips took 2.22 s wall and 2.22 s CPU. Independent replay took 2.79 s wall and 2.78 s CPU. Replay used a variance calculation and explicit range-bin sums, reproduced every chosen offset exactly and matched floating-point profiles and losses within the implementation tolerances. Sample IDs, profiles, fit offsets and full losses are in the private 4,209,982-byte archive. Its raw readback matched SHA-256 `c7839ef1a14b619897fa977c001c1ecd4fd33616e5ba173cce52bde541d9c44b`. [Freeze manifest](freeze.json) · [Private readback receipt](PRIVATE_READBACK.json)

Protocol commit `7d69574` preceded measurement. Implementation `393a996` matches the frozen source hash. During the one-time release, JSON serialization stopped at a NumPy integer after writing the six pair rows and all four aggregate statistics. Commit `8608585` corrected the conversion and reconstructed the three missing summary fields from those released rows after checking the partial file hash. The release lock was retained and the release ran once. [Implementation](../../research/cloud_20261130_range_offsets/offsets.py) · [Recovery](../../research/cloud_20261130_range_offsets/finish_summary.py)
