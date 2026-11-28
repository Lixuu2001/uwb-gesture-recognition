# Range attenuation across repeated recordings

The nominal range of the tracked reflection explained some repeat-to-repeat amplitude variation at fixed person, gesture and receiver. The inverse-square amplitude law reduced normalized squared error by **9.54%** and a slope estimated on the other three people by **11.12%**. The source coverage criterion failed. Two people's tracking data supported only 66.7% and 50.0% of their person/gesture/receiver cells, below the registered 75% minimum. The proposed correction is closed for this cohort. No gesture recognition score was opened for this screen.

The source screen used 800 nonempty-gesture clips from people 3–6, across ten shared gestures, three receivers and 20 repeats per cell. The original Viterbi tracker and original range scale yielded clip-level median log range and median log Hilbert-envelope amplitude at qualifying frames. The slope before controlling person, gesture or radar was -2.4160 on clip summaries. The historical pooled slope was −2.41 on selected frame observations with a different sample. Numerical proximity across those distinct sampling procedures does not establish the target physics. [Registered protocol](../../research/cloud_20261128_distance_decay/SCREEN.md) · [Original calibration](../../original/project/tools/w2_calib_pulse.py)

| Person | Eligible cells | Coverage | Fixed −2 NMSE | Learned slope NMSE | Range-swapped NMSE |
|---|---:|---:|---:|---:|---:|
| 3 | 27/30 | 90.0% | 0.8591 | 0.7785 | 1.0832 |
| 4 | 26/30 | 86.7% | 1.1177 | 1.1195 | 1.4536 |
| 5 | 20/30 | 66.7% | 0.7942 | 0.7405 | 1.5039 |
| 6 | 15/30 | 50.0% | 0.8474 | 0.9166 | 1.2951 |

Each model predicted centered log amplitude within an eligible evaluation cell. A zero prediction has normalized squared error 1 by definition. Mean errors give cells equal weight within each person, followed by equal weighting of the four people. Both true-range slopes beat zero in three of four people. The fitted slope beat the range-swapped control in four of four. Across the covered cells the swapped control scored 1.3340. The accuracy of identifying an actual hand scatterer was not measured. The cell-centered outcomes use known gesture labels only for the offline mechanism test. There is no deployable, validated correction here. [Per-cell eligibility, slopes and errors](SOURCE_CHECK.json)

The first pilot stopped on its first record during the independent envelope check. Its float32 FFT inputs differed from the float64 reference, with maximum absolute error 1.23e−9. The fix converted both envelope inputs to float64 with the original audit tolerance and Viterbi inputs preserved. This occurred before extracting a scientific outcome. The failed attempt was not separately timed. The repaired pilot used 12.28 s wall, production 22.94/22.93 s wall/CPU, replay 22.25/22.24 s. Results and clip materials replayed byte-for-byte, and a private 32,795-byte archive was read back and verified. [Repair record](PILOT_REPAIR.json) · [Costs](COST.json) · [Archive proof](PRIVATE_READBACK.json)
