# Same-frame local range normalization in six-person recognition

The same-frame local reference attained 93.9944% equal-person recognition accuracy across the six development users. Its average gain was 0.3311 percentage points over the half-clip time shift, 0.0045 points over a whole-frame mean and −0.1169 points against time-averaging the local reference. The same-frame local comparison failed the registered spending criterion. These controls indicate little additional mean accuracy from this specific local alignment. No arm is selected retrospectively. [Prospective protocol](../../research/cloud_20261128_local_reference/PROTOCOL.md)

For each receiver, a test cell was compared with the mean of 16 surrounding range bins separated by a guard interval. We summarized exceedances and bounded power ratios within time and range groups. Shift, static and global describe the three alternative reference powers with identical output size. The first four arms each add a descriptor to the frozen fold-specific GAP64 representation. GAP fits the same ridge without added features. Native uses original supervised GAP64 and standalone uses local features alone. The descriptor has an established local detection precedent. Gesture accuracy does not calibrate the false-alarm probability. [Original CFAR study](https://ieeexplore.ieee.org/document/4102829/) · [Implementation](../../research/cloud_20261128_local_reference/experiment.py)

| Held person | Clips | Absent class | local | shift | static | global | gap | native | standalone |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1200 | none | 98.7500 | 98.6667 | 98.7500 | 98.4167 | 98.4167 | 98.4167 | 83.6667 |
| 2 | 1000 | 10,11 | 98.8000 | 98.7000 | 99.1000 | 98.5000 | 98.4000 | 98.7000 | 84.2000 |
| 3 | 1200 | none | 90.6667 | 90.5833 | 90.5000 | 90.6667 | 90.4167 | 90.0000 | 73.5833 |
| 4 | 1200 | none | 93.7500 | 94.5000 | 95.1667 | 94.9167 | 94.8333 | 94.2500 | 63.5833 |
| 5 | 1200 | none | 96.0000 | 96.1667 | 96.3333 | 96.1667 | 96.0833 | 96.0000 | 84.8333 |
| 6 | 1100 | 3 | 86.0000 | 83.3636 | 84.8182 | 85.2727 | 84.9091 | 84.6364 | 54.9091 |
| mean |  |  | 93.9944 | 93.6634 | 94.1114 | 93.9899 | 93.8432 | 93.6672 | 74.1293 |
| worst |  |  | 86.0000 | 83.3636 | 84.8182 | 85.2727 | 84.9091 | 84.6364 | 54.9091 |

Accuracy divides correct decisions by all clips for each person. Present-class macro recall averages recall of that person's represented classes. The two values coincide because each represented class has 100 clips. Class indices start at zero. The mean weights people equally, and worst gives each model's minimum held-person accuracy. Each classifier used the four training people only. The fifth person supplied the original encoder's validation and the sixth was tested. Users 7–8 supplied no data. Previous eight-user development results are exploratory. [All class supports, recalls and per-user contrasts](SUMMARY.json)

| Comparator | Mean gain (pp) | Worst paired (pp) | Wins / ties / losses |
|---|---|---|---|
| shift | +0.3311 | -0.7500 | 4 / 0 / 2 |
| static | -0.1169 | -1.4167 | 2 / 1 / 3 |
| global | +0.0045 | -1.1667 | 3 / 1 / 2 |
| gap | +0.1513 | -1.0833 | 4 / 0 / 2 |
| native | +0.3273 | -0.5000 | 4 / 1 / 1 |

The source-only pilot cost 4.50 s wall and projected 155.04 s wall, 154.87 s CPU under 900 s caps. Production took 27.93/27.81 s wall/CPU. Extraction took 23.18 CPU s, fitting all heads 1.05 CPU s and inference from cached features 0.06 CPU s. Replay took 27.13/27.09 s wall/CPU. Historical backbone training and GAP extraction are separate costs. Thirteen feature, model and prediction files were identical on fresh replay. Direct raw-cell checks on seven source clips, same-frame gain cancellation and all 36 fitted score arrays passed audit. A three-part 29,650,647-byte owner-only archive passed raw readback before the one joint scoring. [Costs](COST.json) · [Audit](AUDIT.json) · [Private readback](PRIVATE_READBACK.json) · [Earlier backbone extraction costs](../cloud_20261128_bit_error_dependence/COST.json)

The separate four-source-person rule selection screen also closed. The same training-person controls recurred, yet adding the selected conjunctions reduced average accuracy relative to the single predicates. [Rule screen](../cloud_20261128_source_rules/RUN_REPORT.md)

The next feasibility test concerns whether finger bending changes a simulated, bandwidth-limited range profile enough to measure beyond wrist translation and gross hand spread. A pinned robot-hand geometry check yielded a 7.32 mm longitudinal span change for one prescribed bend. The nominal X4 resolution is roughly 75–100 mm. No X4 hand-pose labels or transfer scores are available. [Source availability, geometry fixture and precedents](../../research/cloud_20261128_articulation/LEAD.md)
