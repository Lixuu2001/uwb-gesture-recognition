# One radar profile per frame in the open-set receiver

At 90 requested profiles per clip the adaptive scheduler retained **89.49%** of full-view issue/silence decisions. Fixed round robin retained **90.15%** and replaying the preceding clip’s adaptive schedule retained **89.00%**. The practical one-third-access gate failed. The separate incremental test against both equal-budget schedules failed. [Preregistration](../../research/cloud_20261129_view_schedule/PROTOCOL.md)

Before seeing the current radar profiles, the scheduler picks one view using the elapsed time since its last read and the observed rate of change between prior reads. A maximum-age rule gives old views another turn. The full-size receiver input holds each view’s last available profile, starting with zero. After 90 frames the unmodified Inspector + JEDAN host consumes that input. No held labels set the scheduling coefficients. The fixed-view baseline was selected separately in each fold on up to 96 validation clips by agreement with the full receiver. The donor ablation uses the preceding clip’s trace in a fixed hash order; the first trace comes from an original training clip. [Request API](../../research/cloud_20261129_view_schedule/scheduler.py) · [Campaign](../../research/cloud_20261129_view_schedule/campaign.py)

## Outcomes per user, averaged equally

| Schedule | Profiles / clip | Native decision retained (%) | Correct known (%) | Present-class macro recall (%) | Lost clean-correct known (%) | Unknown false release (%) | New unknown false release (%) | Idle false release (%) | All-action accuracy (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 270 | 100.00 | 72.25 | 72.25 | 0.00 | 37.52 | 0.00 | 0.00 | 69.03 |
| fixed | 90 | 44.30 | 8.87 | 8.87 | 88.01 | 12.61 | 6.00 | 0.20 | 55.35 |
| cyclic | 90 | 90.15 | 71.12 | 71.12 | 7.16 | 36.50 | 3.76 | 0.00 | 69.07 |
| donor | 90 | 89.00 | 70.81 | 70.81 | 7.98 | 35.84 | 3.99 | 0.00 | 69.29 |
| adaptive | 90 | 89.49 | 71.69 | 71.69 | 6.77 | 36.67 | 4.33 | 0.00 | 69.27 |

Adaptive correct release changed -0.56 pp versus full. Unknown false release changed -0.86 pp. Its worst user agreement with full was 87.42%. Against round robin the agreement change was -0.66 pp, with 0/6 strict wins. Against donor replay it was +0.48 pp, with 3/6 wins. The minimum required incremental advantage was +1 pp with four strict wins against each. The practical limits were 90% mean agreement, 85% worst agreement, at most 3 pp loss of correct known releases and at most 2 pp extra unknown false release.

Agreement counts retained names and retained silence, including unchanged mistakes. Correct known release uses all true active-known gestures, with wrong names and silence counted as misses. Macro recall first computes recall within each present active class. Newly triggered unknown means full silent and reduced-input active, divided by all unknown clips. Lost clean-correct known uses only the full receiver’s correctly issued known commands. Idle is separate and averages over the five people with recorded idle examples. Native all-action accuracy counts a correct active name or appropriate silence on idle and unknown clips.

| Held person | Clips | Validation-selected fixed view | Agreement (%), cyclic / donor / adaptive | Known correct (%), full / adaptive | Unknown false (%), full / adaptive | Adaptive reads, left / top / right |
|---|---:|---|---|---|---|---|
| 1 | 1200 | left | 92.33 / 90.00 / 92.00 | 62.00 / 59.60 | 4.33 / 4.17 | 41324 / 31707 / 34969 |
| 2 | 1000 | left | 90.70 / 90.60 / 89.50 | 89.50 / 89.75 | 35.00 / 30.67 | 40811 / 22827 / 26362 |
| 3 | 1200 | top | 90.17 / 88.08 / 89.25 | 74.40 / 73.20 | 57.00 / 56.50 | 43735 / 29711 / 34554 |
| 4 | 1200 | top | 87.42 / 87.50 / 87.42 | 75.80 / 76.80 | 45.33 / 46.67 | 47763 / 27579 / 32658 |
| 5 | 1200 | top | 91.00 / 88.75 / 89.75 | 64.80 / 67.00 | 68.67 / 67.00 | 44764 / 30695 / 32541 |
| 6 | 1100 | left | 89.27 / 89.09 / 89.00 | 67.00 / 63.80 | 14.80 / 15.00 | 41070 / 23257 / 34673 |

## Observation and execution costs

Each reduced-input arm requested exactly 90 × 189 single-precision values, 17,010 values or 68,040 bytes of profile payload per clip. Full input used 51,030 values or 204,120 bytes. All reduced policies constructed a full three-channel tensor and ran the same network. The 66.7% reduction concerns the receiver’s access to already clutter-removed profiles. Each unit is a previously recorded, aligned-by-index three-radar event. The records do not demonstrate power savings, real-time synchronization, reducing sensor-side acquisition, or a causal reproduction of the original upstream clutter preprocessing. Control requests and protocol overhead are unmeasured. [Original acquisition](https://doi.org/10.1038/s41597-021-00876-0)

Across all held clips adaptive requests were distributed left/top/right as 41.78%, 26.70%, 31.52%. It switched views on 89.41% of adjacent frame pairs, versus 100% for round robin and 0% for the fixed view. The source-only engineering pilot used 96 clips from person 3 with the held-1 host, whose original training included person 3. It took 2.92 s wall / 2.89 s CPU. Replacing all unread profiles with nonfinite values reproduced the original requests and receiver inputs exactly. Its descriptive agreement was 96.88%. The feasibility decision used read integrity only.

The six folds took 284.47 s wall / 283.71 s CPU in their recorded production sections, including validation. The separate archive/trace and host replay took 7.07 / 6.99 s, and the single joint label release took 0.02 / 0.02 s. These exclude prior host training and full native inference, initial checkpoint loading, file transfer and archive compression. Compared schedules share the same 6,900 clips. Original training and cyclic validation people are disjoint from the held person. Users 7–8 were excluded. Reported action metrics average people equally. The archive contains IDs, all adaptive traces, validation choices, donor initialization, commands and timings. Per-user supports and paired differences are in the summary. [Full statistics](SUMMARY.json) · [Freeze](FREEZE.json) · [Private readback](PRIVATE_READBACK.json)

Instance-wise sensor selection and age-based transmission scheduling have published precedents. The practical and incremental gates address this fixed UWB receiver. They cannot establish algorithmic priority or performance on independent hardware. [HAR sensor selection](https://ojs.aaai.org/index.php/AAAI/article/view/5461) · [AoI-based scheduling](https://people.kth.se/~gyuri/Pub/SunDGC-AoISchedulingEstimation_TAC25.pdf)

## Measured held computation

| Arm | Request and fill (wall / CPU s) | Frozen network (wall / CPU s) |
|---|---:|---:|
| fixed | 1.12 / 0.97 | 63.84 / 63.73 |
| cyclic | 1.10 / 1.06 | 64.89 / 64.77 |
| adaptive | 1.80 / 1.79 | 64.36 / 64.23 |
| donor | 0.91 / 0.90 | 63.74 / 63.63 |

Full-channel inference was reused from its pinned original archive. Source feasibility records were previously available to the original host during training.

## Next question

Test whether an open-set receiver can offer a correct gesture family when it cannot safely issue an exact command. Keep family feedback non-actuating. Use a fixed documented taxonomy, distinguish exact names, correct family-only outputs, wrong family feedback and unsupported gestures, and compare at matched output specificity and coverage. Check against a hierarchical posterior-summing baseline and a detector-centroid evidence ablation before crediting a radar-specific contribution. An earlier proposal considered factorized training of swipe scores; the new question concerns selective feedback attached to a frozen receiver. [Published gesture definitions](https://doi.org/10.1038/s41597-021-00876-0) · [Earlier ontology review](../cloud_20261026_motion_primitive_ontology_gate/RUN_REPORT.md) · [Hierarchical Selective Classification](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c8b100b376a7b338c84801b699935098-Abstract-Conference.html)
