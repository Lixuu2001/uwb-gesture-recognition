# A command filter for recordings with a mismatched radar view

The integrity filter reduced releases on synthetically mispaired recordings from 41.11% to 35.85%, improving on all six people. It flagged 19.27% of correctly paired recordings. At equal flag counts, aligned timing improved fault recall by 0.27 pp over activity and semantic agreement alone. Both prespecified gates failed.

One radar clip from another trial by the same person replaced the corresponding view of the anchor. The replacement radar and donor were chosen before inspecting gesture labels. This yields 6,900 simulated invalid triples paired with their 6,900 original triples. The reference is the dataset’s within-person, within-gesture ordinal joining of three 90-frame records. The original loader and acquisition paper support that convention. No physical clock-level ground truth or field incident rate is available. [Original loader](../../original/project/uwb_osr/data.py) · [Acquisition](https://pmc.ncbi.nlm.nih.gov/articles/PMC8041886/) · [Protocol](../../research/cloud_20261129_trial_pairing/PROTOCOL.md)

## Fixed validation thresholds

Every attachment can veto an existing command. A fault flag on any clean recording is counted as an integrity false alarm, even when the original dispatcher was silent. Correct known release counts the correct exact command among all genuine active-known gestures. The invalid release rate counts any command on a constructed composite. Classifier accuracy on a composite has no assigned meaning. Six people receive equal weight; idle rates average the five people with idle recordings.

| Filter | False alarm on clean (%) | Detected faulty (%) | Same-gesture fault recall (%) | Different-gesture fault recall (%) | Invalid input issuing a command (%) | Clean correct known (%) | Clean known macro recall (%) | Clean unknown issuing a command (%) | Clean idle issuing a command (%) | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 0.00 | 0.00 | 0.00 | 0.00 | 41.11 | 72.25 | 72.25 | 37.52 | 0.00 | — |
| activity | 11.65 | 24.68 | 10.10 | 26.10 | 37.77 | 69.65 | 69.65 | 31.40 | 0.00 | 0.5986 |
| semantic | 19.76 | 34.70 | 22.38 | 35.93 | 35.40 | 70.22 | 70.22 | 29.10 | 0.00 | 0.6680 |
| combined | 20.60 | 35.83 | 23.74 | 37.01 | 35.63 | 70.67 | 70.67 | 27.93 | 0.00 | 0.6618 |
| timing | 19.27 | 35.00 | 22.64 | 36.22 | 35.85 | 70.80 | 70.80 | 29.00 | 0.00 | 0.6653 |
| reversal | 20.31 | 35.63 | 24.11 | 36.74 | 35.80 | 70.81 | 70.81 | 27.93 | 0.00 | 0.6617 |

The fixed operating point allowed at most 2% flags on each cyclic known-only validation set. Held clean examples include both new people and unknown gesture classes. The practical criterion required 15 pp less invalid command release, at least four wins, at most 5% genuine false alarms, and no more than 2 pp mean or 5 pp worst-person clean known-command loss. The observed mean and worst losses were 1.45 pp and 4.20 pp.

## Added value of temporal alignment

Each comparator received the same retrospective total flag count as the candidate on clean and corrupted trials together for that person. The semantic arm compares gesture-class score patterns across views against source templates. The activity arm compares average log power. The timing candidate adds correlations of 18-bin activity profiles. The reversal arm uses the same inputs with the second time profile reversed in each pair.

| Equal-volume filter | Fault recall (%) | Clean false alarm (%) | Candidate advantage in recall (pp) | Strict user wins for candidate |
|---|---:|---:|---:|---:|
| combined | 34.72 | 19.54 | 0.27 | 4/6 |
| reversal | 34.69 | 19.58 | 0.30 | 4/6 |
| timing | 35.00 | 19.27 | — | — |

Added value required at least 5 pp extra recall with four strict wins over each comparator. The small paired differences do not establish a benefit specific to alignment. The earlier cross-radar experiment addressed repeated-gesture retrieval and stopped at its source screen. [Earlier experiment](../cloud_20261128_event_retrieval/RUN_REPORT.md)

| Person | Clips | Same-gesture swaps | Clean false alarm (%) | Fault recall (%) | Invalid command release, native / filtered (%) | Known correct release, native / filtered (%) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1200 | 113 | 16.25 | 33.83 | 17.83 / 17.08 | 62.00 / 60.40 |
| 2 | 1000 | 105 | 27.50 | 37.10 | 40.10 / 31.00 | 89.50 / 89.00 |
| 3 | 1200 | 90 | 4.83 | 21.08 | 52.83 / 51.25 | 74.40 / 74.40 |
| 4 | 1200 | 90 | 27.00 | 45.08 | 53.25 / 42.75 | 75.80 / 73.80 |
| 5 | 1200 | 115 | 12.33 | 26.42 | 56.08 / 50.00 | 64.80 / 64.40 |
| 6 | 1100 | 104 | 27.73 | 46.45 | 26.55 / 23.00 | 67.00 / 62.80 |

## Cost and reproducibility

The source-only pilot used 96 recordings and took 0.041 s wall / 0.038 s CPU. Across six folds, generation took 67.15 s wall / 66.63 s CPU including 1.77 s wall / 1.77 s CPU for reusable per-record descriptors. This includes fitting 30 fixed classifiers and running the original dispatcher on the swapped inputs. Original clean actions came from the pinned archive. Raw-input replay and archive audit took 5.94 s wall / 5.87 s CPU and the single aggregate score pass took 0.068 s wall. Prior host training, file transfer and archive compression are excluded. All 6 folds were frozen before the private byte readback and release. No users 7–8. [Scoring and supports](SUMMARY.json) · [Models and predictions manifest](FREEZE.json) · [Readback receipt](PRIVATE_READBACK.json) · [Receiver](../../research/cloud_20261129_trial_pairing/integrity.py) · [Reproduction](../../research/cloud_20261129_trial_pairing/release.py)

Cross-modal temporal correspondence has published precedents. These fixed operating points on repeatedly used development users establish the measured tradeoff for the simulated fault. They do not establish an original recognition method. [Prior work](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Andrew_Owens_Audio-Visual_Scene_Analysis_ECCV_2018_paper.pdf)

## Next candidate

Screen a review module for discovering different unknown gesture classes among events silenced by the frozen receiver. At one fixed review budget, count distinct unknown active classes surfaced and labels spent on idle, known classes and duplicate discoveries. Compare representative coverage in frozen embeddings against uniform, confidence-only and ordinary farthest-first selection. All held labels stay sealed until the full review lists are fixed. Earlier command audits focused on already issued commands. Class discovery and diverse search have published precedents. [Diverse discovery](https://proceedings.mlr.press/v206/nguyen23d.html)
