# Can a gesture rehearsal checklist detect a skipped command?

The attached checklist marked 14.64% of omitted gestures complete and requested a repeat for 32.02% of gestures already performed. The native command-count checklist produced 24.55% and 28.21%, respectively. The mean of these error rates improved by 3.04 pp across the six development users (5/6 strict wins). The prespecified practical threshold was 5 pp. Requiring distinct supporting clips improved balanced error by 0.17 pp over the same mixed evidence pooled by its maximum, below the prespecified 2 pp. Both gates failed and the fixed configuration is closed.

Each rehearsal includes three requested commands, five distinct gesture recordings and a repeated distractor. The participant either performed all three commands or omitted one and repeated another. The detector receives the menu and original recognizer outputs for the shuffled recordings. It independently marks each item complete or requests a repeat. Actual rehearsal behavior, user satisfaction and compliance with a prompt are unmeasured. [Preregistered design](../../research/cloud_20261129_rehearsal/PROTOCOL.md) · [Checklist implementation](../../research/cloud_20261129_rehearsal/checklist.py)

| Checklist rule | Omitted marked done (%) | Performed marked missing (%) | Balanced error (%) | Whole list correct (%) | Complete session exact (%) | One omission exact (%) |
|---|---|---|---|---|---|---|
| native | 24.55 | 28.21 | 26.38 | 39.89 | 28.77 | 43.60 |
| host_max | 13.06 | 51.00 | 32.03 | 19.47 | 9.31 | 22.85 |
| host_linear | 12.04 | 53.77 | 32.90 | 18.79 | 9.56 | 21.87 |
| detector_max | 33.20 | 2.40 | 17.80 | 71.23 | 91.45 | 64.49 |
| mixed_max | 13.51 | 33.49 | 23.50 | 36.62 | 23.02 | 41.15 |
| host_assignment | 13.41 | 50.24 | 31.82 | 19.58 | 9.94 | 22.79 |
| mixed_assignment | 14.64 | 32.02 | 23.33 | 37.41 | 26.07 | 41.20 |

Whole-list accuracy requires all three marks to be correct in the same session. It fell from 39.89% to 37.41% with mixed assignment, despite the lower balanced error. Detector max obtained 71.23% exact checklists and had the lowest balanced error among the seven registered rules. Its false-completion rate of 33.20% exceeded the 15% practical ceiling. These numbers distinguish usefulness as a repeat prompt from certifying that a skipped action occurred. The low specificity limits use as a completion check.

## People and distraction conditions

| Person | Native balanced error (%) | Mixed assignment error (%) | Paired reduction (pp) | Mixed max error (%) | Detector max error (%) |
|---|---|---|---|---|---|
| 1 | 22.92 | 19.24 | 3.68 | 19.36 | 15.34 |
| 2 | 22.04 | 16.92 | 5.12 | 17.14 | 8.04 |
| 3 | 29.20 | 26.11 | 3.09 | 26.00 | 18.74 |
| 4 | 29.39 | 27.90 | 1.49 | 28.31 | 27.66 |
| 5 | 26.62 | 20.15 | 6.48 | 20.34 | 5.47 |
| 6 | 28.08 | 29.68 | -1.60 | 29.85 | 31.54 |

| Distractor | Rule | False completion (%) | Unnecessary repeat (%) | Whole list correct (%) |
|---|---|---|---|---|
| Known outside menu | native | 21.99 | 29.01 | 40.12 |
| Known outside menu | detector_max | 20.98 | 2.60 | 79.89 |
| Known outside menu | mixed_max | 8.31 | 34.91 | 36.76 |
| Known outside menu | mixed_assignment | 8.95 | 33.78 | 37.32 |
| Unknown active | native | 27.10 | 27.40 | 39.66 |
| Unknown active | detector_max | 45.42 | 2.19 | 62.57 |
| Unknown active | mixed_max | 18.71 | 32.07 | 36.48 |
| Unknown active | mixed_assignment | 20.34 | 30.27 | 37.51 |

Cells first average supported three-command menus. Both distraction conditions and four vocabularies then contribute equally per person. Six development people contribute equally to final rates. The frozen six-person LOSO used cyclic validation to set the continuous decision thresholds and the other four people for the original recognizer training. Calibration used only known distractors and the same 10% absent-command budget per continuous arm. The operating point transfers imperfectly to the held person and to unknown active distractors. All source-class supports are part of the upstream fold manifests; [scored metadata](SUMMARY.json) lists missing menus and sampled clip-use counts per case, person and distractor. Eligible menus are all sorted triples absent from the skipped list. Each eligible menu/condition contributes 96 sessions, comprising 24 full-list sessions and 24 per omission position. The 53,376 constructed sessions reused real clips; each was shared by all seven decision rules. The data support a controlled replay finding on these six people. They cannot establish behavior in naturally recorded practice sessions or on independent participants.

## Reproduction and prior work

Preregistration 84bf753 and scoring code 1134530 preceded label release. Family-feedback native outputs were SHA-verified for all 24 cells. Every fold separately compared the distinct-clip solver against a rectangular linear assignment solver on actual validation probabilities. The real pilot calibrated 4 supported menus, using 400 validation recordings in 0.027 s wall. Preparation took 1.16 s wall / 1.14 s CPU; replay took 0.99 / 0.99 s and reproduced the entire frozen parameter and input arrays exactly. Scoring took 5.45 / 5.44 s including artifact generation. The scored archive stores IDs, scores, decisions and intended items. A separate reducer verified all per-person and per-background results from those saved decisions. The freeze and scored archives both passed private byte readback. [Frozen hashes](FREEZE.json) · [Private input receipt](PRIVATE_READBACK.json) · [Scored-session receipt](SCORED_READBACK.json)

Maximum and linear softmax pooling have published multiple-instance precedents. Marginal changes in an optimal assignment are a structured decision applied here to UWB rehearsal. The matched mixed-max comparison isolates the benefit of assignment from the two signals. It yielded insufficient incremental improvement for the proposed mechanism. [Wang et al., ICASSP 2019](https://ieeexplore.ieee.org/document/8682847) · [Kuhn, 1955](https://doi.org/10.1002/nav.3800020109)

## Next question

Screen a configuration module that chooses three physical gestures before deployment for three interchangeable command slots. Select using source-only recall and unintended releases. Compare to a uniformly selected triple and selecting by known-gesture recall alone at identical menu size. Freeze the menu before held-user and disjoint unknown-gesture evaluation. Prior gesture-design work predicts false activations using background gesture libraries. Test whether accounting for unsupported movement helps when configuring this frozen UWB receiver. [MAGIC 2.0](https://doi.org/10.1109/FG.2011.5771412)
