# Configuring three gesture commands for a new user

Choosing the gestures using both source hit rate and proxy false-trigger rate gave 63.49% correct release on requested gestures and 26.77% false release on held unknown movements. Uniform choice gave 62.27% and 28.98%. Balanced utility gained 1.71 pp in the paired mean, with 4/6 strict person wins. The minimum practical gain was 3 pp. Relative to recall-only choice the joint selector reduced false triggers by 1.64 pp, below the 5 pp target. The fixed configuration is closed.

The selector assigns three interchangeable command slots to gesture names before deployment. The frozen Inspector + JEDAN receiver emits a command only when its original active prediction is on the chosen list. For each vocabulary and held user, the cyclic validation user supplies class hit rates. The four training users supply a reference set of movements outside the vocabulary. Distinct unknown gesture identities from the opposite group are used for testing the selected menu in that role. This assesses a configurable interface. A system with three mandatory physical gestures has a different use case. [Preregistration](../../research/cloud_20261129_menu_design/PROTOCOL.md) · [Selector and dispatcher](../../research/cloud_20261129_menu_design/selector.py)

## Outcomes

| Menu selection | Hit (%) | Unknown trigger (%) | Balanced utility (%) | Wrong enabled command (%) | Disabled-known trigger (%) | Idle trigger (%) |
|---|---|---|---|---|---|---|
| uniform | 62.27 | 28.98 | 66.65 | 12.13 | 17.46 | 2.86 |
| recall | 63.77 | 28.41 | 67.68 | 8.85 | 17.82 | 5.55 |
| known_background | 65.93 | 30.81 | 67.56 | 12.81 | 12.23 | 0.55 |
| proxy_only | 55.63 | 22.16 | 66.73 | 14.69 | 12.44 | 2.88 |
| combined | 63.49 | 26.77 | 68.36 | 11.20 | 16.93 | 5.60 |

Uniform denotes the exact expectation across eligible menus. Recall uses only validation hit rates. Known-background penalizes mistaken activations on validation gestures outside the candidate menu. Proxy-only minimizes activations on the source proxy gestures. Combined maximizes the equal average of hit rate and correct unknown rejection. Each component weights present gesture classes equally. Unknown trigger is per recorded unknown gesture. There is no recording-duration denominator for false alarms per hour. People 7 and 8 were excluded.

| Comparator | Utility gain (pp) | Strict person wins / 6 | Hit change (pp) | Unknown-trigger reduction (pp) |
|---|---|---|---|---|
| uniform | 1.71 | 4 | 1.21 | 2.21 |
| recall | 0.68 | 3 | -0.28 | 1.64 |
| known_background | 0.80 | 3 | -2.44 | 4.04 |
| proxy_only | 1.62 | 3 | 7.85 | -4.61 |

Proxy-only choice attained the lowest unknown-trigger rate, 22.16%, with a hit rate of 55.63%. Joint selection matched the recall-only menu in 18 of 48 fold/role decisions and the known-background menu in 5. Compared with known-background choice, joint selection reduced unknown triggers by 4.04 pp and lost 2.44 pp of hit rate. The additional proxy-specific balanced utility was 0.80 pp with 3/6 wins. Both incremental gates failed. The comparisons concern operating rates of the configured receiver, conditional on the selected physical gesture names and the recorded unknown group. Human ease of use and natural deployment gesture frequencies were unmeasured.

## People and support

| Held user | Combined utility (%) | Uniform (%) | Recall-only (%) | Known-background (%) | Combined hit (%) | Unknown trigger (%) |
|---|---|---|---|---|---|---|
| 1 | 75.78 | 73.74 | 76.86 | 71.22 | 62.79 | 11.23 |
| 2 | 75.05 | 71.00 | 73.19 | 69.78 | 83.08 | 32.98 |
| 3 | 67.81 | 61.99 | 64.27 | 57.81 | 53.58 | 17.96 |
| 4 | 62.57 | 62.48 | 64.04 | 66.64 | 58.21 | 33.06 |
| 5 | 59.49 | 60.59 | 60.47 | 66.47 | 66.96 | 47.98 |
| 6 | 69.44 | 70.07 | 67.26 | 73.45 | 56.29 | 17.42 |

One case/person fold may have 4, 10 or 20 eligible triples depending on the active vocabulary present on validation. In the primary analysis an unobserved requested gesture has no measured hit rate. Giving all unobserved requested slots either zero or full recall gives bounds of 61.15–63.92% for joint selection and 60.26–64.43% for recall-only. On the 37/48 cells with every eligible and evaluation-unknown gesture recorded, combined utility was 67.70%, uniform was 67.00% and recall-only was 69.17%. The comparison with recall-only reverses on complete support. Cases and roles reuse the same recordings and people. Source-selected menus, class counts, missing labels, per-menu rates, native confusion tables, and all six paired results are available in [SUMMARY.json](SUMMARY.json).

## Audit and prior work

Preregistration 5ef96fb and implementation cc33a65 preceded scoring. The pilot recovered named native outputs for 324 source clips and calibrated on 400 validation clips in 5.03 s wall. All 24 model-fold cells verified pinned logits-derived confidence against archived source observations and held commands against native scores. Fresh replay regenerated every saved menu, prediction and source rate exactly. All files were privately archived and byte-verified before a single held-label release. Native confusion tables independently reproduced the three primary metrics for every eligible menu. Preparation took 89.29 s wall / 87.85 s CPU, replay took 89.03 / 88.80 s, and scoring took 0.24 / 0.24 s. [Freeze hashes](FREEZE.json) · [Private archive readback](PRIVATE_READBACK.json)

Gesture-set selection and library-based prediction of false positives have direct precedents. These results measure transfer to six development users under a fixed operating utility. The measurements do not establish an original recognition mechanism. [Gesture lexicon selection](https://www.ijcaonline.org/archives/volume119/number5/21060-3722/) · [MAGIC 2.0](https://doi.org/10.1109/FG.2011.5771412)

## Independent data source for the next question

Test external transfer of the earlier single-alternative confirmation module on mID D3 movement features. Freeze an external-data classifier, independent centroid proposal, runner-up comparator, source-only prompt limit and disjoint known/unknown classes before group-held scoring. Report per-directory-group evidence and modeled confirmation separately from X4 or independent-person validation.

At publisher commit b8a3b5beedbb9cbf4bf96c0f83ec08f6c30fb2f2 the external feature tree contains 5,040 MAT files in six directory codes, each with 14 movement categories and 60 recordings per category. One feature file per code was decoded and checked for finite values and shape 100 × 9 × 60. The raw D3 Git tree contains one directory code. The README describes 840 recordings from one volunteer, so the directory-level observation alone cannot establish six distinct people. This is an input feasibility check. No method has been fitted or scored on D3 in this run. The earlier external D1 air-writing study covered a different task. [Input probes](EXTERNAL_FORMAT.json) · [Publisher and recording protocol](https://github.com/mID-dataset/mID-dataset/tree/b8a3b5beedbb9cbf4bf96c0f83ec08f6c30fb2f2) · [Earlier X4 alternative-proposal results](../cloud_20261128_command_alternative/RUN_REPORT.md)
