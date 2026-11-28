# Does the fixed echo-distance rejection module transfer to the other original gesture vocabularies?

Across all four additional vocabularies and six development people, the fixed module moved mean OSCR from 62.06% to 64.49% (+2.44 pp). 5/6 person means and 4/4 vocabulary means improved. Unknown false acceptance changed by -14.05 pp and correctly accepted known gestures by -0.51 pp. The configuration met the prespecified transport criteria.

All 24 case-by-person cells were frozen before a single score release. The four cases reuse 6,900 distinct recordings from the same six people, yielding 27,600 paired case-level decisions. The earlier case-1 gain of +2.02 pp is historical and excluded from the primary mean. [Registered protocol](../../research/cloud_20261128_inspector_transport/PROTOCOL.md) · [Historical case 1](../cloud_20261128_full_source_inspector/RUN_REPORT.md)

## Results on the same native class decisions

Each metric is a percentage averaged equally over four cases and six people. OSCR is the area under the open-set classification rate curve. Its value is the probability of correctly identifying a known gesture and ranking it above a random unknown gesture, with half credit for tied scores. FAR uses unknown gestures as its denominator. Known coverage and correct-known acceptance both use all known gestures. Each rule calibrates to accept at least 95% of a separate known validation person.

| Rule | OSCR ↑ | Known AUROC ↑ | Unknown FAR ↓ | Known coverage | Known correct and released ↑ | Worst person OSCR |
|---|---:|---:|---:|---:|---:|---:|
| Original Inspector | 62.06 | 78.82 | 72.58 | 92.46 | 67.75 | 55.98 |
| Inspector + echo distance | 64.49 | 84.84 | 58.53 | 90.86 | 67.24 | 58.03 |
| Echo distance alone | 62.25 | 86.93 | 48.05 | 90.70 | 64.55 | 53.86 |
| Inspector + learned distance | 60.40 | 77.21 | 72.56 | 92.10 | 67.59 | 55.00 |
| NNGuide | 46.24 | 58.91 | 91.07 | 93.13 | 66.38 | 41.21 |

Before rejection, native known top-1 averaged 69.05%. Holding the host class IDs fixed, the attached gate differed in mean OSCR by +2.25 pp against distance alone, +4.09 pp against the same fusion using neural features and +18.25 pp against NNGuide.

## Differences by vocabulary and held person

| Case | Native OSCR | Attached OSCR | OSCR change (pp) | Unknown FAR change (pp) | Correct-known acceptance change (pp) |
|---|---:|---:|---:|---:|---:|
| 2 | 71.59 | 75.97 | +4.39 | -17.24 | +0.17 |
| 3 | 60.99 | 62.19 | +1.20 | -11.01 | -0.53 |
| 4 | 61.82 | 65.66 | +3.84 | -15.83 | -0.72 |
| 5 | 53.83 | 54.16 | +0.33 | -12.11 | -0.97 |

| Person | Native OSCR | Attached OSCR | OSCR change (pp) | Unknown FAR change (pp) | Correct-known acceptance change (pp) |
|---|---:|---:|---:|---:|---:|
| 1 | 63.85 | 67.35 | +3.50 | -16.92 | -0.54 |
| 2 | 71.93 | 74.52 | +2.59 | -19.10 | -0.12 |
| 3 | 58.17 | 61.68 | +3.51 | -1.88 | +0.04 |
| 4 | 58.69 | 58.03 | -0.66 | -9.50 | +0.04 |
| 5 | 63.73 | 66.82 | +3.10 | -7.29 | +0.04 |
| 6 | 55.98 | 58.57 | +2.59 | -29.60 | -2.54 |

All partition-by-person results follow. The machine-readable summary also includes per-class support, class-wise accept counts, thresholds through the private manifest and every control metric.

| Case | Person | Known / unknown clips | Known top-1 | Native OSCR | Attached OSCR | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 600 / 600 | 81.00 | 69.31 | 74.20 | +4.88 |
| 2 | 2 | 400 / 600 | 89.75 | 85.21 | 87.94 | +2.72 |
| 2 | 3 | 600 / 600 | 78.83 | 70.48 | 75.44 | +4.96 |
| 2 | 4 | 600 / 600 | 80.83 | 72.89 | 74.70 | +1.81 |
| 2 | 5 | 600 / 600 | 70.50 | 61.23 | 68.52 | +7.29 |
| 2 | 6 | 600 / 500 | 76.67 | 70.39 | 75.05 | +4.66 |
| 3 | 1 | 600 / 600 | 71.67 | 67.05 | 66.48 | -0.57 |
| 3 | 2 | 500 / 500 | 75.20 | 71.73 | 73.72 | +1.99 |
| 3 | 3 | 600 / 600 | 56.33 | 48.34 | 50.11 | +1.77 |
| 3 | 4 | 600 / 600 | 78.50 | 71.94 | 71.66 | -0.28 |
| 3 | 5 | 600 / 600 | 64.67 | 60.03 | 60.89 | +0.87 |
| 3 | 6 | 600 / 500 | 55.67 | 46.87 | 50.29 | +3.42 |
| 4 | 1 | 600 / 600 | 74.67 | 63.40 | 69.23 | +5.82 |
| 4 | 2 | 400 / 600 | 69.25 | 63.03 | 67.30 | +4.27 |
| 4 | 3 | 600 / 600 | 75.17 | 65.76 | 70.55 | +4.79 |
| 4 | 4 | 600 / 600 | 50.33 | 45.94 | 46.51 | +0.57 |
| 4 | 5 | 600 / 600 | 83.17 | 76.49 | 80.30 | +3.81 |
| 4 | 6 | 600 / 500 | 63.50 | 56.31 | 60.06 | +3.75 |
| 5 | 1 | 600 / 600 | 64.67 | 55.64 | 59.48 | +3.85 |
| 5 | 2 | 500 / 500 | 69.80 | 67.73 | 69.12 | +1.39 |
| 5 | 3 | 600 / 600 | 52.17 | 48.10 | 50.62 | +2.52 |
| 5 | 4 | 600 / 600 | 56.67 | 43.99 | 39.25 | -4.74 |
| 5 | 5 | 600 / 600 | 61.67 | 57.17 | 57.58 | +0.41 |
| 5 | 6 | 600 / 500 | 56.50 | 50.36 | 48.88 | -1.47 |

## Prespecified conditions

| Condition | Met |
|---|---:|
| At least +1 pp OSCR against native | yes |
| Positive OSCR gain against distance alone | yes |
| Strict gain in at least four people | yes |
| Strict gain in at least three vocabularies | yes |
| Lower mean unknown false acceptance | yes |
| Correct-known acceptance loss at most 1 pp | yes |

## Training, verification and scope

Each case trained a fresh copy of the repository’s original three-view Inspector within each outer fold. Four source people supplied only the six known gestures for that vocabulary. The next person cyclically supplied known calibration gestures. No case-1 model initialized these new vocabularies. A three-epoch, eight-per-source-person/class original warm start preceded one full known-data encoder pass and 12 epochs of fresh per-class/view Inspector heads. All five post-classification rules shared exactly the same native gesture IDs. No users 7–8 entered the experiment. The previously published eight-person development history remains exploratory.

Across the 24 cells, warm starts used 1255 CPU s, full encoder passes 5324 CPU s and new Inspector heads 2151 CPU s. Native production inference, gate calibration and serialization used 627 CPU s. Fresh primary inference replay used 581 CPU s. Learned control computation used 1139 CPU s. End-to-end workers used 3.08 CPU h in a 1.01 h campaign. [Cost](COST.json)

All 24 reloaded primary prediction archives matched byte for byte. The audit independently verified calibration distances and cutoff decisions and sampled raw-waveform feature calculations across all cells. The archive comprises 299 members in 41 private chunks (505,127,086 bytes). Each chunk was fetched as raw data and verified before scoring. This established inference reproducibility from saved weights. [Audit](AUDIT.json) · [Private readback manifest](PRIVATE_READBACK.json) · [Counts and paired results](SUMMARY.json)

Nearest-distance checks, learning distance-based radar gesture rejection and joint radar OOD scores have precedents. JEDAN, for example, combines reconstruction error with distance to learned centroids. The evidence covers the fixed waveform-based addition on six development users. Independent-user validation and a direct comparison with trained JEDAN remain open. [Radar literature and scope](../../research/cloud_20261128_inspector_transport/RELATED_WORK.md)

## Reproduction

The versioned training entry point is `campaign.py`, with `worker.py` loading the original project modules and checking pinned input hashes through the controller. In a fresh cloud workspace with those inputs restored, run `campaign.py`, then the training-person diagnostic `signal_check.py` and the blind verifier/archiver `freeze.py`. Private raw readback precedes the one-time `release.py` step. The archive retains warm and final weights, reference banks, split and calibration IDs, scores, thresholds, replay hashes, per-update full-source losses, and timing records. [Training entry point](../../research/cloud_20261128_inspector_transport/campaign.py) · [Signal check](../../research/cloud_20261128_inspector_transport/signal_check.py) · [Verifier](../../research/cloud_20261128_inspector_transport/freeze.py) · [Scorer](../../research/cloud_20261128_inspector_transport/release.py)

## Source-only mechanism check

With tile energies preserved to 3.3e-16, permuting the 30 frames within each time window increased distance from the other source people’s known waveforms for 132/192 recordings. Three of four source users had positive median changes. For source user 4 the median change was −0.13 standardized distance units. Fixed per-view gain and static range offsets changed descriptors by at most 4.1e-14. This controlled perturbation demonstrates sensitivity to within-window order. It does not attribute the held-user recognition effect to correlation alone. [Registered controls](../../research/cloud_20261128_inspector_transport/SIGNAL_CHECK.md) · [Source results](SIGNAL_CHECK.json)

## Research decision

Keep the demonstrated operating range and the limits of the radar-domain originality claim on record. The next research step is a matched, radar-specific two-score comparator such as JEDAN. First verify its algorithm and data requirements; register a separate experiment before training.
