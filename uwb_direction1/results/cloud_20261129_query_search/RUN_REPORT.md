# Retrieving an unfamiliar gesture from another person’s silent recordings

One source example retrieved 3.66 true matches per eight reviewed records (45.78% precision), versus 3.70 with ordinary mean cosine and 0.86 expected from uniform selection. On target-deleted galleries the validation-calibrated rule returned a false list for 29.53% of queries. Practical enrichment passed, the density-correction increment failed, and the return-or-abstain gate failed.

The search receives one example of an active gesture outside the frozen dispatcher’s vocabulary. The other person’s searchable recordings are exactly the clips on which that dispatcher rejected or predicted idle. Each of the five source examples starts a separate one-example search. Query truth identifies its requested gesture; no held-user label participates in feature extraction, gallery selection, density correction, threshold calibration or ranking. The eight-review ranking and the thresholded return-or-abstain operation answer different questions. [Preregistration](../../research/cloud_20261129_query_search/PROTOCOL.md) · [Implementation](../../research/cloud_20261129_query_search/retrieval.py)

## Eight-review retrieval

| Similarity | Precision@8 (%) | Correct among eight | Recall@8 on present targets (%) | Average precision on present targets (%) |
|---|---:|---:|---:|---:|
| Per-view background correction | 45.78 | 3.66 | 17.24 | 50.53 |
| Pooled background correction | 46.50 | 3.72 | 17.24 | 51.17 |
| Mean three-view cosine | 46.19 | 3.70 | 17.33 | 50.76 |
| Left radar cosine | 28.47 | 2.28 | 9.75 | 32.97 |
| Top radar cosine | 34.55 | 2.76 | 13.50 | 40.39 |
| Right radar cosine | 30.19 | 2.42 | 10.70 | 34.71 |
| Uniform expectation | 10.71 | 0.86 | — | — |

Natural zero-target searches contribute zero to fixed-budget precision. Uniform expectation equals the target fraction in the relevant silent pool. Average precision and recall require at least one relevant clip. Each reported rate averages examples within requested gesture, gestures within vocabulary, vocabularies within held person, and people equally, skipping undefined values only for the affected metric.

| Comparator | Candidate precision@8 difference (pp) | Strict person wins | Worst person difference (pp) |
|---|---:|---:|---:|
| Pooled background correction | -0.72 | 2/6 | -2.40 |
| Mean three-view cosine | -0.41 | 1/6 | -0.94 |
| Left radar cosine | +17.32 | 6/6 | +9.10 |
| Top radar cosine | +11.24 | 5/6 | -0.83 |
| Right radar cosine | +15.59 | 6/6 | +10.81 |
| Uniform expectation | +35.07 | 6/6 | +24.10 |

Practical enrichment required +10 pp over uniform expectation and four strict wins. Added value required +2 pp and four wins against both the ordinary mean cosine and the pooled correction. All three single-radar comparisons were descriptive.

Ordinary three-view cosine already recovered 3.70 matches among eight reviews. Separate-view correction lost 0.41 pp of precision against cosine and 0.72 pp against pooled correction. Its 29.53% false-list rate after target removal and 44.83% successful return rate with the target present missed both operating requirements. The fixed-budget result supports a human search queue on this cohort.

## Return or abstain

Calibration allowed at most 5% of the example queries to produce any false list in the silent known-only validation pool. The target-deleted counterfactual removes all relevant gallery items after ranking and counts a false list when any remaining item exceeds the frozen threshold. No removed item affects scores or their calibration. Natural absence is reported separately and may have sparse support. A correct return requires at least one actual match among the up to eight thresholded results.

| Similarity | Correct return on naturally present queries (%) | Any false list after target removal (%) | False items per target-deleted query | False list on naturally absent queries (%) |
|---|---:|---:|---:|---:|
| Per-view background correction | 44.83 | 29.53 | 1.29 | 15.80 |
| Pooled background correction | 47.61 | 34.44 | 1.50 | 28.80 |
| Mean three-view cosine | 42.86 | 29.42 | 1.25 | 18.20 |
| Left radar cosine | 21.34 | 29.25 | 1.11 | 17.00 |
| Top radar cosine | 28.89 | 27.92 | 0.99 | 12.00 |
| Right radar cosine | 18.11 | 24.22 | 0.78 | 28.20 |

The independent operating-point requirement was at least 50% of present searches returning a match and at most 10% false lists after target removal. Validation and held galleries can differ in size and content, so the validation false-list rate need not transfer.

| Held person | Per-view corrected P@8 (%) | Cosine P@8 (%) | Uniform P@8 (%) | Any false list after target removal (%) |
|---|---:|---:|---:|---:|
| 1 | 59.56 | 60.27 | 12.21 | 51.50 |
| 2 | 60.60 | 59.77 | 16.65 | 24.33 |
| 3 | 42.35 | 43.29 | 9.60 | 28.00 |
| 4 | 32.08 | 32.40 | 7.98 | 18.67 |
| 5 | 40.52 | 41.44 | 7.56 | 13.33 |
| 6 | 39.56 | 40.00 | 10.25 | 41.33 |

| Original vocabulary | Queries, including natural absences | Naturally absent queries | Corrected / cosine P@8 (%) |
|---|---:|---:|---:|
| 2 | 180 | 10 | 48.61 / 49.51 |
| 3 | 180 | 15 | 50.35 / 49.86 |
| 4 | 180 | 15 | 44.17 / 45.07 |
| 5 | 150 | 40 | 40.00 / 40.33 |

## Reproduction and interpretation

The 690 searches include 80 natural target absences. They reuse 6,900 recordings from six development people across four original vocabularies. The per-view correction discounts a recording when it closely resembles many source background recordings in individual radar views. The pooled control uses common background neighbors after averaging the three similarities. Background references came exclusively from the four source people’s known training rows. Query examples came from the prior source-only registration bank. Only the cyclic validation person’s silent known records supplied cutoff scores. Users 7–8 were excluded. Dataset labels stand in for relevance judgments. The results cannot establish independent replication or human review time.

The first validation feasibility check used 30 separate source queries, 96 background clips and 20 silent validation clips. It took 2.80 s wall / 2.78 s CPU including loading and encoding. The complete generation took 151.86 s wall / 150.32 s CPU, including 0.135 s wall for held similarity computations and ranking after encoding. The independent sort checks, full embedding/score reproduction and archive audit took 161.83 s wall / 161.45 s CPU; joint scoring took 0.275 s wall. The totals exclude prior training and private transfer. [Query counts, supports and metrics](SUMMARY.json) · [Freeze manifest](FREEZE.json) · [Readback receipt](PRIVATE_READBACK.json) · [Producer](../../research/cloud_20261129_query_search/campaign.py) · [Release](../../research/cloud_20261129_query_search/release.py)

One-shot gesture matching, few-shot radar gestures and neighborhood correction for similarity retrieval all have precedents. These measurements concern the use of a frozen radar recognizer for search. Evidence for original algorithmic contribution would require a distinguishable gain over the strong controls and independent reproduction. [Gesture matching](https://www.sciencedirect.com/science/article/pii/S0031320314004439) · [Radar prior](https://ieeexplore.ieee.org/document/9522128/) · [Local scaling](https://arxiv.org/abs/1710.04087)

## Next question

Can an unlabeled batch of receiver outputs reveal the fraction of incoming active gestures outside the vocabulary? The earlier review-budget study estimated mistakes among issued commands using sampled labels. Here the estimand includes both issued and silent inputs and no target labels may be inspected by the estimator. Compare a source-trained output-distribution mixture estimate with raw rejection frequency and ordinary confusion-rate correction. Keep source proxy unknown gestures separate from the evaluation unknown types; prespecify target mixture scenarios and report estimation error per held person and error under pure-known batches. [Open-set label shift](https://proceedings.neurips.cc/paper_files/paper/2022/file/8d5f526a31d3731a30eb58d5874cf5b1-Paper-Conference.pdf) · [Black-box shift estimation](https://proceedings.mlr.press/v80/lipton18a) · [Earlier issued-command audit](../cloud_20261129_audit_rate/RUN_REPORT.md)
