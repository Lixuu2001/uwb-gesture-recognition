# Transfer of class-associated echo conjunctions

The source-person stability criterion selected 22 conjunctions, two for each common gesture. Adding these to the 63 single inputs reached 64.89% average accuracy. Singles alone reached 66.93%, scoring higher on every person. Pooled selection reached 65.34%. The robust rule overlap was 0.144 by mean Jaccard across the six pairs of fits, above the registered 0.10 minimum. Pooled rules reached 0.159. The training pools overlap, and the Jaccard comparison matches coordinates and class without requiring identical numerical thresholds. Recurrent selections did not yield a recognition improvement. The source configuration is closed. [Prospective protocol](../../research/cloud_20261128_source_rules/SCREEN.md)

| Excluded source person | robust | pooled | singles |
|---|---|---|---|
| 3 | 67.27% | 70.45% | 70.91% |
| 4 | 65.91% | 65.00% | 66.82% |
| 5 | 74.55% | 75.45% | 77.73% |
| 6 | 51.82% | 50.45% | 52.27% |
| Mean | 64.89% | 65.34% | 66.93% |

In the conditional comparison the three models use the same train-person medians and ridge fitting. The robust and pooled models differ in ranking and support eligibility. The source sample has 220 clips for each of four people and 20 per common gesture, including the empty class. The 88 held-person rule slots fired on 3.18% to 55.45% of excluded-person clips (median 23.18%). Support and the two selection encodings are available for independent inspection. This small study is a source mechanism screen. [Source scores, support and overlap](SOURCE_CHECK.json) · [Implementation](../../research/cloud_20261128_source_rules/rules.py)

A source-only pilot used 0.19 s wall. Production took 0.23 s wall and 0.23 s CPU; replay took 0.24 s wall and 0.24 s CPU. The separate audit recomputed all 1,953 candidate pair counts via matrix products, recovered all selected rules, checked IDs and reconstructed all 12 score arrays from affine weights. Five numerical archives replayed byte-for-byte. The private 874,596-byte archive was read back before scoring. The storage adapter initially expected an octet-stream MIME type. Drive detected gzip instead; the same uploaded object passed the metadata, exact byte and checksum checks. [Audit](AUDIT.json) · [Costs](COST.json) · [Readback](PRIVATE_READBACK.json)
