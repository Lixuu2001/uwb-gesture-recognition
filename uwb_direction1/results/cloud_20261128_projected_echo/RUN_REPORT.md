# Does the time–range association improve gesture recognition?

Across six development people, the joint power projection reached 94.1538% equal-person accuracy. Replacing each time–range energy map by the product of its own marginals, then applying exactly the same projections, reached 94.0525%. Joint structure gained 0.1013 percentage points, with four wins and two ties. The gain fell below the registered 0.5-point minimum. The configuration is closed. [Preregistration](../../research/cloud_20261128_projected_echo/PROTOCOL.md)

For each radar the descriptor records nine energy quantiles in eight directions on a normalized time–range grid. The product control preserves both the time profile and the range profile and disrupts their association. Grid supplies all 63 original energy cells. Axes uses the two marginal quantile vectors. The first four arms add their descriptor to the same fold-specific frozen GAP features. GAP uses those features alone with the same fitted classifier, native uses the supervised GAP64 model's original logits, and standalone uses joint projections alone. The result concerns this discretization and readout. Projected distribution classifiers have published precedents. [Radon-CDT](https://pmc.ncbi.nlm.nih.gov/articles/PMC4871726/) · [Implementation](../../research/cloud_20261128_projected_echo/experiment.py)

| Held person | Clips | Absent class (0-based) | joint | product | grid | axes | gap | native | standalone |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1200 | none | 98.5000 | 98.5000 | 98.5000 | 98.3333 | 98.4167 | 98.4167 | 76.6667 |
| 2 | 1000 | 10,11 | 98.4000 | 98.3000 | 98.8000 | 98.4000 | 98.4000 | 98.7000 | 82.2000 |
| 3 | 1200 | none | 90.4167 | 90.4167 | 90.5833 | 90.4167 | 90.4167 | 90.0000 | 73.5833 |
| 4 | 1200 | none | 95.2500 | 95.0000 | 94.4167 | 94.9167 | 94.8333 | 94.2500 | 71.0833 |
| 5 | 1200 | none | 96.0833 | 95.9167 | 96.2500 | 95.9167 | 96.0833 | 96.0000 | 77.6667 |
| 6 | 1100 | 3 | 86.2727 | 86.1818 | 84.6364 | 85.9091 | 84.9091 | 84.6364 | 75.5455 |
| mean |  |  | 94.1538 | 94.0525 | 93.8644 | 93.9821 | 93.8432 | 93.6672 | 76.1242 |
| worst |  |  | 86.2727 | 86.1818 | 84.6364 | 85.9091 | 84.9091 | 84.6364 | 71.0833 |

Accuracy divides correct predictions by all clips per person. Macro recall averages recall over that person's present classes. Every present class had 100 clips, so the values coincide to the precision shown. See the separate metrics, counts and class recalls in the machine-readable result. User means weight people equally. Each fold held out one person, reserved the next person cyclically for the frozen encoder's validation and trained each readout on the remaining four. No user 7–8 entered this study. The historical eight-person evaluation remains exploratory. [Detailed result](SUMMARY.json)

| Comparator | Mean gain (pp) | Worst paired gain (pp) | Wins / ties / losses |
|---|---|---|---|
| product | +0.1013 | +0.0000 | 4 / 2 / 0 |
| grid | +0.2894 | -0.4000 | 2 / 1 / 3 |
| axes | +0.1717 | +0.0000 | 4 / 2 / 0 |
| gap | +0.3106 | +0.0000 | 3 / 3 / 0 |
| native | +0.4866 | -0.3000 | 5 / 0 / 1 |

The 220-source-clip pilot projected 105.27 s wall and 105.26 s CPU against 900 s ceilings. Production took 6.13 s wall and 6.12 s CPU. Independent replay took 6.12 s wall and 6.11 s CPU. Extraction cost 1.65 CPU s, the six sets of readouts cost 1.08 CPU s to fit and 0.06 CPU s for inference from cached features. The existing encoder and historical GAP feature extraction costs are separate. All 13 files replayed byte-for-byte. The audit reconstructed quantiles from raw source clips, checked axial equality across the joint and product maps, and verified all 36 fitted readouts and six native outputs. The 17,263,957-byte two-part private archive passed raw readback before the single joint scoring. [Costs](COST.json) · [Audit](AUDIT.json) · [Readback](PRIVATE_READBACK.json) · [Historical feature cost](../cloud_20261128_bit_error_dependence/COST.json)

## Separate retrieval screen and next mechanism

In the preceding source-only screen, cross-radar four-way retrieval reached 31.40% with an advantage of 2.58 points over the shifted-pair control. Its gate failed. [Retrieval results and pilot repair](../cloud_20261128_event_retrieval/RUN_REPORT.md)

Test whether a small set of conjunctive range/time conditions learned only on source people can transfer across people. Compare against the same single conditions in an additive model and an equally sized unconstrained rule model. Check source-held rule stability, support and overlap with existing tree ensembles before registration. A published radar rule-learning study uses a hand-distance anchor and a fixed ten-frame window. Its construction motivates checking label provenance before treating external frame labels as target measurements. This continuation verified the published procedure, not the label construction of every file in the 36.5 GB Zenodo release. Direct Zenodo API access from the executor returned HTTP proxy 403. No external data or rule classifier was trained in this run. [Rule-learning precedent, section 4.2](https://ceur-ws.org/Vol-4017/paper_12.pdf) · [Data release](https://zenodo.org/records/15178095)
