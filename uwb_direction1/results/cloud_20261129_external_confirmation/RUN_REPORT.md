# Does the X4 alternative-confirmation rule transfer to mID D3?

The archived rule improved candidate correctness by 6.58 pp versus the host runner-up in seven-command vocabulary A and changed it by -3.80 pp in complementary vocabulary B. Each vocabulary improved in three of six held directory codes. The external direct-transfer criterion required at least 5 pp and four improving codes in both. Close this implementation. The X4 study had reported gains of 34.42 and 27.99 pp on its matched prompt sets. [X4 report](../cloud_20261128_command_alternative/RUN_REPORT.md) · [External preregistration](../../research/cloud_20261129_external_confirmation/PROTOCOL.md)

## Observed proposal outcomes

Each D3 event is one of 14 recorded movement categories. Seven represented commands were used to fit a linear ridge classifier and a nearest-class-mean head on the same standardized pooled features from four source directory codes. The cyclic next code calibrated native acceptance and the disagreement cutoff using known clips only. We reused the X4 prompt-selection and proposal functions unchanged. The external weights, features and admission gate are specific to D3. Each held group contributed 105 known and 105 unknown movements to each vocabulary. The two vocabularies reuse the same 1,260 recordings.

| Alternative or control | A correct / prompts (%) | B correct / prompts (%) | A correct / 100 accepted | B correct / 100 accepted |
|---|---|---|---|---|
| candidate | 21.22 | 9.02 | 1.97 | 1.51 |
| runner | 14.64 | 12.82 | 1.70 | 1.41 |
| issued | 10.91 | 8.22 | 0.63 | 1.70 |
| exemplar | 26.98 | 11.30 | 2.43 | 1.59 |
| uncertainty_runner | 9.56 | 7.00 | 1.16 | 1.34 |

The first four rules use identical prompted events. The uncertainty runner-up control chooses the same number of events from the full held accepted queue using smallest host confidence gap and no labels. It is an offline matched-workload diagnostic. Nearest training example excluded the issued class, shared the candidate's prompt set, and had higher average correctness in both vocabularies. There is no incremental evidence for a class centroid over this control.

| Held code | A prompts / accepted | B prompts / accepted | A centroid minus runner-up (pp) | B difference (pp) | Mean centroid match (%) |
|---|---|---|---|---|---|
| GHY | 17 / 183 | 3 / 198 | 11.76 | -33.33 | 20.59 |
| LHP | 15 / 178 | 42 / 185 | 0.00 | 2.38 | 8.33 |
| PPL | 19 / 183 | 10 / 188 | -5.26 | 10.00 | 18.16 |
| WKP | 34 / 190 | 37 / 190 | 5.88 | 2.70 | 21.34 |
| YJT | 16 / 195 | 22 / 203 | -6.25 | -4.55 | 2.27 |
| YWQ | 3 / 185 | 30 / 182 | 33.33 | 0.00 | 20.00 |

Numbers of prompted events were 104 in A and 144 in B, including 52 and 77 truly unknown movements. A known-name suggestion cannot match those unknowns. Per-code prompt loads averaged 9.30% and 12.72% of accepted events respectively; held loads ranged from 1.52% to 22.70%. Each reported mean gives codes equal weight. The lowest code-averaged centroid precision was 2.27%. Small denominators in individual cells warrant attention. For each code and vocabulary the archive preserves unthresholded outputs, decisions and IDs. [Cell counts, classwise recall and validation cutoffs](SUMMARY.json)

## Dispatch outcomes

| Policy | A correct known (%) | A wrong known (%) | A unknown false (%) | B correct known (%) | B wrong known (%) | B unknown false (%) |
|---|---|---|---|---|---|---|
| native | 42.38 | 46.03 | 88.41 | 39.21 | 52.22 | 90.48 |
| substitute | 44.76 | 43.65 | 88.41 | 38.89 | 52.54 | 90.48 |
| suppress | 41.27 | 38.89 | 80.16 | 36.19 | 44.60 | 78.25 |
| confirm_perfect | 44.76 | 38.89 | 80.16 | 38.89 | 44.60 | 78.25 |
| confirm_false_yes_10pct | 44.76 | 39.37 | 80.98 | 38.89 | 45.40 | 79.48 |

Native, substitution and suppression follow directly from recorded labels and frozen predictions. Substitution issues the suggested class on every prompt. Suppression issues nothing on those same events. Perfect confirmation assumes yes exactly when the proposed class matches. The 10% false-yes scenario accepts all correct suggestions and a tenth of incorrect suggestions in expectation. These human responses were modeled. Perfect confirmation and suppressing every prompt yield identical unknown false-release rates. In both cases every prompted unknown is suppressed. Perfect confirmation increased known correct releases by 2.38 pp in A and changed them by -0.32 pp in B. Only A met the modeled utility gate. The native receiver's high false release on unknowns limits applicability to lower-false-alarm deployments.

## Scope and reproduction

Publisher feature revision b8a3b5beedbb9cbf4bf96c0f83ec08f6c30fb2f2 contains six D3 directory codes and 14 named movements. The README describes 840 D3 recordings from one volunteer. Grouped transfer to another radar corpus is measurable here; independence of the participants behind the six codes is unverified. No X4 clips, sealed scores or users 7–8 entered any fit. The numeric sampling rule retained 15 of 60 repetitions per code and movement. All 1,260 sampled decoded tensors had distinct content hashes. Vocabulary membership, feature extraction, training penalty, calibration rule and gates were fixed before external fitting or scoring. This result supports a limited transfer finding. The original work already cited interactive ambiguity mediation; the present evidence does not establish method originality. [Publisher](https://github.com/mID-dataset/mID-dataset/tree/b8a3b5beedbb9cbf4bf96c0f83ec08f6c30fb2f2) · [Prior art](https://repository.gatech.edu/items/afbbb8be-27ea-4e9a-8dbe-9b3dc76e0c0a)

The numerical environment used Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0 with one OpenBLAS thread. Preregistration 9443fb4 and implementation 8653586 preceded held release. Source acquisition and pooling took 99.71 s wall. An initial multi-object Git fetch failed and on-demand fetching plus batched promisor requests completed retrieval. Python process time excludes Git subprocesses. A second pass over cached MAT bytes took 5.89 s and reproduced the feature and full recording-manifest hashes. A real source/validation pilot used 420 training and 105 validation inputs, accepted 94 validation events and proposed 9 alternatives in 0.025 s. Production of the 12 cells took 0.599 s wall and independent process replay 0.551 s. Both checked the validation logits against a dual ridge solution. Byte-verified private readback preceded one score release. A separate check verified conditional rates from raw counts and modeled dispatch identities for all cells. [Native rule, model and input hashes](FREEZE.json) · [Private readback](PRIVATE_READBACK.json) · [Published feature preparation](../../research/cloud_20261129_external_confirmation/features.py) · [Transfer implementation](../../research/cloud_20261129_external_confirmation/transfer.py)

## Next question

Return to the frozen X4 dispatcher and test a hard online prompt quota. In label-blind, prespecified replay blocks, reserve scarce prompts for higher-value disagreements using source distributions and remaining slots. Compare with first eligible until quota and workload-matched fixed spacing. Report correct alternative suggestions per 100 issued events, forgone correct commands, realized workload and order sensitivity before interpreting modeled confirmation. The measured D3 load spread motivates the operating constraint. These are simulations of event order unless a genuinely ordered recording stream is available. Hard-budget sequential selection has established prior art; any contribution needs a matched utility comparison. [Multiple-choice secretary problem](https://www.cs.cornell.edu/~rdk/papers/MultSec.pdf)
