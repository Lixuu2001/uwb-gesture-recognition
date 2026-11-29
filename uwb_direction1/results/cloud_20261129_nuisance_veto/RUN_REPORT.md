# Enrolling an unwanted gesture to suppress false commands

With five source examples, the two-view veto reduced false commands on the enrolled nuisance from 51.48% to 30.68% and reduced correct known release from 63.08% to 61.18%. At the same veto count its additional nuisance reduction versus nearest exemplar was -2.55 pp (1/6 strict person wins). The practical gate passed and the incremental gate failed.

The frozen Inspector + JEDAN receiver issues a command first. A separate veto compares the event with five source-person recordings of one declared nuisance gesture. For each radar view it compares distance to the nuisance example with distance to the source centroid of the issued command. The candidate takes the median across three views for the same example, then the maximum across the five examples. It can only cancel an issued command. Each nuisance enrollment is a separate counterfactual configuration. The deployment model assumes the nuisance category is declared and examples have been collected before testing on another person. [Preregistration](../../research/cloud_20261129_nuisance_veto/PROTOCOL.md) · [Veto implementation](../../research/cloud_20261129_nuisance_veto/veto.py)

## Online thresholds fixed on the validation person

| Rule | Enrolled nuisance false release (%) | Correct known release (%) | Known macro recall (%) | Other unknown false release (%) | Idle false release (%) | Canceled per 100 clips |
|---|---:|---:|---:|---:|---:|---:|
| Native dispatcher | 51.48 | 63.08 | 63.08 | 51.48 | 5.70 | 0.00 |
| Same example, median across views | 30.68 | 61.18 | 61.18 | 44.51 | 4.72 | 6.69 |
| Nearest negative example | 30.36 | 59.29 | 59.29 | 47.40 | 5.69 | 5.66 |
| Same example, mean across views | 26.11 | 60.77 | 60.77 | 43.17 | 4.76 | 8.10 |
| Separate example per view | 31.09 | 61.38 | 61.38 | 45.04 | 4.69 | 6.25 |

Each method used its own validation cutoff allowing at most 2% of correctly issued validation commands to be canceled. Transfer to a different person can yield a larger loss. False releases use every example of the specified category as the denominator. Correct known release uses all known non-idle examples; an incorrectly named or silent event is a miss. Macro recall weights present known active classes equally. Idle rates exclude the person with no idle examples. Each rate averages nuisance configurations, vocabularies and people in that order, omitting undefined denominators for that metric.

## Same number of cancellations on the held events

| Rule | Enrolled nuisance false release (%) | Correct known release (%) | Known macro recall (%) | Other unknown false release (%) | Idle false release (%) | Canceled per 100 clips |
|---|---:|---:|---:|---:|---:|---:|---:|
| Same example, median across views | 30.68 | 61.18 | 61.18 | 44.51 | 4.72 | 6.69 |
| Nearest negative example | 28.13 | 58.77 | 58.77 | 46.28 | 5.65 | 6.69 |
| Same example, mean across views | 28.94 | 61.38 | 61.38 | 44.60 | 4.80 | 6.69 |
| Separate example per view | 31.19 | 61.10 | 61.10 | 44.44 | 4.97 | 6.69 |
| Hash order | 45.56 | 56.85 | 56.85 | 45.79 | 5.04 | 6.69 |
| Matched count within issued name | 42.37 | 57.50 | 57.51 | 45.76 | 4.80 | 6.69 |

Every held person showed fewer nuisance false commands. The largest person-level loss of correct known commands was 3.56 pp. At identical cancellation counts, averaging the three relative distances gave a lower nuisance false release rate (28.94% versus 30.68%) and a slightly higher correct known release rate (61.38% versus 61.18%) than the median. This establishes a practical benefit of negative enrollment on this cohort. It provides no incremental advantage for the two-view requirement.

The remaining rules receive the exact cancellation count of the candidate for the held enrollment. Command-only also receives its cancellation count by output name. These retrospective controls measure how well the veto ranked events at equal volume. Hash order is deterministic and independent of gesture labels.

| Comparator | Additional enrolled nuisance reduction (pp) | Strict user wins | Extra correct known release lost (pp) |
|---|---:|---:|---:|
| Native dispatcher | 20.80 | 6/6 | 1.90 |
| Nearest negative example | -2.55 | 1/6 | -2.42 |
| Same example, mean across views | -1.74 | 0/6 | 0.19 |
| Separate example per view | 0.50 | 4/6 | -0.08 |
| Hash order | 14.87 | 6/6 | -4.33 |
| Matched count within issued name | 11.69 | 6/6 | -3.68 |

For the primary gate the candidate had to reduce the nuisance false release rate by 10 pp, improve on at least four people, cost at most 2 pp mean correct known release and cost at most 5 pp on its worst person. At matched cancellation volume it needed 2 pp further reduction, four wins and at most 1 pp extra correct known loss against each comparator.

| Held person | Native / veto nuisance false release (%) | Native / veto known correct (%) | Veto minus nearest in nuisance reduction at equal count (pp) |
|---|---:|---:|---:|
| 1 | 23.34 / 16.96 | 63.78 / 61.32 | -1.00 |
| 2 | 58.40 / 31.46 | 75.87 / 75.03 | -5.01 |
| 3 | 61.27 / 46.02 | 58.85 / 57.76 | -3.90 |
| 4 | 64.58 / 34.49 | 61.22 / 57.66 | 0.33 |
| 5 | 78.73 / 40.36 | 66.02 / 64.47 | -5.31 |
| 6 | 22.56 / 14.82 | 52.73 / 50.87 | -0.43 |

| Original vocabulary | Native / veto nuisance false release (%) | Native / veto known correct (%) |
|---|---:|---:|
| 2 | 37.52 / 25.33 | 72.25 / 70.42 |
| 3 | 49.85 / 30.69 | 58.33 / 56.26 |
| 4 | 49.38 / 27.80 | 62.23 / 60.59 |
| 5 | 69.17 / 38.92 | 59.49 / 57.46 |

## Reproduction and scope

The four vocabularies reused 6,900 recordings, six development people and 138 person/vocabulary/nuisance evaluations. All five examples for each bank came from the original training people. Their IDs and embeddings were checked against the earlier registration bank. Validation used the next person cyclically. Held commands were checked against frozen logits and native dispatch decisions. Enrollment categories are drawn from documented gesture labels. The recordings do not establish the frequency of spontaneous background motions or hardware latency. Users 7–8 were excluded.

On 338 real correctly issued validation events, scoring and selecting vetoes for 6 banks took 0.0073 s wall / 0.0080 s CPU. The full campaign took 292.18 s wall / 290.63 s CPU including model loading and frozen feature extraction. Held distance computations and the online and matched decision routines together took 0.53 s wall / 0.52 s CPU, excluding feature extraction. Replay took 0.78 s wall; one joint scoring pass took 0.24 s wall. Original training costs and file transfer are separate. [Inputs and freeze](FREEZE.json) · [Private raw readback](PRIVATE_READBACK.json) · [Per-class supports, counts and paired outcomes](SUMMARY.json) · [Campaign](../../research/cloud_20261129_nuisance_veto/campaign.py) · [Independent replay and scoring](../../research/cloud_20261129_nuisance_veto/release.py)

Example-based recognition, incidental gesture modeling and personalized negative examples have published precedents. The results measure cross-person transfer for this receiver, with the ordinary exemplar and single-mechanism controls supplying the tests of added value. An algorithmic priority claim would require additional evidence. [Gesture background modeling](https://www.jmlr.org/papers/v14/kohlsdorf13a.html) · [Example-based gesture recognition](https://depts.washington.edu/acelab/proj/dollar/index.html) · [Negative hotword enrollment](https://patents.google.com/patent/EP4226363A1/en)

## Next question

Can a receiver flag a three-radar recording containing one view from another event before issuing a command? Verify trial pairing in the corpus, then compare relative timing of motion energy across views against global activity and gesture-agreement controls. Use fixed label-blind donor permutations within each person; stratify matched-gesture and different-gesture swaps only after freezing. Include naturally paired recordings to quantify clean false alarms and lost commands. This tests simulated event mispairing. Cross-modal synchrony and temporal correspondence are established ideas. [Multisensory alignment](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Andrew_Owens_Audio-Visual_Scene_Analysis_ECCV_2018_paper.pdf)
