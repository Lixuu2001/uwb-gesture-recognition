# Gesture-family feedback on silent open-set events

The online attachment produced 12.01 correct non-actuating hints per 100 recordings at 69.19% hint precision. It hinted on 20.65% of unsupported non-idle gestures and 19.50% of idle events. At equal hint counts the mixed rule changed precision by +10.44 pp versus host family probabilities. The practical gate failed; the incremental gate failed.

Each of four original vocabularies was evaluated on the same 6,900 development recordings by six-person LOSO. This is a feedback-only attachment to the frozen Inspector + JEDAN receiver. Any exact command already issued takes precedence. A silent event can receive “swipe” or “rotation” when the training vocabulary contains an example of that family. Push and idle are ineligible as generic feedback. In case 2 rotation is unrepresented and counts as unsupported. For a withheld leaf in a represented family the correct generic hint is credited. Correctness uses the recorded gesture annotation. User benefit, intent in natural use and human response have not been measured. [Preregistration](../../research/cloud_20261129_family_feedback/PROTOCOL.md) · [Feedback rule](../../research/cloud_20261129_family_feedback/family_hint.py)

## Online operation

For each arm, set its confidence threshold from the cyclic validation person’s silent events, accepting at most the top fifth. Use that threshold unchanged for every held event. Confidence comes from the maximum eligible family probability. The host sums softmax probabilities. The centroid arm uses softmax of negative class distance with validation-derived temperature. The mixed arm averages their leaf probabilities before summation. Silence-only has no extra hints or hint errors.

| Rule | Hints per 100 clips | Correct hints per 100 clips | Wrong hints per 100 clips | Correct among hints (%) | Unsupported non-idle hinted (%) | Idle hinted (%) | Correct hints among supported withheld gestures (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| host | 20.33 | 12.77 | 7.56 | 67.59 | 21.35 | 18.45 | 27.45 |
| centroid | 18.52 | 12.55 | 5.97 | 78.93 | 26.96 | 8.95 | 26.18 |
| mixed | 18.73 | 12.01 | 6.73 | 69.19 | 20.65 | 19.50 | 25.28 |

Rates use all events of the indicated type, including events on which the native receiver issued a command. A zero denominator is omitted from its rate only. Means weight each available vocabulary within a person, then each person equally. Precision excludes cells with zero hints; the counts in the summary preserve them. For mixed online, 24 of 24 cells issued hints. The practical requirements were 3 correct hints per 100 clips, 85% precision, and at most 5% hints on each of idle and unsupported non-idle clips.

At the same feedback count, centroid-only family evidence improved precision by 23.74 pp over summed host probabilities, with 6/6 strict person wins. Its fixed validation threshold still gave hints on 26.96% of unsupported non-idle gestures. This is evidence for the existing detector as a feedback ranker on these development people. A reliable online trigger and an original algorithmic gain remain unestablished.

## Matched feedback count

For this retrospective ranking diagnostic each arm offers exactly one family name on the top fifth (rounded down) of silent recordings in each cell. The held batch size sets only the comparison budget. The always-swipe control uses precisely the events selected by the mixed arm.

| Rule | Hints per 100 clips | Correct hints per 100 clips | Wrong hints per 100 clips | Correct among hints (%) | Unsupported non-idle hinted (%) | Idle hinted (%) | Correct hints among supported withheld gestures (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| host | 7.10 | 3.83 | 3.27 | 57.90 | 9.13 | 11.50 | 8.02 |
| centroid | 7.10 | 5.79 | 1.31 | 81.64 | 9.81 | 1.00 | 9.50 |
| mixed | 7.10 | 4.70 | 2.40 | 68.34 | 9.29 | 8.40 | 8.58 |
| swipe | 7.10 | 4.53 | 2.57 | 67.01 | 9.29 | 8.40 | 8.33 |

| Matched comparator | Mixed precision difference (pp) | Strict person wins | Worst paired difference (pp) |
|---|---:|---:|---:|
| host | 10.44 | 6/6 | 3.48 |
| centroid | -13.30 | 0/6 | -25.31 |
| swipe | 1.33 | 1/6 | 0.00 |

Increment required at least +2 pp and four strict person wins against each comparator.

| Held person | Online mixed hints per 100 | Correct per 100 | Precision (%) | Unsupported hinted (%) | Idle hinted (%) | Matched mixed minus host precision (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 14.58 | 10.23 | 77.33 | 18.50 | 24.50 | 11.31 |
| 2 | 11.50 | 10.12 | 96.00 | 27.50 | — | 8.40 |
| 3 | 22.23 | 14.62 | 71.03 | 25.25 | 25.00 | 11.93 |
| 4 | 12.50 | 8.12 | 58.26 | 9.42 | 0.00 | 4.18 |
| 5 | 11.06 | 6.54 | 57.98 | 10.25 | 22.50 | 3.48 |
| 6 | 40.52 | 22.39 | 54.56 | 33.00 | 25.50 | 23.34 |

| Original vocabulary | Online correct per 100 | Online precision (%) | Unsupported hinted (%) | Idle hinted (%) | Matched host / mixed precision (%) |
|---|---:|---:|---:|---:|---|
| 2 | 14.69 | 70.96 | 24.03 | 0.60 | 64.49 / 74.10 |
| 3 | 14.27 | 77.84 | 47.00 | 0.20 | 66.54 / 70.43 |
| 4 | 11.69 | 84.02 | 5.60 | 0.20 | 73.88 / 84.64 |
| 5 | 7.37 | 43.96 | 1.20 | 77.00 | 26.67 / 44.17 |

Across all four vocabulary evaluations, 5095 swipe hints included 3269 correct swipes, and 46 rotation hints included 18 correct rotations. These pooled counts reuse recordings across vocabularies. The preceding tables give the prespecified participant-equal estimates.

## Reproduction and interpretation

The validation-only pilot ran the attachment ten times on 400 real rows in 0.0050 s wall. Generating the 24 cell files took 314.57 s wall / 312.48 s CPU, dominated by frozen host logits. Computing held family decisions from available logits and distances took 0.0307 s wall / 0.0321 s CPU in total. Auditing took 0.22 s wall and the joint scoring pass took 0.11 s wall. Training costs of the existing host and detector are excluded. Integration initially encountered an import name collision before any pilot or fitting; renaming the new feedback module resolved it. [Campaign](../../research/cloud_20261129_family_feedback/campaign.py) · [Replay and metrics](../../research/cloud_20261129_family_feedback/release.py) · [Freeze manifest](FREEZE.json) · [Readback](PRIVATE_READBACK.json) · [All cells, class counts, exact releases and paired statistics](SUMMARY.json)

The gesture families come from the published acquisition protocol. Hierarchical selective classification with summed posterior mass already has precedent. The online comparison measures the utility of a fixed feedback operating point in this corpus. The matched comparison tests whether the additional centroid evidence improves on simpler rules. These six development users and reused vocabularies cannot establish independent-subject replication or originality. [Gesture definitions](https://doi.org/10.1038/s41597-021-00876-0) · [Hierarchical Selective Classification](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c8b100b376a7b338c84801b699935098-Abstract-Conference.html)

## Next candidate

Screen whether a small nuisance-gesture enrollment bank can suppress repeated false commands on other people. Enroll from source people only and reserve all held samples for one evaluation. Use command-only suppression and an equal-budget ordinary nearest-negative-exemplar veto as controls. Capture changes to false releases on the enrolled nuisance, other unknowns, and lost correct known commands. This differs from earlier registration of positive commands. Background-gesture modeling and personalized negative examples already have precedents. [MAGIC Summoning](https://www.jmlr.org/papers/v14/kohlsdorf13a.html) · [Personalized negative hotword examples](https://patents.google.com/patent/EP4226363A1/en)
