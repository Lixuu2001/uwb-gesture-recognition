# Naming admitted gestures with demonstrations from the same source person

The admission mask was identical for every method on all 6,900 distinct held recordings. With intact enrollment, matched-demonstrator naming changed the conditional correct-name rate from 74.36% to 74.19% (-0.17 percentage points, 1/6 strict wins; worst -6.35 pp). Across all true new gestures, including those the receiver never passed to registration, the gain was -0.38 pp. The registered practical gate failed. The specificity gate against pooled exemplars, independent owners and shuffled identities failed.

The native five-shot base-first receiver supplies one of three states: a base prediction, silence, or admission to the new bank. Only on the last state does the adapter choose among three registered gesture names. For each pair of candidate names, it compares their mean exemplar distances within each source person who demonstrated both. It averages normalized contrasts across those people and adds the pairwise votes. There is no test-person identity input. The independent-owner control takes all cross-owner combinations from the same eligible people. The sham assigns the same per-class owner counts to hash-ordered slots. The ordinary receiver names a new gesture by distance to a class center normalized by its spread. [Preregistration](../../research/cloud_20261129_demonstrator_naming/PROTOCOL.md) · [Naming adapter](../../research/cloud_20261129_demonstrator_naming/naming.py) · [Original bank](../cloud_20261129_support_quality/RUN_REPORT.md)

## Intact five-shot enrollment

| Policy | Correct name among admitted true new (%) | All new correct (%) | Macro new recall (%) | Base correct (%) | Unknown false accept (%) | Utility (%) |
| --- | --- | --- | --- | --- | --- | --- |
| ordinary | 74.36 | 32.12 | 32.12 | 69.50 | 73.84 | 42.59 |
| nearest | 76.06 | 32.20 | 32.20 | 69.50 | 73.84 | 42.62 |
| pooled | 76.53 | 32.79 | 32.79 | 69.50 | 73.84 | 42.82 |
| matched | 74.19 | 31.74 | 31.74 | 69.50 | 73.84 | 42.47 |
| independent | 74.18 | 31.73 | 31.73 | 69.50 | 73.84 | 42.46 |
| sham | 74.36 | 31.82 | 31.82 | 69.50 | 73.84 | 42.49 |

| Comparator | Intact matched − comparator (pp) | Strict person wins | Worst paired difference (pp) |
| --- | --- | --- | --- |
| ordinary | -0.17 | 1 | -6.35 |
| nearest | -1.87 | 1 | -5.02 |
| pooled | -2.34 | 1 | -7.69 |
| independent | +0.01 | 1 | +0.00 |
| sham | -0.17 | 3 | -2.50 |

| Held | Native name (%) | Matched name (%) | Intact difference (pp) | All-new difference (pp) | One-error naming difference (pp) |
| --- | --- | --- | --- | --- | --- |
| 1 | 79.86 | 77.17 | -2.69 | -1.33 | +2.31 |
| 2 | 93.20 | 87.38 | -5.82 | -1.28 | -1.39 |
| 3 | 70.34 | 63.99 | -6.35 | -0.67 | -0.19 |
| 4 | 78.12 | 72.93 | -5.19 | -3.00 | -1.62 |
| 5 | 57.43 | 77.24 | +19.82 | +4.22 | +14.03 |
| 6 | 67.21 | 66.43 | -0.78 | -0.25 | +3.35 |

## One wrong demonstration per registration

| Policy | Correct name among admitted true new (%) | All new correct (%) | Macro new recall (%) | Base correct (%) | Unknown false accept (%) | Utility (%) |
| --- | --- | --- | --- | --- | --- | --- |
| ordinary | 70.21 | 32.15 | 32.15 | 69.50 | 78.72 | 40.97 |
| nearest | 71.89 | 32.70 | 32.70 | 69.50 | 78.72 | 41.16 |
| pooled | 75.09 | 34.49 | 34.49 | 69.50 | 78.72 | 41.76 |
| matched | 72.95 | 33.52 | 33.52 | 69.50 | 78.72 | 41.43 |
| independent | 72.91 | 33.50 | 33.50 | 69.50 | 78.72 | 41.43 |
| sham | 73.60 | 33.65 | 33.65 | 69.50 | 78.72 | 41.48 |

The conditional matched-to-native difference on one-error enrollment was +2.75 pp (3/6 strict wins); the all-new difference was +1.37 pp. A wrong example was simulated by substituting a different gesture from the same source owner. These are controlled substitutions in measured UWB recordings.

The prespecified pooled-exemplar control had the highest mean conditional rate in each condition. Paired pooled-minus-ordinary differences by condition were clean: conditional +2.17 pp, 3/6 strict wins, range -6.30 to +19.83 pp; all-new recall +0.67 pp. corrupt: conditional +4.88 pp, 5/6 strict wins, range -0.35 to +15.34 pp; all-new recall +2.34 pp. The checkpoint’s original rule normalizes distance to the class center by enrollment spread. Pooled naming changes both the distance summary and its normalization. The present comparisons cannot apportion the gain between those changes. The exact matched-demonstrator rule is closed.

## Denominators and interpretation

| Enrollment | True new event–bank pairs | True new admitted | All admitted to new bank | Native errors fixed | Native correct names broken | Empty conditional cells |
| --- | --- | --- | --- | --- | --- | --- |
| clean | 10400 | 4411 | 8677 | 392 | 444 | 0 |
| corrupt | 31200 | 14102 | 28949 | 1966 | 1593 | 0 |

Counts repeat recordings across vocabularies and assignments. The conditional rate includes only truly registered gestures admitted to the new bank. All-new recall includes every true registered gesture, including those rejected or intercepted by the base host. Utility gives equal weight to base correct, new correct and residual unknown rejection. All reported rates average scenarios, assignments and vocabularies within people, then weight the six people equally. Class pairs shared between 3 and 4 demonstrators; 0 comparisons required the pooled fallback. [Per-cell counts, class supports and paired outcomes](SUMMARY.json)

## Scope and verification

Cases 2–4 keep idle in the base vocabulary, use four source people for enrollment and the cyclic validation person for the original acceptance threshold. The six development users and 36 intact and 108 contaminated banks have been studied previously. Users 7–8 were excluded. This mechanism addresses naming under a fixed admission decision and cannot reduce the number of false admissions. Conditioning on a support set and nearest-exemplar naming have prior art. Attribution to matching people requires improvement against the matched ablations. [Matching Networks](https://proceedings.neurips.cc/paper/2016/hash/90e1357833654983612fb05e3ec9148c-Abstract.html) · [Prior corroboration rejector](../cloud_20261128_open_person_support/RUN_REPORT.md)

The source pilot cost 2.26 CPU seconds for 96 queries. The 18 production cells cost 81.39 CPU seconds and 81.84 summed wall seconds including encoder calls, naming and output writes. Every native admitted name was checked. Independent scalar reconstruction and re-encoding reproduced 6,912 decisions in 20.55 CPU seconds and checked the gate for every output. Training cost was zero. Startup, initial input hashing and private transfer are outside worker timings. The private archive (86,930 bytes) was downloaded and byte-verified before the single joint scoring release. [Freeze](FREEZE.json) · [Replay](replay.json) · [Readback receipt](PRIVATE_READBACK.json)
