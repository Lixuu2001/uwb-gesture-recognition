# Finding different unknown gestures in eight reviews of silent recordings

Eight reviews of silent recordings yielded 3.67 distinct unknown active gestures on average with weighted per-view coverage, versus 2.92 in exact uniform expectation, 1.79 for lowest knownness and 3.62 for farthest-first selection. The comparison to uniform passed; the joint incremental test failed.

This offline module receives a pool of silent recordings from one person. It selects eight examples before any labels are revealed. Each first occurrence of a non-idle gesture outside the native vocabulary counts as one discovery. Known gestures, idle recordings and additional examples of an already discovered class use budget. The measured endpoint assumes a reviewer can identify the annotated class. [Preregistration](../../research/cloud_20261129_unknown_discovery/PROTOCOL.md) · [Selection algorithm](../../research/cloud_20261129_unknown_discovery/selector.py)

## Outcomes at eight reviews

| Selection rule | Distinct unknown | Discoverable unknown classes found (%) | Known reviewed | Idle reviewed | Duplicate unknown reviewed |
|---|---:|---:|---:|---:|---:|
| Novelty-weighted, per-view coverage | 3.67 | 71.53 | 1.29 | 1.00 | 2.04 |
| Uniform-weight, per-view coverage | 3.92 | 76.32 | 1.33 | 1.12 | 1.62 |
| Novelty-weighted, pooled kernel | 3.96 | 77.15 | 1.46 | 0.83 | 1.75 |
| Farthest first | 3.62 | 71.78 | 2.62 | 0.83 | 0.92 |
| Lowest knownness | 1.79 | 35.21 | 1.33 | 0.62 | 4.25 |
| Fixed uniform draw | 3.04 | 58.68 | 1.46 | 1.79 | 1.71 |
| Novelty filter then coverage | 3.83 | 74.79 | 1.58 | 0.29 | 2.29 |
| Uniform expectation | 2.92 | 56.60 | 1.35 | 1.68 | 2.05 |

The denominator for discovery fraction is the number of different unknown active gestures actually present among native silent events for that cell. Uniform expectation uses the hypergeometric probability of observing each class at least once in eight draws without replacement. The fixed draw illustrates a single realization. Means first average four vocabularies within a person, then average the six people.

At this operating point the lowest-knownness queue spent 4.25 of eight reviews on repeated unknown classes. Weighted per-view coverage reduced that to 2.04. Pooling view similarities before selecting representatives yielded 3.96 distinct unknowns per eight reviews and matched or exceeded separate-view coverage on all six people. The data support representative selection at this review budget; they do not support an additional gain from the proposed separate-view objective.

## Comparisons at the same budget

| Comparator | Candidate minus comparator (classes) | People strictly improved | Worst paired change |
|---|---:|---:|---:|
| Uniform-weight, per-view coverage | -0.25 | 1/6 | -0.75 |
| Novelty-weighted, pooled kernel | -0.29 | 0/6 | -0.75 |
| Farthest first | +0.04 | 3/6 | -0.75 |
| Lowest knownness | +1.88 | 6/6 | +1.25 |
| Fixed uniform draw | +0.62 | 6/6 | +0.25 |
| Novelty filter then coverage | -0.17 | 1/6 | -0.75 |
| Uniform expectation | +0.74 | 6/6 | +0.19 |

Practical benefit required 0.5 more classes than the exact uniform expectation and at least four person wins. Incremental benefit required 0.25 more classes and four wins against each of unweighted view coverage, pooled weighted coverage, farthest first, lowest knownness and novelty filtering.

| Held person | Candidate distinct | Uniform expectation | Farthest first | Unweighted per-view | Pooled weighted |
|---|---:|---:|---:|---:|---:|
| 1 | 4.50 | 3.62 | 4.50 | 4.50 | 4.50 |
| 2 | 4.25 | 3.45 | 4.50 | 4.00 | 4.50 |
| 3 | 3.00 | 2.81 | 3.75 | 3.50 | 3.75 |
| 4 | 3.25 | 2.31 | 3.00 | 3.25 | 3.25 |
| 5 | 3.25 | 2.30 | 3.00 | 3.75 | 3.50 |
| 6 | 3.75 | 3.04 | 3.00 | 4.50 | 4.25 |

| Original vocabulary | Silent recordings across six people | Candidate distinct | Uniform expectation | Lowest knownness | Farthest first |
|---|---:|---:|---:|---:|---:|
| 2 | 2929 | 4.50 | 3.59 | 1.67 | 4.17 |
| 3 | 2629 | 3.83 | 2.92 | 2.17 | 3.50 |
| 4 | 2623 | 4.17 | 3.26 | 2.33 | 4.00 |
| 5 | 1677 | 2.17 | 1.91 | 1.00 | 2.83 |

The following pools contained no unknown active class: case5_held4. Every rule and the exact uniform comparator receives zero discoveries there. Only the class-coverage fraction is undefined and omitted for those cells. The scoring process initially stopped on this denominator after acquiring the release lock. It resumed under the same lock with the same archive, review lists, primary endpoint and gates. The extra pre-recovery audits are outside the reported completed-run time.

## Operation and reproducibility

For each candidate representative, the greedy scorer measures the improvement in similarity coverage across the entire silent pool. It weights the covered records by their rank on the frozen open-set detector. Each radar direction can be covered by a different previously selected record. The pooled-kernel ablation requires agreement after averaging the directions. The filtered control retains the upper half of the pool by novelty before selecting representatives. No labels or feedback from the held pool enter selection. Fitting the earlier models used four source people and a separate cyclic validation person. These are the same 6,900 development recordings reused across vocabularies. Users 7–8 were excluded. The experiment does not test natural class prevalence, human labeling accuracy, or subsequent training gains.

The real validation pilot included 96 records and took 2.122 s wall / 2.102 s CPU. Production took 112.88 s wall / 111.83 s CPU; all seven selectors together took 1.41 s wall after extracting embeddings. Full feature and selection replay plus audit took 118.74 s wall / 118.40 s CPU. Joint scoring took 0.029 s wall. These exclude earlier host training and archive transfer. Predictions, pools and selection order are in the private byte-verified archive. [Cell counts and supports](SUMMARY.json) · [Freeze manifest](FREEZE.json) · [Archive receipt](PRIVATE_READBACK.json) · [Campaign](../../research/cloud_20261129_unknown_discovery/campaign.py) · [Independent selection replay](../../research/cloud_20261129_unknown_discovery/release.py)

The first independent replay stopped before scoring in the novelty-filtered control for case 5, person 2. Its seventh choice involved marginal gains of 0.7731394773451594 and 0.7731394773451593. Ranking the absolute covered mass after adding the common baseline changed one list entry through floating-point rounding. The repaired audit checks both formulations for numerical equivalence and ranks by the frozen marginal-gain arithmetic. All original lists and models were preserved; the failed audit was additional overhead outside the completed replay time.

Active class discovery, uncertainty-filtered facility location and geometric core sets have prior art. This study measures transfer to the native silent pool at one review budget. A result on these reused development users does not establish priority or an independently replicated contribution. [Diverse discovery](https://proceedings.mlr.press/v206/nguyen23d.html) · [Submodular subset selection](https://proceedings.mlr.press/v37/wei15.html) · [Core sets](https://arxiv.org/abs/1708.00489)

## Next question

Once an analyst can supply one source-person example of a specific unfamiliar gesture, can the receiver retrieve matching silent recordings from another person? Evaluate recall or precision at a fixed review count per query, with an explicit absent-target case. Compare pooled cosine nearest neighbors, per-view distances, and a density correction for gallery items that match many unrelated source examples. Use source-only exemplar choice and a frozen gallery. This asks for examples of a named target, rather than an automatic decision to register a new command. [Conditional distance matching](https://www.sciencedirect.com/science/article/pii/S0031320314004439) · [Few-shot user-definable radar gestures](https://ieeexplore.ieee.org/document/9522128/)
