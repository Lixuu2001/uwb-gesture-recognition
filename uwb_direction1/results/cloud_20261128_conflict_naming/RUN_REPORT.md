# Can five enrollment examples identify which old gesture will be triggered?

Adding a specific old gesture to the five-shot warning was unreliable. Pooled over 138 evaluable proposals, ordinary plurality named 61 conflicts (24 correct, 37 wrong). Requiring the probability leader to survive omission of each source person named 37 (18 correct, 19 wrong). Its precision among names was 48.65%. Equal-cell utility improved from -0.3694 to -0.1500, but generic warnings without a name scored zero. The preregistered absolute-utility criterion failed.

At enrollment the existing generic warning fired if at least three of five source examples triggered the old recognizer. The optional naming module read only the source examples and their frozen outputs. The candidate averaged base-class probabilities within each contributing source person, then over people equally. It named a gesture only if every leave-one-source-person-out calculation retained the same unique leader. Every arm retained the same generic warning. The outcome is the name a different performer would most often trigger.

Each of the four base vocabularies used six held development people. There were 144 proposals. Six had no clips for the proposed gesture on the held person. Of the 138 evaluated proposals, 71 had at least half their clips classified as old gestures and a unique most frequent old class. The remaining 67 had no actionable name under the protocol. These repeated people and gesture vocabularies were used in earlier development. Users 7–8 were excluded. Each proposal received one outcome even if the module abstained.

| Naming rule | Correct | Wrong | Silent | Precision when naming | Coverage | Utility per proposal¹ |
|---|---:|---:|---:|---:|---:|---:|
| Existing accepted-vote plurality | 24 | 37 | 77 | 39.34% | 44.20% | -0.3694 |
| Equal-person hard votes | 23 | 38 | 77 | 37.70% | 44.20% | -0.3875 |
| Stable equal-person hard votes | 13 | 17 | 108 | 43.33% | 21.74% | -0.1569 |
| Equal-person probabilities | 28 | 49 | 61 | 36.36% | 55.80% | -0.5236 |
| Stable equal-person probabilities | 18 | 19 | 101 | 48.65% | 26.81% | -0.1500 |
| Generic warning only | 0 | 0 | 138 | — | 0.00% | +0.0000 |

¹ Counts, precision and coverage pool all 138 evaluable proposals. Utility weights proposals equally within each person and vocabulary, then weights the 24 cells equally. Correct, wrong and silent names receive +1, −2 and 0 respectively. These costs are a design assumption. With equal rewards and penalties, the candidate still scored −0.0125 per proposal. No operator actions or changes in per-clip recognition were measured.

The candidate made 11 wrong-ID calls on proposals with a target and eight calls where there was no actionable target. It correctly named 18 of the 71 targets, leaving 53 unnamed or incorrectly named. Compared with plurality, it avoided 18 wrong names and lost six correct names. Equal-cell utility rose on all six people and all four vocabularies, but the precision and coverage do not support adding this specific-name advice at the declared costs. The generic warning remains available.

| Group | Plurality utility | Stable-probability utility | Difference |
|---|---:|---:|---:|
| Held person 1 | -0.2083 | -0.1250 | +0.0833 |
| Held person 2 | -0.5750 | -0.2000 | +0.3750 |
| Held person 3 | -0.2500 | -0.2083 | +0.0417 |
| Held person 4 | -0.4167 | -0.0417 | +0.3750 |
| Held person 5 | -0.4167 | -0.1250 | +0.2917 |
| Held person 6 | -0.3500 | -0.2000 | +0.1500 |
| Vocabulary 2 | -0.2611 | -0.1778 | +0.0833 |
| Vocabulary 3 | -0.4278 | -0.2722 | +0.1556 |
| Vocabulary 4 | -0.3722 | -0.0556 | +0.3167 |
| Vocabulary 5 | -0.4167 | -0.0944 | +0.3222 |

All 24 frozen hosts were reused. Batch and individual forward passes agreed on every naming decision, and the count comparator matched the existing summarizer. Source-only production and replay including the reused pilot took 23.0 wall and 22.8 CPU seconds. Forecasts were privately read back and verified before one held-identity join. Per-proposal histograms, abstentions, missing classes and paired measures are recorded in the [detailed results](SUMMARY.json).

Gesture-design systems have already warned about confusing gesture pairs. This result concerns the reliability of naming the dominant conflict for a different performer on this frozen UWB system. It supplies no evidence of originality for conflict feedback itself. [PolyRec Gesture Design Tool](https://doi.org/10.1002/spe.3024)

# Source-only screen for a different endpoint

The frozen recognizer and its detector also ran on 24 known training clips from the first transport cell. At 30 frames four clips triggered an old command; at 45 frames eight did. Four triggered the same command at both checkpoints. The input transformation was verified to ignore all later frames by replacing the suffix with NaNs on two source clips. This establishes feasibility of releasing at frame 45 of a presegmented 90-frame clip. Accuracy, unknown false activation, and wall-clock latency on a device have not been evaluated. The published dataset uses recursive clutter filtering. [Source screen](../../research/cloud_20261128_early_open/SOURCE_SCREEN.md) · [Pilot outputs](../cloud_20261128_early_open/SOURCE_PILOT.json)

[Preregistered naming criteria](../../research/cloud_20261128_conflict_naming/PROTOCOL.md) · [Raw readback](PRIVATE_READBACK.json)
