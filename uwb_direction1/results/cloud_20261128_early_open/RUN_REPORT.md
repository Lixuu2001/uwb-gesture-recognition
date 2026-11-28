# Earlier open-set commands under aligned and random-onset observation

On constructed random-onset streams, the posture-checked policy used 131.65 of 135 frames on average. Correct known release was 25.80% versus 25.84% at the deadline. Unknown false commands were 33.54% versus 31.67%; idle-only false commands were 0.00% versus 0.00%. The policy issued 17 correct and 206 erroneous early commands. The frozen joint criteria were missed.

We used the frozen case-2 Inspector/JEDAN system. Its six base IDs include G12 (empty), which produces no command. A command is one of the five active known IDs. Each 30- or 45-frame checkpoint uses only the observed three-view prefix, interpolated to 90 frames before original normalization. Releasing at 45 requires the same accepted, non-idle ID at 30 and 45. The additional check asks whether the actual prefix gives stronger classifier log odds for that ID than the current posture repeated through time. If either check fails the model waits until the deadline. The posture control tests the reliance of this decision rule on motion; the intervention itself can be out of distribution.

Source review recovered the original random-onset evaluation and the previous negative result for stand-alone stability signals. The repository reports 53.2% nine-class LOSO accuracy from the first frame alone. This is an older study on a different vocabulary. The original cache builder reshapes rows into 90 successive frames of 189 range bins, stacks the three views and saves float32 without clip-wide feature fitting. The published clutter filter updates recursively. This study verified the pinned cache SHA, shape, dtype, and that altering future frames does not alter the supplied prefix. It reused the prior migration verification; no new comparison with the original acquisition CSV bytes was made. [Original data conversion](../../original/project/uwb_osr/data.py) · [Original streaming pilot](../../original/project/proposal_v2/pilot/early_stream.py) · [UWB-Gestures descriptor](https://www.nature.com/articles/s41597-021-00876-0)

All six held development people enter the aligned analysis. The primary stress test uses the original stream builder with 5–45 leading frames and a real clip followed by more idle frames. Each retained clip supplies one central segment, including all-idle controls. Person 2 has no retained G12 recording, so only people 1, 3, 4, 5, 6 enter that test. Idle fragments can be reused. No onset is provided to the predictor. A command at or before the end of the leading idle segment is an error, even if its ID happens to match the upcoming gesture. The baseline processes the entire 135-frame stream resampled to 90; it has no oracle crop. These are constructed boundaries in recorded gestures, not continuous real-world interactions.

All rates and mean frame counts weight the eligible people equally. Counts of correct and wrong early commands sum the clips. Correct/wrong known and unknown false commands use all active clips of their respective groups as denominators. Idle false commands use all idle-only clips and available people. Fixed 45 returns a decision after 45 frames even when it abstains. The adaptive policies can wait for the full input.

## Onset-aligned 90-frame clips

| Policy | Mean frames | Correct known | Wrong known | Unknown false | Idle false | Early correct / wrong | Modeled CPU ms/clip |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full observation | 90.00 | 72.25% | 18.89% | 37.52% | 0.00% | 0 / 0 | 13.16 |
| Fixed 45 | 45.00 | 27.48% | 24.50% | 33.25% | 0.20% | 808 / 1880 | 13.06 |
| Single accepted prefix + fallback | 72.66 | 62.36% | 30.97% | 52.11% | 0.20% | 808 / 1880 | 21.05 |
| Two accepted matching prefixes + fallback | 81.58 | 67.86% | 24.39% | 44.54% | 0.20% | 356 / 957 | 29.25 |
| Agreement + static-posture check + fallback | 82.78 | 68.34% | 23.53% | 43.54% | 0.20% | 308 / 819 | 31.93 |

| Held person | Mean frames | Correct known | Unknown false | Idle false | Early correct / wrong |
|---|---:|---:|---:|---:|---:|
| 1 | 89.14 | 62.40% | 4.67% | 0.00% | 21 / 2 |
| 2 | 86.58 | 82.25% | 40.50% | — | 0 / 76 |
| 3 | 80.29 | 68.40% | 63.83% | 0.00% | 66 / 193 |
| 4 | 80.55 | 64.80% | 55.50% | 0.00% | 20 / 232 |
| 5 | 76.05 | 66.60% | 72.17% | 1.00% | 139 / 233 |
| 6 | 84.07 | 65.60% | 24.60% | 0.00% | 62 / 83 |

Posture-check fallback 83.95%. Worst participant correct-known release 62.40%, unknown false-command rate 72.17%, idle false-command rate 1.00%, and mean frames 89.14. Preregistered checks: frames passed, known missed, unknown missed, idle passed.

## Random-onset 135-frame constructed streams

| Policy | Mean frames | Correct known | Wrong known | Unknown false | Idle false | Early correct / wrong | Modeled CPU ms/clip |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full observation | 135.00 | 25.84% | 40.04% | 31.67% | 0.00% | 0 / 0 | 12.49 |
| Fixed 45 | 45.00 | 4.64% | 15.68% | 14.30% | 0.20% | 116 / 818 | 12.30 |
| Single accepted prefix + fallback | 120.90 | 25.88% | 43.84% | 39.47% | 0.20% | 116 / 818 | 22.84 |
| Two accepted matching prefixes + fallback | 131.58 | 25.80% | 40.76% | 33.57% | 0.00% | 18 / 210 | 25.76 |
| Agreement + static-posture check + fallback | 131.65 | 25.80% | 40.76% | 33.54% | 0.00% | 17 / 206 | 26.19 |

| Held person | Mean frames | Correct known | Unknown false | Idle false | Early correct / wrong |
|---|---:|---:|---:|---:|---:|
| 1 | 134.93 | 17.00% | 6.67% | 0.00% | 0 / 1 |
| 3 | 130.50 | 21.60% | 44.17% | 0.00% | 4 / 56 |
| 4 | 128.85 | 32.80% | 58.00% | 0.00% | 1 / 81 |
| 5 | 129.07 | 35.80% | 48.67% | 0.00% | 11 / 68 |
| 6 | 134.92 | 21.80% | 10.20% | 0.00% | 1 / 0 |

Posture-check fallback 96.28%. Worst participant correct-known release 17.00%, unknown false-command rate 58.00%, idle false-command rate 0.00%, and mean frames 134.93. Preregistered checks: frames missed, known passed, unknown missed, idle passed, fewer_early_errors passed, retain_early_correct passed.

On the constructed streams the candidate used 2.10 expected host passes and 2.06 detector passes per clip, versus one each at the deadline. It made 0 pre-onset commands. Among correct known releases, the participant-averaged observation time counted from the constructed onset was 109.12 frames versus 111.17 for full observation. Prefix and full inference were timed on a CPU in batches. The modeled short-circuit costs weight the measured per-clip component costs by execution frequencies, including the static host pass only when both prefixes agree. They assume linear cost with batch occupancy and are not device latency measurements.

Six worker runs took 708.2 CPU seconds and 266.4 seconds of campaign wall time. The separate source-only cost pilot took 3.0 CPU seconds. All aligned full commands matched the archived system exactly. Prefix/decision checks, the assigned idle fragments and frozen score matrices were archived, downloaded privately and byte-verified before one held-label join. The prefix worker file was renamed to resolve a Python import collision in the source pilot before score release. The worker contents and frozen predictions were unchanged. No new models were fit. Users 7 and 8 were excluded. Prior eight-person results are exploratory.

Consecutive confident predictions are an established early classification technique. The gated-policy ablations quantify this specific UWB use; they cannot establish priority for early classification. [TEASER, Schäfer and Leser](https://doi.org/10.1007/s10618-020-00690-z)

Close the fixed 30/45 posture-checked configuration. Do not tune clocks or thresholds on these held cases. A separate repeat-confirmation feasibility check paired 96 distinct recordings of source person 3 into 48 simulated interactions. The first attempt triggered 19 requests and the second produced the same command in 16. This checks feasibility only. The next comparison is selective confirmation versus stricter single-attempt rejection, including the cost of an extra action and the assumption of perfect compliance. [Source screen and prior work](../../research/cloud_20261128_repeat_confirmation/SOURCE_SCREEN.md) · [Source pilot outputs](../cloud_20261128_repeat_confirmation/SOURCE_PILOT.json)

[Preregistered protocol](../../research/cloud_20261128_early_open/PROTOCOL.md) · [Full paired results](SUMMARY.json) · [Raw readback](PRIVATE_READBACK.json)
