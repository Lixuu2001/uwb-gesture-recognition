# Selective repeat confirmation on open-set cross-person commands

Selective confirmation recovered 9.82 percentage points of correct known commands over validation-risk-matched single-attempt rejection (65.68% versus 55.87%, four of six people improved). Unknown false commands rose from 3.50% to 19.26% and requests averaged 37.50% of interactions. Close the fixed rule.

The frozen original case-2 Inspector/JEDAN host predicts five active command IDs. Empty predictions (G12) and rejections issue no command. Native, fixed stricter rejection, risk-matched single attempt, selective confirmation, and confirming every native acceptance were evaluated on the same 3,450 disjoint pairs from 6,900 development records. Each pair contains two distinct recordings of the same intent and person. All six networks used the original four-person training and next-person validation splits, with sample IDs rechecked. The study fit operating thresholds on known-only validation data. Past development with all eight people was exploratory. Participants 7–8 did not enter this study.

The decision to request did not use the second recording. For a low-margin accepted command, selective confirmation releases it only when the second native command agrees. High-margin commands pass directly. The strict control rejects the entire low-margin band. The primary comparator uses the least restrictive single-attempt threshold meeting the selective policy’s count of wrong commands on paired known/idle validation interactions. Unknown gestures were absent from threshold calibration. Comparable validation risk therefore required an explicit unknown-risk check on held people.

| Policy | Correct known | Wrong known | Unknown false | Idle false | Repeat requests | Expected attempts |
|---|---:|---:|---:|---:|---:|---:|
| Original | 72.00% | 18.83% | 37.12% | 0.00% | 0.00% | 1.000 |
| Strict rejection | 42.30% | 4.05% | 0.67% | 0.00% | 0.00% | 1.000 |
| Single attempt matched on validation risk | 55.87% | 8.72% | 3.50% | 0.00% | 0.00% | 1.000 |
| Selective repeat | 65.68% | 8.37% | 19.26% | 0.00% | 37.50% | 1.375 |
| Repeat every accepted command | 59.52% | 5.53% | 19.09% | 0.00% | 57.16% | 1.572 |

| Held person | Interactions | Correct, single attempt | Correct, selective | Paired gain (pp) | Unknown false, single attempt | Unknown false, selective | Asked |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 600 | 44.00% | 51.60% | +7.60 | 0.00% | 0.33% | 20.83% |
| 2 | 500 | 88.00% | 86.50% | -1.50 | 8.33% | 19.00% | 37.40% |
| 3 | 600 | 68.80% | 71.60% | +2.80 | 1.67% | 24.33% | 43.17% |
| 4 | 600 | 40.80% | 65.20% | +24.40 | 0.00% | 25.33% | 50.17% |
| 5 | 600 | 62.40% | 62.00% | -0.40 | 11.00% | 43.33% | 40.33% |
| 6 | 550 | 31.20% | 57.20% | +26.00 | 0.00% | 3.20% | 33.09% |

Known and unknown rates use all interactions with the corresponding intent as denominator. Each eligible participant has equal weight. The idle rate covers five people. Each represented class contributed 50 pairs per person. Person 2 lacked G11 and G12, and person 6 lacked G4. No unpaired recording was discarded. The summary includes per-person class supports, conditional outcomes per request and calibration settings are in the freeze receipt.

Selective confirmation reduced known wrong commands by 0.35 percentage points versus the primary comparator. The unknown false-command difference was +15.76 points, above the +1 point limit. The candidate also exceeded its 20% interaction-burden ceiling. It asked for 1,296 extra performances across the 3,450 pairs. Among requests, participant-averaged correct and erroneous confirmations were 28.54% and 28.02%. The rest ended with no command. Two recordings of an unknown gesture can elicit the same erroneous known ID. Agreement does not establish membership in the known vocabulary.

The simulator used intent only to assign the second input, and assumed the prompted person would repeat the intended action. The experiment measured neither real compliance nor response time. Archived model outputs are reused for held inference. Re-evaluating validation classifiers, checking hashes and freezing six folds took 37.57 CPU seconds and 37.89 wall seconds. The cached held-label release took 0.023 CPU seconds. Each requested repeat corresponds to another complete host inference in deployment. All six input files were privately archived and checked before the single held-label join. Paired decisions were archived and read back separately. No new backbone was fit.

Prior work already used agreement across repetitions. These results show a cross-person tradeoff for the attached module. They do not establish originality or a comparable-risk open-set gain. [Prior work and source trial](../../research/cloud_20261128_repeat_confirmation/SOURCE_SCREEN.md) · [Preregistration](../../research/cloud_20261128_repeat_confirmation/PROTOCOL.md) · [Paired results](SUMMARY.json) · [Input freeze](freeze.json) · [Decision archive](RELEASE_READBACK.json)

## Separate source-only signal-repair screen

One simulated 12-frame erasure was applied to one radar per clip from source participant 3. A bidirectional order-2 autoregressive bridge reduced average normalized waveform MSE from 1.748 for linear interpolation to 1.074. Linear interpolation reproduced the intact command on 96/96 recordings, holding the previous frame on 95/96, and the AR bridge on 94/96. These are exact command matches, including abstentions. The gap rarely changed this host’s output, and waveform fidelity did not predict command fidelity. The fixed screen closed before any held test. [Source protocol and radar precedent](../../research/cloud_20261128_echo_gap/SOURCE_SCREEN.md) · [Source outputs](../cloud_20261128_echo_gap/SOURCE_SCREEN.json)

One documented reference for subsequent event-level evaluation is the Ulm Traffic Gesture Dataset, whose continuous measurements have per-frame known gesture, background, idle and walking labels for six people. Its traffic gestures and radar representation differ from this UWB host. Its event protocol can inform endpoint design, while direct claims about this UWB recognizer require compatible recordings. [Ulm dataset and documentation](https://www.uni-ulm.de/in/mwt/forschung/online-datenbank/traffic-gesture-dataset/)
