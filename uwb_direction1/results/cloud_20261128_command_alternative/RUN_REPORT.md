# A single alternative for disputed UWB commands

The controller runs between the frozen open-set recognizer and command dispatch. It normally passes through the original active gesture. When the class named by the host is sufficiently far from the closest competing JEDAN centroid, it can withhold the original and ask about one alternative. Yes issues the alternative. No or timeout suppresses the event. The native rejection and idle paths produce no active command. The score and cutoff use no future test events. [Single-event adapter](../../research/cloud_20261128_command_alternative/controller.py) · [Protocol](../../research/cloud_20261128_command_alternative/PROTOCOL.md)

The centroid alternative matched 250 of 362 prompted gestures in case 2 and 1,054 of 1,360 in the three further vocabularies. It beat the host runner-up by 34.42 and 27.99 percentage points on the prespecified user-equal endpoint. Both groups passed the direct and simulated utility gates. Blanket centroid naming was stronger for known commands: 88.84% and 83.09% correct known release without confirmation. Its unknown false-command rates were 37.52% and 56.14%. This exposes a remaining verification problem after renaming.

## Does the proposed command match the recorded gesture?

| Measured on recorded gestures | Original vocabulary, case 2 | Three further vocabularies, cases 3–5 |
|---|---:|---:|
| Prompts / native-issued commands (pooled counts) | 362 / 3,971 | 1,360 / 13,771 |
| Prompts / issued, equal-person % | 10.17 | 9.81 |
| Confirm nearest centroid, correct proposals / prompts | 250 / 362 | 1,054 / 1,360 |
| Confirm nearest centroid, equal-person match % | 68.24 | 81.69 |
| Confirm host runner-up, correct proposals / prompts | 131 / 362 | 640 / 1,360 |
| Confirm host runner-up, equal-person match % | 33.82 | 53.70 |
| Confirm original host choice, correct proposals / prompts | 0 / 362 | 0 / 1,360 |
| Confirm original host choice, equal-person match % | 0.00 | 0.00 |
| Centroid minus runner-up match (pp) | +34.42 | +27.99 |
| People with a strict proposal gain | 5/6 | 6/6 |
| Prespecified combined proposal and workload gate | Pass | Pass |
| Prompted clips with true known active / unknown / idle | 250 / 112 / 0 | 1,093 / 267 / 0 |

Each fold uses four source people and a separate cyclic validation person. The threshold limited prompts to at most 10% of active commands on that known-only validation person. Test workloads can differ. The study used the same six people and 6,900 recordings previously used in development. Transport changes the gesture vocabulary and reuses recordings. Every percentage in the comparison tables first weights the vocabularies within each person equally, then the people equally. One primary person received no prompt. Under the frozen convention this contributes zero to the paired gain and the absolute equal-person match rates. Precision for that individual is undefined. Pooled counts are also given; they weight larger queues more.

## Command outcomes at the same trigger positions

Entries are percentages of all clips with the indicated true intent. A correctly issued known gesture, a wrong name for a known gesture, and an unknown gesture causing an active command have different denominators. No/timeout/deferred commands are excluded from successful and incorrect issues but remain in the respective denominator. Rows starting with “Confirm” model 90% yes for a correct suggestion and 10% yes for an incorrect suggestion. No user responses or elapsed interaction times were collected. Automatic rows are directly computable from recordings. The blanket centroid comparator can suppress idle predictions.

| Rule | Case 2 correct known | Wrong known | Unknown false commands | Cases 3–5 correct known | Wrong known | Unknown false commands |
|---|---:|---:|---:|---:|---:|---:|
| Original issued commands | 72.25 | 18.89 | 37.52 | 60.02 | 26.79 | 56.14 |
| Defer every prompted command | 72.25 | 10.25 | 34.41 | 60.02 | 15.09 | 53.47 |
| Confirm original host choice | 72.25 | 11.11 | 34.72 | 60.02 | 16.26 | 53.74 |
| Confirm host runner-up | 76.35 | 10.66 | 34.72 | 66.29 | 15.57 | 53.74 |
| Confirm nearest centroid | 80.03 | 10.25 | 34.72 | 70.22 | 15.13 | 53.74 |
| Perfect confirmation upper bound | 80.89 | 10.25 | 34.41 | 71.36 | 15.09 | 53.47 |
| Automatic substitution on triggered clips | 80.89 | 10.25 | 37.52 | 71.36 | 15.45 | 56.14 |
| Nearest centroid for every native-issued clip | 88.84 | 2.30 | 37.52 | 83.09 | 3.72 | 56.14 |

| Paired scenario effects of centroid confirmation vs deferral | Case 2 | Cases 3–5 |
|---|---:|---:|
| Additional known commands correctly issued (pp) | +7.78 | +10.20 |
| Additional unknown false commands (pp) | +0.31 | +0.27 |
| Prespecified scenario gate | Pass | Pass |

With a common true-confirmation rate α and false-confirmation rate β, the user-equal gains over the same deferral decisions are 8.64 × α pp in correctly issued known gestures and 3.11 × β pp in unknown false commands for case 2. Across cases 3–5 the corresponding coefficients are 11.34 and 2.66. The registered mean utility thresholds therefore require α of at least 23.14% and β of at most 32.14% in case 2, or α of at least 17.64% and β of at most 37.55% for the other vocabularies. These are algebraic consequences of the observed counts under constant response probabilities. Actual responses may depend on user, gesture and classifier error.

At each trigger all three yes/no controls offer one active known-class name. Under the fixed false-yes assumption any such suggestion to an unknown movement has the same erroneous confirmation probability. The deferral comparator suppresses the same clips and requires no actual yes/no exchange. Comparisons between confirmations match both the trigger and the number of proposed interactions. [All group counts, class supports, idle outcomes and decision rates](SUMMARY.json)

| Held person | Case 2 prompts | Case 2 proposal gain (pp) | Case 2 workload % | Other vocabularies proposal gain (pp) | Other workload % |
|---:|---:|---:|---:|---:|---:|
| 1 | 66 | +51.52 | 16.34 | +38.77 | 19.82 |
| 2 | 137 | +10.22 | 22.57 | +20.22 | 7.25 |
| 3 | 70 | +31.43 | 8.37 | +23.87 | 10.81 |
| 4 | 0 | +0.00 | 0.00 | +12.72 | 3.89 |
| 5 | 47 | +27.66 | 5.41 | +38.21 | 13.19 |
| 6 | 42 | +85.71 | 8.32 | +34.18 | 3.89 |

## Reproduction and interpretation

Source-only pilot took 2.51 s wall / 2.49 s process CPU.
Production including validation host inference took 153.99 s wall / 152.30 s process CPU.
Independent per-event dispatch replay took 0.71 s wall / 0.71 s process CPU.
Original host and detector training were earlier costs. All 24 calibration/test ID sets, thresholds, original outcomes and label-blind proposals were frozen, then privately read back byte-for-byte. The scorer separately reconstructed the calibration gates, alternative IDs, host runner-up and thresholds before joining test truth once. The dispatch interface replay checked every event including yes, no, and timeout branches. No new backbone was fitted. [Production receipt](FREEZE.json) · [Private raw readback](PRIVATE_READBACK.json) · [Dispatch replay](CONTROLLER_REPLAY.json)

The measured contribution is the comparison of class proposals at identical UWB prompt positions. The scenario additionally assumes an explicit yes/no channel. The data provide no evidence of human adherence, response latency, independent-user transfer, or priority for the idea of offering an alternative. The known-only warm start and bounded Inspector training are archived in the [host experiment](../cloud_20261128_inspector_transport/RUN_REPORT.md).
