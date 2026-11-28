# Preventing duplicate commands across two consecutive UWB gestures

The motion-reset filter reduced same-ID duplicate commands from 50.21 to 12.34 per 100 known actions versus the fixed timer. It also reduced recognition of the second deliberately repeated action from 85.83% to 71.67%. The simpler reset after two abstentions had fewer duplicates (8.54) and recognized more second actions (74.79%). The motion rule missed three registered criteria and is closed.

Each sequence contains a same-person unknown-class recording as warm-up followed by two distinct original 90-frame recordings. The recognizer saw 90-frame trailing windows every five frames and had no access to intent or interval boundaries. An event was counted as detected if at least one command with the correct ID was emitted within that recording. Additional commands with the correct ID inside the same interval count as duplicates. Wrong-ID releases are recorded separately. These are clip intervals in constructed sequences, not timestamped natural gesture boundaries. The recording concatenation changes motion at seams, and there are no controlled real inter-action gaps.

The old streaming code already requires consecutive evidence and a refractory interval. We adapted its duration from 33 Hz to the X4 20 Hz timebase. All additional filters operate on exactly the same proposed commands. The motion rule allows another release with the same ID only after five consecutive quiet differences in the raw radar rows or an intervening different command. Source-only calibration fixes the quiet threshold. The two-abstention control uses only native classifier outputs. The permanent class lock provides a suppression extreme. [Original streaming rule](../../original/project/tools/fmcw_stream.py) · [Preregistered experiment](../../research/cloud_20261128_event_rearm/PROTOCOL.md)

| Rule | Duplicates per 100 known | Known hit | Second repeat hit | Both repeats hit | Commands/min on negatives |
|---|---:|---:|---:|---:|---:|
| Fixed timer | 50.21 | 68.28% | 85.83% | 50.42% | 15.75 |
| Reset after two abstentions | 8.54 | 65.31% | 74.79% | 39.38% | 10.05 |
| Class lock until ID changes | 1.30 | 58.85% | 49.79% | 14.38% | 8.39 |
| Reset after quiet motion | 12.34 | 64.53% | 71.67% | 36.25% | 10.48 |

| Held person | Known actions | Genuine repeat pairs | Timer duplicates/100 | Motion duplicates/100 | Timer second hit | Motion second hit |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 80 | 20 | 13.75 | 3.75 | 80.00% | 65.00% |
| 2 | 64 | 16 | 43.75 | 20.31 | 100.00% | 75.00% |
| 3 | 80 | 20 | 56.25 | 17.50 | 90.00% | 90.00% |
| 4 | 80 | 20 | 67.50 | 2.50 | 75.00% | 60.00% |
| 5 | 80 | 20 | 75.00 | 15.00 | 85.00% | 55.00% |
| 6 | 80 | 20 | 45.00 | 15.00 | 85.00% | 85.00% |

The six held people contributed 392 two-recording sequences, 14,112 real model windows and 24.0 minutes of scored negative recordings. Native full-length decisions at both clip ends matched the archived case-2 outputs. Source pilot: 108 windows, 1.84 CPU seconds. Production: 140.4 CPU seconds, 140.9 wall seconds. The decoder was independently reconstructed from frozen traces before the label join. Rates weight participants equally. Person 2 lacked idle/G11, and person 6 lacked G4. Users 7–8 were excluded. The previously developed eight-person system is exploratory.

The Ulm authors document real continuous traffic gestures, background, walking and idle measurements with per-frame labels. This setting uses a different sensor representation and vocabulary. Both download directories returned HTTP 403 through the execution environment. No rate here is a field or external-corpus false-alarm rate. Single activation and multiple-detection scoring also have prior art in online vision-based gesture recognition. [Ulm data](https://www.uni-ulm.de/in/mwt/forschung/online-datenbank/traffic-gesture-dataset/) · [Köpüklü et al.](https://doi.org/10.1109/TBIOM.2020.2968216)

[All counts and person-level results](SUMMARY.json) · [Input freeze and measured costs](FREEZE.json) · [Private raw-readback receipt](PRIVATE_READBACK.json)
