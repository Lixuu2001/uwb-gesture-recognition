# Three-radar echo transport at a fixed byte rate

Direct μ-law quantization reduced the serialized payload from 204,120 to 26,738 bytes per three-radar clip (86.90%) and reproduced 98.91% of the raw receiver’s final commands or silence across six held people. The worst person retained 98.25%. Of 6,900 recordings, 76 changed outcome: 20 active commands became silent, 35 silences became commands and 21 active commands changed name. All four codecs used exactly the same bytes. The proposed adaptive encoder retained 96.15%, missed both preregistered gates and is closed. Direct μ-law was a preregistered conventional control and passed the practical gate.

Every mode encodes the same three 90 × 189 clutter-removed float32 echo maps. Each of the 270 radar frames sends a 32-bit scale and 95 bytes of quantizer codes. The complete eight-byte header is included. With 189 bins, the last nibble is padding. Decoding precedes the frozen original case-2 Inspector + JEDAN classifier and rejection stage. The encoder has no classifier, labels, or look-ahead. [Packet implementation](../../research/cloud_20261128_echo_codec/codec.py) · [Frozen protocol](../../research/cloud_20261128_echo_codec/PROTOCOL.md)

## Command fidelity and task outcomes

| Receiver input | Same command or silence (%) | Same on native active commands (%) | Known gestures correctly issued (%) | Unknown gestures triggering a command (%) | Reconstruction SNR (dB) |
|---|---:|---:|---:|---:|---:|
| Raw float32 | 100.00 | 100.00 | 72.25 | 37.52 | Exact |
| Direct linear | 95.84 | 95.72 | 72.03 | 38.19 | 18.23 |
| Direct μ-law | 98.91 | 98.94 | 72.30 | 37.77 | 17.91 |
| Fixed DPCM | 96.50 | 96.08 | 71.98 | 38.19 | 14.89 |
| Adaptive direct/DPCM | 96.15 | 95.88 | 71.97 | 38.46 | 18.84 |

Decision rates give each held person equal weight. SNR pools signal and reconstruction-error energy over all clips. True known-active and unknown-active denominators include all respective inputs. A correct-known numerator requires issuing the correct command. Idle is separate in the machine-readable results. Accuracy and preservation of the original output can move in different directions. The six development users gave 6,900 distinct recordings in one original open-set vocabulary. Each native fold uses four source people and a cyclic validation person. The original case-2 calibration was reused for all byte streams. Users 7 and 8 were excluded.

| Held person | Clips | Direct linear agreement (%) | μ-law (%) | Fixed DPCM (%) | Adaptive (%) | Adaptive active → silence / silence → active / changed active name |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 1200 | 97.75 | 99.25 | 96.83 | 97.67 | 10 / 14 / 4 |
| 2 | 1000 | 96.60 | 99.10 | 97.30 | 96.90 | 11 / 6 / 14 |
| 3 | 1200 | 95.58 | 99.17 | 95.83 | 94.83 | 10 / 24 / 28 |
| 4 | 1200 | 93.17 | 98.25 | 96.33 | 93.75 | 11 / 41 / 23 |
| 5 | 1200 | 95.67 | 98.50 | 96.58 | 96.83 | 13 / 6 / 19 |
| 6 | 1100 | 96.27 | 99.18 | 96.09 | 96.91 | 10 / 12 / 12 |

| Same-byte comparator | Adaptive minus comparator agreement (pp) | People improved | Worst paired difference (pp) |
|---|---:|---:|---:|
| Direct linear | +0.31 | 4/6 | -0.75 |
| Direct μ-law | -2.76 | 0/6 | -4.50 |
| Fixed DPCM | -0.35 | 3/6 | -2.58 |

The worst-person adaptive agreement was 93.75%. Correct-known release shifted -0.28 pp and unknown false commands +0.94 pp versus raw. The adaptive encoder selected prediction for 772,701 of 1,863,000 radar frames. Its agreement exceeded all three same-byte controls for 0/6 people. The protocol requires at least +0.5 pp against each control and at least four simultaneous wins for incremental value. [Counts, supports, participant deltas and operating gates](SUMMARY.json)

## Actual packet storage and software cost

| Encoding | Total payload for 6,900 clips (bytes) | Ratio vs float32 |
|---|---:|---:|
| Raw float32 tensor | 1,408,428,000 | 1.00× |
| Lossless DEFLATE | 1,324,122,309 | 1.06× |
| Lossless byte shuffle + DEFLATE | 1,176,731,671 | 1.20× |
| Each four-bit mode | 184,492,200 | 7.63× |

Lossless references include their packet headers and reproduced every input byte; 0 of 6,900 clips also survived an unscaled float16 round trip exactly. Shuffled DEFLATE produced 6.38× as many bytes as the fixed-rate packet. These measurements start with the project's float32 tensor. Sensor ADC words, network framing, radio airtime and device energy were not measured. [Lossless byte references and timings](LOSSLESS.json)

| Encoding | Encoder CPU (s) | Decoder CPU (s) | Independent packet audit CPU (s) | Frozen receiver CPU (s) |
|---|---:|---:|---:|---:|
| Direct linear | 4.46 | 2.26 | 6.20 | 78.27 |
| Direct μ-law | 6.44 | 2.03 | 9.33 | 79.92 |
| Fixed DPCM | 4.62 | 2.80 | 7.31 | 76.82 |
| Adaptive direct/DPCM | 9.83 | 2.86 | 6.61 | 76.70 |

The source-only 96-clip pilot took 5.58 s wall / 5.56 s CPU. Six-fold production took 175.38 s wall and 469.22 s aggregate worker CPU. The raw receiver accounted for 83.30 s CPU. Lossless codec measurement was separate. The 24 first-example packets can be decoded directly from the private bundle. Every clip has a frozen packet hash, size, distortion, original decision and paired predictions. The scorer verified byte-for-byte private readback and reran the saved packet through the receiver for each fold/mode before joining held intents once. No original training was repeated. [Private archive receipt](PRIVATE_READBACK.json) · [Checkpoint and input provenance](FREEZE.json) · [Scorer and replay](../../research/cloud_20261128_echo_codec/release.py)

Predictive radar compression and block quantization have prior art. Earlier project work pooled or truncated range features; this experiment serialized temporal echo packets and measured the resulting open-set commands. [Predictive SAR compression](https://ieeexplore.ieee.org/document/1206721/) · [Radar-cube compression](https://www.ti.com/lit/an/swra663/swra663.pdf) · [Historical range-pooling diagnostic](../../research/RANGE_COMPRESSION_REVIEW.md)

The adaptive encoder achieved the best pooled waveform SNR (18.84 dB) while the µ-law control delivered better command fidelity for every person at 17.91 dB. The evidence supports a conventional low-bandwidth input stage for this vocabulary; it does not establish a new quantization algorithm. The initial byte-only DEFLATE worker encountered a Python module-name collision before loading the clips. The import was isolated and all 6,900 buffers subsequently passed exact recovery. [Execution fix](../../research/cloud_20261128_echo_codec/worker_import.py)
