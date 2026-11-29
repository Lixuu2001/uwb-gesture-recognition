# Preserving open-set decisions when radar packets are lost

When each six-frame block lost two consecutive packets, parity dedicated to coarse echoes preserved **94.18%** of the clean receiver’s commands or silences, versus **93.84%** for interleaved conventional parity and **89.67%** for sequential conventional parity. The candidate gained 0.35 percentage points over the interleaved control (four additional decisions out of 1,152). This fell below the registered 1-point threshold. With a single packet lost per block it also fell 1.48 points behind both conventional codes, outside the 1-point allowance. Close the fixed configuration. [Protocol](../../research/cloud_20261129_erasure/PROTOCOL.md)

In the severe regime, interleaving alone improved command agreement by 4.17 pp over sequential packetization. The coarse-only code lowered waveform MSE by 18.16% relative to interleaved conventional parity, but its correct release on known gestures was 70.32%, versus 71.23% for that control. Decision agreement counts silence as well as commands, including any erroneous decisions shared with clean reception. Neither quantity is a substitute for intent accuracy.

## Equal packet budgets

All three transmitted 75 serialized packets per clip, 450 payload bytes plus 7 header bytes each, totaling 34,275 bytes. Every six-frame block used four data packets and one XOR packet, with no retransmission. Sequential data pairs adjacent frames; interleaved data pairs frames 0/3, 1/4 and 2/5. Conventional parity covers all four data packets. The candidate covers three packets with frame scales, sign and coarse magnitude, so it can recover one coarse loss even if refinement was also lost. Its parity cannot recover a missing refinement packet alone. Unrecovered frames copy the nearest available frame in the same block. All arms wait at most until the same six-frame block ends. These are serialized application bytes and a frame deadline; no link-layer overhead, network latency or power was measured. [Wire format and receiver](../../research/cloud_20261129_erasure/wire.py)

| Link | Parity / frame layout | Clean decisions retained (%) | Known correct (%) | Present-class macro recall (%) | Clean correct known lost (%) | Newly triggered unknown (%) | All unknown false release (%) | Waveform MSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| clean | sequential | 100.00 | 73.50 | 74.31 | 0.00 | 0.00 | 40.65 | 0 |
| clean | interleaved | 100.00 | 73.50 | 74.31 | 0.00 | 0.00 | 40.65 | 0 |
| clean | coarse | 100.00 | 73.50 | 74.31 | 0.00 | 0.00 | 40.65 | 0 |
| single | sequential | 100.00 | 73.50 | 74.31 | 0.00 | 0.00 | 40.65 | 0 |
| single | interleaved | 100.00 | 73.50 | 74.31 | 0.00 | 0.00 | 40.65 | 0 |
| single | coarse | 98.52 | 72.24 | 73.11 | 1.90 | 0.85 | 41.01 | 1.15e-07 |
| sparse | sequential | 98.44 | 72.64 | 73.42 | 1.20 | 0.85 | 40.50 | 7.29e-07 |
| sparse | interleaved | 98.70 | 72.64 | 73.50 | 1.29 | 0.66 | 40.49 | 7.43e-07 |
| sparse | coarse | 98.87 | 72.85 | 73.72 | 0.91 | 0.51 | 40.17 | 6.27e-07 |
| severe | sequential | 89.67 | 69.54 | 70.21 | 8.26 | 4.43 | 39.83 | 9.57e-06 |
| severe | interleaved | 93.84 | 71.23 | 72.22 | 5.06 | 3.10 | 40.99 | 9.72e-06 |
| severe | coarse | 94.18 | 70.32 | 71.25 | 5.12 | 3.44 | 40.85 | 7.96e-06 |

Sparse means that just one of 15 blocks lost an adjacent pair. Severe means every block lost an adjacent pair (30 of 75 packets). Single means one slot was lost in every block. Slot positions vary by clip and block and are identical across arms. The data do not establish the prevalence of any such link condition. Newly triggered unknown uses all truly unknown gestures as its denominator and counts only clean silence changing to an active command. Loss of clean correct known uses clean correctly issued active gestures as its denominator. All observed idle false-release rates were zero.

| Held person | Severe clean decisions retained (%), sequential / interleaved / coarse | Coarse minus interleaved (pp) | Severe correct known (%), interleaved / coarse | Native class supports, IDs 0–11 |
|---|---|---:|---|---|
| 1 | 93.23 / 93.23 / 94.27 | +1.04 | 54.55 / 51.95 | 16, 22, 15, 12, 15, 15, 17, 12, 23, 17, 13, 15 |
| 2 | 89.06 / 93.75 / 93.23 | -0.52 | 87.65 / 86.42 | 21, 14, 14, 17, 23, 23, 19, 21, 22, 18, 0, 0 |
| 3 | 90.10 / 93.75 / 94.27 | +0.52 | 77.33 / 76.00 | 16, 11, 16, 17, 22, 15, 13, 14, 18, 19, 13, 18 |
| 4 | 84.38 / 92.19 / 93.75 | +1.56 | 72.29 / 74.70 | 14, 14, 13, 15, 17, 18, 18, 19, 21, 14, 15, 14 |
| 5 | 93.75 / 95.83 / 96.35 | +0.52 | 66.22 / 63.51 | 15, 12, 16, 15, 17, 17, 21, 15, 19, 16, 13, 16 |
| 6 | 87.50 / 94.27 / 93.23 | -1.04 | 69.33 / 69.33 | 18, 18, 19, 0, 16, 15, 22, 17, 22, 23, 9, 13 |

Each of the six held people provided 192 hash-selected recordings, disjoint from the original model’s four source people and cyclic validation person in that fold. The reference is the original four-bit μ-law receiver with intact packets. Its commands were recovered from archive for all 1,152 recordings. The study averages rates equally across people with support. Users 7–8 were excluded and the six development people were previously studied. Repeated erasure regimes reuse the same clips and checkpoints.

## Reproduction and limits

The source feasibility check used 96 real recordings from person 3 with the held-1 model. Person 3 had been available for host training. MSE against intact four-bit amplitudes in the severe regime was 3.157e−6 for interleaved conventional parity and 2.465e−6 for coarse-only parity. The measured source run took 7.76 s wall and 7.73 s CPU. Systematic single-erasure reconstruction and coarse recovery checks passed. The final replay independently reconstructed waveforms from quantized amplitudes and observable slots on one prespecified recording for each held user and the source set. It verified all twelve mode/regime outputs and native decisions on each. Receiver import naming was repaired before the held-label release. The same predictions and erasure masks remained frozen throughout.

Held execution took 93.13 s wall / 93.03 s CPU across folds. Timed wall/CPU stages were encoding 3.24/3.24 s, link masking, decoding and distortion measurement 19.83/19.82 s, and inference or verified equivalent-output reuse 68.42/68.36 s. Standalone audit took 5.88/5.78 s, joint scoring 0.02/0.02 s. Historical model training, checkpoint construction, shared input checks and archive transport are separate. No weights were refitted. The private archive of source and held decisions, IDs and erasure masks was read back byte-for-byte before release. [Exact paired outcomes](SUMMARY.json) · [Source screen](SCREEN.json) · [File hashes](FREEZE.json) · [Readback](PRIVATE_READBACK.json)

Unequal protection and interleaved XOR have published precedence. The conditional UWB observations support the value of conventional interleaving in the severe test. The additional coarse protection missed the practical gate. [RFC 5109](https://www.rfc-editor.org/rfc/rfc5109)

## Next question

Test a different resource constraint before feature extraction: read exactly one of the three radar views per time step, with a causal controller that sees only previously requested range profiles. Compare a fixed round-robin schedule, a fixed-view schedule and an adaptive schedule driven by elapsed time and range-profile change. Verify the access count and absence of lookahead on source clips, then score clean-command recovery, known correct release and unknown false release. Replaying synchronized recordings estimates the effect of missing observations; it cannot measure hardware power or asynchronous acquisition. Instance-wise selection and same-corpus multiview fusion already exist. The proposed test concerns which frames are actually read inside a gesture at a fixed observation budget. [Earlier view selection review](../cloud_20261011_cost_aware_view_selection_gate/RUN_REPORT.md)
