# One refinement request for an uncertain open-set command

Across six held development people, receiver-triggered refinement used 22,636.1 bytes per clip on average, 15.34% below fixed four-bit μ-law. The final command or silence matched the raw receiver on 98.61% versus 98.91% for four bits, 97.03% for equal-budget random and 96.38% for a fixed mixed-resolution packet.

The four-bit practical gate passed. The selective policy used 5.00% more bytes than the mixed packet, exceeding its 2% allowance. Its decision-specific relevance conditions also missed the mechanism criterion. Each trigger used only the lower-resolution receiver output and its own known validation person. The 6,900 clips come from the same six repeatedly studied development people and one predefined vocabulary. Users 7 and 8 were excluded. Each original model used four source people and the cyclic next validation person. No new fitting or test-person cutoff selection. [Preregistration](../../research/cloud_20261129_packet_refinement/PROTOCOL.md) · [Ablation preregistration](../../research/cloud_20261129_packet_refinement/ABLATION.md)

## Actual packets and live decisions

Send a 20,262-byte three-bit packet for each clip. The receiver considers the admission margin only if the top gesture is active, and the top-two class gap only if the clip passes admission. It compares their lower-tail validation ranks with a frozen cutoff. A request carries 8 bytes, and the reply carries 6,492 bytes of event-bound low bits. A requested event therefore costs 26,762 bytes including both headers and feedback. Decoding the reply reproduced every four-bit waveform value in all evaluated clips. A fixed four-bit packet costs 26,738 bytes. The mixed control costs 21,558 bytes and sends the extra bit every fifth frame. A rank-based random control selects exactly the same number of events within each held person. The expected random result averages over all such subsets. [Packet implementation](../../research/cloud_20261129_packet_refinement/packets.py) · [Request logic](../../research/cloud_20261129_packet_refinement/trigger.py)

| Policy | Requests / clips (%) | Bytes / clip | Final-command agreement (%) | Known commands correctly issued (%) | Unknown gestures issuing an active command (%) |
|---|---:|---:|---:|---:|---:|
| Three-bit first packet alone | 0.00 | 20,262.0 | 95.72 | 71.90 | 38.75 |
| Fixed four-bit μ-law | 0.00 | 26,738.0 | 98.91 | 72.30 | 37.77 |
| Fixed mixed-resolution packet | 0.00 | 21,558.0 | 96.38 | 72.50 | 38.38 |
| Matched-count random, fixed draw | 36.52 | 22,636.1 | 97.17 | 71.97 | 38.49 |
| Admission-only live requests | 43.95 | 23,118.6 | 98.08 | 72.25 | 37.37 |
| Two-boundary requests | 36.52 | 22,636.1 | 98.61 | 72.06 | 37.26 |

The uncompressed reference correctly issued 72.25% of all known active gestures and issued active commands for 37.52% of all unknown active gestures. Agreement credits the same final command or the same silence even if the original receiver was wrong. All percentage results above are user-equal means. Pooled totals below weight larger queues more. Native idle and rejection both suppress dispatch.

| Held person | Requests / events | Net corrected decisions (rescued − newly broken) | Expected net, random | Selective vs four-bit agreement (pp) | Selective vs random expectation (pp) |
|---:|---:|---:|---:|---:|---:|
| 1 | 293 / 1200 | 22 (26 − 4) | 5.37 | +0.00 | +1.39 |
| 2 | 393 / 1000 | 21 (25 − 4) | 11.00 | -0.70 | +1.00 |
| 3 | 461 / 1200 | 45 (47 − 2) | 19.98 | -0.58 | +2.09 |
| 4 | 697 / 1200 | 67 (74 − 7) | 40.08 | -0.17 | +2.24 |
| 5 | 273 / 1200 | 25 (32 − 7) | 5.92 | -0.08 | +1.59 |
| 6 | 398 / 1100 | 22 (25 − 3) | 9.05 | -0.27 | +1.18 |

Of 6,900 clips, 2,515 requested refinement. Of those, 229 recovered the native command and 27 changed an initially matching decision. Total bytes were 156,155,300, versus 184,492,200 for four bits. Relative to four bits, correct-known release changed -0.24 pp and unknown false-command rate -0.52 pp. Worst paired command agreement changed -0.70 pp. [Full paired results, intent supports and counts](SUMMARY.json)

## Equal-budget comparisons

At the same request count the policy gained +1.58 pp over the exact random expectation, with 6/6 strict wins. Against fixed mixed resolution the difference was +2.23 pp in agreement and +5.00% in bytes. Each offline ablation below gets the live policy’s exact realized count. The offline rankings require the complete backlog. The deployed trigger acts on one event at a time.

| Equal-count offline comparator | Live minus comparator agreement (pp) | People improved |
|---|---:|---:|
| Absolute admission margin only | +0.66 | 6 |
| Top-two logit gap only | +0.41 | 5 |
| Two percentiles ignoring decision relevance | -0.21 | 0 |

The live policy beat all three controls for 0/6 people. The comparison separating the two relevance conditions from generic uncertainty selection missed. Progressive feedback based on uncertainty already has precedents; the engineering evidence here concerns serialized X4 echoes and actual open-set commands. [ProgressFTX](https://ieeexplore.ieee.org/abstract/document/9834000/) · [Progressive feature transmission](https://vbn.aau.dk/en/publications/progressive-feature-transmission-for-split-classification-at-the-/)

## Cost and reproduction

The source-only pilot ran on 96 recordings in 4.27 s wall / 4.23 s CPU. On the 400 known validation clips, 79 requests rescued 16 decisions and broke one. Equal-budget random would have netted 2.765 in expectation. Adaptive, mixed and four-bit agreement were 99.25%, 97.50% and 99.00%. Passing this screen activated all six held folds. [Frozen screen](SCREEN.json)

The end-to-end replay actually executed a second receiver pass only for requested events. Nested encoding used 7.49 CPU s, first-pass decoding, inference and the independent empirical-rank calculation 91.32 s, and requested exchanges, decoding and second inference 30.55 s. Fixed four-bit encoding used 7.39 s and decoding/inference 84.93 s. The validation trigger targeted at most 20% of known calibration events. The held request fraction averaged 36.52% and ranged from 22.75% to 58.08% across people. Define payload budgets against the measured workload when interpreting the bandwidth saving. Encoder timing includes constructing all possible reply bytes and the mixed control in memory. Those extra bytes count as transmitted only when actually sent in the tested policy. The replay's independently coded rank calculation is intentionally simple; these CPU measurements describe this implementation. RF energy, round-trip delay and packet loss were not measured. Original training costs are historical. [Live replay timings](LIVE_REPLAY.json)

All stage outputs, sample IDs, role splits, cutoffs, requests and packet hashes were frozen. The private archive was read back byte-for-byte. Independent replay reconstructed all requests and actual final commands before one held-label join. [Private receipt](PRIVATE_READBACK.json) · [Frozen file hashes](FREEZE.json) · [Score release](../../research/cloud_20261129_packet_refinement/release.py)

Close the fixed selective policy under its incremental criteria. Retain the measured saving against four bits and the benefit over random requests. The unconditional two-boundary priority was an offline equal-count comparator. It did not demonstrate an online hard-budget guarantee. The next distinct direction is two-gesture command encoding with an explicit confirmation movement. A source-only feasibility screen should compare a command-specific second gesture, repeating the first, and a common activation delimiter at the same two-movement cost. Isolated clips permit an offline pairing test; continuous false activations and human timing need recorded streams. The earlier repeat-confirmation study and published gesture delimiters are mandatory comparisons for this design. [Earlier repeat experiment](../cloud_20261128_repeat_confirmation/RUN_REPORT.md) · [DoubleFlip gesture delimiter](https://www.ruizlab.org/publications/doubleflip-a-motion-gesture-delimiter-for-mobile-interaction/)
