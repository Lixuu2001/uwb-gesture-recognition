# Person-specific fast-time spectral coloration across disjoint gestures

Across 880 real recordings from four source people, a person's spectral shape estimated on one set of gestures explained **38.34%** of their centered spectral difference on the other set. A projection fitted on three people removed **34.76%** of that difference on an excluded fourth person, alongside **28.51%** of the squared differences between that person's gesture means. The registered selectivity limit was 10%. This closes the proposed spectral suppression configuration at the source stage.

## What was predicted

Each clip supplied one 282-coordinate vector covering three receivers and 94 positive fast-time frequency bins per receiver. The profile used the log of average power across slow-time frames and removed the broadband gain of each receiver. The FFT ran along the 189 range bins. The identity test asked whether the gesture-centered profile of a person could be predicted from a disjoint set of gestures of the *same* person. A receiver-specific scalar gain accounts for zero of the residual shape by construction. Mismatching the known identities gave a second control. The equal mean advantage over that control can exceed 100% because a wrong template can produce larger error than predicting zero. Both directions of the gesture split were used. [Registration](../../research/cloud_20261128_spectral_color/SCREEN.md)

| Person | Shape recovered (%) | Advantage over mismatched profiles (% of target energy) | Person energy removed (%) | Gesture energy removed (%) |
|---|---:|---:|---:|---:|
| 3 | 28.93 | 168.38 | 41.89 | 33.36 |
| 4 | 25.81 | 165.23 | 48.22 | 13.04 |
| 5 | 33.38 | 162.97 | 43.55 | 26.63 |
| 6 | 65.25 | 122.39 | 5.37 | 41.01 |
| Equal mean | 38.34 | 154.74 | 34.76 | 28.51 |

The second test learned the projection from only three people and one subset of gestures. Both the fourth person and the evaluation gestures were excluded from that fit. Its numerator was projected squared energy; gesture and person contrasts have separate denominators. Projection removed more person than gesture energy for 3/4 participants. Gesture contrast retention averaged 71.49%. These are descriptive contrasts among gesture means. They cannot establish physical channel identity or an effect on recognition accuracy. No outer user was scored and users 7–8 supplied no data. Historical eight-person recognition remains exploratory. [Both split directions, ranks and results](SOURCE_CHECK.json)

## Reproduction

The source-only pilot took 5.57 s wall. Production took 2.61/2.60 s wall/CPU and independent replay 2.45/2.45 s. All totals include raw file identity checks. Direct complex sinusoidal projections, explicit broadband rescaling and log-spectrum reconstruction passed. All numerical materials and results matched the fresh replay byte-for-byte. The owner-private archive of 2,056,231 bytes was read back and verified. [Implementation](../../research/cloud_20261128_spectral_color/screen.py) · [Cost](COST.json) · [Archive proof](PRIVATE_READBACK.json)
