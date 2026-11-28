# Five examples as an enrollment warning for unseen performers

In 138 evaluable five-shot enrollment proposals, a warning when at least three examples triggered a base gesture flagged 59 of 71 collision-prone proposals and unnecessarily flagged 18 of 67 lower-risk proposals. The person-shift forecast flagged 59 of 71 and unnecessarily flagged 19 of 67. Its mean squared fraction error was 0.06309, compared with 0.06522 for raw counts and 0.05850 for Laplace-smoothed counts. The registered forecast missed its continuation criteria.

A collision-prone proposal is one whose old recognizer accepts at least half of the held person’s clips as any old gesture. The operator would see the warning when registering a gesture. The experiment measured warning outcomes and did not implement automatic refusals or measure user responses. Six held development people and four fixed base vocabularies create 144 proposals. Six lacked a matching gesture from the held person. Each eligible gesture has the same weight within its vocabulary/person cell. The 24 cells contribute equally. Counts and precision/recall use the 138 evaluable proposals directly. These repeated people and overlapping vocabularies make this a retrospective development evaluation.

| Advisory rule | Fraction MSE ↓ | Fraction MAE ↓ | Warning error ↓ (%) | Missed / 71 | Unnecessary / 67 | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Five-shot count | 0.06522 | 0.17856 | 22.22% | 12 | 18 | 76.62% | 83.10% |
| Laplace-smoothed count | 0.05850 | 0.19607 | 22.22% | 12 | 18 | 76.62% | 83.10% |
| Continuous margin | 0.06385 | 0.17922 | 22.08% | 12 | 18 | 76.62% | 83.10% |
| Continuous margin with person shifts | 0.06309 | 0.18089 | 22.92% | 12 | 19 | 75.64% | 83.10% |
| Constant 0.5 | 0.13179 | 0.32750 | 49.44% | 0 | 67 | 51.45% | 100.00% |
| Always warn | — | — | 49.44% | 0 | 67 | 51.45% | 100.00% |
| Never warn | — | — | 50.56% | 71 | 0 | — | 0.00% |

For each new gesture, the five examples came from four source people where possible. The frozen old recognizer supplied a distance above or below its known-class cutoff. The candidate adjusted each score by the changes observed between source people performing the same base gesture, then averaged estimated acceptance probabilities. The unshifted arm used the same scale and weights. The raw-count warning triggers at three of five examples. Smoothing the count changes its probability estimate and preserves the same yes/no decisions. Error definitions, missing gestures and proposal-level results are archived. [Detailed results](SUMMARY.json)

| Held person | Raw count MSE | Shifted MSE | Raw minus shifted |
|---|---:|---:|---:|
| 1 | 0.02446 | 0.03017 | -0.00571 |
| 2 | 0.11660 | 0.11177 | +0.00484 |
| 3 | 0.09563 | 0.08017 | +0.01546 |
| 4 | 0.03419 | 0.02765 | +0.00654 |
| 5 | 0.03213 | 0.03236 | -0.00023 |
| 6 | 0.08831 | 0.09642 | -0.00811 |

| Vocabulary | Raw count MSE | Shifted MSE | Raw minus shifted |
|---|---:|---:|---:|
| 2 | 0.06638 | 0.05909 | +0.00729 |
| 3 | 0.06868 | 0.06385 | +0.00484 |
| 4 | 0.06150 | 0.06904 | -0.00754 |
| 5 | 0.06432 | 0.06038 | +0.00394 |

The mean squared-error improvement over raw counts was 0.00213 against a prespecified 0.01 minimum. Three of six person means and three of four vocabulary means improved. Unshifted continuous margins had slightly higher MSE, smoothed counts had lower MSE, and the warning loss increased. The equal-cost warning error for raw counts was 22.22%, compared with 49.44% for always warning and 50.56% for never warning. Five-shot counts therefore provide a practical benchmark even though more elaborate transfer of base-gesture score shifts did not improve the decision. The evaluation demonstrates no change in gesture recognition accuracy.

The pilot took 6.70 wall seconds and was reused. Pilot plus all production cells took 144.4 CPU seconds. The remaining 23 cells took 78.5 wall seconds in parallel. Previously trained checkpoints and original model training costs are separate. Source IDs and model bindings, per-example margins, simulated shifts and forecasts were frozen and privately read back before a single per-gesture outcome join. All probabilities were checked by a second implementation. Users 7–8 were excluded. Prior eight-person results are exploratory.

Gesture-design conflict feedback has precedents such as PolyRec GDT. Reference-sample quality as a predictor of future recognition utility is established in biometrics. These studies motivate enrollment feedback; the current development result does not establish originality. [PolyRec GDT](https://onlinelibrary.wiley.com/doi/full/10.1002/spe.3024) · [NIST biometric quality](https://www.nist.gov/programs-projects/biometric-quality)

Close the person-shift predictor and retain the five-example count as the advisory baseline. The next distinct test is whether feedback can name the specific conflicting old gesture. Check the existing dominant-class warning, then preregister a matched test of top-conflict naming, coverage and wrong-name cost. Permit explicit abstention and count all eligible proposals; avoid score-threshold tuning on these cases.

[Preregistration](../../research/cloud_20261128_collision_forecast/PROTOCOL.md) · [Private readback](PRIVATE_READBACK.json)
