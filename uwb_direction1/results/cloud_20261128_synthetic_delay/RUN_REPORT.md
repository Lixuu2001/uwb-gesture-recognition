# Synthetic delay pretraining and six-person recognition

The locally trained encoder learned the synthetic task (560/560 on fresh ordered signals). Its features combined with the frozen supervised GAP64 readout reached **93.7412%** across six development people. The identical randomly initialized encoder reached **94.0162%** and the unchanged GAP ridge reached **93.8432%**. The registered spending gate failed. This closes the fixed delay-pretraining configuration.

## Experiment identity

For each synthetic example we generated a new smooth waveform and varied its signed delay across nine range bands. A compact convolutional model predicted one of seven delays. A matched arm had the same initial weights, 128 updates, labels, sample values and minibatches, with an independent permutation of the range-band order for each example. A third encoder kept initialization weights. All real-data feature banks used fixed per-record normalization. Each receiver contributed its own features. The direct lag control used adjacent-band correlations on the same real power map. Historical MantisPlus is a separate published checkpoint. The author's public model card lists a 32.5 MB weights file; this execution host again returned HTTP 403 on the official host. No MantisPlus transfer accuracy has been measured. [Registration](../../research/cloud_20261128_synthetic_delay/PROTOCOL.md) · [Implementation](../../research/cloud_20261128_synthetic_delay/experiment.py) · [Author weights](https://huggingface.co/paris-noah/MantisPlus/blob/main/model.safetensors)

On the fresh balanced synthetic set, ordered training gave 100% on ordered inputs and 32.32% on shuffled inputs. Shuffled training gave 14.29% and 47.50% respectively. The initialized model gave 11.07% and 13.57%. These are synthetic pretext accuracies. [Pretext results in ordered/shuffled input order](PRETEXT.json)

## Recognition on the complete development cohort

For held person h, the next person cyclically had the validation role of the frozen GAP backbone. The remaining four supplied all downstream standardization and ridge coefficients. The ordered, shuffled, random and lag arms each concatenate their corresponding features to the same fold's frozen GAP features. Pooled uses GAP features alone with the same ridge. Native uses the original GAP64 logits. Standalone uses ordered synthetic features alone. All 6,900 IDs were frozen before scoring. User 7–8 data were excluded. Historical eight-person results are exploratory.

| Held person | N | Missing class | ordered | shuffled | random | lag | pooled | native | standalone |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1200 | none | 98.5000 | 98.5000 | 98.6667 | 98.5000 | 98.4167 | 98.4167 | 77.5833 |
| 2 | 1000 | 10,11 | 98.5000 | 98.3000 | 98.4000 | 98.6000 | 98.4000 | 98.7000 | 80.5000 |
| 3 | 1200 | none | 90.4167 | 90.2500 | 90.3333 | 90.1667 | 90.4167 | 90.0000 | 76.0000 |
| 4 | 1200 | none | 95.5833 | 95.3333 | 95.1667 | 94.9167 | 94.8333 | 94.2500 | 76.6667 |
| 5 | 1200 | none | 96.0833 | 95.9167 | 96.1667 | 96.0000 | 96.0833 | 96.0000 | 86.2500 |
| 6 | 1100 | 3 | 83.3636 | 84.0909 | 85.3636 | 84.5455 | 84.9091 | 84.6364 | 64.2727 |
| mean |  |  | 93.7412 | 93.7318 | 94.0162 | 93.7881 | 93.8432 | 93.6672 | 76.8788 |
| worst |  |  | 83.3636 | 84.0909 | 85.3636 | 84.5455 | 84.9091 | 84.6364 | 64.2727 |

Accuracy divides the number correct by the number of clips. Present-class macro recall averages class recalls over the classes observed on that person. All present classes had 100 clips, so the two measures coincide here. The summary includes the full support vectors, per-class recalls and per-person differences for all registered comparators. Class indices are zero-based. [Joint score](SUMMARY.json)

| Comparator | Mean difference (pp) | Worst difference (pp) | Wins / ties / losses |
|---|---|---|---|
| shuffled | +0.0093 | -0.7273 | 4 / 1 / 1 |
| random | -0.2750 | -2.0000 | 3 / 0 / 3 |
| lag | -0.0470 | -1.1818 | 3 / 1 / 2 |
| pooled | -0.1020 | -1.5455 | 3 / 2 / 1 |
| native | +0.0740 | -1.2727 | 4 / 0 / 2 |

The rule required at least +0.5 pp on the equal-person mean, four strict wins and worst paired loss no larger than 2 pp against every main comparator. The ordered arm gained 0.0093 pp over shuffled training and lost 0.2750 pp relative to its random initialization. The largest loss relative to initialization was 2.0000 pp on person 6. That person's 83.3636% was the primary arm's lowest accuracy. The random arm remains a control. There is no demonstrated incremental accuracy or original contribution for this configuration.

## Post-score source diagnostic

After release we checked how closely the generator's constant-delay assumption describes the X4 signals. For each receiver and each of three time blocks we identified the best shared correlation lag and asked what fraction of the eight adjacent band pairs selected that same lag on their own. We used the same seven lags and central 24 samples per block as the direct lag control. This independent descriptive test used a previously frozen balanced set of 880 clips from source people 3–6. It affected no model, threshold or release decision.

Average agreement was 62.89% on ordered synthetic inputs, 37.86% after synthetic band shuffling, and 41.78% on source radar clips. Across the four people real agreement ranged from 41.11% to 42.20%. The best shared lag was zero in 79.34% of real receiver/time blocks and 12.56% on ordered synthetic inputs. This documents a mismatch on the chosen observable; it cannot identify physical hand velocity or establish the cause of the accuracy result. The diagnostic replayed exactly. [Diagnostic values](SOURCE_DIAGNOSTIC.json) · [Code](../../research/cloud_20261128_synthetic_delay/check_domain.py)

## Costs and private recovery

The real pilot projected 107.43 s wall and 106.88 s CPU for two runs under the 1200 s cap. Production cost 7.83/7.80 s wall/CPU in the experiment process, including 1.50/1.50 s for synthetic training and 3.02/3.01 s for feature extraction. Across all six folds the ridge fits cost 0.60 CPU s; downstream inference on the cached features cost 0.03 CPU s. The historical frozen backbone and its extraction cost are separate (99.03 CPU s for feature extraction). Fresh full replay took 8.02/8.01 s and audit took 0.69/0.69 s. Independent release took 2.26/2.26 s including interpreter startup. All class decisions were verified by argmax on the recomputed scores. The audit checked byte identities for the 15 replayed artifacts, feature extraction from stored weights on a separate source batch, native output identity, canonical IDs, and independent affine score reconstruction. The two private chunks totaled 14,234,814 bytes. Whole-archive readback and per-chunk comparison succeeded before the single new score release. The post-release diagnostic is separate from the blind archive. [Pilot, costs and per-fold timing](COST.json) · [Audit](AUDIT.json) · [Private archive proof](PRIVATE_READBACK.json) · [Historical extraction](../cloud_20261128_bit_error_dependence/COST.json)

## Next question

Can a person's fast-time spectral coloration measured on some gestures predict their spectrum on *different* gestures after accounting for gesture and overall energy? Test the premise on source people before defining a recognition method. The original range-frequency experiment studied low/high DCT bands and the empty-class whitening study estimated a pooled noise spectrum. A disjoint-gesture prediction of a person-specific log-spectral profile would test a different premise. Include overall gain and a shuffled person assignment as controls and measure whether subtraction also removes gesture information. The signal may include posture, subject, background and device effects. Any deployment rule must work on one clip without a held person's labeled calibration or a test batch. Cepstral radar features are established; an invertible change of coordinates alone offers no new information. [Range-frequency history](../cloud_20261003_range_frequency/RUN_REPORT.md) · [Whitening history](../../research/EMPTY_WHITEN_REVIEW.md) · [Radar spectral precedents](https://doi.org/10.1049/iet-rsn.2015.0113)
