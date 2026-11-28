# Observability of articulated finger motion after matching range spread

At 20 dB, accounting for echo spread reduced ideal-observer discrimination to 56.09–63.02% across the four nominal X4 settings. The prespecified minimum was 75% in every setting. This closed the two-link simulation as a pretraining target. The result tests nine-frame positive incoherent pulse mixtures, paired gains and independent per-cell Gaussian noise. The observer knows both noiseless templates and their covariance. Human tissue, multipath, coherent phase and real noise could change the answer. [Protocol and implementation](../../research/cloud_20261128_articulation/SCREEN.md)

256 source geometries and 256 new geometries used distinct angle and scale ranges, with paired flexed versus control observations. Rigid matches the weighted centroid and gain, while spread-matched also matches the weighted range variance frame by frame. Full profile uses a trained ridge classifier on seven-bin means. Summary uses total positive mass, centroid and width. All percentages in this table discriminate simulated motion.

| Pulse | FWHM (mm) | SNR (dB) | Control | Ideal observer (%) | Profile (%) | Summary (%) |
|---|---:|---:|---|---:|---:|---:|
| gauss | 99.93 | 20 | rigid | 85.25 | 49.02 | 50.98 |
| gauss | 99.93 | 20 | matched | 56.09 | 50.78 | 50.78 |
| gauss | 99.93 | 30 | rigid | 99.67 | 46.48 | 46.88 |
| gauss | 99.93 | 30 | matched | 68.06 | 46.29 | 47.07 |
| gauss | 74.95 | 20 | rigid | 93.49 | 52.15 | 50.78 |
| gauss | 74.95 | 20 | matched | 62.19 | 50.39 | 52.34 |
| gauss | 74.95 | 30 | rigid | 99.99 | 48.24 | 53.12 |
| gauss | 74.95 | 30 | matched | 80.94 | 49.22 | 52.34 |
| sinc | 99.93 | 20 | rigid | 87.16 | 46.88 | 49.61 |
| sinc | 99.93 | 20 | matched | 56.47 | 46.88 | 49.22 |
| sinc | 99.93 | 30 | rigid | 99.81 | 51.76 | 50.59 |
| sinc | 99.93 | 30 | matched | 69.03 | 52.93 | 50.39 |
| sinc | 74.95 | 20 | rigid | 94.84 | 52.54 | 53.32 |
| sinc | 74.95 | 20 | matched | 63.02 | 50.00 | 51.76 |
| sinc | 74.95 | 30 | rigid | 100.00 | 49.02 | 48.63 |
| sinc | 74.95 | 30 | matched | 82.16 | 48.05 | 51.56 |
| gauss | 10.00 | 30 | rigid | 100.00 | 51.37 | 50.59 |
| gauss | 10.00 | 30 | matched | 100.00 | 50.39 | 50.78 |

At 10 mm and 30 dB, the spread-matched ideal observer reached effectively 100%, yet the profile classifier reached only 50.39%. Its poor transfer across the geometry shift limits conclusions from that classifier. At 30 dB the ideal observer also exceeded 75% under both 75-mm pulse models. The 20 dB result therefore bounds this specific experiment. No human recognition accuracy was estimated.

Pilot, production and fresh replay took 0.152/0.152, 1.759/1.754 and 1.799/1.793 s wall/CPU, respectively. Replay matched the full artifact byte for byte. Independent scalar-template checks covered 18 settings and Monte Carlo agreement with the ideal observer was within 0.0011 probability. One owner-only 343,916-byte archive passed raw readback before the joint score. [Costs](COST.json) · [Audit](AUDIT.json) · [Private readback](PRIVATE_READBACK.json) · [Scores](SUMMARY.json)
