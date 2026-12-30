# RS experiment results

KITTI full-sequence accuracy is paired with a separate short benchmark (100 images, 99 pairs, five repetitions).

## Unit scale

| Sequence | Version | Applied pairs | APE RMSE (m) | RPE RMSE (m) | Tracking (%) | Inliers (%) | Reprojection (px) | Median time (ms/pair) | IQR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | v1 | 4507/4540 | 59.622 | 0.2842 | 91.59 | 85.19 | N/A | 7.372 | 0.050 |
| 00 | v2 | 4540/4540 | 46.609 | 0.2790 | 91.59 | 86.32 | N/A | 28.844 | 0.256 |
| 02 | v1 | 4660/4660 | 56.493 | 0.2398 | 90.17 | 82.58 | N/A | 8.396 | 0.041 |
| 02 | v2 | 4660/4660 | 58.937 | 0.2370 | 90.17 | 83.88 | N/A | 28.884 | 0.056 |
| 05 | v1 | 2689/2760 | 35.582 | 0.2698 | 92.50 | 86.88 | N/A | 7.677 | 0.019 |
| 05 | v2 | 2760/2760 | 42.297 | 0.3010 | 92.50 | 88.03 | N/A | 28.396 | 0.051 |

## Local scale

| Sequence | Version | Applied pairs | APE RMSE (m) | RPE RMSE (m) | Tracking (%) | Inliers (%) | Reprojection (px) | Median time (ms/pair) | IQR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | v1 | 4511/4540 | 188.130 | 0.8082 | 91.59 | 85.18 | 1.448 | 7.964 | 0.038 |
| 00 | v2 | 4511/4540 | 172.443 | 0.7479 | 91.59 | 86.31 | 1.392 | 29.552 | 0.050 |
| 02 | v1 | 4540/4660 | 238.696 | 1.0620 | 90.17 | 82.89 | 1.433 | 9.127 | 0.189 |
| 02 | v2 | 4540/4660 | 232.243 | 1.0568 | 90.17 | 84.21 | 1.372 | 29.693 | 0.257 |
| 05 | v1 | 2691/2760 | 159.125 | 0.7989 | 92.50 | 86.83 | 1.452 | 8.457 | 0.029 |
| 05 | v2 | 2691/2760 | 123.428 | 0.6450 | 92.50 | 87.99 | 1.392 | 29.383 | 0.084 |

## Clean-build memory check (KITTI 00, local, paired V1/V2)

| Images | Wall time (s) | Peak RSS (MiB) |
|---:|---:|---:|
| 100 | 5.06 | 57.77 |
| 4541 | 187.04 | 67.17 |

## TUM RGB-only smoke test (100 images, unit scale)

| Version | Applied pairs | Tracking (%) | Inliers (%) |
|---|---:|---:|---:|
| v1 | 75/99 | 99.31 | 91.38 |
| v2 | 99/99 | 99.31 | 93.52 |

## Interpretation

- APE and one-frame translational RPE use the prior offline Sim(3) alignment. They are not estimates of metric scale from the monocular images.
- Tracking and inlier percentages pool the observed counts over all frame pairs. Reprojection is the mean of available accepted-pair means; N/A denotes missing or undefined measurements, including unit mode.
- Processing times are medians/IQRs of the five run means, not full-sequence wall-clock times; image loading and file output are excluded.
- Local scale can collapse over long sequences despite a high acceptance rate. The block distance ratios in scale_drift.csv use unaligned trajectories in arbitrary scale and are diagnostic only.
- Two peak RSS measurements do not prove the absence of memory leaks. TUM is an integration check, not a quantitative accuracy benchmark.
- The original benchmark manifest records the commit and dirty-tree status at execution time; the later validation commit must not be substituted for it.
