# Custom Visual Odometry Evaluation

## Experimental Setup

- Dataset: KITTI Odometry, Sequence 00
- Total frames: 4541
- Frame pairs: 4540
- Feature detection: FAST
- Feature tracking: Pyramidal Lucas–Kanade
- Custom essential matrix estimation: Five-point solver with RANSAC
- Pose recovery: SVD decomposition and cheirality check
- Triangulation: Direct Linear Transform (DLT)
- Evaluation tool: evo
- Alignment: Sim(3) with global scale correction
- RPE interval: 1 frame

## 1. Sampson Error Threshold Evaluation

| Threshold | Total inliers | APE RMSE (m) | Translational RPE RMSE (m) |
|---|---:|---:|---:|
| 1e-6 | 14403221 | 49.349787 | 0.280014 |
| 2e-6 | 14803544 | 51.379091 | 0.281701 |
| 3e-6 | 14998976 | 53.229576 | 0.282851 |
| 1e-5 | 15539050 | 59.249778 | 0.291494 |
| 5e-5 | 16272604 | 146.112201 | 0.424182 |

All threshold experiments successfully processed 4540 frame pairs.

Among the tested thresholds, 1e-6 produced the lowest trajectory errors on Sequence 00. A larger inlier count did not necessarily correspond to better motion estimation accuracy.

## 2. Hybrid Component Evaluation

The essential matrix estimation and pose recovery components were independently replaced with their OpenCV counterparts to investigate their effects on trajectory accuracy.

| Experiment | Essential + RANSAC | Pose Recovery | APE RMSE (m) | RPE RMSE (m) | Skipped pairs |
|---|---|---|---:|---:|---:|
| A | OpenCV | OpenCV | 52.046628 | 0.275954 | 27 |
| B | OpenCV | Custom | 52.171981 | 0.281677 | 0 |
| C | Custom | OpenCV | 49.283673 | 0.273915 | 30 |
| D | Custom | Custom | 49.349787 | 0.280014 | 0 |

The custom essential matrix estimation and RANSAC component reduced both APE and RPE in the hybrid comparisons.

The custom pose recovery component accepted more frame pairs but produced slightly higher trajectory errors than its OpenCV counterpart.

## 3. Depth Filtering Experiment

A maximum normalized depth threshold of 50 was evaluated while retaining the existing majority-based cheirality acceptance criterion.

| Configuration | APE RMSE (m) | RPE RMSE (m) | Skipped pairs |
|---|---:|---:|---:|
| Without depth filtering | 49.349787 | 0.280014 | 0 |
| With depth filtering | 72.704085 | 0.295931 | 323 |

The tested depth filtering configuration increased trajectory errors and rejected substantially more frame pairs. Therefore, this experimental modification was reverted.

## 4. Baseline and Custom VO Comparison

| Metric | OpenCV Baseline | Custom VO |
|---|---:|---:|
| APE RMSE (m) | 52.046628 | 49.349787 |
| Translational RPE RMSE (m) | 0.275954 | 0.280014 |
| Successful frame pairs | 4513 | 4540 |
| Skipped frame pairs | 27 | 0 |
| Saved poses | 4541 | 4541 |

The custom configuration with a Sampson threshold of 1e-6 achieved approximately 5.18% lower APE RMSE and 1.47% higher translational RPE RMSE than the OpenCV baseline.

## 5. Limitations

- The threshold and hybrid experiments were conducted on KITTI Sequence 00 only.
- OpenCV and custom RANSAC implementations use different threshold definitions and sampling strategies.
- Pose recovery acceptance criteria differ between the implementations.
- The hybrid experiments evaluate complete components rather than isolating the five-point solver alone.
- Global scale correction is applied during evaluation; metric scale is not recovered internally by the monocular VO pipeline.
- The best-performing threshold on Sequence 00 may not generalize to other sequences.

## 6. Implementation Decisions

- Retain the custom five-point solver and RANSAC implementation.
- Retain SVD-based pose recovery and DLT triangulation.
- Retain the hybrid evaluation functionality.
- Revert the experimental maximum-depth filter.
- Keep the existing default Sampson threshold until further multi-sequence validation.