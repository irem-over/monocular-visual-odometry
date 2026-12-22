# Refactoring and Regression Evaluation

## Experimental setup

- Dataset: KITTI Odometry, Sequence 00 (4541 frames, 4540 consecutive pairs).
- Evaluation: evo, Sim(3) Umeyama alignment with global scale correction.
- Metrics: translational APE RMSE and translational RPE RMSE (delta = 1 frame), in metres.
- Custom configuration: five-point solver, RANSAC, SVD-based pose recovery and DLT triangulation; squared normalized Sampson threshold = 1e-6.
- Baseline: OpenCV essential matrix estimation and pose recovery.
- Both pipelines use FAST and pyramidal Lucas–Kanade tracking.
- Validation date: 2026-12-22. Code revision: `cb1fe95`.

## Automated tests

All nine CTest targets passed in 3.39 seconds in the recorded final test run: KITTI loader, calibration, pose loading, KITTI dataset, five-point solver, essential RANSAC, pose recovery, feature tracking and pose chaining.

The controlled image translation test produced a median tracking error of 0.000356567 pixels. Three additional exact synthetic geometry scenarios reported essential matrix similarities of 1 at the displayed precision.

The noisy RANSAC scenario used 80 genuine and 20 incorrect correspondences, Gaussian noise with standard deviation 0.0005 in normalized image coordinates, and a squared Sampson threshold of 5e-6.

| Metric | Observed | Acceptance criterion |
|---|---:|---:|
| Correctly classified inliers | 80/80 | >= 72/80 |
| Rejected outliers | 19/20 | >= 18/20 |
| Essential matrix similarity | 0.999964 | >= 0.95 |
| Mean Sampson error | 3.32091e-7 | < 5e-6 |

## Full-sequence regression

Historical reference values are taken from `custom_evaluation.md`.

| Metric | Baseline before | Baseline after | Custom before | Custom after |
|---|---:|---:|---:|---:|
| Successful pairs | 4513 | 4514 | 4540 | 4540 |
| Skipped pairs | 27 | 26 | 0 | 0 |
| Saved poses | 4541 | 4541 | 4541 | 4541 |
| APE RMSE (m) | 52.046628 | 55.023568 | 49.349787 | 48.760743 |
| RPE RMSE (m) | 0.275954 | 0.279430 | 0.280014 | 0.279255 |

The final custom run reported 14262038 total RANSAC inliers, compared with 14403221 in the historical threshold experiment. Both final trajectory files contained 4541 rows with 12 fields per row.

Baseline APE and RPE increased by approximately 5.72% and 1.26%, respectively. Custom APE and RPE decreased by approximately 1.19% and 0.27%, respectively. The baseline regression is recorded rather than treated as evidence of unchanged accuracy. No quantitative regression acceptance limit was established in advance.

## Reproduction

Run from the repository root with the KITTI dataset installed and evo available:

```sh
mkdir -p results/final_validation
./build/monocular_vo data/kitti 00 results/final_validation/baseline_full.txt
./build/monocular_vo_custom data/kitti 00 results/final_validation/custom_full.txt 0 1e-6 custom custom

for experiment in baseline_full custom_full; do
    evo_ape kitti data/kitti/poses/00.txt "results/final_validation/${experiment}.txt" --align --correct_scale
    evo_rpe kitti data/kitti/poses/00.txt "results/final_validation/${experiment}.txt" --align --correct_scale --pose_relation trans_part --delta 1 --delta_unit f
done
```

The generated trajectories are retained locally; this document records the measured results.

## Limitations

- The regression comparison covers Sequence 00 only. The selected threshold was previously evaluated on the same sequence and is not independently validated here.
- Feature filtering and pose acceptance conditions changed during refactoring. Their individual effects on trajectory accuracy have not been isolated.
- The comparison evaluates complete VO pipelines, not the five-point solver in isolation.
- Successful pose estimation does not guarantee an accurate pose.
- Synthetic tests do not establish general robustness to real-world noise or degeneracy.
- Global scale correction is applied during evaluation; metric scale is not recovered internally.
- Persistent sparse mapping, multi-view refinement and UAV-specific validation are outside the scope of this regression evaluation.
