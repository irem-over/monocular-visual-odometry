# Week 12 — Trajectory Evaluation and Scale Analysis

## 1. Objective

The objective of Week 12 is to validate global pose chaining, compare the OpenCV baseline with the custom monocular visual odometry pipeline, and investigate the effect of unknown translation scale on trajectory accuracy.

The evaluation extends the previous KITTI sequence 00 experiments to sequences 02 and 05.

## 2. Experimental Configuration

- Dataset: KITTI Odometry
- Sequences: 00, 02, 05
- Baseline: OpenCV essential matrix estimation and pose recovery
- Custom: Five-point essential matrix solver, RANSAC and custom pose recovery
- Custom RANSAC threshold: 1e-6 (squared normalized Sampson error)
- Evaluation tool: evo
- Alignment: Sim(3) Umeyama alignment
- APE: Translation part
- RPE: Translation part, consecutive frame pairs (delta = 1 frame)

The custom threshold was selected during previous experiments on sequence 00 and was kept unchanged for sequences 02 and 05.

## 3. Pose Chaining

Both pipelines use a shared pose-chaining implementation to accumulate relative camera transformations in the world coordinate system.

The initial camera pose is represented by an identity rotation and zero translation. When pose estimation fails, the previous global pose is retained to preserve frame correspondence.

Pose chaining was validated through unit tests covering translation direction, pure rotation, transformation composition and rotation matrix properties.

## 4. Pose Estimation Results

| Sequence | Frames | Attempted pairs | Baseline successful | Baseline skipped | Custom successful | Custom skipped |
|---|---:|---:|---:|---:|---:|---:|
| 00 | 4541 | 4540 | 4514 | 26 | 4540 | 0 |
| 02 | 4661 | 4660 | 4660 | 0 | 4660 | 0 |
| 05 | 2761 | 2760 | 2708 | 52 | 2760 | 0 |
| Total | 11963 | 11960 | 11882 | 78 | 11960 | 0 |

Both methods produced one saved pose per input frame.

The baseline successfully estimated motion for approximately 99.35% of the attempted frame pairs, while the custom pipeline returned a motion estimate for every attempted pair.

A successful estimation does not necessarily imply an accurate motion estimate.

## 5. Trajectory Accuracy

### 5.1 Absolute Pose Error

APE RMSE after Sim(3) alignment:

| Sequence | Baseline (m) | Custom (m) | Custom error reduction |
|---|---:|---:|---:|
| 00 | 55.023568 | 48.760743 | 11.38% |
| 02 | 56.570974 | 46.024002 | 18.64% |
| 05 | 33.420585 | 33.868348 | -1.34% |

The custom pipeline achieves lower global position error on sequences 00 and 02. The baseline performs slightly better on sequence 05.

### 5.2 Relative Pose Error

Translational RPE RMSE with a one-frame interval:

| Sequence | Baseline (m) | Custom (m) |
|---|---:|---:|
| 00 | 0.279430 | 0.279255 |
| 02 | 0.237788 | 0.234849 |
| 05 | 0.277459 | 0.298163 |

The methods demonstrate comparable local translation accuracy on sequences 00 and 02. The baseline achieves lower local translation error on sequence 05.

### 5.3 Trajectory Comparison

#### Sequence 00

![Sequence 00 trajectory](week12/plots/sequence_00_trajectory_trajectories.png)

#### Sequence 02

![Sequence 02 trajectory](week12/sequence_02/plots/trajectory_trajectories.png)

#### Sequence 05

![Sequence 05 trajectory](week12/sequence_05/plots/trajectory_trajectories.png)

Both methods reconstruct the general trajectory geometry but exhibit accumulated position errors and distortions.

A single global scale correction cannot compensate for variations in the true translation magnitude between consecutive frames.

## 6. Oracle Scale Experiment

### 6.1 Purpose

Monocular essential matrix decomposition provides translation direction but cannot independently recover metric translation magnitude.

A controlled experiment was performed on sequence 00 to investigate trajectory accuracy when the true per-frame translation magnitudes are available.

### 6.2 Method

The Python script `scripts/oracle_scale.py` reconstructs the estimated trajectory using:

- Original estimated translation directions
- Ground-truth translation magnitudes
- Original estimated rotation matrices

Missing translation directions are retained as zero-displacement steps.

The reconstructed trajectories are evaluated using SE(3) alignment without additional global scale correction.

### 6.3 Validation

Numerical checks confirmed that:

- Original rotation matrices were preserved.
- Valid translation step magnitudes matched the corresponding ground-truth magnitudes.
- Missing translation directions remained zero.
- Both reconstructed trajectories contained 4541 poses.

### 6.4 Results

| Metric | Baseline Sim(3) | Baseline oracle | Custom Sim(3) | Custom oracle |
|---|---:|---:|---:|---:|
| APE RMSE (m) | 55.023568 | 11.537249 | 48.760743 | 4.458480 |
| RPE RMSE (m) | 0.279430 | 0.032414 | 0.279255 | 0.021896 |

Trajectory lengths after oracle scaling:

| Trajectory | Length (m) |
|---|---:|
| Ground truth | 3724.187 |
| Baseline | 3723.249 |
| Custom | 3724.187 |

![Oracle scale trajectory](week12/oracle_scale/00/plots/trajectory_trajectories.png)

The oracle scale experiment substantially reduces trajectory errors for both methods.

Under oracle scale conditions, the custom pipeline achieves approximately 61.36% lower APE RMSE and 32.45% lower translational RPE RMSE than the baseline.

These results suggest that unknown per-frame translation magnitude is a major contributor to the observed trajectory errors.

### 6.5 Limitations

Oracle scaling uses ground-truth information that is unavailable during independent monocular visual odometry.

Therefore, these results must not be interpreted as autonomous metric-scale recovery or independent monocular VO accuracy.

The original and oracle-scaled trajectories also use different alignment conditions. Their error differences should not be interpreted as an exact decomposition of scale-related error.

## 7. Reproduction

Run the following commands from the repository root.

### Build and test

```bash
cmake --build build --parallel
ctest --test-dir build --output-on-failure
source evo312/bin/activate
```

### Generate trajectories

```bash
for seq in 00 02 05; do
    dir="results/week12/reproduction/$seq"
    mkdir -p "$dir"

    ./build/monocular_vo \
        data/kitti "$seq" "$dir/baseline.txt"

    ./build/monocular_vo_custom \
        data/kitti "$seq" "$dir/custom.txt" \
        0 1e-6 custom custom
done
```

### Evaluate trajectories

```bash
export MPLBACKEND=Agg

for seq in 00 02 05; do
    dir="results/week12/reproduction/$seq"
    ref="data/kitti/poses/$seq.txt"

    mkdir -p "$dir/plots"

    evo_traj kitti \
        "$dir/baseline.txt" "$dir/custom.txt" \
        --ref "$ref" --align --correct_scale \
        --plot_mode xz \
        --save_plot "$dir/plots/trajectory.png"

    for method in baseline custom; do
        evo_ape kitti "$ref" "$dir/$method.txt" \
            --align --correct_scale \
            --pose_relation trans_part \
            --save_results "$dir/ape_$method.zip"

        evo_rpe kitti "$ref" "$dir/$method.txt" \
            --align --correct_scale \
            --pose_relation trans_part \
            --delta 1 --delta_unit f \
            --save_results "$dir/rpe_$method.zip"
    done

    for metric in ape rpe; do
        evo_res \
            "$dir/${metric}_baseline.zip" \
            "$dir/${metric}_custom.zip" \
            --use_filenames \
            --save_plot "$dir/plots/$metric.png" \
            --save_table "$dir/$metric.csv"
    done
done
```

### Reproduce oracle scaling

```bash
dir="results/week12/reproduction/00"
out="results/week12/reproduction/oracle_scale/00"
ref="data/kitti/poses/00.txt"

mkdir -p "$out"

for method in baseline custom; do
    python scripts/oracle_scale.py \
        "$dir/$method.txt" "$ref" "$out/$method.txt"

    evo_ape kitti "$ref" "$out/$method.txt" \
        --align --pose_relation trans_part

    evo_rpe kitti "$ref" "$out/$method.txt" \
        --align --pose_relation trans_part \
        --delta 1 --delta_unit f
done
```

## 8. Conclusion

The Week 12 experiments validate the global pose-chaining implementation and demonstrate the operation of both visual odometry pipelines across three KITTI sequences.

The custom pipeline produces motion estimates for all evaluated frame pairs and achieves lower global position error on two of the three sequences. However, its accuracy is not consistently superior across all sequences.

The oracle scale experiment demonstrates the importance of per-frame translation magnitude and highlights metric-scale ambiguity as a fundamental limitation of the current monocular pipeline.

Future improvements may include multi-view triangulation, persistent landmark tracking, PnP-based pose estimation and local bundle adjustment to improve scale consistency and reduce accumulated drift.