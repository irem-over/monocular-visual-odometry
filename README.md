# Monocular Visual Odometry

Graduation Project I — Ankara University, Computer Engineering

İrem Över · C++20, OpenCV and Eigen

This project compares an OpenCV-based reference implementation (V1) with an
independent five-point essential matrix solver (V2) on a shared monocular
visual odometry pipeline. The first semester covers camera motion estimation,
local 3D reconstruction and relative scale transfer, and experimental
comparison on KITTI. Persistent mapping and UAV-specific experiments are
outside the implemented first-semester scope.

## Pipeline

- V1: OpenCV essential matrix estimation with RANSAC and pose recovery.
- V2: five-point essential matrix solver, custom RANSAC, SVD decomposition and
  cheirality-based pose selection.
- Shared frontend: FAST corner detection, pyramidal KLT tracking, persistent
  feature IDs and common pixel-space Sampson error scoring.
- Shared backend: pose composition, DLT triangulation and optional local
  3D-to-2D relative scale transfer. Invalid local updates retain the last
  accepted reference pose.
- Output: KITTI or TUM trajectories, per-frame CSV diagnostics and local PLY
  point clouds. The latter contain the most recent accepted local point set,
  not a persistent global map.

## Requirements

- C++20 compiler and CMake
- OpenCV and Eigen3
- Python 3.12 with [evo](https://github.com/MichaelGrupp/evo) for offline
  evaluation and plotting

The experiments were run on a MacBook Air (M5, 24 GB memory) with AppleClang
21 and OpenCV 5.0.0 in Release mode. The clean-build validation used the
`e7d136e` implementation commit.

On macOS:

```bash
xcode-select --install
brew install cmake opencv eigen python@3.12
python3.12 -m venv evo312
source evo312/bin/activate
python -m pip install evo
```

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s tests -p 'test_*rs.py'
```

The final validation passed 14 C++ tests and 7 Python tests (including the
result aggregation tests).

## Datasets

Download the original datasets from the providers and keep them locally.

**KITTI Odometry:** [download page](https://www.cvlibs.net/datasets/kitti/eval_odometry.php).
The experiments use the left grayscale camera of sequences 00, 02 and 05.
Place the extracted sequences, calibration files and reference trajectories
under the following layout:

```text
data/kitti/
├── sequences/
│   ├── 00/
│   │   ├── image_0/
│   │   └── calib.txt
│   ├── 02/
│   └── 05/
└── poses/
    ├── 00.txt
    ├── 02.txt
    └── 05.txt
```

The dataset loader checks the reference file and frame count. Ground truth
is not passed into the VO motion or scale estimators; it is used for offline
evaluation only. The separate historical oracle-scale experiment is not part
of the reported V1/V2 results.

**TUM RGB-D:** [RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset).
Only RGB images from `freiburg1_xyz` are used for an integration check. The
loader accepts the original sequence directory with `rgb.txt`, or a
directory of timestamp-named RGB images. Depth images are not used. The
Freiburg 1 camera calibration is applied before feature tracking.

KITTI data is published under CC BY-NC-SA 3.0; the TUM benchmark paper
identifies its dataset as CC BY 3.0. Dataset files are not intended to be
redistributed with this repository. See the provider websites for dataset
terms and citation requirements.

## Run

Use the common experiment executable to select a solver, dataset and scale
mode. The existing standalone executables are retained for earlier
experiments.

```bash
./build/monocular_vo_rs --help

./build/monocular_vo_rs \
  --version compare --dataset kitti --root data/kitti \
  --sequence 00 --scale-mode unit --frames 100 \
  --ransac-iterations 100 --output-dir results/rs/demo_run
```

- `--version v1|v2|compare`: run one or both solvers.
- `--scale-mode unit`: set the estimated translation magnitude to one.
- `--scale-mode local`: transfer relative scale from local 3D-to-2D
  observations. Initial scale is arbitrary; it is not metric scale.
- `--frames 0`: process the complete sequence.

The current output layout places each solver's trajectory and diagnostics
in its own directory:

```text
results/rs/demo_run/
├── run_config.txt
├── v1/
│   ├── v1.txt
│   └── v1_metrics.csv
└── v2/
    ├── v2.txt
    └── v2_metrics.csv
```

Local mode additionally writes `local_landmarks.ply` to each version
directory. The CSV logs include validity and acceptance flags, tracking
and inlier counts, E matrix entries, rejection reasons, scale diagnostics
and stage timings.

For the TUM smoke test, replace the root with the actual dataset path:

```bash
./build/monocular_vo_rs \
  --dataset tum --root data/tum/rgbd_dataset_freiburg1_xyz \
  --sequence freiburg1_xyz --version compare \
  --scale-mode unit --frames 100 --ransac-iterations 2000 \
  --output-dir results/rs/tum_run
```

## Evaluation

### Full sequences

The following commands repeat the full-sequence comparison with the current
executable and store new results separately from the original archives.

```bash
for mode in unit local; do
  for seq in 00 02 05; do
    out="results/rs/reproduction/$mode/$seq"
    ./build/monocular_vo_rs \
      --version compare --dataset kitti --root data/kitti \
      --scale-mode "$mode" --sequence "$seq" --frames 0 \
      --ransac-iterations 100 --output-dir "$out" || break 2

    for v in v1 v2; do
      evo_ape kitti "data/kitti/poses/$seq.txt" "$out/$v/$v.txt" \
        --align --correct_scale --pose_relation trans_part \
        --save_results "$out/$v/${v}_ape.zip" || break 3

      evo_rpe kitti "data/kitti/poses/$seq.txt" "$out/$v/$v.txt" \
        --align --correct_scale --pose_relation trans_part \
        --delta 1 --delta_unit f --save_results "$out/$v/${v}_rpe.zip" || break 3
    done
    evo_traj kitti "$out/v1/v1.txt" "$out/v2/v2.txt" \
      --ref "data/kitti/poses/$seq.txt" --align --correct_scale \
      --plot_mode xz --save_plot "$out/trajectory.png" || break 2
  done
done
```

APE is the absolute pose error for the translation component. RPE uses
consecutive frame pairs (delta = 1 frame). The reference trajectory is used
only for the final Sim(3) evaluation alignment.

### Short performance benchmark

```bash
python3 scripts/benchmark_rs.py \
  --sequence 00 --scale-mode unit --frames 100 \
  --ransac-iterations 100 --repetitions 5 \
  --output-dir results/rs/reproduction_bench/unit/00
```

The benchmark reports the median and IQR of the five run-level mean
processing times, not the full sequence wall time. Image decoding and file
output are excluded. It also checks trajectory repeatability and records
the executable checksum, Git commit, working-tree status and experiment
configuration.

### Consolidated results

[Final experiment summary](results/rs/final_summary/summary.md) ·
[Comparison CSV](results/rs/final_summary/comparison.csv) ·
[Experiment provenance](results/rs/final_summary/provenance.json)

The original full-sequence runs and five-repeat benchmark archives were
created during development. The summary script collects these **existing
local archives**, rather than the new reproduction directory above:

```bash
python3 scripts/summarize_rs.py --output-dir results/rs/summary_regenerated
```

It expects the original `results/rs/stage4` directory (including
`00_robust`, or the equivalent complete `local/00` archive), the
`final_validation` and `final_functional/tum` directories, and the local
KITTI reference poses. The raw archives are not tracked in Git, so a fresh
clone alone cannot regenerate that historical summary; use the commands
above to run new experiments. Exact original benchmark metadata and source
file hashes are recorded in the provenance file. Runs performed before a
commit may have a dirty working tree; they are not retroactively attributed
to a later commit.

## Main results

Full-sequence translation RMSE after offline Sim(3) alignment:

| Scale | Sequence | V1 APE (m) | V2 APE (m) | V1 RPE (m) | V2 RPE (m) |
|---|---|---:|---:|---:|---:|
| Unit | 00 | 59.622 | 46.609 | 0.2842 | 0.2790 |
| Unit | 02 | 56.493 | 58.937 | 0.2398 | 0.2370 |
| Unit | 05 | 35.582 | 42.297 | 0.2698 | 0.3010 |
| Local | 00 | 188.130 | 172.443 | 0.8082 | 0.7479 |
| Local | 02 | 238.696 | 232.243 | 1.0620 | 1.0568 |
| Local | 05 | 159.125 | 123.428 | 0.7989 | 0.6450 |

- V2 has a higher pooled inlier ratio in all six comparisons. Unit-scale
  trajectory error is not consistently lower for either solver.
- In the five-repeat benchmarks, V2 takes approximately 3.3–3.9 times as
  long per processed frame pair as V1.
- The two versions produce reproducible trajectories across the five
  repetitions of each benchmark.
- For the clean-build local-mode test (both solvers in one process), peak
  RSS increased from 57.77 MiB at 100 images to 67.17 MiB at 4541 images.
  This is a measured result, not proof of the absence of memory leaks.
- The TUM integration test accepted 75/99 pairs for V1 and 99/99 for V2.
  No quantitative TUM trajectory accuracy is established by that test.

The local-scale method accepts most frame pairs but can suffer substantial
scale collapse over long sequences. Its evaluated trajectory errors are
higher than the unit-scale reference on all three sequences. This is a
known experimental limitation, not a solved metric-scale estimation
problem. The block-distance observations in
[scale_drift.csv](results/rs/final_summary/scale_drift.csv) show the change
in the ratio of unaligned estimated travel distance to reference distance.
That ratio is diagnostic only because the estimated scale is arbitrary.

### Example trajectory

![KITTI 00 unit-scale trajectory comparison](results/rs/final_summary/plots/kitti_00_unit_trajectory.png)

## Repository structure

- `include/dataset/`, `src/dataset/`: dataset and calibration readers
- `include/vo/`, `src/vo/`: feature tracking, geometry, scale and output modules
- `src/rs_main.cpp`: common experiment runner
- `tests/`: deterministic unit tests
- `scripts/benchmark_rs.py`: repeatable performance measurements
- `scripts/summarize_rs.py`: historical experiment aggregation
- `results/rs/final_summary/`: curated tables and plots, not raw datasets

Older evaluation documents and plots remain in `results/` for historical
reference. They are not the final RS comparison.

## References

- D. Nistér, “An Efficient Solution to the Five-Point Relative Pose Problem,”
  IEEE TPAMI, 2004. [DOI](https://doi.org/10.1109/TPAMI.2004.17).
- A. Geiger, P. Lenz and R. Urtasun, “Are We Ready for Autonomous Driving?
  The KITTI Vision Benchmark Suite,” CVPR, 2012.
  [Dataset and citation](https://www.cvlibs.net/datasets/kitti/).
- J. Sturm et al., “A Benchmark for the Evaluation of RGB-D SLAM Systems,”
  IEEE/RSJ IROS, 2012.
  [Paper](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf).
- M. A. Fischler and R. C. Bolles, “Random Sample Consensus,”
  Communications of the ACM, 1981.
- M. Grupp, [evo: Python package for the evaluation of odometry and SLAM](https://github.com/MichaelGrupp/evo).
