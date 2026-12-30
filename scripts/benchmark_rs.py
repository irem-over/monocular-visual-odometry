#!/usr/bin/env python3
"""Run repeated paired VO experiments and summarize milliseconds per processed frame."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

VERSIONS = ("v1", "v2")
SHARED_FIELDS = (
    "frame", "reference_frame", "attempted_tracks", "tracked", "tracking_ratio",
    "active_tracks", "reference_tracks", "matched", "reference_match_ratio",
    "load_ms", "tracking_ms", "anchor_ms",
)
TIMING_FIELDS = ("tracking_ms", "pose_ms", "scale_ms", "update_ms", "anchor_ms")


def median_iqr(values):
    """Median and Q3-Q1 using inclusive, linearly interpolated quartiles."""
    if not values:
        raise ValueError("Cannot summarize an empty sample")
    if len(values) == 1:
        return values[0], 0.0
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return statistics.median(values), q3 - q1


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_metrics(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No frame pairs in {path}")

    for frame, row in enumerate(rows, start=1):
        if int(row["frame"]) != frame or not 0 <= int(row["reference_frame"]) < frame:
            raise ValueError(f"Invalid frame/reference in {path}: {frame}")
        for numerator, denominator, ratio in (
            ("tracked", "attempted_tracks", "tracking_ratio"),
            ("matched", "reference_tracks", "reference_match_ratio"),
            ("inliers", "matched", "inlier_ratio"),
        ):
            n, d = int(row[numerator]), int(row[denominator])
            if not 0 <= n <= d:
                raise ValueError(f"Invalid count in {path}: {frame}, {numerator}")
            if d:
                if not math.isclose(float(row[ratio]), n / d, abs_tol=1e-9):
                    raise ValueError(f"Invalid ratio in {path}: {frame}, {ratio}")
            elif row[ratio] != "":
                raise ValueError(f"Undefined ratio must be empty: {path}, {frame}")
        timings = [float(row[field]) for field in (*TIMING_FIELDS, "load_ms", "processing_ms")]
        if not all(math.isfinite(t) and t >= 0.0 for t in timings):
            raise ValueError(f"Invalid timing in {path}: {frame}")
        if not math.isclose(sum(timings[:len(TIMING_FIELDS)]), timings[-1], abs_tol=1e-7):
            raise ValueError(f"Processing time does not equal the stage sum: {path}, {frame}")
        matrix = [row[f"E{r}{c}"] for r in range(3) for c in range(3)]
        if row["essential_valid"] == "1":
            if not all(value and math.isfinite(float(value)) for value in matrix):
                raise ValueError(f"Invalid essential matrix in {path}: {frame}")
        elif row["essential_valid"] != "0" or any(matrix):
            raise ValueError(f"Unexpected essential matrix in {path}: {frame}")
        if row["applied"] == "1" and row["rejection_reason"]:
            raise ValueError(f"Unexpected rejection reason in {path}: {frame}")
        if row["applied"] == "0" and row["rejection_reason"] not in (
            "essential", "pose", "scale", "paired_scale",
        ):
            raise ValueError(f"Missing rejection reason in {path}: {frame}")
        if row["applied"] not in ("0", "1"):
            raise ValueError(f"Invalid acceptance flag in {path}: {frame}")
        if row["scale_valid"] == "1":
            scale = float(row["scale"])
            reprojection = float(row["mean_reprojection_error_px"])
            if (not math.isfinite(scale) or scale <= 0 or not math.isfinite(reprojection)
                    or reprojection < 0 or int(row["scale_inliers"]) <= 0):
                raise ValueError(f"Invalid scale proposal in {path}: {frame}")
        elif row["mean_reprojection_error_px"] != "":
            raise ValueError(f"Unexpected reprojection value in {path}: {frame}")
        diagnostic_fields = ("scale_eligible_points", "scale_required_inliers",
                             "scale_best_consensus")
        if any(row.get(field, "") != "" for field in diagnostic_fields):
            eligible, required, best = (int(row[field]) for field in diagnostic_fields)
            if not 0 <= best <= eligible or required < 5:
                raise ValueError(f"Invalid scale diagnostics in {path}: {frame}")
            if row["scale_valid"] == "1" and (best < required or best != int(row["scale_inliers"])):
                raise ValueError(f"Scale acceptance contradicts consensus: {path}, {frame}")
    return rows


def validate_pair(v1, v2, scale_mode):
    if len(v1) != len(v2):
        raise ValueError("V1/V2 have different frame counts")
    for first, second in zip(v1, v2):
        if any(first[field] != second[field] for field in SHARED_FIELDS):
            raise ValueError(f"V1/V2 shared inputs or timings differ at frame {first['frame']}")
        if scale_mode == "local" and first["applied"] != second["applied"]:
            raise ValueError(f"V1/V2 acceptance differs at frame {first['frame']}")


def run_statistics(run, version, rows, trajectory):
    with trajectory.open(encoding="utf-8") as stream:
        pose_count = sum(bool(line.strip()) for line in stream)
    if pose_count != len(rows) + 1:
        raise ValueError(f"Pose count differs from frame log in {trajectory}")
    processing = [float(row["processing_ms"]) for row in rows]
    median, iqr = median_iqr(processing)
    return {
        "run": run,
        "version": version,
        "pair_count": len(rows),
        "applied_pairs": sum(int(row["applied"]) for row in rows),
        "mean_processing_ms": statistics.fmean(processing),
        "median_frame_processing_ms": median,
        "iqr_frame_processing_ms": iqr,
        "mean_tracking_ms": statistics.fmean(float(row["tracking_ms"]) for row in rows),
        "mean_pose_ms": statistics.fmean(float(row["pose_ms"]) for row in rows),
        "mean_scale_ms": statistics.fmean(float(row["scale_ms"]) for row in rows),
        "trajectory_sha256": file_hash(trajectory),
    }, processing


def summarize(run_rows, frame_times):
    summary = []
    for version in VERSIONS:
        runs = [row for row in run_rows if row["version"] == version]
        if len(runs) < 5 or len({row["pair_count"] for row in runs}) != 1:
            raise ValueError(f"{version}: expected at least five runs with equal frame counts")
        result = {
            "version": version,
            "repetitions": len(runs),
            "pairs_per_run": runs[0]["pair_count"],
        }
        for field in ("processing", "tracking", "pose", "scale"):
            median, iqr = median_iqr([row[f"mean_{field}_ms"] for row in runs])
            result[f"median_run_mean_{field}_ms"] = median
            result[f"iqr_run_mean_{field}_ms"] = iqr
        median, iqr = median_iqr(frame_times[version])
        result["pooled_frame_median_ms"] = median
        result["pooled_frame_iqr_ms"] = iqr
        result["min_applied_pairs"] = min(row["applied_pairs"] for row in runs)
        result["max_applied_pairs"] = max(row["applied_pairs"] for row in runs)
        result["trajectory_identical"] = len({row["trajectory_sha256"] for row in runs}) == 1
        summary.append(result)
    return summary


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def optional_command(args, directory=None):
    try:
        return subprocess.run(
            args, cwd=directory, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/monocular_vo_rs"))
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--sequence", default="00")
    parser.add_argument("--frames", type=int, default=100, help="0 means the whole sequence")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scale-mode", choices=("local", "unit"), default="local")
    parser.add_argument("--ransac-iterations", type=int, default=100)
    parser.add_argument("--ransac-threshold-px", type=float, default=1.0)
    parser.add_argument("--confidence", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast-threshold", type=int, default=20)
    parser.add_argument("--min-tracks", type=int, default=600)
    parser.add_argument("--max-tracks", type=int, default=3000)
    parser.add_argument("--min-inliers", type=int, default=8)
    parser.add_argument("--scale-min-points", type=int, default=8)
    parser.add_argument("--scale-min-parallax-deg", type=float, default=0.4)
    parser.add_argument("--scale-max-error-px", type=float, default=3.0)
    parser.add_argument("--scale-min-inlier-ratio", type=float, default=0.25)
    args = parser.parse_args()
    if args.repetitions < 5:
        parser.error("--repetitions must be at least 5")
    if args.frames < 0 or args.frames == 1:
        parser.error("--frames must be 0 or at least 2")
    return args


def benchmark(args):
    binary = args.binary.resolve(strict=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"Invalid executable: {binary}")
    root = args.root.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)

    command = [str(binary), "--version", "compare", "--dataset", "kitti", "--root", str(root)]
    for name in (
        "sequence", "frames", "scale_mode", "ransac_iterations", "ransac_threshold_px",
        "confidence", "seed", "fast_threshold", "min_tracks", "max_tracks", "min_inliers",
        "scale_min_points", "scale_min_parallax_deg", "scale_max_error_px",
        "scale_min_inlier_ratio",
    ):
        command.extend(("--" + name.replace("_", "-"), str(getattr(args, name))))

    repo = Path(__file__).resolve().parent.parent
    manifest = {
        "command": command,
        "repetitions": args.repetitions,
        "binary_sha256": file_hash(binary),
        "git_commit": optional_command(["git", "rev-parse", "HEAD"], repo),
        "git_status": optional_command(["git", "status", "--short"], repo),
        "system": platform.platform(),
        "machine": platform.machine(),
        "cpu": optional_command(["sysctl", "-n", "machdep.cpu.brand_string"])
        if platform.system() == "Darwin" else platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "timing_definition": (
            "Processing ms = tracking + pose + scale + update + anchor. "
            "Shared stages attributed once per solver, excludes image loading and output."
        ),
        "protocol": "Paired runs, alternating solver order by frame; no concurrent runs.",
        "statistics": (
            "Median and inclusive IQR across repetition-level mean frame times; "
            "pooled frame median/IQR reported separately."
        ),
    }
    (output / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                             encoding="utf-8")

    run_rows = []
    frame_times = {version: [] for version in VERSIONS}
    expected_config = None
    for repetition in range(1, args.repetitions + 1):
        run_dir = output / f"run_{repetition:02d}"
        run_dir.mkdir()
        with (run_dir / "console.log").open("w", encoding="utf-8") as log:
            subprocess.run(command + ["--output-dir", str(run_dir)], stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        config = (run_dir / "run_config.txt").read_text(encoding="utf-8")
        if expected_config is None:
            expected_config = config
        elif config != expected_config:
            raise ValueError(f"Effective VO settings changed in run {repetition}")

        rows = {version: load_metrics(run_dir / version / f"{version}_metrics.csv") for version in VERSIONS}
        validate_pair(rows["v1"], rows["v2"], args.scale_mode)
        for version in VERSIONS:
            result, times = run_statistics(
                repetition, version, rows[version], run_dir / version / f"{version}.txt"
            )
            run_rows.append(result)
            frame_times[version].extend(times)
        write_csv(output / "run_summary.csv", run_rows)
        print(f"Run {repetition}/{args.repetitions}: "
              f"V1 {run_rows[-2]['mean_processing_ms']:.3f} ms/frame | "
              f"V2 {run_rows[-1]['mean_processing_ms']:.3f} ms/frame", flush=True)

    summary = summarize(run_rows, frame_times)
    write_csv(output / "summary.csv", summary)
    for row in summary:
        print(f"{row['version'].upper()}: "
              f"median run mean {row['median_run_mean_processing_ms']:.3f} ms/frame | "
              f"IQR {row['iqr_run_mean_processing_ms']:.3f} ms/frame | "
              f"identical trajectories: {row['trajectory_identical']}")
    print(f"Results: {output}")


if __name__ == "__main__":
    try:
        benchmark(parse_args())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        sys.exit(1)
