#!/usr/bin/env python3
"""Collect the completed RS experiments without rerunning the VO pipeline."""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import statistics
import sys
import zipfile
from pathlib import Path

SEQUENCES = {"00": 4541, "02": 4661, "05": 2761}
VERSIONS = ("v1", "v2")
MODES = ("unit", "local")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def read_config(path):
    config = dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)
    config.pop("root", None)  # Do not publish machine-specific dataset paths.
    return config


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite value: {value}")
    return number


def fraction(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else None


def metric_summary(path, frames):
    rows = read_csv(path)
    if len(rows) != frames - 1:
        raise ValueError(f"Expected {frames - 1} frame pairs in {path}, got {len(rows)}")
    for i, row in enumerate(rows, 1):
        if int(row["frame"]) != i or row["applied"] not in ("0", "1"):
            raise ValueError(f"Invalid frame or acceptance flag in {path}: {i}")
        for numerator, denominator in (("tracked", "attempted_tracks"), ("inliers", "matched")):
            if not 0 <= int(row[numerator]) <= int(row[denominator]):
                raise ValueError(f"Invalid {numerator} count in {path}: {i}")
    accepted = [row for row in rows if row["applied"] == "1"]
    reprojection = [
        finite(row["mean_reprojection_error_px"])
        for row in accepted if row["mean_reprojection_error_px"] != ""
    ]
    if any(value < 0 for value in reprojection):
        raise ValueError(f"Negative reprojection error in {path}")
    return {
        "frames": frames,
        "applied_pairs": len(accepted),
        "attempted_pairs": len(rows),
        "applied_pct": fraction(len(accepted), len(rows)),
        "tracking_pct": fraction(sum(int(r["tracked"]) for r in rows),
                                 sum(int(r["attempted_tracks"]) for r in rows)),
        "inlier_pct": fraction(sum(int(r["inliers"]) for r in rows),
                               sum(int(r["matched"]) for r in rows)),
        "mean_reprojection_px": statistics.fmean(reprojection) if reprojection else None,
        "reprojection_pairs": len(reprojection),
    }


def evo_stats(path):
    with zipfile.ZipFile(path) as archive:
        stats = json.loads(archive.read("stats.json"))
    return {key: finite(stats[key]) for key in ("mean", "median", "rmse", "std", "min", "max")}


def read_positions(path, frames):
    positions = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            values = [finite(value) for value in line.split()]
            if len(values) != 12:
                raise ValueError(f"Expected 12 KITTI pose values in {path}")
            positions.append((values[3], values[7], values[11]))
    if len(positions) != frames:
        raise ValueError(f"Expected {frames} poses in {path}, got {len(positions)}")
    return positions


def scale_blocks(estimated, reference, block_size=500):
    if len(estimated) != len(reference) or block_size < 1 or len(reference) < 2:
        raise ValueError("Invalid scale-drift inputs")
    est_steps = [math.dist(a, b) for a, b in zip(estimated, estimated[1:])]
    gt_steps = [math.dist(a, b) for a, b in zip(reference, reference[1:])]
    result = []
    for start in range(0, len(gt_steps), block_size):
        end = min(start + block_size, len(gt_steps))
        est_distance = math.fsum(est_steps[start:end])
        gt_distance = math.fsum(gt_steps[start:end])
        result.append({
            "start_frame": start, "end_frame": end,
            "estimated_distance_arbitrary": est_distance,
            "reference_distance_m": gt_distance,
            "distance_ratio": est_distance / gt_distance if gt_distance > 0 else None,
        })
    return result


def experiment_dir(stage4, mode, sequence):
    path = stage4 / mode / sequence
    if mode == "local" and sequence == "00":
        # The final robust consensus experiment preceded the local/<seq> naming.
        candidates = [stage4 / "00_robust", path]
        required = ["run_config.txt"] + [
            f"{v}{suffix}" for v in VERSIONS
            for suffix in (".txt", "_metrics.csv", "_ape.zip", "_rpe.zip")
        ]
        for candidate in candidates:
            if all((candidate / file).is_file() for file in required):
                return candidate
        raise FileNotFoundError("Missing completed local 00 experiment (00_robust or local/00)")
    return path


def performance_rows(path):
    rows = read_csv(path)
    if len(rows) != 2 or {row["version"] for row in rows} != set(VERSIONS):
        raise ValueError(f"Expected one summary row for each version in {path}")
    result = {}
    for row in rows:
        if int(row["repetitions"]) != 5 or int(row["pairs_per_run"]) != 99:
            raise ValueError(f"Expected 5 repetitions of 99 frame pairs in {path}")
        if row["trajectory_identical"] not in ("True", "False"):
            raise ValueError(f"Invalid repeatability flag in {path}")
        result[row["version"]] = {
            "benchmark_repetitions": int(row["repetitions"]),
            "benchmark_pairs_per_run": int(row["pairs_per_run"]),
            "processing_median_ms": finite(row["median_run_mean_processing_ms"]),
            "processing_iqr_ms": finite(row["iqr_run_mean_processing_ms"]),
            "trajectory_identical": row["trajectory_identical"] == "True",
        }
    return result


def resources(path, frames):
    text = path.read_text(encoding="utf-8")
    rss = re.search(r"^\s*(\d+)\s+maximum resident set size\s*$", text, re.MULTILINE)
    real = re.search(r"^\s*([\d.]+)\s+real\b", text, re.MULTILINE)
    if not rss or not real:
        raise ValueError(f"Missing macOS time -l measurements in {path}")
    return {
        "frames": frames,
        "wall_time_s": finite(real[1]),
        "peak_rss_bytes": int(rss[1]),
        "peak_rss_mib": int(rss[1]) / 1024**2,
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"


def markdown(comparison, memory, tum):
    lines = [
        "# RS experiment results", "",
        "KITTI full-sequence accuracy is paired with a separate short benchmark "
        "(100 images, 99 pairs, five repetitions).",
        "",
    ]
    for mode in MODES:
        lines.extend([
            f"## {mode.capitalize()} scale", "",
            "| Sequence | Version | Applied pairs | APE RMSE (m) | RPE RMSE (m) | "
            "Tracking (%) | Inliers (%) | Reprojection (px) | Median time (ms/pair) | IQR |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in comparison:
            if r["mode"] == mode:
                lines.append(
                    f'| {r["sequence"]} | {r["version"]} | '
                    f'{r["applied_pairs"]}/{r["attempted_pairs"]} | '
                    f'{fmt(r["ape_rmse_m"])} | {fmt(r["rpe_rmse_m"], 4)} | '
                    f'{fmt(r["tracking_pct"], 2)} | {fmt(r["inlier_pct"], 2)} | '
                    f'{fmt(r["mean_reprojection_px"])} | {fmt(r["processing_median_ms"])} | '
                    f'{fmt(r["processing_iqr_ms"])} |'
                )
        lines.append("")
    lines.extend([
        "## Clean-build memory check (KITTI 00, local, paired V1/V2)", "",
        "| Images | Wall time (s) | Peak RSS (MiB) |",
        "|---:|---:|---:|",
        *[f'| {r["frames"]} | {fmt(r["wall_time_s"], 2)} | {fmt(r["peak_rss_mib"], 2)} |'
          for r in memory],
        "", "## TUM RGB-only smoke test (100 images, unit scale)", "",
        "| Version | Applied pairs | Tracking (%) | Inliers (%) |",
        "|---|---:|---:|---:|",
        *[f'| {r["version"]} | {r["applied_pairs"]}/{r["attempted_pairs"]} | '
          f'{fmt(r["tracking_pct"], 2)} | {fmt(r["inlier_pct"], 2)} |' for r in tum],
        "", "## Interpretation", "",
        "- APE and one-frame translational RPE use the prior offline Sim(3) alignment. "
        "They are not estimates of metric scale from the monocular images.",
        "- Tracking and inlier percentages pool the observed counts over all frame pairs. "
        "Reprojection is the mean of available accepted-pair means; N/A denotes missing "
        "or undefined measurements, including unit mode.",
        "- Processing times are medians/IQRs of the five run means, not full-sequence "
        "wall-clock times; image loading and file output are excluded.",
        "- Local scale can collapse over long sequences despite a high acceptance rate. "
        "The block distance ratios in scale_drift.csv use unaligned trajectories in "
        "arbitrary scale and are diagnostic only.",
        "- Two peak RSS measurements do not prove the absence of memory leaks. "
        "TUM is an integration check, not a quantitative accuracy benchmark.",
        "- The original benchmark manifest records the commit and dirty-tree status "
        "at execution time; the later validation commit must not be substituted for it.",
        "",
    ])
    return "\n".join(lines)


def collect(rs_dir, gt_dir, output):
    stage4 = rs_dir / "stage4"
    comparison, drift, memory, tum, provenance, plots = [], [], [], [], [], []
    for mode in MODES:
        for sequence, frames in SEQUENCES.items():
            directory = experiment_dir(stage4, mode, sequence)
            config = read_config(directory / "run_config.txt")
            if (config["sequence"], config["scale_mode"], int(config["actual_frames"])) != (
                sequence, mode, frames
            ):
                raise ValueError(f"Wrong sequence, scale mode or frame count in {directory}")
            bench = stage4 / "benchmarks" / mode / sequence
            performance = performance_rows(bench / "summary.csv")
            manifest = json.loads((bench / "experiment.json").read_text(encoding="utf-8"))
            gt = read_positions(gt_dir / f"{sequence}.txt", frames) if mode == "local" else None
            source_hashes = {}
            for version in VERSIONS:
                metrics = directory / f"{version}_metrics.csv"
                trajectory = directory / f"{version}.txt"
                positions = read_positions(trajectory, frames)
                row = {"mode": mode, "sequence": sequence, "version": version}
                row.update(metric_summary(metrics, frames))
                for name in ("ape", "rpe"):
                    stats = evo_stats(directory / f"{version}_{name}.zip")
                    row.update({f"{name}_{key}_m": value for key, value in stats.items()})
                row.update(performance[version])
                comparison.append(row)
                for source in (metrics, trajectory, directory / f"{version}_ape.zip",
                               directory / f"{version}_rpe.zip"):
                    source_hashes[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
                if gt is not None:
                    drift.extend({"sequence": sequence, "version": version, **block}
                                 for block in scale_blocks(positions, gt))
            provenance.append({
                "mode": mode, "sequence": sequence,
                "full_sequence_dir": str(directory.relative_to(rs_dir)),
                "full_sequence_config": config,
                "full_sequence_sha256": source_hashes,
                "benchmark_dir": str(bench.relative_to(rs_dir)),
                "benchmark_git_commit": manifest.get("git_commit"),
                "benchmark_working_tree_dirty": (
                    bool(manifest["git_status"]) if manifest.get("git_status") is not None else None
                ),
                "benchmark_binary_sha256": manifest.get("binary_sha256"),
                "benchmark_summary_sha256": hashlib.sha256((bench / "summary.csv").read_bytes()).hexdigest(),
            })
            if mode == "unit":
                plot = directory / "trajectory_trajectories.png"
                if plot.is_file():
                    plots.append((plot, f"kitti_{sequence}_unit_trajectory.png"))
    for folder, frames in (("100", 100), ("0", SEQUENCES["00"])):
        directory = rs_dir / "final_validation" / folder
        # The newest clean-build outputs use per-version subdirectories.
        for version in VERSIONS:
            read_positions(directory / version / f"{version}.txt", frames)
            metric_summary(directory / version / f"{version}_metrics.csv", frames)
        memory.append(resources(directory / "resources.txt", frames))

    for version in VERSIONS:
        directory = rs_dir / "final_functional" / "tum" / version
        tum.append({"version": version,
                    **metric_summary(directory / f"{version}_metrics.csv", 100)})

    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("comparison", comparison), ("scale_drift", drift),
                       ("memory", memory), ("tum_smoke", tum)):
        write_csv(output / f"{name}.csv", rows)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n",
                                            encoding="utf-8")
    report = markdown(comparison, memory, tum)
    (output / "summary.md").write_text(report, encoding="utf-8")
    if plots:
        (output / "plots").mkdir()
        for source, name in plots:
            shutil.copyfile(source, output / "plots" / name)
    if len(plots) != len(SEQUENCES):
        print(f"Warning: copied {len(plots)}/{len(SEQUENCES)} existing trajectory plots.")
    print(report)
    print(f"Summary: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rs-dir", type=Path, default=Path("results/rs"))
    parser.add_argument("--gt-dir", type=Path, default=Path("data/kitti/poses"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rs/final_summary"))
    args = parser.parse_args()
    try:
        collect(args.rs_dir, args.gt_dir, args.output_dir)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Summary failed: {error}\n")


if __name__ == "__main__":
    main()
