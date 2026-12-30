import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import summarize_rs as summary


def write_metrics(path, frames, local):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "frame": i, "applied": int(i != 2),
            "tracked": 8, "attempted_tracks": 10,
            "inliers": 6, "matched": 8,
            "mean_reprojection_error_px": 0.5 if local and i != 2 else "",
        }
        for i in range(1, frames)
    ]
    summary.write_csv(path, rows)


def write_poses(path, frames):
    path.write_text("".join(f"1 0 0 {i} 0 1 0 0 0 0 1 0\n" for i in range(frames)))


class SummaryTests(unittest.TestCase):
    def test_scale_blocks(self):
        gt = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
        est = [(0, 0, 0), (2, 0, 0), (4, 0, 0), (4.5, 0, 0)]
        blocks = summary.scale_blocks(est, gt, 2)
        self.assertEqual([row["distance_ratio"] for row in blocks], [2.0, 0.5])
        self.assertEqual(blocks[1]["end_frame"], 3)

    def test_reprojection_unavailable_in_unit_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            write_metrics(path, 3, False)
            values = summary.metric_summary(path, 3)
            self.assertEqual(values["tracking_pct"], 80.0)
            self.assertEqual(values["inlier_pct"], 75.0)
            self.assertEqual(values["applied_pct"], 50.0)
            self.assertIsNone(values["mean_reprojection_px"])
            with self.assertRaises(ValueError):
                summary.metric_summary(path, 4)

    def test_complete_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rs = root / "rs"
            gt = root / "poses"
            gt.mkdir()
            write_poses(gt / "00.txt", 3)
            for mode in summary.MODES:
                source = rs / "stage4" / ("00_robust" if mode == "local" else "unit/00")
                source.mkdir(parents=True)
                (source / "run_config.txt").write_text(
                    f"sequence=00\nscale_mode={mode}\nactual_frames=3\nroot=/private\n"
                )
                if mode == "unit":
                    (source / "trajectory_trajectories.png").write_bytes(b"existing plot")
                for version in summary.VERSIONS:
                    write_poses(source / f"{version}.txt", 3)
                    write_metrics(source / f"{version}_metrics.csv", 3, mode == "local")
                    for metric in ("ape", "rpe"):
                        with zipfile.ZipFile(source / f"{version}_{metric}.zip", "w") as archive:
                            archive.writestr("stats.json", json.dumps({
                                key: 1.0 for key in ("mean", "median", "rmse", "std", "min", "max")
                            }))
                bench = rs / "stage4" / "benchmarks" / mode / "00"
                bench.mkdir(parents=True)
                summary.write_csv(bench / "summary.csv", [
                    {"version": version, "repetitions": 5, "pairs_per_run": 99,
                     "median_run_mean_processing_ms": 10, "iqr_run_mean_processing_ms": 0.1,
                     "trajectory_identical": True}
                    for version in summary.VERSIONS
                ])
                (bench / "experiment.json").write_text(json.dumps({
                    "git_commit": "test", "git_status": " M scripts/example.py",
                }))

            for folder, frames in (("100", 100), ("0", 3)):
                validation = rs / "final_validation" / folder
                for version in summary.VERSIONS:
                    path = validation / version
                    write_metrics(path / f"{version}_metrics.csv", frames, True)
                    write_poses(path / f"{version}.txt", frames)
                (validation / "resources.txt").write_text(
                    "  5.06 real 5.61 user 0.16 sys\n  60571648 maximum resident set size\n"
                )
            for version in summary.VERSIONS:
                write_metrics(rs / "final_functional" / "tum" / version /
                              f"{version}_metrics.csv", 100, False)

            out = root / "output"
            with patch.dict(summary.SEQUENCES, {"00": 3}, clear=True), redirect_stdout(io.StringIO()):
                summary.collect(rs, gt, out)
            comparison = summary.read_csv(out / "comparison.csv")
            self.assertEqual(len(comparison), 4)
            self.assertEqual(comparison[0]["mean_reprojection_px"], "")
            self.assertEqual(comparison[2]["mean_reprojection_px"], "0.5")
            self.assertEqual(len(summary.read_csv(out / "scale_drift.csv")), 2)
            self.assertEqual(len(summary.read_csv(out / "memory.csv")), 2)
            self.assertTrue((out / "plots" / "kitti_00_unit_trajectory.png").is_file())
            provenance = json.loads((out / "provenance.json").read_text())
            self.assertEqual(provenance[1]["full_sequence_dir"], "stage4/00_robust")
            self.assertNotIn("root", provenance[0]["full_sequence_config"])
            self.assertTrue(provenance[0]["benchmark_working_tree_dirty"])
            self.assertIn("N/A", (out / "summary.md").read_text())


if __name__ == "__main__":
    unittest.main()
