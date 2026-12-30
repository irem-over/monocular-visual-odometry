import csv
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import benchmark_rs as benchmark


def frame_row(frame, pose_ms):
    return {
        "frame": str(frame), "reference_frame": str(frame - 1),
        "attempted_tracks": "100", "tracked": "80", "tracking_ratio": "0.8",
        "active_tracks": "100", "reference_tracks": "100", "matched": "80",
        "reference_match_ratio": "0.8", "essential_valid": "1", "inliers": "60",
        "inlier_ratio": "0.75", "positive_depth_count": "55", "pose_valid": "1",
        "scale_valid": "1", "applied": "1", "mean_sampson_error_px2": "0.25",
        "scale": "1", "scale_inliers": "50", "mean_reprojection_error_px": "0.5",
        "local_landmarks": "80", "scale_eligible_points": "70", "scale_required_inliers": "18",
        "scale_best_consensus": "50", "load_ms": "10", "tracking_ms": "2",
        "pose_ms": str(pose_ms), "scale_ms": "1", "update_ms": "0.5",
        "anchor_ms": "0.5", "processing_ms": str(pose_ms + 4),
        **{f"E{r}{c}": str(int(r == c and r != 2)) for r in range(3) for c in range(3)},
        "rejection_reason": "",
    }


class BenchmarkTests(unittest.TestCase):
    def test_median_iqr(self):
        self.assertEqual(benchmark.median_iqr([5, 1, 3, 2, 4]), (3, 2))
        self.assertEqual(benchmark.median_iqr([4]), (4, 0))

    def test_shared_inputs_and_invalid_timings(self):
        first = frame_row(1, 2)
        second = frame_row(1, 3)
        benchmark.validate_pair([first], [second], "local")
        second["matched"] = "79"
        with self.assertRaises(ValueError):
            benchmark.validate_pair([first], [second], "local")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            first["processing_ms"] = "999"
            benchmark.write_csv(path, [first])
            with self.assertRaises(ValueError):
                benchmark.load_metrics(path)
            first = frame_row(1, 2)
            first["scale_required_inliers"] = "55"
            benchmark.write_csv(path, [first])
            with self.assertRaises(ValueError):
                benchmark.load_metrics(path)

    def test_essential_matrix_and_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            row = frame_row(1, 2)
            benchmark.write_csv(path, [row])
            self.assertEqual(len(benchmark.load_metrics(path)), 1)
            row["E00"] = "nan"
            benchmark.write_csv(path, [row])
            with self.assertRaises(ValueError):
                benchmark.load_metrics(path)
            row = frame_row(1, 2)
            row["applied"] = "0"
            benchmark.write_csv(path, [row])
            with self.assertRaises(ValueError):
                benchmark.load_metrics(path)

    def test_five_run_protocol(self):
        # Mock only the binary execution; exercise actual CSV validation, hashes,
        # configuration checks, per-run statistics and final summary.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "monocular_vo_rs"
            binary.write_text("test executable", encoding="utf-8")
            binary.chmod(0o755)
            args = Namespace(
                binary=binary, root=root, output_dir=root / "results",
                sequence="00", frames=3, repetitions=5, scale_mode="local",
                ransac_iterations=100, ransac_threshold_px=1.0, confidence=0.999,
                seed=42, fast_threshold=20, min_tracks=600, max_tracks=3000, min_inliers=8,
                scale_min_points=8, scale_min_parallax_deg=0.4, scale_max_error_px=3.0,
                scale_min_inlier_ratio=0.25,
            )

            def fake_run(command, **kwargs):
                run_dir = Path(command[-1])
                repetition = int(run_dir.name.split("_")[-1])
                self.assertEqual(command[command.index("--seed") + 1], "42")
                (run_dir / "run_config.txt").write_text("same settings\n", encoding="utf-8")
                for index, version in enumerate(benchmark.VERSIONS):
                    rows = [frame_row(frame, repetition + index) for frame in (1, 2)]
                    version_dir = run_dir / version
                    version_dir.mkdir()
                    benchmark.write_csv(version_dir / f"{version}_metrics.csv", rows)
                    (version_dir / f"{version}.txt").write_text("pose\npose\npose\n", encoding="utf-8")

            with patch.object(benchmark, "optional_command", return_value=None), \
                    patch.object(benchmark, "subprocess") as runner, \
                    redirect_stdout(io.StringIO()):
                runner.run.side_effect = fake_run
                benchmark.benchmark(args)
            self.assertEqual(runner.run.call_count, 5)
            with (args.output_dir / "summary.csv").open(newline="") as stream:
                results = list(csv.DictReader(stream))
            self.assertEqual(len(results), 2)
            self.assertEqual(float(results[0]["median_run_mean_processing_ms"]), 7.0)
            self.assertEqual(float(results[0]["iqr_run_mean_processing_ms"]), 2.0)
            self.assertEqual(float(results[1]["median_run_mean_processing_ms"]), 8.0)
            self.assertEqual(results[0]["trajectory_identical"], "True")
            manifest = json.loads((args.output_dir / "experiment.json").read_text())
            self.assertEqual(manifest["repetitions"], 5)
            with self.assertRaises(FileExistsError):
                benchmark.benchmark(args)


if __name__ == "__main__":
    unittest.main()
