
import argparse
from pathlib import Path

import numpy as np


def load_poses(path: Path) -> np.ndarray:
    poses = np.loadtxt(path, ndmin=2)

    if poses.shape[1] != 12:
        raise ValueError(f"Invalid KITTI pose format: {path}")

    if not np.isfinite(poses).all():
        raise ValueError(f"Non-finite pose values: {path}")

    return poses.reshape(-1, 3, 4)


def apply_oracle_scale(
    estimated: np.ndarray,
    ground_truth: np.ndarray,
) -> tuple[np.ndarray, int]:
    if estimated.shape != ground_truth.shape:
        raise ValueError("Trajectory sizes do not match.")

    scaled = estimated.copy()
    scaled[0, :, 3] = 0.0

    missing_directions = 0

    for k in range(1, len(estimated)):
        estimated_step = (
            estimated[k, :, 3] - estimated[k - 1, :, 3]
        )

        ground_truth_step = (
            ground_truth[k, :, 3] - ground_truth[k - 1, :, 3]
        )

        estimated_length = np.linalg.norm(estimated_step)
        metric_length = np.linalg.norm(ground_truth_step)

        scaled[k, :, 3] = scaled[k - 1, :, 3]

        if estimated_length > 1e-10:
            direction = estimated_step / estimated_length
            scaled[k, :, 3] += metric_length * direction
        elif metric_length > 1e-10:
            missing_directions += 1

    return scaled, missing_directions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ground-truth-assisted oracle scale experiment."
    )

    parser.add_argument("estimated", type=Path)
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("output", type=Path)

    args = parser.parse_args()

    estimated = load_poses(args.estimated)
    ground_truth = load_poses(args.ground_truth)

    scaled, missing_directions = apply_oracle_scale(
        estimated, ground_truth
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    np.savetxt(
        args.output,
        scaled.reshape(-1, 12),
        fmt="%.12e",
    )

    print(f"Saved poses: {len(scaled)}")
    print(f"Missing motion directions: {missing_directions}")
    print(f"Trajectory: {args.output}")


if __name__ == "__main__":
    main()
