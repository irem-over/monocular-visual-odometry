#include "dataset/kitti_dataset.hpp"

#include <stdexcept>
#include <utility>

namespace dataset
{
KittiDataset::KittiDataset(const fs::path& base_directory, const std::string& sequence_id)
{
    const fs::path sequence_directory = base_directory / "sequences" / sequence_id;
    const fs::path calibration_path = sequence_directory / "calib.txt";
    const fs::path image_directory = sequence_directory / "image_0";
    const fs::path pose_path = base_directory / "poses" / (sequence_id + ".txt");

    if (!fs::is_directory(sequence_directory))
    {
        throw std::runtime_error("Sequence path is not a directory: "
                                 + sequence_directory.string());
    }

    if (!fs::is_regular_file(calibration_path))
    {
        throw std::runtime_error("Calibration path is not a regular file: "
                                 + calibration_path.string());
    }

    if (!fs::is_directory(image_directory))
    {
        throw std::runtime_error("Image path is not a directory: " + image_directory.string());
    }

    if (!fs::is_regular_file(pose_path))
    {
        throw std::runtime_error("Pose path is not a regular file: " + pose_path.string());
    }

    calibration_ = load_camera_calibration(calibration_path.string(), "P0");
    ground_truth_poses_ = load_ground_truth_poses(pose_path.string());

    std::vector<fs::path> image_paths = scan_image_directory(image_directory);

    if (image_paths.empty())
    {
        throw std::runtime_error("No images found in directory: " + image_directory.string());
    }

    if (image_paths.size() != ground_truth_poses_.size())
    {
        throw std::runtime_error(
            "Frame count mismatch: image count does not match ground truth pose count.");
    }

    image_sequence_ = std::make_unique<ImageSequence>(std::move(image_paths));
}

const CameraCalibration& KittiDataset::get_calibration() const
{
    return calibration_;
}

ImageSequence& KittiDataset::get_image_sequence()
{
    return *image_sequence_;
}

const PoseList& KittiDataset::get_ground_truth_poses() const
{
    return ground_truth_poses_;
}

std::size_t KittiDataset::get_total_frames() const
{
    return ground_truth_poses_.size();
}
}
