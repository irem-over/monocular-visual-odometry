#pragma once

#include "dataset/calibration.hpp"
#include "dataset/kitti_loader.hpp"

#include <array>
#include <memory>
#include <vector>

namespace dataset
{

// RGB-only loader for the Freiburg 1 xyz regression sequence.
class TumDataset
{
  public:
    explicit TumDataset(const fs::path& directory);

    ImageSequence& get_image_sequence();
    const CameraCalibration& get_calibration() const;
    const std::vector<double>& get_timestamps() const;
    const std::array<double, 5>& get_distortion() const;

  private:
    CameraCalibration calibration_;
    std::vector<double> timestamps_;
    std::unique_ptr<ImageSequence> image_sequence_;
    std::array<double, 5> distortion_{0.2624, -0.9531, -0.0054, 0.0026, 1.1633};
};

} // namespace dataset
