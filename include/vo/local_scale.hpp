#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

namespace vo
{

struct ScaleConfig
{
    std::size_t min_points = 8;
    double min_parallax_degrees = 0.4;
    double max_reprojection_error_pixels = 3.0;
};

struct ScaleObservation
{
    std::uint64_t id;
    Eigen::Vector2d previous_pixel;
    Eigen::Vector2d current_pixel;
};

// Landmarks are expressed in the last accepted camera coordinate system.
using LandmarkMap = std::unordered_map<std::uint64_t, Eigen::Vector3d>;

struct ScaleUpdate
{
    double scale = 0.0;
    std::size_t inlier_count = 0;
    double mean_reprojection_error_pixels = 0.0;
    LandmarkMap landmarks;
};

// An empty map initializes the arbitrary scale to one. Subsequent updates transfer
// that scale using 3D-2D observations. The input map is never changed on failure.
bool estimate_local_scale(const LandmarkMap& previous_landmarks,
                          const std::vector<ScaleObservation>& observations,
                          const Eigen::Matrix3d& K, const Eigen::Matrix3d& R,
                          const Eigen::Vector3d& direction, const ScaleConfig& config,
                          ScaleUpdate& result);

} // namespace vo
