#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <Eigen/Core>

namespace vo
{

struct RansacConfig
{
    int max_iterations = 2000;

    // Threshold for the squared Sampson distance in normalized coordinates.
    double sampson_threshold = 1e-4;

    std::size_t min_inliers = 8;
    std::uint32_t random_seed = 42;
};

struct RansacResult
{
    bool success = false;
    Eigen::Matrix3d essential_matrix = Eigen::Matrix3d::Zero();
    std::vector<bool> inlier_mask;
    std::size_t inlier_count = 0;
    double mean_sampson_error = std::numeric_limits<double>::infinity();
    int iterations = 0;
};

// Correspondences use normalized image coordinates and p2^T E p1 = 0.
bool estimate_essential_ransac(const std::vector<Eigen::Vector2d>& points1,
                               const std::vector<Eigen::Vector2d>& points2, RansacResult& result,
                               const RansacConfig& config = {});

// Pixel-space Sampson classification shared by both essential matrix estimators.
bool score_essential_pixels(const Eigen::Matrix3d& E,
                            const std::vector<Eigen::Vector2d>& pixels1,
                            const std::vector<Eigen::Vector2d>& pixels2,
                            const Eigen::Matrix3d& K_inverse, double threshold_pixels,
                            RansacResult& result);

bool estimate_essential_ransac_pixels(const std::vector<Eigen::Vector2d>& points1,
                                      const std::vector<Eigen::Vector2d>& points2,
                                      const std::vector<Eigen::Vector2d>& pixels1,
                                      const std::vector<Eigen::Vector2d>& pixels2,
                                      const Eigen::Matrix3d& K_inverse, double threshold_pixels,
                                      RansacResult& result, const RansacConfig& config);

} // namespace vo
