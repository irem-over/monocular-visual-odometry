#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace vo
{

struct FrameMetrics
{
    std::size_t frame = 0;
    std::size_t reference_frame = 0;
    std::size_t attempted_tracks = 0;
    std::size_t tracked = 0;
    std::size_t active_tracks = 0;
    std::size_t reference_tracks = 0;
    std::size_t matched = 0;
    std::size_t inliers = 0;
    std::size_t positive_depth_count = 0;
    bool essential_valid = false;
    bool pose_valid = false;
    std::optional<bool> scale_valid;
    bool applied = false;
    std::optional<Eigen::Matrix3d> essential_matrix;
    std::string rejection_reason;
    std::optional<double> mean_sampson_error_pixels_squared;
    std::optional<double> scale;
    std::optional<std::size_t> scale_inliers;
    std::optional<double> mean_reprojection_error_pixels;
    std::size_t local_landmarks = 0;
    std::optional<std::size_t> scale_eligible_points;
    std::optional<std::size_t> scale_required_inliers;
    std::optional<std::size_t> scale_best_consensus;

    double load_ms = 0.0;
    double tracking_ms = 0.0;
    double pose_ms = 0.0;
    double scale_ms = 0.0;
    double update_ms = 0.0;
    double anchor_ms = 0.0;

    // Shared tracking/anchor work is attributed once to each solver.
    // Image loading and file output are excluded.
    double processing_ms() const;
};

void save_frame_metrics(const std::filesystem::path& path,
                        const std::vector<FrameMetrics>& metrics);

} // namespace vo
