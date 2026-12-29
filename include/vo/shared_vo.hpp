#pragma once

#include "vo/essential_ransac.hpp"
#include "vo/feature_tracking.hpp"
#include "vo/local_scale.hpp"

#include <Eigen/Core>

namespace vo
{

enum class SolverVersion
{
    V1,
    V2
};

struct SharedVOConfig
{
    FeatureTrackerConfig tracking;
    RansacConfig ransac;
    ScaleConfig scale;
    double threshold_pixels = 1.0;
    double confidence = 0.999;
    std::size_t max_frames = 0;
};

// Maps previous camera coordinates to current camera coordinates.
// Translation is a unit direction; scale is applied separately.
struct RelativePose
{
    RansacResult essential;
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    std::size_t positive_depth_count = 0;
    bool success = false;
};

struct PoseDifference
{
    double essential_similarity = 0.0;
    double rotation_degrees = 0.0;
    double translation_degrees = 0.0;
};

bool estimate_relative_pose(const FeatureMatches& matches, const Eigen::Matrix3d& K,
                            SolverVersion version, const SharedVOConfig& config,
                            RelativePose& result);

PoseDifference compare_relative_poses(const RelativePose& v1, const RelativePose& v2);

} // namespace vo
