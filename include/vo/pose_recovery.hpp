
#pragma once

#include <cstddef>
#include <vector>

#include <Eigen/Core>

namespace vo
{

struct PoseRecoveryResult
{
    bool success = false;

    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();

    std::vector<Eigen::Vector3d> points3d;
    std::size_t positive_depth_count = 0;
};

// Triangulates one normalized image correspondence using DLT.
bool triangulate_dlt(const Eigen::Vector2d& point1, const Eigen::Vector2d& point2,
                     const Eigen::Matrix3d& rotation, const Eigen::Vector3d& translation,
                     Eigen::Vector3d& point3d);

// Selects the correct (R, t) among the four essential-matrix solutions
// using the cheirality condition.
bool recover_pose_cheirality(const Eigen::Matrix3d& essential_matrix,
                             const std::vector<Eigen::Vector2d>& points1,
                             const std::vector<Eigen::Vector2d>& points2,
                             const std::vector<bool>& inlier_mask, PoseRecoveryResult& result);

} // namespace vo
