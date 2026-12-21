#pragma once

#include <cstddef>
#include <vector>

#include <Eigen/Core>

namespace vo
{

struct PoseRecoveryResult
{
    bool success = false;

    // Maps camera 1 coordinates to camera 2: X2 = R * X1 + t.
    // Translation has unit length; metric scale is unknown.
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();

    // Points in camera 1 coordinates, indexed by input correspondence.
    // Rejected or invalid points contain NaN.
    std::vector<Eigen::Vector3d> points3d;
    std::size_t positive_depth_count = 0;
};

// Triangulates normalized image points with P1 = [I | 0], P2 = [R | t].
// Returns a point in camera 1 coordinates at the scale of translation.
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
