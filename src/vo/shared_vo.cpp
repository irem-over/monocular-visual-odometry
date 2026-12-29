#include "vo/shared_vo.hpp"

#include "vo/pose_recovery.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

#include <Eigen/LU>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

namespace vo
{

bool estimate_relative_pose(const FeatureMatches& matches, const Eigen::Matrix3d& K,
                            SolverVersion version, const SharedVOConfig& config,
                            RelativePose& result)
{
    result = RelativePose{};
    if (matches.size() != matches.current.size() || config.ransac.min_inliers < 5
        || matches.size() < config.ransac.min_inliers || config.ransac.max_iterations <= 0
        || !std::isfinite(config.threshold_pixels) || config.threshold_pixels <= 0.0
        || !std::isfinite(config.confidence) || config.confidence <= 0.0
        || config.confidence >= 1.0 || !K.allFinite() || K(0, 0) <= 0.0 || K(1, 1) <= 0.0
        || std::abs(K.determinant()) < 1e-12)
    {
        return false;
    }

    const Eigen::Matrix3d K_inverse = K.inverse();
    std::vector<Eigen::Vector2d> pixels1, pixels2, normalized1, normalized2;
    for (std::size_t i = 0; i < matches.size(); ++i)
    {
        const auto p = matches.previous[i];
        const auto q = matches.current[i];
        const Eigen::Vector3d x = K_inverse * Eigen::Vector3d(p.x, p.y, 1.0);
        const Eigen::Vector3d y = K_inverse * Eigen::Vector3d(q.x, q.y, 1.0);
        if (!x.allFinite() || !y.allFinite() || std::abs(x.z()) < 1e-12
            || std::abs(y.z()) < 1e-12)
        {
            return false;
        }
        pixels1.emplace_back(p.x, p.y);
        pixels2.emplace_back(q.x, q.y);
        normalized1.push_back(x.head<2>() / x.z());
        normalized2.push_back(y.head<2>() / y.z());
    }

    if (version == SolverVersion::V1)
    {
        cv::Mat camera_matrix;
        cv::eigen2cv(K, camera_matrix);
        cv::setRNGSeed(static_cast<int>(config.ransac.random_seed));
        cv::Mat initial_mask;
        const cv::Mat matrices = cv::findEssentialMat(
            matches.previous, matches.current, camera_matrix, cv::RANSAC, config.confidence,
            config.threshold_pixels, config.ransac.max_iterations, initial_mask);

        for (int row = 0; row + 3 <= matrices.rows && matrices.cols == 3; row += 3)
        {
            Eigen::Matrix3d E;
            cv::cv2eigen(matrices.rowRange(row, row + 3), E);
            RansacResult candidate;
            if (score_essential_pixels(E, pixels1, pixels2, K_inverse, config.threshold_pixels,
                                       candidate)
                && (candidate.inlier_count > result.essential.inlier_count
                    || (candidate.inlier_count == result.essential.inlier_count
                        && candidate.mean_sampson_error < result.essential.mean_sampson_error)))
            {
                result.essential = std::move(candidate);
            }
        }

        if (result.essential.inlier_count < config.ransac.min_inliers)
        {
            result.essential.success = false;
            return false;
        }

        cv::Mat E, R, t;
        cv::eigen2cv(result.essential.essential_matrix, E);
        cv::Mat mask(static_cast<int>(matches.size()), 1, CV_8UC1);
        for (int i = 0; i < mask.rows; ++i)
        {
            mask.at<unsigned char>(i) = result.essential.inlier_mask[i] ? 1 : 0;
        }
        const int positive = cv::recoverPose(E, matches.previous, matches.current, camera_matrix,
                                             R, t, mask);
        if (positive < static_cast<int>(config.ransac.min_inliers))
        {
            return false;
        }
        cv::cv2eigen(R, result.rotation);
        cv::cv2eigen(t, result.translation);
        result.positive_depth_count = static_cast<std::size_t>(positive);
    }
    else
    {
        if (!estimate_essential_ransac_pixels(normalized1, normalized2, pixels1, pixels2, K_inverse,
                                              config.threshold_pixels, result.essential,
                                              config.ransac))
        {
            return false;
        }

        PoseRecoveryResult pose;
        if (!recover_pose_cheirality(result.essential.essential_matrix, normalized1, normalized2,
                                     result.essential.inlier_mask, pose)
            || pose.positive_depth_count < config.ransac.min_inliers)
        {
            return false;
        }
        result.rotation = pose.rotation;
        result.translation = pose.translation;
        result.positive_depth_count = pose.positive_depth_count;
    }

    if (!result.rotation.allFinite() || !result.translation.allFinite()
        || result.translation.norm() < 1e-12)
    {
        return false;
    }
    result.translation.normalize();
    result.success = true;
    return true;
}

PoseDifference compare_relative_poses(const RelativePose& v1, const RelativePose& v2)
{
    if (!v1.success || !v2.success)
    {
        throw std::invalid_argument("Both relative poses must be valid");
    }

    const auto to_degrees = [](double cosine)
    {
        return std::acos(std::clamp(cosine, -1.0, 1.0)) * 180.0 / std::numbers::pi;
    };
    const double similarity = std::abs(
        (v1.essential.essential_matrix.normalized().array()
         * v2.essential.essential_matrix.normalized().array()).sum());
    const double rotation_cosine = ((v1.rotation.transpose() * v2.rotation).trace() - 1.0) / 2.0;
    return {std::clamp(similarity, 0.0, 1.0), to_degrees(rotation_cosine),
            to_degrees(v1.translation.normalized().dot(v2.translation.normalized()))};
}

} // namespace vo
