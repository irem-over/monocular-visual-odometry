#include "vo/custom_vo.hpp"

#include "vo/essential_ransac.hpp"
#include "vo/feature_tracking.hpp"
#include "vo/pose_recovery.hpp"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "vo/baseline_vo.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

namespace vo {
namespace {

bool read_next_gray_frame(dataset::ImageSequence& sequence, cv::Mat& gray) {
    cv::Mat frame;
    if (!sequence.get_next_frame(frame) || frame.empty()) {
        return false;
    }

    switch (frame.channels()) {
        case 1:
            gray = frame;
            break;
        case 3:
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
            break;
        case 4:
            cv::cvtColor(frame, gray, cv::COLOR_BGRA2GRAY);
            break;
        default:
            return false;
    }

    return !gray.empty();
}

Eigen::Matrix4d make_pose_matrix(
    const Eigen::Matrix3d& rotation,
    const Eigen::Vector3d& translation) {
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose.block<3, 3>(0, 0) = rotation;
    pose.block<3, 1>(0, 3) = translation;
    return pose;
}

std::vector<Eigen::Vector2d> normalize_points(
    const std::vector<cv::Point2f>& pixels,
    const Eigen::Matrix3d& K_inverse) {
    std::vector<Eigen::Vector2d> normalized;
    normalized.reserve(pixels.size());

    for (const cv::Point2f& pixel : pixels) {
        const Eigen::Vector3d homogeneous(
            static_cast<double>(pixel.x),
            static_cast<double>(pixel.y),
            1.0);
        const Eigen::Vector3d point = K_inverse * homogeneous;
        normalized.emplace_back(point.x() / point.z(), point.y() / point.z());
    }

    return normalized;
}
    bool estimate_essential_opencv(
        const FeatureMatches& matches,
        const Eigen::Matrix3d& K,
        RansacResult& result) {

        result = RansacResult{};

        const BaselineVOConfig config;

        cv::Mat camera_matrix;
        cv::eigen2cv(K, camera_matrix);

        cv::Mat mask;

        cv::Mat essential = cv::findEssentialMat(
            matches.previous,
            matches.current,
            camera_matrix,
            cv::RANSAC,
            config.ransac_probability,
            config.ransac_threshold_pixels,
            1000,
            mask);

        if (essential.empty() ||
            essential.rows != 3 ||
            essential.cols != 3 ||
            mask.total() != matches.size()) {
            return false;
        }

        cv::cv2eigen(essential, result.essential_matrix);

        result.inlier_mask.resize(matches.size(), false);

        for (std::size_t i = 0; i < matches.size(); ++i) {
            const bool is_inlier =
                mask.at<unsigned char>(static_cast<int>(i)) != 0;

            result.inlier_mask[i] = is_inlier;

            if (is_inlier) {
                ++result.inlier_count;
            }
        }

        result.success = true;
        return true;
    }

    bool recover_pose_opencv(
        const RansacResult& ransac_result,
        const FeatureMatches& matches,
        const Eigen::Matrix3d& K,
        std::size_t min_inliers,
        PoseRecoveryResult& result) {

        result = PoseRecoveryResult{};

        if (ransac_result.inlier_mask.size() != matches.size()) {
            return false;
        }

        cv::Mat essential;
        cv::Mat camera_matrix;

        cv::eigen2cv(
            ransac_result.essential_matrix, essential);
        cv::eigen2cv(K, camera_matrix);

        cv::Mat mask(
            static_cast<int>(matches.size()),
            1,
            CV_8U,
            cv::Scalar(0));

        for (std::size_t i = 0; i < matches.size(); ++i) {
            mask.at<unsigned char>(static_cast<int>(i)) =
                ransac_result.inlier_mask[i] ? 1 : 0;
        }

        cv::Mat rotation;
        cv::Mat translation;

        const int count = cv::recoverPose(
            essential,
            matches.previous,
            matches.current,
            camera_matrix,
            rotation,
            translation,
            mask);

        if (count < static_cast<int>(min_inliers)) {
            return false;
        }

        cv::cv2eigen(rotation, result.rotation);
        cv::cv2eigen(translation, result.translation);

        result.positive_depth_count =
            static_cast<std::size_t>(count);

        result.success = true;

        return true;
    }
} // namespace

CustomVOResult run_custom_vo(
    dataset::KittiDataset& dataset,
    const CustomVOConfig& config) {

    if (config.fast_threshold <= 0 ||
        config.ransac_max_iterations <= 0 ||
        config.sampson_threshold <= 0.0 ||
        config.min_inliers < 5) {
        throw std::invalid_argument("Invalid custom VO configuration.");
    }

    const Eigen::Matrix3d K = dataset.get_calibration().intrinsic_matrix;
    if (!K.allFinite() || std::abs(K.determinant()) < 1e-12) {
        throw std::runtime_error("Camera intrinsic matrix is invalid.");
    }
    const Eigen::Matrix3d K_inverse = K.inverse();

    dataset::ImageSequence& sequence = dataset.get_image_sequence();
    sequence.reset_stream();

    cv::Mat previous_gray;
    if (!read_next_gray_frame(sequence, previous_gray)) {
        throw std::runtime_error("Could not read the first image frame.");
    }

    Eigen::Matrix3d R_world_camera = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_world_camera = Eigen::Vector3d::Zero();

    CustomVOResult result;
    result.poses.push_back(make_pose_matrix(R_world_camera, t_world_camera));

    std::size_t processed_frames = 1;

    while (sequence.has_next_frame() &&
           (config.max_frames == 0 || processed_frames < config.max_frames)) {
        cv::Mat current_gray;
        if (!read_next_gray_frame(sequence, current_gray)) {
            throw std::runtime_error(
                "An image frame could not be decoded; stopping to preserve trajectory alignment.");
        }

        ++result.attempted_pairs;

        FeatureMatches matches;
        bool motion_found =
            track_features(
                previous_gray,
                current_gray,
                config.fast_threshold,
                matches)
            && matches.size() >= config.min_inliers;

        if (motion_found) {
            const std::vector<Eigen::Vector2d> points_previous =
                normalize_points(matches.previous, K_inverse);
            const std::vector<Eigen::Vector2d> points_current =
                normalize_points(matches.current, K_inverse);

            RansacConfig ransac_config;
            ransac_config.max_iterations = config.ransac_max_iterations;
            ransac_config.sampson_threshold = config.sampson_threshold;
            ransac_config.min_inliers = config.min_inliers;
            ransac_config.random_seed =
                config.random_seed + static_cast<std::uint32_t>(result.attempted_pairs);

            RansacResult ransac_result;

            if (config.use_opencv_essential) {
                motion_found = estimate_essential_opencv(
                    matches, K, ransac_result);
            } else {
                motion_found = estimate_essential_ransac(
                    points_previous,
                    points_current,
                    ransac_result,
                    ransac_config);
            }

            if (motion_found) {
                PoseRecoveryResult pose_result;

                if (config.use_opencv_pose_recovery) {
                    motion_found = recover_pose_opencv(
                        ransac_result,
                        matches,
                        K,
                        config.min_inliers,
                        pose_result);
                } else {
                    motion_found = recover_pose_cheirality(
                        ransac_result.essential_matrix,
                        points_previous,
                        points_current,
                        ransac_result.inlier_mask,
                        pose_result);
                }

                if (motion_found) {
                    // Translation from monocular geometry has direction but no metric scale.
                    const Eigen::Vector3d translation_direction =
                        pose_result.translation.normalized();

                    // Convert previous-to-current motion into the camera pose in world.
                    const Eigen::Matrix3d R_previous_current =
                        pose_result.rotation.transpose();

                    t_world_camera -=
                        R_world_camera * R_previous_current * translation_direction;
                    R_world_camera = R_world_camera * R_previous_current;

                    result.total_inliers += ransac_result.inlier_count;
                    ++result.successful_pairs;
                }
            }
        }

        if (!motion_found) {
            ++result.skipped_pairs;
        }

        result.poses.push_back(make_pose_matrix(R_world_camera, t_world_camera));
        previous_gray = current_gray;
        ++processed_frames;
    }

    return result;
}

} // namespace vo
