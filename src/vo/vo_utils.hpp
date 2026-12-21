#pragma once

#include "dataset/kitti_dataset.hpp"

#include <Eigen/Dense>
#include <opencv2/imgproc.hpp>

namespace vo::detail
{

inline bool read_next_gray_frame(dataset::ImageSequence& sequence, cv::Mat& gray)
{
    cv::Mat frame;
    if (!sequence.get_next_frame(frame) || frame.empty())
    {
        return false;
    }

    switch (frame.channels())
    {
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

inline Eigen::Matrix4d make_pose_matrix(const Eigen::Matrix3d& rotation,
                                        const Eigen::Vector3d& translation)
{
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose.block<3, 3>(0, 0) = rotation;
    pose.block<3, 1>(0, 3) = translation;
    return pose;
}

// Invert previous-to-current motion before composing the camera-to-world pose.
inline void update_world_pose(Eigen::Matrix3d& R_world_camera, Eigen::Vector3d& t_world_camera,
                              const Eigen::Matrix3d& R_current_previous,
                              const Eigen::Vector3d& t_current_previous)
{
    const Eigen::Matrix3d R_world_previous = R_world_camera;
    const Eigen::Matrix3d R_previous_current = R_current_previous.transpose();
    t_world_camera -= R_world_previous * R_previous_current * t_current_previous;
    R_world_camera = R_world_previous * R_previous_current;
}

} // namespace vo::detail
