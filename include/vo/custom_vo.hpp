#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

#include <Eigen/Dense>

#include "dataset/kitti_dataset.hpp"

namespace vo
{

struct CustomVOConfig
{
    int fast_threshold = 20;
    int ransac_max_iterations = 500;
    double sampson_threshold = 1e-5;
    std::size_t min_inliers = 8;
    std::size_t max_frames = 0; // 0 means all frames
    std::uint32_t random_seed = 42;
    bool use_opencv_essential = false;
    bool use_opencv_pose_recovery = false;
};

struct CustomVOResult
{
    std::vector<Eigen::Matrix4d> poses;
    std::size_t attempted_pairs = 0;
    std::size_t successful_pairs = 0;
    std::size_t skipped_pairs = 0;
    std::size_t total_inliers = 0;
};

CustomVOResult run_custom_vo(dataset::KittiDataset& dataset,
                             const CustomVOConfig& config = CustomVOConfig{});

} // namespace vo
