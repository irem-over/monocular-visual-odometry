#pragma once

#include "vo/local_scale.hpp"

#include <Eigen/Core>
#include <filesystem>
#include <span>
#include <vector>

namespace vo
{

void save_tum_trajectory(const std::vector<Eigen::Matrix4d>& poses,
                         std::span<const double> timestamps, const std::filesystem::path& path);

// Export only the last accepted local map in the trajectory's arbitrary world scale.
void save_local_landmarks_ply(const LandmarkMap& landmarks, const Eigen::Matrix4d& world_camera,
                              const std::filesystem::path& path);

} // namespace vo
