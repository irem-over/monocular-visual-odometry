#include "vo/trajectory_output.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>

namespace vo
{

void save_tum_trajectory(const std::vector<Eigen::Matrix4d>& poses,
                         std::span<const double> timestamps, const std::filesystem::path& path)
{
    if (poses.size() != timestamps.size())
    {
        throw std::runtime_error("Pose and timestamp counts differ");
    }
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    for (std::size_t i = 0; i < poses.size(); ++i)
    {
        if (!poses[i].allFinite() || !std::isfinite(timestamps[i])
            || (i > 0 && timestamps[i] <= timestamps[i - 1]))
        {
            throw std::runtime_error("Invalid TUM trajectory pose or timestamp");
        }
        const Eigen::Vector3d t = poses[i].block<3, 1>(0, 3);
        Eigen::Quaterniond q(poses[i].block<3, 3>(0, 0));
        q.normalize();
        if (!q.coeffs().allFinite())
        {
            throw std::runtime_error("Invalid TUM trajectory rotation");
        }
        out << timestamps[i] << ' ' << t.x() << ' ' << t.y() << ' ' << t.z() << ' '
            << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w() << '\n';
    }
    out.close();
    if (!out)
    {
        throw std::runtime_error("Failed to save TUM trajectory: " + path.string());
    }
}

void save_local_landmarks_ply(const LandmarkMap& landmarks, const Eigen::Matrix4d& world_camera,
                              const std::filesystem::path& path)
{
    if (!world_camera.allFinite())
    {
        throw std::runtime_error("Invalid landmark reference pose");
    }
    std::vector<std::uint64_t> ids;
    ids.reserve(landmarks.size());
    for (const auto& [id, point] : landmarks)
    {
        if (!point.allFinite())
        {
            throw std::runtime_error("Invalid local landmark");
        }
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());

    std::ofstream out(path);
    out.imbue(std::locale::classic());
    out << std::setprecision(17)
        << "ply\nformat ascii 1.0\n"
        << "comment Last accepted local landmarks in arbitrary world scale\n"
        << "element vertex " << ids.size() << '\n'
        << "property double x\nproperty double y\nproperty double z\nend_header\n";
    for (auto id : ids)
    {
        const Eigen::Vector3d point = world_camera.block<3, 3>(0, 0) * landmarks.at(id)
                                      + world_camera.block<3, 1>(0, 3);
        if (!point.allFinite())
        {
            throw std::runtime_error("Invalid world landmark");
        }
        out << point.x() << ' ' << point.y() << ' ' << point.z() << '\n';
    }
    out.close();
    if (!out)
    {
        throw std::runtime_error("Failed to save local landmarks: " + path.string());
    }
}

} // namespace vo
