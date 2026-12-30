#include "vo/trajectory_output.hpp"
#include "test_utils.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numbers>
#include <sstream>

int main()
{
    try
    {
        test::TemporaryDirectory dir;
        Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
        pose.block<3, 3>(0, 0) =
            Eigen::AngleAxisd(std::numbers::pi / 2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        pose.block<3, 1>(0, 3) = Eigen::Vector3d(10, 20, 30);
        const std::vector<Eigen::Matrix4d> poses{Eigen::Matrix4d::Identity(), pose};
        const std::vector<double> timestamps{1305031102.175304, 1305031102.243211};
        const auto trajectory = dir.path / "tum.txt";
        vo::save_tum_trajectory(poses, timestamps, trajectory);
        std::ifstream input(trajectory);
        for (std::size_t i = 0; i < poses.size(); ++i)
        {
            double time, x, y, z, qx, qy, qz, qw;
            test::require(static_cast<bool>(input >> time >> x >> y >> z >> qx >> qy >> qz >> qw),
                          "Malformed TUM trajectory row");
            const Eigen::Quaterniond q(qw, qx, qy, qz);
            test::require(time == timestamps[i] &&
                              (Eigen::Vector3d(x, y, z) - poses[i].block<3, 1>(0, 3)).norm()
                                  < 1e-10 &&
                              (q.toRotationMatrix() - poses[i].block<3, 3>(0, 0)).norm() < 1e-10,
                          "TUM pose or timestamp not preserved");
        }
        double extra;
        test::require(!(input >> extra), "Unexpected trajectory columns");
        test::require_failure(
            [&] { vo::save_tum_trajectory(poses, std::span(timestamps).first(1), trajectory); },
            "Mismatched timestamp count accepted");

        vo::LandmarkMap landmarks;
        landmarks.emplace(9, Eigen::Vector3d(0, 1, 2));
        landmarks.emplace(4, Eigen::Vector3d(1, 0, 3));
        const auto ply = dir.path / "landmarks.ply";
        vo::save_local_landmarks_ply(landmarks, pose, ply);
        std::ifstream cloud(ply);
        std::string line;
        bool correct_count = false, end_header = false;
        while (std::getline(cloud, line))
        {
            correct_count |= line == "element vertex 2";
            if (line == "end_header")
            {
                end_header = true;
                break;
            }
        }
        test::require(correct_count && end_header, "Invalid PLY header");
        for (auto id : {4, 9})
        {
            double x, y, z;
            test::require(static_cast<bool>(cloud >> x >> y >> z), "Missing PLY vertex");
            const Eigen::Vector3d expected =
                pose.block<3, 3>(0, 0) * landmarks.at(id) + pose.block<3, 1>(0, 3);
            test::require((Eigen::Vector3d(x, y, z) - expected).norm() < 1e-10,
                          "PLY must use the world coordinate frame");
        }
        test::require(!(cloud >> extra), "Unexpected PLY vertices");
        std::cout << "Trajectory and PLY export tests passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
