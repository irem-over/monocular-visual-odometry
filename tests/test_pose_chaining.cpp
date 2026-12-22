#include "../src/vo/vo_utils.hpp"
#include "test_utils.hpp"
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <iostream>

int main()
{
    try
    {
        Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t = Eigen::Vector3d::Zero();
        const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
        vo::detail::update_world_pose(R, t, identity, Eigen::Vector3d(1, 0, 0));
        test::require((t - Eigen::Vector3d(-1, 0, 0)).norm() < 1e-12, "Translation sign incorrect");
        test::require((R - identity).norm() < 1e-12, "Unexpected rotation");
        Eigen::Matrix4d expected = Eigen::Matrix4d::Identity();
        expected(0, 3) = -1;
        auto step = [&](const Eigen::Matrix3d& relative_R, const Eigen::Vector3d& relative_t)
        {
            Eigen::Matrix4d relative = Eigen::Matrix4d::Identity();
            relative.block<3, 3>(0, 0) = relative_R;
            relative.block<3, 1>(0, 3) = relative_t;
            expected = (expected * relative.inverse()).eval();
            vo::detail::update_world_pose(R, t, relative_R, relative_t);
            const auto actual = vo::detail::make_pose_matrix(R, t);
            test::require((actual - expected).norm() < 1e-10, "Pose composition mismatch");
            test::require((R.transpose() * R - identity).norm() < 1e-10, "Rotation not orthogonal");
            test::require(std::abs(R.determinant() - 1) < 1e-10, "Invalid rotation determinant");
        };
        step(Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ()).toRotationMatrix(),
             Eigen::Vector3d::Zero());
        test::require((t - Eigen::Vector3d(-1, 0, 0)).norm() < 1e-12,
                      "Pure rotation moved camera center");
        step(Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()).toRotationMatrix(),
             Eigen::Vector3d(0.3, -0.2, 0.7));
        step(Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitX()).toRotationMatrix(),
             Eigen::Vector3d(-0.4, 0.1, 0.2));
        std::cout << "Pose chaining tests passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
