#include "vo/pose_recovery.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{

void require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

} // namespace

int main()
{
    try
    {
        const Eigen::Matrix3d R =
            Eigen::AngleAxisd(0.12, Eigen::Vector3d(0.2, 0.7, 0.4).normalized()).toRotationMatrix();

        const Eigen::Vector3d t(0.35, -0.08, 0.12);

        Eigen::Matrix3d skew_t;
        skew_t << 0.0, -t.z(), t.y(), t.z(), 0.0, -t.x(), -t.y(), t.x(), 0.0;

        const Eigen::Matrix3d E = skew_t * R;

        std::vector<Eigen::Vector2d> points1;
        std::vector<Eigen::Vector2d> points2;
        std::vector<bool> mask;

        // Generate 30 points visible in both camera views.
        for (int i = 0; i < 30; ++i)
        {
            const double x = -0.8 + 0.055 * i;
            const double y = -0.4 + 0.07 * (i % 11);
            const double z = 4.0 + 0.12 * i;

            const Eigen::Vector3d X(x, y, z);
            const Eigen::Vector3d X2 = R * X + t;

            require(X.z() > 0.0 && X2.z() > 0.0,
                    "Synthetic point is not in front of both cameras.");

            points1.emplace_back(X.x() / X.z(), X.y() / X.z());
            points2.emplace_back(X2.x() / X2.z(), X2.y() / X2.z());
            mask.push_back(true);
        }

        // Add two outliers; they must not affect pose recovery.
        points1.emplace_back(0.7, -0.5);
        points2.emplace_back(-0.4, 0.8);
        mask.push_back(false);

        points1.emplace_back(-0.2, 0.9);
        points2.emplace_back(0.6, -0.7);
        mask.push_back(false);

        // Test DLT triangulation independently with the known pose.
        Eigen::Vector3d triangulated;
        require(vo::triangulate_dlt(points1[0], points2[0], R, t, triangulated),
                "DLT triangulation failed.");

        const Eigen::Vector3d original(-0.8, -0.4, 4.0);

        require((triangulated - original).norm() < 1e-8,
                "DLT did not recover the original 3D point.");

        // Recover pose from E and select the correct solution.
        vo::PoseRecoveryResult result;

        require(vo::recover_pose_cheirality(E, points1, points2, mask, result),
                "Pose recovery failed.");

        require(result.success, "Pose result was not marked successful.");

        require((result.rotation - R).norm() < 1e-6,
                "Recovered rotation does not match ground truth.");

        require(result.translation.normalized().dot(t.normalized()) > 1.0 - 1e-6,
                "Recovered translation direction is incorrect.");

        require(result.positive_depth_count == 30,
                "Cheirality check did not retain all valid points.");

        require(result.points3d.size() == points1.size(),
                "Triangulated point vector has an incorrect size.");

        require(std::abs(result.translation.norm() - 1.0) < 1e-8,
                "Recovered translation is not unit length.");
        require(std::abs(result.rotation.determinant() - 1.0) < 1e-8,
                "Recovered rotation is not proper.");

        for (int i = 0; i < 30; ++i)
        {
            const Eigen::Vector3d expected(-0.8 + 0.055 * i, -0.4 + 0.07 * (i % 11),
                                           4.0 + 0.12 * i);
            const Eigen::Vector3d& X = result.points3d[i];
            require(X.allFinite(), "Valid point is not finite.");
            require((X - expected / t.norm()).norm() < 1e-6,
                    "Recovered point has incorrect coordinates or scale.");
            require(X.z() > 0.0 && (result.rotation * X + result.translation).z() > 0.0,
                    "Recovered point violates cheirality.");
        }

        for (std::size_t i = 30; i < points1.size(); ++i)
        {
            require(result.points3d[i].array().isNaN().all(),
                    "Masked outlier was not stored as NaN.");
        }

        std::cout << "Positive-depth points: " << result.positive_depth_count << '\n';
        std::cout << "Rotation recovery passed.\n";
        std::cout << "Translation direction recovery passed.\n";
        std::cout << "DLT triangulation passed.\n";
        require(
            !vo::recover_pose_cheirality(Eigen::Matrix3d::Zero(), points1, points2, mask, result),
            "Zero essential matrix was accepted.");
        require(!result.success && result.points3d.empty() && result.positive_depth_count == 0,
                "Failed recovery did not reset the result.");

        std::cout << "Pose recovery test passed.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
