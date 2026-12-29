#include "vo/shared_vo.hpp"
#include "test_utils.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <iostream>
#include <random>

int main()
{
    try
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> xy(-1.5, 1.5);
        std::uniform_real_distribution<double> depth(4.0, 8.0);
        Eigen::Matrix3d K;
        K << 700, 0, 600, 0, 650, 180, 0, 0, 1;
        const Eigen::Matrix3d R =
            Eigen::AngleAxisd(0.12, Eigen::Vector3d(0.2, 0.7, 0.4).normalized()).toRotationMatrix();
        const Eigen::Vector3d t(0.35, -0.08, 0.12);

        vo::FeatureMatches matches;
        for (int i = 0; i < 60; ++i)
        {
            const double x = xy(rng);
            const double y = xy(rng);
            const Eigen::Vector3d P(x, y, depth(rng));
            const Eigen::Vector3d p = K * P;
            const Eigen::Vector3d q = K * (R * P + t);
            matches.previous.emplace_back(p.x() / p.z(), p.y() / p.z());
            matches.current.emplace_back(q.x() / q.z(), q.y() / q.z());
            matches.ids.push_back(i);
        }

        vo::SharedVOConfig config;
        config.threshold_pixels = 0.5;
        config.ransac.max_iterations = 100;
        vo::RelativePose v1, v2;
        test::require(vo::estimate_relative_pose(matches, K, vo::SolverVersion::V1, config, v1),
                      "OpenCV pose estimation failed");
        test::require(vo::estimate_relative_pose(matches, K, vo::SolverVersion::V2, config, v2),
                      "Custom pose estimation failed");

        for (const auto* pose : {&v1, &v2})
        {
            test::require(pose->essential.inlier_mask.size() == matches.size(),
                          "Inlier mask does not match shared observations");
            test::require(pose->essential.inlier_count >= 55, "Too few inliers");
            test::require((pose->rotation - R).norm() < 0.05, "Rotation differs from ground truth");
            test::require(pose->translation.dot(t.normalized()) > 0.98,
                          "Translation direction differs from ground truth");
        }

        const auto difference = vo::compare_relative_poses(v1, v2);
        test::require(difference.essential_similarity > 0.95, "Essential matrix disagreement");
        test::require(difference.rotation_degrees < 2.0, "Rotation disagreement");
        test::require(difference.translation_degrees < 5.0, "Translation disagreement");
        std::cout << "Shared VO: E similarity = " << difference.essential_similarity
                  << ", R difference = " << difference.rotation_degrees
                  << " deg, t difference = " << difference.translation_degrees << " deg\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
