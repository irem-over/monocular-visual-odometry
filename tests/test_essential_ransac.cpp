#include "vo/essential_ransac.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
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
        constexpr std::size_t inlier_total = 40;
        constexpr std::size_t outlier_total = 10;

        std::mt19937 rng(123);
        std::uniform_real_distribution<double> xy(-1.0, 1.0);
        std::uniform_real_distribution<double> depth(4.0, 8.0);

        const Eigen::Matrix3d R =
            Eigen::AngleAxisd(0.12, Eigen::Vector3d(0.2, 0.7, 0.4).normalized()).toRotationMatrix();

        const Eigen::Vector3d t(0.35, -0.08, 0.12);

        std::vector<Eigen::Vector2d> points1;
        std::vector<Eigen::Vector2d> points2;

        // Generate geometrically consistent correspondences.
        for (std::size_t i = 0; i < inlier_total; ++i)
        {
            const Eigen::Vector3d P(xy(rng), xy(rng), depth(rng));
            const Eigen::Vector3d P2 = R * P + t;

            points1.emplace_back(P.x() / P.z(), P.y() / P.z());
            points2.emplace_back(P2.x() / P2.z(), P2.y() / P2.z());
        }

        // Add deliberately incorrect correspondences.
        for (std::size_t i = 0; i < outlier_total; ++i)
        {
            points1.emplace_back(xy(rng), xy(rng));
            points2.emplace_back(xy(rng), xy(rng));
        }

        vo::RansacConfig config;
        config.max_iterations = 250;
        config.sampson_threshold = 1e-7;
        config.min_inliers = 30;
        config.random_seed = 42;

        vo::RansacResult result;

        const bool success = vo::estimate_essential_ransac(points1, points2, result, config);

        require(success, "RANSAC failed to estimate an essential matrix.");
        require(result.success, "RANSAC result was not marked successful.");
        require(result.inlier_mask.size() == points1.size(), "Inlier mask has an incorrect size.");
        require(result.inlier_count >= config.min_inliers, "RANSAC found too few inliers.");

        std::size_t correctly_classified_inliers = 0;
        std::size_t rejected_outliers = 0;

        for (std::size_t i = 0; i < inlier_total; ++i)
        {
            if (result.inlier_mask[i])
            {
                ++correctly_classified_inliers;
            }
        }

        for (std::size_t i = inlier_total; i < points1.size(); ++i)
        {
            if (!result.inlier_mask[i])
            {
                ++rejected_outliers;
            }
        }

        require(correctly_classified_inliers >= 35,
                "RANSAC rejected too many valid correspondences.");
        require(rejected_outliers >= 8, "RANSAC failed to reject enough outliers.");

        require(result.essential_matrix.allFinite(), "Non-finite essential matrix.");
        require(std::isfinite(result.mean_sampson_error), "Non-finite mean error.");
        require(result.mean_sampson_error >= 0.0
                    && result.mean_sampson_error < config.sampson_threshold,
                "Mean inlier error is outside the threshold.");
        require(result.inlier_count
                    == static_cast<std::size_t>(
                        std::count(result.inlier_mask.begin(), result.inlier_mask.end(), true)),
                "Inlier count does not match the mask.");
        require(result.iterations == config.max_iterations, "Unexpected iteration count.");

        std::cout << "RANSAC inliers: " << result.inlier_count << '\n';
        std::cout << "Correctly classified inliers: " << correctly_classified_inliers << '\n';
        std::cout << "Rejected outliers: " << rejected_outliers << '\n';
        std::cout << "Iterations: " << result.iterations << '\n';
        // Reuse a successful result to verify that invalid input resets it.
        const auto expect_failure = [&](const std::vector<Eigen::Vector2d>& a,
                                        const std::vector<Eigen::Vector2d>& b,
                                        const vo::RansacConfig& invalid_config)
        {
            vo::RansacResult failed = result;
            require(!vo::estimate_essential_ransac(a, b, failed, invalid_config),
                    "Invalid input was accepted.");
            require(!failed.success && failed.inlier_mask.empty() && failed.inlier_count == 0
                        && failed.iterations == 0,
                    "Failed result was not reset.");
        };

        auto invalid_config = config;
        for (double threshold : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::quiet_NaN()})
        {
            invalid_config.sampson_threshold = threshold;
            expect_failure(points1, points2, invalid_config);
        }

        invalid_config = config;
        invalid_config.max_iterations = 0;
        expect_failure(points1, points2, invalid_config);
        invalid_config = config;
        invalid_config.min_inliers = 4;
        expect_failure(points1, points2, invalid_config);
        invalid_config.min_inliers = points1.size() + 1;
        expect_failure(points1, points2, invalid_config);

        auto invalid_points = points2;
        invalid_points.pop_back();
        expect_failure(points1, invalid_points, config);
        invalid_points = points2;
        invalid_points[0].x() = std::numeric_limits<double>::quiet_NaN();
        expect_failure(points1, invalid_points, config);
        const std::vector<Eigen::Vector2d> too_few(4, Eigen::Vector2d::Zero());
        expect_failure(too_few, too_few, config);

        std::cout << "RANSAC test passed.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
