#include "vo/essential_ransac.hpp"

#include <Eigen/Geometry>
#include <Eigen/LU>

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

void test_noisy_correspondences()
{
    constexpr std::size_t inlier_total = 80;
    constexpr std::size_t outlier_total = 20;
    std::mt19937 rng(321);
    std::uniform_real_distribution<double> xy(-1.0, 1.0);
    std::uniform_real_distribution<double> depth(4.0, 8.0);
    std::normal_distribution<double> noise(0.0, 0.0005);
    const Eigen::Matrix3d R =
        Eigen::AngleAxisd(0.12, Eigen::Vector3d(0.2, 0.7, 0.4).normalized()).toRotationMatrix();
    const Eigen::Vector3d t(0.35, -0.08, 0.12);
    std::vector<Eigen::Vector2d> points1, points2;

    for (std::size_t i = 0; i < inlier_total; ++i)
    {
        const double x = xy(rng);
        const double y = xy(rng);
        const Eigen::Vector3d P(x, y, depth(rng));
        const Eigen::Vector3d P2 = R * P + t;
        Eigen::Vector2d p1 = P.head<2>() / P.z();
        Eigen::Vector2d p2 = P2.head<2>() / P2.z();
        p1.x() += noise(rng);
        p1.y() += noise(rng);
        p2.x() += noise(rng);
        p2.y() += noise(rng);
        points1.push_back(p1);
        points2.push_back(p2);
    }
    for (std::size_t i = 0; i < outlier_total; ++i)
    {
        const double x1 = xy(rng);
        const double y1 = xy(rng);
        const double x2 = xy(rng);
        const double y2 = xy(rng);
        points1.emplace_back(x1, y1);
        points2.emplace_back(x2, y2);
    }

    vo::RansacConfig config;
    config.max_iterations = 500;
    config.sampson_threshold = 5e-6;
    config.min_inliers = 72;
    config.random_seed = 42;
    vo::RansacResult result;
    require(vo::estimate_essential_ransac(points1, points2, result, config),
            "RANSAC failed on noisy correspondences.");
    require(result.success && result.inlier_mask.size() == points1.size(),
            "Invalid noisy RANSAC result.");
    const auto split = result.inlier_mask.begin() + inlier_total;
    const auto correct = std::count(result.inlier_mask.begin(), split, true);
    const auto rejected = std::count(split, result.inlier_mask.end(), false);
    require(result.essential_matrix.allFinite() && result.essential_matrix.norm() > 0.0,
            "Invalid noisy essential matrix.");
    Eigen::Matrix3d skew_t;
    skew_t << 0.0, -t.z(), t.y(), t.z(), 0.0, -t.x(), -t.y(), t.x(), 0.0;
    const Eigen::Matrix3d expected = (skew_t * R).normalized();
    // Essential matrices are equivalent up to nonzero scale, including sign.
    const double similarity =
        std::abs((expected.array() * result.essential_matrix.normalized().array()).sum());
    std::cout << "Noisy inliers correctly classified: " << correct << "/80\n";
    std::cout << "Noisy outliers rejected: " << rejected << "/20\n";
    std::cout << "Noisy essential matrix similarity: " << similarity << '\n';
    std::cout << "Noisy mean Sampson error: " << result.mean_sampson_error << '\n';
    require(correct >= 72, "Too many noisy inliers rejected.");
    require(rejected >= 18, "Too few noisy outliers rejected.");
    require(similarity >= 0.95, "Noisy essential matrix differs from ground truth.");
    require(std::isfinite(result.mean_sampson_error) && result.mean_sampson_error >= 0.0
                && result.mean_sampson_error < config.sampson_threshold,
            "Invalid noisy mean Sampson error.");
    require(result.inlier_count
                == static_cast<std::size_t>(
                    std::count(result.inlier_mask.begin(), result.inlier_mask.end(), true)),
            "Noisy inlier count does not match mask.");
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

        // A horizontal epipolar line has squared pixel Sampson error dy^2 / 2.
        Eigen::Matrix3d K;
        K << 700, 0, 600, 0, 500, 180, 0, 0, 1;
        Eigen::Matrix3d E;
        E << 0, 0, 0, 0, 0, -1, 0, 1, 0;
        const std::vector<Eigen::Vector2d> pixel_a{{600, 180}, {600, 180}};
        const std::vector<Eigen::Vector2d> pixel_b{{620, 181}, {620, 182}};
        vo::RansacResult pixel_score;
        require(vo::score_essential_pixels(E, pixel_a, pixel_b, K.inverse(), 1.0, pixel_score),
                "Pixel scorer failed.");
        require(pixel_score.inlier_count == 1 && pixel_score.inlier_mask[0]
                    && !pixel_score.inlier_mask[1]
                    && std::abs(pixel_score.mean_sampson_error - 0.5) < 1e-9,
                "Pixel-space Sampson classification is incorrect.");

        std::vector<Eigen::Vector2d> pixels1, pixels2;
        for (std::size_t i = 0; i < points1.size(); ++i)
        {
            const Eigen::Vector3d a = K * points1[i].homogeneous();
            const Eigen::Vector3d b = K * points2[i].homogeneous();
            pixels1.push_back(a.hnormalized());
            pixels2.push_back(b.hnormalized());
        }
        vo::RansacResult pixel_ransac, rescored;
        require(vo::estimate_essential_ransac_pixels(points1, points2, pixels1, pixels2, K.inverse(),
                                                     0.5, pixel_ransac, config),
                "Pixel-space RANSAC failed.");
        require(vo::score_essential_pixels(pixel_ransac.essential_matrix, pixels1, pixels2,
                                           K.inverse(), 0.5, rescored),
                "Shared scorer could not rescore RANSAC estimate.");
        require(pixel_ransac.inlier_mask == rescored.inlier_mask,
                "RANSAC and final shared scorer use different masks.");

        test_noisy_correspondences();

        std::cout << "RANSAC test passed.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
