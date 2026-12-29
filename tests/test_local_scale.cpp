#include "vo/local_scale.hpp"
#include "test_utils.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <iostream>
#include <random>

namespace
{

Eigen::Vector2d project(const Eigen::Matrix3d& K, const Eigen::Vector3d& point)
{
    return (K * point).hnormalized();
}

std::vector<vo::ScaleObservation> observe(const vo::LandmarkMap& points,
                                          const Eigen::Matrix3d& K, const Eigen::Matrix3d& R,
                                          const Eigen::Vector3d& t)
{
    std::vector<vo::ScaleObservation> observations;
    for (std::uint64_t id = 0; id < 100; ++id)
    {
        const auto found = points.find(id);
        if (found != points.end())
        {
            observations.push_back({id, project(K, found->second),
                                    project(K, R * found->second + t)});
        }
    }
    return observations;
}

} // namespace

int main()
{
    try
    {
        Eigen::Matrix3d K;
        K << 700.0, 0.0, 600.0, 0.0, 650.0, 180.0, 0.0, 0.0, 1.0;
        vo::LandmarkMap points;
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> xy(-2.0, 2.0);
        std::uniform_real_distribution<double> depth(4.0, 12.0);

        for (std::uint64_t id = 0; id < 60; ++id)
        {
            const double x = xy(rng);
            const double y = xy(rng);
            points.emplace(id, Eigen::Vector3d(x, y, depth(rng)));
        }
        const Eigen::Matrix3d R1 =
            Eigen::AngleAxisd(0.04, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Vector3d d1 = Eigen::Vector3d(0.7, 0.1, 0.5).normalized();
        vo::ScaleConfig config;
        const auto first = observe(points, K, R1, d1);
        vo::ScaleUpdate initial;
        test::require(vo::estimate_local_scale({}, first, K, R1, d1, config, initial),
                      "Scale initialization failed");
        test::require(initial.scale == 1.0 && initial.landmarks.size() >= 50,
                      "First valid pair did not initialize the scale to one");
        for (const auto& [id, point] : initial.landmarks)
        {
            test::require((point - (R1 * points.at(id) + d1)).norm() < 1e-8,
                          "DLT point was not expressed in the current camera");
        }

        // Re-observe in the next camera with a non-unit baseline and known outliers.
        vo::LandmarkMap current_points;
        for (const auto& [id, point] : points)
        {
            current_points.emplace(id, R1 * point + d1);
        }
        for (std::uint64_t id = 60; id < 68; ++id)
        {
            const double x = xy(rng);
            const double y = xy(rng);
            current_points.emplace(id, Eigen::Vector3d(x, y, depth(rng)));
        }
        const Eigen::Matrix3d R2 =
            Eigen::AngleAxisd(-0.06, Eigen::Vector3d::UnitX()).toRotationMatrix();
        const Eigen::Vector3d d2 = Eigen::Vector3d(0.3, -0.2, 0.9).normalized();
        constexpr double expected = 1.65;
        auto second = observe(current_points, K, R2, expected * d2);
        for (auto& observation : second)
        {
            if (observation.id < 8)
            {
                observation.current_pixel += Eigen::Vector2d(60.0, -45.0);
            }
            else
            {
                observation.current_pixel += Eigen::Vector2d(0.08, -0.06);
            }
        }
        vo::ScaleUpdate transferred;
        test::require(vo::estimate_local_scale(initial.landmarks, second, K, R2, d2, config,
                                              transferred),
                      "3D-2D scale transfer failed");
        test::require(std::abs(transferred.scale - expected) < 0.02,
                      "Transferred relative scale deviates from ground truth");
        test::require(transferred.inlier_count >= 40
                          && transferred.mean_reprojection_error_pixels < 0.3,
                      "Scale transfer did not reject inconsistent reprojections");
        for (std::uint64_t id = 0; id < 8; ++id)
        {
            test::require(!transferred.landmarks.contains(id), "Outlier landmark retained");
        }
        test::require(transferred.landmarks.contains(60), "New DLT landmark not added");
        const auto& kept = transferred.landmarks.at(20);
        test::require((kept - (R2 * initial.landmarks.at(20) + transferred.scale * d2)).norm()
                          < 1e-8,
                      "Existing landmark was not transformed into the current camera");

        vo::LandmarkMap third_points;
        for (const auto& [id, point] : current_points)
        {
            third_points.emplace(id, R2 * point + expected * d2);
        }
        const Eigen::Matrix3d R3 =
            Eigen::AngleAxisd(0.02, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        const Eigen::Vector3d d3 = Eigen::Vector3d(0.6, 0.1, 0.2).normalized();
        constexpr double next_scale = 0.7;
        const auto third = observe(third_points, K, R3, next_scale * d3);
        vo::ScaleUpdate continued;
        test::require(vo::estimate_local_scale(transferred.landmarks, third, K, R3, d3, config,
                                              continued),
                      "Scale transfer failed after map update");
        test::require(std::abs(continued.scale - next_scale) < 0.02,
                      "Scale was not preserved across multiple accepted cameras");

        // Most stored depths are incorrect, but their previous image projections
        // are still exact. A median-only seed and majority gate cannot recover this case.
        vo::LandmarkMap contaminated = initial.landmarks;
        for (auto& [id, point] : contaminated)
        {
            if (id >= 20)
            {
                // Distinct erroneous depths on the same viewing rays.
                point *= 0.1 + 0.12 * static_cast<double>(id - 20);
            }
        }
        vo::ScaleConfig robust_config = config;
        robust_config.max_reprojection_error_pixels = 0.75;
        const auto minority_observations = observe(current_points, K, R2, expected * d2);
        vo::ScaleUpdate robust;
        test::require(vo::estimate_local_scale(contaminated, minority_observations, K, R2, d2,
                                              robust_config, robust),
                      "Coherent minority scale consensus was not recovered");
        test::require(std::abs(robust.scale - expected) < 0.03,
                      "Minority consensus yielded an incorrect scale");
        test::require(robust.eligible_points >= 50 && robust.best_consensus >= 20
                          && robust.best_consensus < robust.eligible_points / 2
                          && robust.best_consensus >= robust.required_inliers,
                      "Minority-consensus diagnostics are incorrect");

        robust_config.min_inlier_ratio = 0.9;
        vo::ScaleUpdate insufficient;
        test::require(!vo::estimate_local_scale(contaminated, minority_observations, K, R2, d2,
                                               robust_config, insufficient),
                      "Insufficient scale consensus was accepted");
        test::require(insufficient.landmarks.empty() && insufficient.scale == 0.0
                          && insufficient.best_consensus < insufficient.required_inliers
                          && insufficient.best_consensus >= 20,
                      "Rejected estimate lost its diagnostic counts");

        // A failed transfer must not overwrite the previous map or return a stale result.
        const auto exact_second = observe(current_points, K, R2, expected * d2);
        const auto map_size = initial.landmarks.size();
        vo::ScaleUpdate rejected = transferred;
        const auto reject = [&](const vo::LandmarkMap& map,
                                const std::vector<vo::ScaleObservation>& observations,
                                const Eigen::Matrix3d& R, const Eigen::Vector3d& d)
        {
            test::require(!vo::estimate_local_scale(map, observations, K, R, d, config, rejected),
                          "Invalid scale proposal accepted");
            test::require(rejected.landmarks.empty() && rejected.scale == 0.0,
                          "Failed estimate returned stale data");
        };
        reject(initial.landmarks, exact_second, R2, -d2);
        reject(initial.landmarks, {exact_second.begin(), exact_second.begin() + 4}, R2, d2);

        vo::LandmarkMap behind = initial.landmarks;
        for (auto& [id, point] : behind)
        {
            point = -point;
        }
        reject(behind, exact_second, R2, d2);

        const auto pure_rotation = observe(points, K, R1, Eigen::Vector3d::Zero());
        reject({}, pure_rotation, R1, d1);
        test::require(initial.landmarks.size() == map_size, "Input map changed after rejection");

        // Retry using the same valid camera anchor and an accumulated baseline.
        constexpr double longer_baseline = 2.4;
        const auto retry = observe(current_points, K, R2, longer_baseline * d2);
        vo::ScaleUpdate recovered;
        test::require(vo::estimate_local_scale(initial.landmarks, retry, K, R2, d2, config,
                                              recovered),
                      "Scale recovery from last accepted camera failed");
        test::require(std::abs(recovered.scale - longer_baseline) < 1e-8,
                      "Recovered baseline is incorrect");
        std::cout << "Local scale tests passed. Initial: " << initial.scale
                  << ", transferred: " << transferred.scale
                  << ", expected: " << expected
                  << ", recovered: " << recovered.scale
                  << ", minority consensus: " << robust.best_consensus << '/'
                  << robust.eligible_points << ", scale: " << robust.scale << '\n';
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
