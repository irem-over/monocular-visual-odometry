#include "vo/essential_ransac.hpp"

#include "vo/five_point_solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <utility>

namespace vo
{
namespace
{

double sampson_error(const Eigen::Matrix3d& E, const Eigen::Vector2d& point1,
                     const Eigen::Vector2d& point2, double min_denominator)
{
    const Eigen::Vector3d x1(point1.x(), point1.y(), 1.0);
    const Eigen::Vector3d x2(point2.x(), point2.y(), 1.0);

    const Eigen::Vector3d Ex1 = E * x1;
    const Eigen::Vector3d Etx2 = E.transpose() * x2;

    // First-order approximation to the squared geometric correction error.
    const double numerator = x2.dot(Ex1);
    const double denominator =
        Ex1.x() * Ex1.x() + Ex1.y() * Ex1.y() + Etx2.x() * Etx2.x() + Etx2.y() * Etx2.y();

    if (!(denominator > 0.0) || denominator < min_denominator)
    {
        return std::numeric_limits<double>::infinity();
    }

    return (numerator * numerator) / denominator;
}

bool score_model(const Eigen::Matrix3d& E, const std::vector<Eigen::Vector2d>& points1,
                 const std::vector<Eigen::Vector2d>& points2, double threshold,
                 std::vector<bool>& mask, std::size_t& inlier_count, double& mean_error, double min_denominator)
{
    mask.assign(points1.size(), false);
    inlier_count = 0;
    double total_error = 0.0;

    for (std::size_t i = 0; i < points1.size(); ++i)
    {
        const double error = sampson_error(E, points1[i], points2[i], min_denominator);

        if (std::isfinite(error) && error < threshold)
        {
            mask[i] = true;
            ++inlier_count;
            total_error += error;
        }
    }

    if (inlier_count == 0)
    {
        mean_error = std::numeric_limits<double>::infinity();
        return false;
    }

    mean_error = total_error / static_cast<double>(inlier_count);
    return true;
}

bool estimate_essential_ransac_impl(const std::vector<Eigen::Vector2d>& points1,
                               const std::vector<Eigen::Vector2d>& points2, RansacResult& result,
                               const RansacConfig& config,
                               const std::vector<Eigen::Vector2d>& score_points1,
                               const std::vector<Eigen::Vector2d>& score_points2,
                               const Eigen::Matrix3d& transform, double squared_threshold, bool pixel_space)
{
    result = RansacResult{};

    if (points1.size() != points2.size() || points1.size() < 5 || config.max_iterations <= 0
        || !std::isfinite(config.sampson_threshold) || config.sampson_threshold <= 0.0
        || config.min_inliers < 5 || config.min_inliers > points1.size()
        || score_points1.size() != points1.size() || score_points2.size() != points2.size()
        || !transform.allFinite() || !std::isfinite(squared_threshold) || squared_threshold <= 0.0)
    {
        return false;
    }

    for (std::size_t i = 0; i < points1.size(); ++i)
    {
        if (!points1[i].allFinite() || !points2[i].allFinite()
            || !score_points1[i].allFinite() || !score_points2[i].allFinite())
        {
            return false;
        }
    }

    std::mt19937 rng(config.random_seed);
    std::vector<std::size_t> indices(points1.size());
    std::iota(indices.begin(), indices.end(), 0);

    std::vector<bool> best_mask;
    std::size_t best_count = 0;
    double best_error = std::numeric_limits<double>::infinity();
    Eigen::Matrix3d best_E = Eigen::Matrix3d::Zero();

    for (int iteration = 0; iteration < config.max_iterations; ++iteration)
    {
        // Sample five distinct correspondence indices without replacement.
        std::shuffle(indices.begin(), indices.end(), rng);

        std::array<Eigen::Vector2d, 5> sample1;
        std::array<Eigen::Vector2d, 5> sample2;

        for (int i = 0; i < 5; ++i)
        {
            sample1[i] = points1[indices[i]];
            sample2[i] = points2[indices[i]];
        }

        const auto candidates = solve_five_point(sample1, sample2);

        for (const Eigen::Matrix3d& candidate : candidates)
        {
            if (!candidate.allFinite())
            {
                continue;
            }

            std::vector<bool> current_mask;
            std::size_t current_count = 0;
            double current_error = 0.0;

            Eigen::Matrix3d model = candidate;
            if (pixel_space)
            {
                model = transform.transpose() * candidate * transform;
                if (model.norm() > 0.0)
                {
                    model.normalize();
                }
            }
            if (!model.allFinite() || model.norm() == 0.0
                || !score_model(model, score_points1, score_points2, squared_threshold,
                                current_mask, current_count, current_error, pixel_space ? 0.0 : 1e-12))
            {
                continue;
            }

            // Prefer consensus size; use mean inlier error to break ties.
            const bool better_model =
                current_count > best_count
                || (current_count == best_count && current_error < best_error);

            if (better_model)
            {
                best_count = current_count;
                best_error = current_error;
                best_mask = std::move(current_mask);
                best_E = candidate;
            }
        }

        result.iterations = iteration + 1;
    }

    if (best_count < config.min_inliers)
    {
        return false;
    }

    result.success = true;
    result.essential_matrix = best_E;
    result.inlier_mask = std::move(best_mask);
    result.inlier_count = best_count;
    result.mean_sampson_error = best_error;

    return true;
}

} // namespace

bool estimate_essential_ransac(const std::vector<Eigen::Vector2d>& points1,
                               const std::vector<Eigen::Vector2d>& points2, RansacResult& result,
                               const RansacConfig& config)
{
    return estimate_essential_ransac_impl(points1, points2, result, config, points1, points2,
                                          Eigen::Matrix3d::Identity(), config.sampson_threshold, false);
}

bool score_essential_pixels(const Eigen::Matrix3d& E,
                            const std::vector<Eigen::Vector2d>& pixels1,
                            const std::vector<Eigen::Vector2d>& pixels2,
                            const Eigen::Matrix3d& K_inverse, double threshold_pixels,
                            RansacResult& result)
{
    result = RansacResult{};
    const Eigen::Matrix3d F = K_inverse.transpose() * E * K_inverse;
    const double threshold = threshold_pixels * threshold_pixels;
    if (!F.allFinite() || F.norm() == 0.0 || pixels1.size() != pixels2.size()
        || !std::isfinite(threshold) || threshold_pixels <= 0.0)
    {
        return false;
    }
    result.essential_matrix = E;
    result.success = score_model(F.normalized(), pixels1, pixels2, threshold, result.inlier_mask,
                                 result.inlier_count, result.mean_sampson_error, 0.0);
    return result.success;
}

bool estimate_essential_ransac_pixels(const std::vector<Eigen::Vector2d>& points1,
                                      const std::vector<Eigen::Vector2d>& points2,
                                      const std::vector<Eigen::Vector2d>& pixels1,
                                      const std::vector<Eigen::Vector2d>& pixels2,
                                      const Eigen::Matrix3d& K_inverse, double threshold_pixels,
                                      RansacResult& result, const RansacConfig& config)
{
    if (threshold_pixels <= 0.0)
    {
        result = RansacResult{};
        return false;
    }
    return estimate_essential_ransac_impl(points1, points2, result, config, pixels1, pixels2,
                                          K_inverse, threshold_pixels * threshold_pixels, true);
}

} // namespace vo
