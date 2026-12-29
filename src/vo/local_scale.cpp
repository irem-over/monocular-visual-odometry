#include "vo/local_scale.hpp"

#include "vo/pose_recovery.hpp"

#include <Eigen/Geometry>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

namespace vo
{
namespace
{

constexpr double min_depth = 1e-9;

struct ScaleConstraint
{
    std::uint64_t id;
    Eigen::Vector3d rotated_point;
    Eigen::Vector2d pixel;
    Eigen::Vector3d a;
    Eigen::Vector3d b;
};

bool project(const Eigen::Matrix3d& K, const Eigen::Vector3d& X, Eigen::Vector2d& pixel)
{
    if (!X.allFinite() || X.z() <= min_depth)
    {
        return false;
    }
    const Eigen::Vector3d p = K * X;
    if (!p.allFinite() || p.z() <= min_depth)
    {
        return false;
    }
    pixel = p.hnormalized();
    return pixel.allFinite();
}

double reprojection_error(const Eigen::Matrix3d& K, const Eigen::Vector3d& X,
                          const Eigen::Vector2d& pixel)
{
    Eigen::Vector2d projected;
    return project(K, X, projected) ? (projected - pixel).norm()
                                   : std::numeric_limits<double>::infinity();
}

std::vector<std::size_t> select_inliers(const std::vector<ScaleConstraint>& constraints,
                                       const Eigen::Matrix3d& K, const Eigen::Vector3d& d,
                                       double scale, double threshold)
{
    std::vector<std::size_t> inliers;
    for (std::size_t i = 0; i < constraints.size(); ++i)
    {
        const auto& c = constraints[i];
        if (reprojection_error(K, c.rotated_point + scale * d, c.pixel) <= threshold)
        {
            inliers.push_back(i);
        }
    }
    return inliers;
}

bool solve_scale(const std::vector<ScaleConstraint>& constraints,
                 const std::vector<std::size_t>& inliers, double& scale)
{
    double numerator = 0.0;
    double denominator = 0.0;
    for (const auto index : inliers)
    {
        const auto& c = constraints[index];
        numerator -= c.a.dot(c.b);
        denominator += c.a.squaredNorm();
    }
    if (!std::isfinite(denominator) || denominator <= 1e-10)
    {
        return false;
    }
    scale = numerator / denominator;
    return std::isfinite(scale) && scale > 0.0;
}

double squared_error(const std::vector<ScaleConstraint>& constraints,
                     const std::vector<std::size_t>& inliers, const Eigen::Matrix3d& K,
                     const Eigen::Vector3d& direction, double scale)
{
    double error = 0.0;
    for (const auto index : inliers)
    {
        const auto& c = constraints[index];
        const double residual = reprojection_error(K, c.rotated_point + scale * direction, c.pixel);
        error += residual * residual;
    }
    return error;
}

bool refine_scale(const std::vector<ScaleConstraint>& constraints,
                  const std::vector<std::size_t>& inliers, const Eigen::Matrix3d& K,
                  const Eigen::Vector3d& direction, double& scale)
{
    const Eigen::Vector3d kd = K * direction;
    double error = squared_error(constraints, inliers, K, direction, scale);
    if (!std::isfinite(error))
    {
        return false;
    }

    // One-dimensional Gauss-Newton with backtracking preserves positivity and depth.
    for (int iteration = 0; iteration < 10; ++iteration)
    {
        double gradient = 0.0;
        double hessian = 0.0;
        for (const auto index : inliers)
        {
            const auto& c = constraints[index];
            const Eigen::Vector3d p = K * (c.rotated_point + scale * direction);
            const Eigen::Vector2d residual = p.hnormalized() - c.pixel;
            const Eigen::Vector2d jacobian =
                (kd.head<2>() - p.hnormalized() * kd.z()) / p.z();
            gradient += jacobian.dot(residual);
            hessian += jacobian.squaredNorm();
        }
        if (!std::isfinite(hessian) || hessian <= 1e-10)
        {
            return false;
        }
        double step = -gradient / hessian;
        if (!std::isfinite(step))
        {
            return false;
        }
        if (std::abs(step) <= 1e-8 * scale)
        {
            break;
        }

        bool accepted = false;
        for (int attempt = 0; attempt < 10; ++attempt)
        {
            const double candidate = scale + step;
            if (std::isfinite(candidate) && candidate > 0.0)
            {
                const double candidate_error =
                    squared_error(constraints, inliers, K, direction, candidate);
                if (candidate_error < error)
                {
                    scale = candidate;
                    error = candidate_error;
                    accepted = true;
                    break;
                }
            }
            step *= 0.5;
        }
        if (!accepted)
        {
            break;
        }
    }
    return true;
}

bool triangulate_landmark(const ScaleObservation& observation, const Eigen::Matrix3d& K,
                          const Eigen::Matrix3d& K_inverse, const Eigen::Matrix3d& R,
                          const Eigen::Vector3d& t, const ScaleConfig& config,
                          Eigen::Vector3d& current_point)
{
    const Eigen::Vector3d ray1 = K_inverse * observation.previous_pixel.homogeneous();
    const Eigen::Vector3d ray2 = K_inverse * observation.current_pixel.homogeneous();
    const double cosine =
        std::clamp(ray1.normalized().dot((R.transpose() * ray2).normalized()), -1.0, 1.0);
    const double parallax = std::acos(cosine) * 180.0 / std::numbers::pi;
    if (!std::isfinite(parallax) || parallax < config.min_parallax_degrees)
    {
        return false;
    }
    Eigen::Vector3d previous_point;
    if (!triangulate_dlt(ray1.hnormalized(), ray2.hnormalized(), R, t, previous_point))
    {
        return false;
    }
    current_point = R * previous_point + t;
    return reprojection_error(K, previous_point, observation.previous_pixel)
               <= config.max_reprojection_error_pixels
           && reprojection_error(K, current_point, observation.current_pixel)
                  <= config.max_reprojection_error_pixels;
}

} // namespace

bool estimate_local_scale(const LandmarkMap& previous_landmarks,
                          const std::vector<ScaleObservation>& observations,
                          const Eigen::Matrix3d& K, const Eigen::Matrix3d& R,
                          const Eigen::Vector3d& direction, const ScaleConfig& config,
                          ScaleUpdate& result)
{
    result = ScaleUpdate{};
    if (config.min_points < 5 || observations.size() < config.min_points
        || !std::isfinite(config.min_parallax_degrees) || config.min_parallax_degrees <= 0.0
        || config.min_parallax_degrees >= 90.0
        || !std::isfinite(config.max_reprojection_error_pixels)
        || config.max_reprojection_error_pixels <= 0.0 || !K.allFinite()
        || K(0, 0) <= 0.0 || K(1, 1) <= 0.0 || std::abs(K.determinant()) < 1e-12
        || !R.allFinite() || !direction.allFinite()
        || std::abs(direction.norm() - 1.0) > 1e-6)
    {
        return false;
    }
    const Eigen::Matrix3d K_inverse = K.inverse();
    ScaleUpdate update;
    update.scale = 1.0;

    if (!previous_landmarks.empty())
    {
        std::vector<ScaleConstraint> constraints;
        std::vector<double> estimates;
        for (const auto& observation : observations)
        {
            const auto found = previous_landmarks.find(observation.id);
            if (!observation.previous_pixel.allFinite() || !observation.current_pixel.allFinite()
                || found == previous_landmarks.end()
                || reprojection_error(K, found->second, observation.previous_pixel)
                       > config.max_reprojection_error_pixels)
            {
                continue;
            }
            const Eigen::Vector3d ray = K_inverse * observation.current_pixel.homogeneous();
            const Eigen::Vector3d rotated = R * found->second;
            // x' × (RX + sd) = 0.
            const Eigen::Vector3d a = ray.cross(direction);
            const Eigen::Vector3d b = ray.cross(rotated);
            if (!a.allFinite() || !b.allFinite() || a.squaredNorm() <= 1e-10)
            {
                continue;
            }
            constraints.push_back({observation.id, rotated, observation.current_pixel, a, b});
            const double estimate = -a.dot(b) / a.squaredNorm();
            if (std::isfinite(estimate) && estimate > 0.0)
            {
                estimates.push_back(estimate);
            }
        }
        const std::size_t required = std::max(config.min_points, (constraints.size() + 1) / 2);
        if (estimates.size() < required)
        {
            return false;
        }

        // A median seed limits the effect of grossly inconsistent landmark depths.
        auto median = estimates.begin() + estimates.size() / 2;
        std::nth_element(estimates.begin(), median, estimates.end());
        update.scale = *median;
        auto inliers = select_inliers(constraints, K, direction, update.scale,
                                      config.max_reprojection_error_pixels);
        if (inliers.size() < required || !solve_scale(constraints, inliers, update.scale))
        {
            return false;
        }
        inliers = select_inliers(constraints, K, direction, update.scale,
                                config.max_reprojection_error_pixels);
        if (inliers.size() < required
            || !refine_scale(constraints, inliers, K, direction, update.scale))
        {
            return false;
        }
        inliers = select_inliers(constraints, K, direction, update.scale,
                                config.max_reprojection_error_pixels);
        if (inliers.size() < required)
        {
            return false;
        }
        update.inlier_count = inliers.size();
        for (const auto index : inliers)
        {
            const auto& c = constraints[index];
            const Eigen::Vector3d point = c.rotated_point + update.scale * direction;
            update.landmarks.emplace(c.id, point);
            update.mean_reprojection_error_pixels += reprojection_error(K, point, c.pixel);
        }
        update.mean_reprojection_error_pixels /= static_cast<double>(update.inlier_count);
    }

    const Eigen::Vector3d t = update.scale * direction;
    double initial_error = 0.0;
    for (const auto& observation : observations)
    {
        if (!observation.previous_pixel.allFinite() || !observation.current_pixel.allFinite()
            || previous_landmarks.contains(observation.id))
        {
            continue;
        }

        Eigen::Vector3d current_point;
        if (triangulate_landmark(observation, K, K_inverse, R, t, config, current_point))
        {
            const auto [position, inserted] =
                update.landmarks.emplace(observation.id, current_point);
            if (inserted && previous_landmarks.empty())
            {
                initial_error += reprojection_error(K, position->second, observation.current_pixel);
            }
        }
    }
    if (update.landmarks.size() < config.min_points)
    {
        return false;
    }
    if (previous_landmarks.empty())
    {
        update.inlier_count = update.landmarks.size();
        update.mean_reprojection_error_pixels =
            initial_error / static_cast<double>(update.inlier_count);
    }
    result = std::move(update);
    return true;
}

} // namespace vo
