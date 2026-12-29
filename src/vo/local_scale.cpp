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

struct ScaleConsensus
{
    double scale = 0.0;
    std::vector<std::size_t> inliers;
    double squared_error = std::numeric_limits<double>::infinity();
};

ScaleConsensus score_scale(const std::vector<ScaleConstraint>& constraints,
                            const Eigen::Matrix3d& K, const Eigen::Vector3d& d,
                            double scale, double threshold)
{
    ScaleConsensus result;
    result.scale = scale;
    if (!std::isfinite(scale) || scale <= 0.0)
    {
        return result;
    }
    result.squared_error = 0.0;
    const Eigen::Vector3d translation = scale * d;
    for (std::size_t i = 0; i < constraints.size(); ++i)
    {
        const auto& c = constraints[i];
        const double error = reprojection_error(K, c.rotated_point + translation, c.pixel);
        if (error <= threshold)
        {
            result.inliers.push_back(i);
            result.squared_error += error * error;
        }
    }
    return result;
}

bool better_consensus(const ScaleConsensus& candidate, const ScaleConsensus& best)
{
    return candidate.inliers.size() > best.inliers.size()
           || (candidate.inliers.size() == best.inliers.size()
               && candidate.squared_error < best.squared_error);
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

ScaleConsensus find_scale_consensus(const std::vector<ScaleConstraint>& constraints,
                                    std::vector<double>& estimates, const Eigen::Matrix3d& K,
                                    const Eigen::Vector3d& direction, const ScaleConfig& config)
{
    ScaleConsensus best;
    if (estimates.empty())
    {
        return best;
    }

    // Sample the sorted one-point LS estimates deterministically. Unlike a median-only
    // seed, this can recover a coherent minority in a contaminated landmark map.
    std::sort(estimates.begin(), estimates.end());
    constexpr std::size_t max_hypotheses = 48;
    const std::size_t count = std::min(max_hypotheses, estimates.size());
    const auto consider = [&](double scale)
    {
        auto candidate = score_scale(constraints, K, direction, scale,
                                     config.max_reprojection_error_pixels);
        if (better_consensus(candidate, best))
        {
            best = std::move(candidate);
        }
    };
    consider(estimates[estimates.size() / 2]);
    for (std::size_t i = 0; i < count; ++i)
    {
        const std::size_t index = count == 1 ? 0 : i * (estimates.size() - 1) / (count - 1);
        consider(estimates[index]);
    }

    // Refit the best consensus, then minimize true pixel reprojection error. Keep the
    // original hypothesis if a refit would lose support.
    if (best.inliers.size() >= config.min_points)
    {
        double scale = best.scale;
        if (solve_scale(constraints, best.inliers, scale)
            && refine_scale(constraints, best.inliers, K, direction, scale))
        {
            consider(scale);
        }
        scale = best.scale;
        if (refine_scale(constraints, best.inliers, K, direction, scale))
        {
            consider(scale);
        }
    }
    return best;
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
    result.required_inliers = config.min_points;
    if (config.min_points < 5 || observations.size() < config.min_points
        || !std::isfinite(config.min_parallax_degrees) || config.min_parallax_degrees <= 0.0
        || config.min_parallax_degrees >= 90.0
        || !std::isfinite(config.max_reprojection_error_pixels)
        || config.max_reprojection_error_pixels <= 0.0
        || !std::isfinite(config.min_inlier_ratio) || config.min_inlier_ratio <= 0.0
        || config.min_inlier_ratio > 1.0 || !K.allFinite()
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
        const std::size_t required = std::max(
            config.min_points, static_cast<std::size_t>(
                                   std::ceil(config.min_inlier_ratio * constraints.size())));
        result.eligible_points = constraints.size();
        result.required_inliers = required;
        const auto consensus = find_scale_consensus(constraints, estimates, K, direction, config);
        result.best_consensus = consensus.inliers.size();
        if (consensus.inliers.size() < required)
        {
            return false;
        }

        update.scale = consensus.scale;
        update.eligible_points = result.eligible_points;
        update.required_inliers = required;
        update.best_consensus = consensus.inliers.size();
        update.inlier_count = consensus.inliers.size();
        const auto& inliers = consensus.inliers;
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
    if (previous_landmarks.empty())
    {
        result.eligible_points = observations.size();
        result.best_consensus = update.landmarks.size();
        update.eligible_points = result.eligible_points;
        update.required_inliers = config.min_points;
        update.best_consensus = result.best_consensus;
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
