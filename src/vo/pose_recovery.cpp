#include "vo/pose_recovery.hpp"

#include <Eigen/SVD>
#include <Eigen/LU>
#include <cmath>
#include <limits>

namespace vo
{
namespace
{

bool triangulate_with_projection_matrices(const Eigen::Vector2d& point1,
                                          const Eigen::Vector2d& point2,
                                          const Eigen::Matrix<double, 3, 4>& P1,
                                          const Eigen::Matrix<double, 3, 4>& P2,
                                          Eigen::Vector3d& point3d)
{
    // Two homogeneous projection equations per view give A * X = 0.
    Eigen::Matrix4d A;

    A.row(0) = point1.x() * P1.row(2) - P1.row(0);
    A.row(1) = point1.y() * P1.row(2) - P1.row(1);
    A.row(2) = point2.x() * P2.row(2) - P2.row(0);
    A.row(3) = point2.y() * P2.row(2) - P2.row(1);

    Eigen::JacobiSVD<Eigen::Matrix4d> svd(A, Eigen::ComputeFullV);

    if (svd.info() != Eigen::Success)
    {
        return false;
    }

    // The last right singular vector minimizes the homogeneous residual.
    const Eigen::Vector4d X = svd.matrixV().col(3);

    if (!X.allFinite() || std::abs(X.w()) < 1e-12)
    {
        return false;
    }

    point3d = X.head<3>() / X.w();

    return point3d.allFinite();
}

} // namespace

bool triangulate_dlt(const Eigen::Vector2d& point1, const Eigen::Vector2d& point2,
                     const Eigen::Matrix3d& rotation, const Eigen::Vector3d& translation,
                     Eigen::Vector3d& point3d)
{
    if (!point1.allFinite() || !point2.allFinite() || !rotation.allFinite()
        || !translation.allFinite())
    {
        return false;
    }

    Eigen::Matrix<double, 3, 4> P1;
    P1.setZero();
    P1.leftCols<3>() = Eigen::Matrix3d::Identity();

    Eigen::Matrix<double, 3, 4> P2;
    P2.leftCols<3>() = rotation;
    P2.rightCols<1>() = translation;

    return triangulate_with_projection_matrices(point1, point2, P1, P2, point3d);
}

bool recover_pose_cheirality(const Eigen::Matrix3d& essential_matrix,
                             const std::vector<Eigen::Vector2d>& points1,
                             const std::vector<Eigen::Vector2d>& points2,
                             const std::vector<bool>& inlier_mask, PoseRecoveryResult& result)
{
    result = PoseRecoveryResult{};

    if (!essential_matrix.allFinite() || essential_matrix.cwiseAbs().maxCoeff() == 0.0
        || points1.size() != points2.size() || points1.size() != inlier_mask.size())
    {
        return false;
    }

    std::size_t inlier_count = 0;

    for (std::size_t i = 0; i < inlier_mask.size(); ++i)
    {
        if (inlier_mask[i])
        {
            if (!points1[i].allFinite() || !points2[i].allFinite())
            {
                return false;
            }
            ++inlier_count;
        }
    }

    if (inlier_count < 5)
    {
        return false;
    }

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(essential_matrix,
                                          Eigen::ComputeFullU | Eigen::ComputeFullV);

    if (svd.info() != Eigen::Success)
    {
        return false;
    }

    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d V = svd.matrixV();

    // Choose proper orthogonal factors so both candidate rotations have det(R) = +1.
    if (U.determinant() < 0.0)
    {
        U.col(2) *= -1.0;
    }

    if (V.determinant() < 0.0)
    {
        V.col(2) *= -1.0;
    }

    Eigen::Matrix3d W;
    W << 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0;

    const Eigen::Matrix3d R1 = U * W * V.transpose();
    const Eigen::Matrix3d R2 = U * W.transpose() * V.transpose();
    const Eigen::Vector3d t = U.col(2);

    // E determines two rotations and two signs of the unit translation.
    const Eigen::Matrix3d rotations[] = {R1, R1, R2, R2};
    const Eigen::Vector3d translations[] = {t, -t, t, -t};

    std::size_t best_count = 0;
    int best_candidate = -1;

    for (int candidate = 0; candidate < 4; ++candidate)
    {
        const Eigen::Matrix3d& R = rotations[candidate];
        const Eigen::Vector3d& translation = translations[candidate];

        if (!R.allFinite() || !translation.allFinite())
        {
            continue;
        }

        std::size_t positive_count = 0;

        for (std::size_t i = 0; i < points1.size(); ++i)
        {
            if (!inlier_mask[i])
            {
                continue;
            }

            Eigen::Vector3d X;

            if (!triangulate_dlt(points1[i], points2[i], R, translation, X))
            {
                continue;
            }

            const Eigen::Vector3d X2 = R * X + translation;

            if (X.z() > 0.0 && X2.z() > 0.0)
            {
                ++positive_count;
            }
        }

        if (positive_count > best_count)
        {
            best_count = positive_count;
            best_candidate = candidate;
        }
    }

    // The correct pose must explain more than half of the inliers
    // with positive depth in both camera coordinate systems.
    if (best_candidate < 0 || best_count <= inlier_count / 2)
    {
        return false;
    }

    result.rotation = rotations[best_candidate];
    result.translation = translations[best_candidate];
    result.points3d.assign(points1.size(),
                           Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN()));

    for (std::size_t i = 0; i < points1.size(); ++i)
    {
        if (!inlier_mask[i])
        {
            continue;
        }

        Eigen::Vector3d X;

        if (!triangulate_dlt(points1[i], points2[i], result.rotation, result.translation, X))
        {
            continue;
        }

        const Eigen::Vector3d X2 = result.rotation * X + result.translation;

        if (X.z() > 0.0 && X2.z() > 0.0)
        {
            result.points3d[i] = X;
        }
    }

    result.positive_depth_count = best_count;
    result.success = true;

    return true;
}

} // namespace vo
