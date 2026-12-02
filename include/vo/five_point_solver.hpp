#pragma once

#include <array>
#include <Eigen/Core>

namespace vo {

    bool compute_nullspace(
        const std::array<Eigen::Vector2d, 5>& points1,
        const std::array<Eigen::Vector2d, 5>& points2,
        Eigen::Matrix<double, 9, 4>& nullspace_basis
    );

} // namespace vo