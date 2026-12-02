#include "vo/five_point_solver.hpp"

#include <iostream>
#include <Eigen/LU>

int main() {
    std::array<Eigen::Vector2d, 5> points1 = {
        Eigen::Vector2d(0.1, 0.2),
        Eigen::Vector2d(0.4, 0.3),
        Eigen::Vector2d(0.2, 0.7),
        Eigen::Vector2d(0.8, 0.6),
        Eigen::Vector2d(0.6, 0.1),
    };

    std::array<Eigen::Vector2d, 5> points2 = {
        Eigen::Vector2d(0.15, 0.25),
        Eigen::Vector2d(0.45, 0.35),
        Eigen::Vector2d(0.25, 0.75),
        Eigen::Vector2d(0.85, 0.65),
        Eigen::Vector2d(0.65, 0.15),
    };

    Eigen::Matrix<double, 5, 9> A;

    for (int i = 0; i < 5; i++) {
        const double u1 = points1[i](0);
        const double v1 = points1[i](1);

        const double u2 = points2[i](0);
        const double v2 = points2[i](1);

        A(i, 0) = u2 * u1;
        A(i, 1) = u2 * v1;
        A(i, 2) = u2;
        A(i, 3) = v2 * u1;
        A(i, 4) = v2 * v1;
        A(i, 5) = v2;
        A(i, 6) = u1;
        A(i, 7) = v1;
        A(i, 8) = 1.0;
    }

    Eigen::FullPivLU<Eigen::Matrix<double, 5, 9>> lu(A);
    int rank = lu.rank();

    std::cout << "Matrix rank: " << rank << std::endl;

    Eigen::Matrix<double, 9, 4> nullspace_basis;

    bool success = vo::compute_nullspace(
        points1,
        points2,
        nullspace_basis
    );

    if (!success) {
        std::cerr << "Nullspace computation failed." << std::endl;
        return 1;
    }

    Eigen::Matrix<double, 5, 4> residual = A * nullspace_basis;

    if (residual.norm() > 1e-10) {
        std::cerr << "Nullspace residual is too large." << std::endl;
        return 1;
    }

    std::cout << "Nullspace residual: " << residual.norm() << std::endl;

    std::array<Eigen::Vector2d, 5> degenerate_points1;
    std::array<Eigen::Vector2d, 5> degenerate_points2;

    for (int i = 0; i < 5; i++) {
        degenerate_points1[i] = Eigen::Vector2d(0.5, 0.5);
        degenerate_points2[i] = Eigen::Vector2d(0.6, 0.6);
    }

    bool degenerate_success = vo::compute_nullspace(
        degenerate_points1,
        degenerate_points2,
        nullspace_basis
    );

    if (degenerate_success) {
        std::cerr << "Degenerate input was incorrectly accepted." << std::endl;
        return 1;
    }

    std::cout << "Degenerate input correctly rejected." << std::endl;

    return 0;
}