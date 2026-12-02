#include "vo/five_point_solver.hpp"

#include <algorithm>
#include <limits>
#include <Eigen/SVD>

namespace vo {

    bool compute_nullspace(
        const std::array<Eigen::Vector2d, 5>& points1,
        const std::array<Eigen::Vector2d, 5>& points2,
        Eigen::Matrix<double, 9, 4>& nullspace_basis
    ) {
        // Katsayı matrisi
        Eigen::Matrix<double, 5, 9> A;

        // Nokta eşleşmelerini dolaş
        for (int i = 0; i < 5; i++) {
            // Koordinatları al (0: noktanın ilk koordinatı, 1: noktanın ikinci koordinatı)
            const double u1 = points1[i](0);
            const double v1 = points1[i](1);

            const double u2 = points2[i](0);
            const double v2 = points2[i](1);

            // Katsayı matrisinin i. satırını doldur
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

        Eigen::JacobiSVD<Eigen::Matrix<double, 5, 9>> svd(
            A,
            Eigen::ComputeFullV
        );

        Eigen::VectorXd singular_values = svd.singularValues();

        const double tolerance =
            std::numeric_limits<double>::epsilon() *
            std::max(A.rows(), A.cols()) *
            singular_values(0);

        int rank = 0;

        for (int i = 0; i < singular_values.size(); i++) {
            if (singular_values(i) > tolerance) {
                rank++;
            }
        }

        if (rank != 5) {
            return false;
        }

        nullspace_basis = svd.matrixV().rightCols<4>();

        return true;
    }

} // namespace vo