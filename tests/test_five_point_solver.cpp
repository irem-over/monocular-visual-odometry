#include "vo/five_point_solver.hpp"

#include <Eigen/LU>
#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}
void check_geometry(const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                    const std::array<Eigen::Vector3d, 5>& points)
{
    std::array<Eigen::Vector2d, 5> first, second;
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        const Eigen::Vector3d transformed = R * points[i] + t;
        require(points[i].z() > 0 && transformed.z() > 0, "Invalid synthetic scene.");
        first[i] = points[i].head<2>() / points[i].z();
        second[i] = transformed.head<2>() / transformed.z();
    }
    Eigen::Matrix3d skew;
    skew << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
    const Eigen::Matrix3d expected = (skew * R).normalized();
    const auto candidates = vo::solve_five_point(first, second);
    require(!candidates.empty() && candidates.size() <= 10, "Invalid candidate count.");
    double best = 0.0;
    for (const auto& E : candidates)
    {
        require(E.allFinite() && E.norm() > 0, "Invalid essential matrix.");
        const Eigen::Matrix3d N = E.normalized();
        require(std::abs(N.determinant()) < 1e-6, "Determinant constraint failed.");
        const Eigen::Matrix3d gram = N * N.transpose();
        require((2.0 * gram * N - gram.trace() * N).norm() < 1e-6, "Demazure constraint failed.");
        for (std::size_t i = 0; i < points.size(); ++i)
        {
            require(std::abs(second[i].homogeneous().dot(N * first[i].homogeneous())) < 1e-6,
                    "Epipolar constraint failed.");
        }
        best = std::max(best, std::abs((N.array() * expected.array()).sum()));
    }
    std::cout << "Synthetic geometry similarity: " << best << '\n';
    require(best > 1.0 - 1e-4, "Ground-truth essential matrix not recovered.");
}
}

int main()
{
    try
    {
        // Five correspondences: nullspace and degeneracy checks.
        const std::array<Eigen::Vector2d, 5> points1 = {
            Eigen::Vector2d(0.1, 0.2), Eigen::Vector2d(0.4, 0.3), Eigen::Vector2d(0.2, 0.7),
            Eigen::Vector2d(0.8, 0.6), Eigen::Vector2d(0.6, 0.1)};

        const std::array<Eigen::Vector2d, 5> points2 = {
            Eigen::Vector2d(0.15, 0.25), Eigen::Vector2d(0.45, 0.35), Eigen::Vector2d(0.25, 0.75),
            Eigen::Vector2d(0.85, 0.65), Eigen::Vector2d(0.65, 0.15)};

        Eigen::Matrix<double, 9, 4> nullspace_basis;
        require(vo::compute_nullspace(points1, points2, nullspace_basis),
                "Nullspace computation failed.");

        Eigen::Matrix<double, 5, 9> epipolar_matrix;
        for (int i = 0; i < 5; ++i)
        {
            const double u1 = points1[i](0);
            const double v1 = points1[i](1);
            const double u2 = points2[i](0);
            const double v2 = points2[i](1);

            epipolar_matrix.row(i) << u2 * u1, u2 * v1, u2, v2 * u1, v2 * v1, v2, u1, v1, 1.0;
        }

        require((epipolar_matrix * nullspace_basis).norm() < 1e-10,
                "Nullspace residual is too large.");

        std::array<Eigen::Vector2d, 5> degenerate1;
        std::array<Eigen::Vector2d, 5> degenerate2;
        for (int i = 0; i < 5; ++i)
        {
            degenerate1[i] = Eigen::Vector2d(0.5, 0.5);
            degenerate2[i] = Eigen::Vector2d(0.6, 0.6);
        }

        require(!vo::compute_nullspace(degenerate1, degenerate2, nullspace_basis),
                "Degenerate correspondences were incorrectly accepted.");

        // Nullspace vector to 3x3 essential-matrix basis conversion.
        Eigen::Matrix<double, 9, 4> test_basis = Eigen::Matrix<double, 9, 4>::Zero();

        for (int i = 0; i < 9; ++i)
            test_basis(i, 0) = i + 1;

        std::array<Eigen::Matrix3d, 4> essential_basis;
        vo::nullspace_to_essential_matrices(test_basis, essential_basis);

        Eigen::Matrix3d expected;
        expected << 1, 2, 3, 4, 5, 6, 7, 8, 9;

        require((essential_basis[0] - expected).norm() < 1e-12,
                "Nullspace-to-matrix conversion failed.");

        // Polynomial arithmetic and evaluation.
        vo::Polynomial p1;
        p1.terms[{2, 1, 0}] = 3.0;
        p1.terms[{0, 0, 1}] = 2.0;

        vo::Polynomial p2;
        p2.terms[{2, 1, 0}] = 5.0;
        p2.terms[{1, 0, 0}] = 4.0;

        const vo::Polynomial sum = p1 + p2;
        require(std::abs(sum.terms.at({2, 1, 0}) - 8.0) < 1e-12
                    && std::abs(sum.terms.at({0, 0, 1}) - 2.0) < 1e-12
                    && std::abs(sum.terms.at({1, 0, 0}) - 4.0) < 1e-12,
                "Polynomial addition failed.");

        const vo::Polynomial difference = p1 - p2;
        require(std::abs(difference.terms.at({2, 1, 0}) + 2.0) < 1e-12
                    && std::abs(difference.terms.at({0, 0, 1}) - 2.0) < 1e-12
                    && std::abs(difference.terms.at({1, 0, 0}) + 4.0) < 1e-12,
                "Polynomial subtraction failed.");

        const vo::Polynomial product = p1 * p2;
        require(std::abs(product.terms.at({4, 2, 0}) - 15.0) < 1e-12
                    && std::abs(product.terms.at({3, 1, 0}) - 12.0) < 1e-12
                    && std::abs(product.terms.at({2, 1, 1}) - 10.0) < 1e-12
                    && std::abs(product.terms.at({1, 0, 1}) - 8.0) < 1e-12,
                "Polynomial multiplication failed.");

        const vo::Polynomial scaled = 2.0 * p1;
        require(std::abs(scaled.terms.at({2, 1, 0}) - 6.0) < 1e-12
                    && std::abs(scaled.terms.at({0, 0, 1}) - 4.0) < 1e-12,
                "Polynomial scalar multiplication failed.");

        const vo::Polynomial linear = vo::make_linear_polynomial(2, 3, -4, 5);

        require(std::abs(vo::evaluate_polynomial(linear, 1.0, 2.0, 3.0) - 1.0) < 1e-12,
                "Linear polynomial construction/evaluation failed.");

        // Build E(x,y,z) and validate determinant and Demazure polynomials.
        std::array<Eigen::Matrix3d, 4> basis;

        basis[0] << 1, 2, 3, 4, 5, 6, 7, 8, 9;

        basis[1] << 2, 1, 0, 1, 3, 2, 0, 2, 1;

        basis[2] << 0, 1, 2, 3, 0, 1, 2, 3, 0;

        basis[3] << 1, 0, 2, 0, 1, 3, 2, 0, 1;

        const vo::PolynomialMatrix3 polynomial_E = vo::make_polynomial_matrix(basis);

        constexpr double x = 0.5;
        constexpr double y = 1.2;
        constexpr double z = -0.7;

        const Eigen::Matrix3d numeric_E = x * basis[0] + y * basis[1] + z * basis[2] + basis[3];

        const double polynomial_det =
            vo::evaluate_polynomial(vo::polynomial_determinant(polynomial_E), x, y, z);

        require(std::abs(polynomial_det - numeric_E.determinant()) < 1e-9,
                "Polynomial determinant does not match numeric determinant.");

        const vo::PolynomialMatrix3 demazure = vo::polynomial_demazure_constraint(polynomial_E);

        const Eigen::Matrix3d numeric_demazure =
            2.0 * numeric_E * numeric_E.transpose() * numeric_E
            - (numeric_E * numeric_E.transpose()).trace() * numeric_E;

        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                const double value = vo::evaluate_polynomial(demazure[r][c], x, y, z);

                require(std::abs(value - numeric_demazure(r, c)) < 1e-8,
                        "Polynomial Demazure constraint does not match numeric result.");
            }
        }

        // Validate the ten constraints and the 10x20 coefficient matrix.
        const auto constraints = vo::build_five_point_constraints(polynomial_E);

        require(std::abs(vo::evaluate_polynomial(constraints[0], x, y, z) - numeric_E.determinant())
                    < 1e-8,
                "Determinant constraint is incorrect.");

        int constraint_index = 1;
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                const double value =
                    vo::evaluate_polynomial(constraints[constraint_index], x, y, z);

                require(std::abs(value - numeric_demazure(r, c)) < 1e-8,
                        "Demazure constraint ordering or value is incorrect.");

                ++constraint_index;
            }
        }

        const Eigen::Matrix<double, 10, 20> constraint_matrix =
            vo::build_constraint_matrix(constraints);

        const vo::MonomialBasis monomials = vo::make_monomial_basis();

        for (int row = 0; row < 10; ++row)
        {
            for (int column = 0; column < 20; ++column)
            {
                const auto it = constraints[row].terms.find(monomials[column]);

                const double expected_coefficient =
                    (it == constraints[row].terms.end()) ? 0.0 : it->second;

                require(std::abs(constraint_matrix(row, column) - expected_coefficient) < 1e-12,
                        "10x20 constraint-matrix coefficient is incorrect.");
            }
        }

        // Check Gauss-Jordan elimination on the actual constraint matrix.
        Eigen::Matrix<double, 10, 20> eliminated_matrix = constraint_matrix;

        require(vo::gauss_jordan_elimination(eliminated_matrix),
                "Gauss-Jordan elimination failed on the constraint matrix.");

        require(
            (eliminated_matrix.leftCols<10>() - Eigen::Matrix<double, 10, 10>::Identity()).norm()
                < 1e-9,
            "Gauss-Jordan elimination did not produce an identity pivot block.");

        const Eigen::Matrix<double, 10, 10> action_matrix =
            vo::build_action_matrix_x(eliminated_matrix);
        require(action_matrix.allFinite(), "Action matrix contains non-finite values.");
        require(std::abs(action_matrix(6, 0) - 1.0) < 1e-12
                    && std::abs(action_matrix(7, 1) - 1.0) < 1e-12
                    && std::abs(action_matrix(8, 3) - 1.0) < 1e-12
                    && std::abs(action_matrix(9, 6) - 1.0) < 1e-12,
                "Action-matrix quotient-basis rows are incorrect.");

        // Synthetic calibrated-camera correspondences for end-to-end solver test.
        const Eigen::Matrix3d R =
            Eigen::AngleAxisd(0.12, Eigen::Vector3d(0.2, 0.7, 0.4).normalized()).toRotationMatrix();
        const Eigen::Vector3d t(0.35, -0.08, 0.12);
        const std::array<Eigen::Vector3d, 5> world_points = {{{-0.8, -0.4, 4.5},
                                                              {0.7, -0.5, 5.2},
                                                              {-0.3, 0.9, 6.1},
                                                              {0.9, 0.6, 7.0},
                                                              {0.1, -0.1, 3.8}}};
        std::array<Eigen::Vector2d, 5> calibrated1, calibrated2;
        std::vector<cv::Point2d> cv_points1, cv_points2;
        for (int i = 0; i < 5; ++i)
        {
            const Eigen::Vector3d p1 = world_points[i];
            const Eigen::Vector3d p2 = R * p1 + t;
            calibrated1[i] = p1.head<2>() / p1.z();
            calibrated2[i] = p2.head<2>() / p2.z();
            cv_points1.emplace_back(calibrated1[i].x(), calibrated1[i].y());
            cv_points2.emplace_back(calibrated2[i].x(), calibrated2[i].y());
        }

        const auto custom_candidates = vo::solve_five_point(calibrated1, calibrated2);
        require(!custom_candidates.empty(), "Custom five-point solver returned no candidates.");

        Eigen::Matrix3d skew_t;
        skew_t << 0.0, -t.z(), t.y(), t.z(), 0.0, -t.x(), -t.y(), t.x(), 0.0;
        Eigen::Matrix3d E_ground_truth = skew_t * R;
        E_ground_truth /= E_ground_truth.norm();

        double best_ground_truth_similarity = 0.0;
        for (const auto& candidate : custom_candidates)
        {
            best_ground_truth_similarity =
                std::max(best_ground_truth_similarity,
                         std::abs((candidate.normalized().array() * E_ground_truth.array()).sum()));
            for (int i = 0; i < 5; ++i)
            {
                const Eigen::Vector3d q1(calibrated1[i].x(), calibrated1[i].y(), 1.0);
                const Eigen::Vector3d q2(calibrated2[i].x(), calibrated2[i].y(), 1.0);
                require(std::abs(q2.dot(candidate * q1)) < 1e-6,
                        "Custom candidate violates an input epipolar constraint.");
            }
        }
        require(best_ground_truth_similarity > 1.0 - 1e-4,
                "Custom candidates do not recover the synthetic ground-truth E.");

        cv::Mat cv_mask;
        const cv::Mat cv_E =
            cv::findEssentialMat(cv_points1, cv_points2, 1.0, cv::Point2d(0.0, 0.0), cv::RANSAC,
                                 0.999, 1e-8, 1000, cv_mask);
        require(!cv_E.empty(), "OpenCV five-point reference returned no matrix.");

        double best_opencv_similarity = 0.0;
        for (int row = 0; row + 2 < cv_E.rows; row += 3)
        {
            cv::Mat block = cv_E.rowRange(row, row + 3);
            cv::Mat block64;
            block.convertTo(block64, CV_64F);
            Eigen::Matrix3d reference;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    reference(r, c) = block64.at<double>(r, c);
            const double reference_norm = reference.norm();
            if (reference_norm == 0.0)
                continue;
            reference /= reference_norm;
            for (const auto& candidate : custom_candidates)
            {
                best_opencv_similarity =
                    std::max(best_opencv_similarity,
                             std::abs((candidate.array() * reference.array()).sum()));
            }
        }
        require(best_opencv_similarity > 1.0 - 1e-3,
                "Custom solver candidates do not match OpenCV's five-point result.");

        // Additional non-degenerate camera motions and depth distributions.
        check_geometry(Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.4, 0.1, 0.05), world_points);
        check_geometry(Eigen::AngleAxisd(-0.18, Eigen::Vector3d::UnitY()).toRotationMatrix(),
                       Eigen::Vector3d(-0.15, 0.2, 0.35), world_points);
        const std::array<Eigen::Vector3d, 5> other_scene = {{{-1.2, 0.4, 3.2},
                                                             {0.5, -0.8, 4.1},
                                                             {1.1, 0.7, 8.2},
                                                             {-0.4, -0.6, 5.6},
                                                             {0.2, 1.0, 6.4}}};
        check_geometry(R, Eigen::Vector3d(0.04, -0.02, 0.03), other_scene);
        require(vo::solve_five_point(degenerate1, degenerate2).empty(),
                "Degenerate input returned essential matrices.");

        std::cout << "Custom solver candidates: " << custom_candidates.size() << '\n';
        std::cout << "OpenCV comparison passed.\n";
        std::cout << "All five-point solver tests passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
