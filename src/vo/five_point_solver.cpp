#include "vo/five_point_solver.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

namespace vo
{

Polynomial operator+(const Polynomial& p1, const Polynomial& p2)
{
    Polynomial result = p1;

    for (const auto& [exponent, coefficient] : p2.terms)
    {
        result.terms[exponent] += coefficient;
    }

    return result;
}

Polynomial operator-(const Polynomial& p1, const Polynomial& p2)
{
    Polynomial result = p1;

    for (const auto& [exponent, coefficient] : p2.terms)
    {
        result.terms[exponent] -= coefficient;
    }

    return result;
}

Polynomial operator*(const Polynomial& p1, const Polynomial& p2)
{
    Polynomial result;

    for (const auto& [exp1, coeff1] : p1.terms)
    {
        for (const auto& [exp2, coeff2] : p2.terms)
        {
            Exponent new_exp;

            for (int i = 0; i < 3; i++)
            {
                new_exp[i] = exp1[i] + exp2[i];
            }

            result.terms[new_exp] += coeff1 * coeff2;
        }
    }

    return result;
}

Polynomial operator*(const Polynomial& p, double scalar)
{
    Polynomial result = p;

    for (auto& [exponent, coefficient] : result.terms)
    {
        coefficient *= scalar;
    }

    return result;
}

Polynomial operator*(double scalar, const Polynomial& p)
{
    return p * scalar;
}

Polynomial polynomial_determinant(const PolynomialMatrix3& E)
{
    // clang-format off
    return
        E[0][0] * E[1][1] * E[2][2]
        + E[0][1] * E[1][2] * E[2][0]
        + E[0][2] * E[1][0] * E[2][1]
        - E[0][2] * E[1][1] * E[2][0]
        - E[0][1] * E[1][0] * E[2][2]
        - E[0][0] * E[1][2] * E[2][1];
    // clang-format on
}

Polynomial make_linear_polynomial(double x_coeff, double y_coeff, double z_coeff, double constant)
{
    Polynomial p;

    if (x_coeff != 0.0)
    {
        p.terms[{1, 0, 0}] = x_coeff;
    }

    if (y_coeff != 0.0)
    {
        p.terms[{0, 1, 0}] = y_coeff;
    }

    if (z_coeff != 0.0)
    {
        p.terms[{0, 0, 1}] = z_coeff;
    }

    if (constant != 0.0)
    {
        p.terms[{0, 0, 0}] = constant;
    }

    return p;
}

double evaluate_polynomial(const Polynomial& p, double x, double y, double z)
{
    double result = 0.0;

    for (const auto& [exponent, coefficient] : p.terms)
    {
        result += coefficient * std::pow(x, exponent[0]) * std::pow(y, exponent[1])
                  * std::pow(z, exponent[2]);
    }

    return result;
}

PolynomialMatrix3 make_polynomial_matrix(const std::array<Eigen::Matrix3d, 4>& essential_basis)
{
    PolynomialMatrix3 E;

    for (int r = 0; r < 3; r++)
    {
        for (int c = 0; c < 3; c++)
        {
            E[r][c] = make_linear_polynomial(essential_basis[0](r, c), essential_basis[1](r, c),
                                             essential_basis[2](r, c), essential_basis[3](r, c));
        }
    }

    return E;
}

PolynomialMatrix3 polynomial_transpose(const PolynomialMatrix3& E)
{
    PolynomialMatrix3 result;

    for (int r = 0; r < 3; r++)
    {
        for (int c = 0; c < 3; c++)
        {
            result[r][c] = E[c][r];
        }
    }

    return result;
}

PolynomialMatrix3 polynomial_matrix_multiply(const PolynomialMatrix3& A, const PolynomialMatrix3& B)
{
    PolynomialMatrix3 result{};

    for (int r = 0; r < 3; r++)
    {
        for (int c = 0; c < 3; c++)
        {
            for (int k = 0; k < 3; k++)
            {
                result[r][c] = result[r][c] + A[r][k] * B[k][c];
            }
        }
    }

    return result;
}

Polynomial polynomial_trace(const PolynomialMatrix3& M)
{
    Polynomial result;

    for (int i = 0; i < 3; i++)
    {
        result = result + M[i][i];
    }

    return result;
}

PolynomialMatrix3 polynomial_gram_matrix(const PolynomialMatrix3& E)
{
    return polynomial_matrix_multiply(E, polynomial_transpose(E));
}

PolynomialMatrix3 polynomial_demazure_constraint(const PolynomialMatrix3& E)
{
    const PolynomialMatrix3 gram_matrix = polynomial_gram_matrix(E);
    const PolynomialMatrix3 cubic_product = polynomial_matrix_multiply(gram_matrix, E);
    const Polynomial trace_value = polynomial_trace(gram_matrix);

    PolynomialMatrix3 D{};

    for (int r = 0; r < 3; r++)
    {
        for (int c = 0; c < 3; c++)
        {
            D[r][c] = 2.0 * cubic_product[r][c] - trace_value * E[r][c];
        }
    }

    return D;
}

std::array<Polynomial, 10> build_five_point_constraints(const PolynomialMatrix3& E)
{
    std::array<Polynomial, 10> constraints;
    constraints[0] = polynomial_determinant(E);

    const PolynomialMatrix3 D = polynomial_demazure_constraint(E);
    int index = 1;

    for (int r = 0; r < 3; r++)
    {
        for (int c = 0; c < 3; c++)
        {
            constraints[index] = D[r][c];
            index++;
        }
    }

    return constraints;
}

bool compute_nullspace(const std::array<Eigen::Vector2d, 5>& points1,
                       const std::array<Eigen::Vector2d, 5>& points2,
                       Eigen::Matrix<double, 9, 4>& nullspace_basis)
{
    // Each row encodes p2^T E p1 = 0 with E flattened in row-major order.
    Eigen::Matrix<double, 5, 9> A;

    for (int i = 0; i < 5; i++)
    {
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

    Eigen::JacobiSVD<Eigen::Matrix<double, 5, 9>> svd(A, Eigen::ComputeFullV);

    const Eigen::VectorXd singular_values = svd.singularValues();
    const double rank_tolerance =
        std::numeric_limits<double>::epsilon() * std::max(A.rows(), A.cols()) * singular_values(0);

    int rank = 0;

    for (int i = 0; i < singular_values.size(); i++)
    {
        if (singular_values(i) > rank_tolerance)
        {
            rank++;
        }
    }

    if (rank != 5)
    {
        return false;
    }

    // Rank 5 leaves four nullspace directions among the nine unknowns.
    nullspace_basis = svd.matrixV().rightCols<4>();
    return true;
}

void nullspace_to_essential_matrices(const Eigen::Matrix<double, 9, 4>& nullspace_basis,
                                     std::array<Eigen::Matrix3d, 4>& essential_basis)
{
    for (int i = 0; i < 4; i++)
    {
        for (int r = 0; r < 3; r++)
        {
            for (int c = 0; c < 3; c++)
            {
                essential_basis[i](r, c) = nullspace_basis(3 * r + c, i);
            }
        }
    }
}

MonomialBasis make_monomial_basis()
{
    // The first 10 monomials are eliminated if the cubic block is invertible.
    // The remaining 10 form the quotient basis in this elimination scheme.
    // clang-format off
    return {{
        {3, 0, 0}, {2, 1, 0}, {1, 2, 0}, {0, 3, 0},
        {2, 0, 1}, {1, 1, 1}, {0, 2, 1},
        {1, 0, 2}, {0, 1, 2}, {0, 0, 3},

        {2, 0, 0}, {1, 1, 0}, {0, 2, 0},
        {1, 0, 1}, {0, 1, 1}, {0, 0, 2},
        {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
        {0, 0, 0}
    }};
    // clang-format on
}

Eigen::Matrix<double, 10, 20> build_constraint_matrix(const std::array<Polynomial, 10>& constraints)
{
    const MonomialBasis monomials = make_monomial_basis();
    Eigen::Matrix<double, 10, 20> matrix = Eigen::Matrix<double, 10, 20>::Zero();

    for (int row = 0; row < 10; row++)
    {
        for (const auto& [exponent, coefficient] : constraints[row].terms)
        {
            const auto it = std::find(monomials.begin(), monomials.end(), exponent);

            if (it == monomials.end())
            {
                throw std::invalid_argument("Polynomial contains an unsupported monomial.");
            }

            const int column = static_cast<int>(it - monomials.begin());
            matrix(row, column) = coefficient;
        }
    }

    return matrix;
}

bool gauss_jordan_elimination(Eigen::Matrix<double, 10, 20>& matrix, double pivot_tolerance)
{
    constexpr int pivot_count = 10;
    const double scale = matrix.leftCols<10>().cwiseAbs().maxCoeff();

    if (!std::isfinite(scale) || scale == 0.0)
    {
        return false;
    }

    const double threshold = pivot_tolerance * scale;

    for (int pivot_col = 0; pivot_col < pivot_count; pivot_col++)
    {
        int pivot_row = pivot_col;
        double max_value = std::abs(matrix(pivot_row, pivot_col));

        for (int row = pivot_col + 1; row < pivot_count; row++)
        {
            const double value = std::abs(matrix(row, pivot_col));

            if (value > max_value)
            {
                max_value = value;
                pivot_row = row;
            }
        }

        if (max_value <= threshold)
        {
            return false;
        }

        if (pivot_row != pivot_col)
        {
            matrix.row(pivot_row).swap(matrix.row(pivot_col));
        }

        const double pivot = matrix(pivot_col, pivot_col);
        matrix.row(pivot_col) /= pivot;

        for (int row = 0; row < pivot_count; row++)
        {
            if (row == pivot_col)
            {
                continue;
            }

            const double factor = matrix(row, pivot_col);
            matrix.row(row) -= factor * matrix.row(pivot_col);
        }
    }

    return matrix.allFinite();
}

Eigen::Matrix<double, 10, 10>
build_action_matrix_x(const Eigen::Matrix<double, 10, 20>& reduced_matrix)
{
    using Matrix10d = Eigen::Matrix<double, 10, 10>;
    const Matrix10d left = reduced_matrix.leftCols<10>();

    if ((left - Matrix10d::Identity()).norm() > 1e-8)
    {
        throw std::invalid_argument("Action matrix requires a reduced [I | B] matrix.");
    }

    const Matrix10d B = reduced_matrix.rightCols<10>();
    Matrix10d action = Matrix10d::Zero();
    // For q = [x^2, xy, y^2, xz, yz, z^2, x, y, z, 1]^T,
    // the reduced equations give cubic monomials = -B * q.
    // The first six entries of x*q are x^3, x^2*y, x*y^2, x^2*z, x*y*z, x*z^2.
    // Their indices follow the cubic order in make_monomial_basis().
    const int reduction_rows[6] = {0, 1, 2, 4, 5, 7};

    for (int row = 0; row < 6; row++)
    {
        action.row(row) = -B.row(reduction_rows[row]);
    }

    // The last four products are already in q: x^2, xy, xz, x.
    // Thus action * q = x * q at a polynomial root.
    action(6, 0) = 1.0;
    action(7, 1) = 1.0;
    action(8, 3) = 1.0;
    action(9, 6) = 1.0;

    return action;
}

std::vector<Eigen::Matrix3d> solve_five_point(const std::array<Eigen::Vector2d, 5>& points1,
                                              const std::array<Eigen::Vector2d, 5>& points2,
                                              double tolerance)
{
    Eigen::Matrix<double, 9, 4> nullspace_basis;

    if (!compute_nullspace(points1, points2, nullspace_basis))
    {
        return {};
    }

    std::array<Eigen::Matrix3d, 4> essential_basis;
    nullspace_to_essential_matrices(nullspace_basis, essential_basis);

    const PolynomialMatrix3 E_poly = make_polynomial_matrix(essential_basis);
    const auto constraints = build_five_point_constraints(E_poly);
    auto constraint_matrix = build_constraint_matrix(constraints);

    if (!gauss_jordan_elimination(constraint_matrix, 1e-12))
    {
        return {};
    }

    const Eigen::Matrix<double, 10, 10> action = build_action_matrix_x(constraint_matrix);

    Eigen::EigenSolver<Eigen::Matrix<double, 10, 10>> eigensolver(action, true);

    if (eigensolver.info() != Eigen::Success)
    {
        return {};
    }

    const auto eigenvalues = eigensolver.eigenvalues();
    const auto eigenvectors = eigensolver.eigenvectors();
    std::vector<Eigen::Matrix3d> solutions;

    for (int i = 0; i < 10; i++)
    {
        const std::complex<double> x_complex = eigenvalues(i);

        if (std::abs(x_complex.imag()) > tolerance * (1.0 + std::abs(x_complex.real())))
        {
            continue;
        }

        // The eigenvalue gives x; normalize the eigenvector by its constant entry
        // to recover y and z from quotient-basis indices 7 and 8.
        const auto eigenvector = eigenvectors.col(i);

        if (std::abs(eigenvector(9)) < tolerance)
        {
            continue;
        }

        const std::complex<double> y_complex = eigenvector(7) / eigenvector(9);
        const std::complex<double> z_complex = eigenvector(8) / eigenvector(9);

        if (std::abs(y_complex.imag()) > tolerance * (1.0 + std::abs(y_complex.real()))
            || std::abs(z_complex.imag()) > tolerance * (1.0 + std::abs(z_complex.real())))
        {
            continue;
        }

        const double x = x_complex.real();
        const double y = y_complex.real();
        const double z = z_complex.real();
        Eigen::Matrix3d E = x * essential_basis[0] + y * essential_basis[1] + z * essential_basis[2]
                            + essential_basis[3];
        const double norm = E.norm();

        if (!std::isfinite(norm) || norm < tolerance)
        {
            continue;
        }

        E /= norm;

        double max_residual = 0.0;

        for (const Polynomial& constraint : constraints)
        {
            max_residual =
                std::max(max_residual, std::abs(evaluate_polynomial(constraint, x, y, z)));
        }

        // Heuristic residual threshold scaled with the size of the cubic variables.
        const double residual_limit =
            1e-6 * (1.0 + std::pow(1.0 + std::abs(x) + std::abs(y) + std::abs(z), 3));

        if (max_residual > residual_limit)
        {
            continue;
        }

        // Unit Frobenius norm makes the absolute inner product sign-invariant:
        // E and -E represent the same epipolar geometry.
        bool duplicate = false;

        for (const auto& existing : solutions)
        {
            if (std::abs(existing.cwiseProduct(E).sum()) > 1.0 - 1e-6)
            {
                duplicate = true;
                break;
            }
        }

        if (!duplicate)
        {
            solutions.push_back(E);
        }
    }

    return solutions;
}

} // namespace vo
