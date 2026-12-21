#pragma once

#include <array>
#include <map>
#include <vector>

#include <Eigen/Core>

namespace vo
{

using Exponent = std::array<int, 3>;
using MonomialBasis = std::array<Exponent, 20>;

struct Polynomial
{
    std::map<Exponent, double> terms;
};

using PolynomialMatrix3 = std::array<std::array<Polynomial, 3>, 3>;

// Polynomial operations.
Polynomial operator+(const Polynomial& p1, const Polynomial& p2);
Polynomial operator-(const Polynomial& p1, const Polynomial& p2);
Polynomial operator*(const Polynomial& p1, const Polynomial& p2);
Polynomial operator*(const Polynomial& p, double scalar);
Polynomial operator*(double scalar, const Polynomial& p);

Polynomial polynomial_determinant(const PolynomialMatrix3& E);
Polynomial make_linear_polynomial(double x_coeff, double y_coeff, double z_coeff, double constant);
double evaluate_polynomial(const Polynomial& p, double x, double y, double z);

PolynomialMatrix3 make_polynomial_matrix(const std::array<Eigen::Matrix3d, 4>& essential_basis);
PolynomialMatrix3 polynomial_transpose(const PolynomialMatrix3& E);
PolynomialMatrix3 polynomial_matrix_multiply(const PolynomialMatrix3& A,
                                             const PolynomialMatrix3& B);
Polynomial polynomial_trace(const PolynomialMatrix3& M);
PolynomialMatrix3 polynomial_gram_matrix(const PolynomialMatrix3& E);
PolynomialMatrix3 polynomial_demazure_constraint(const PolynomialMatrix3& E);
std::array<Polynomial, 10> build_five_point_constraints(const PolynomialMatrix3& E);

// Five-point solver helpers.
MonomialBasis make_monomial_basis();
Eigen::Matrix<double, 10, 20>
build_constraint_matrix(const std::array<Polynomial, 10>& constraints);
bool gauss_jordan_elimination(Eigen::Matrix<double, 10, 20>& matrix,
                              double pivot_tolerance = 1e-12);
Eigen::Matrix<double, 10, 10>
build_action_matrix_x(const Eigen::Matrix<double, 10, 20>& reduced_matrix);

bool compute_nullspace(const std::array<Eigen::Vector2d, 5>& points1,
                       const std::array<Eigen::Vector2d, 5>& points2,
                       Eigen::Matrix<double, 9, 4>& nullspace_basis);
void nullspace_to_essential_matrices(const Eigen::Matrix<double, 9, 4>& nullspace_basis,
                                     std::array<Eigen::Matrix3d, 4>& essential_basis);

// Takes five calibrated point correspondences in normalized coordinates.
// Returns up to 10 essential matrix candidates satisfying p2^T E p1 = 0.
std::vector<Eigen::Matrix3d> solve_five_point(const std::array<Eigen::Vector2d, 5>& points1,
                                              const std::array<Eigen::Vector2d, 5>& points2,
                                              double tolerance = 1e-8);

} // namespace vo
