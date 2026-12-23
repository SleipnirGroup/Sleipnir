// Copyright (c) Sleipnir contributors

#pragma once

#include <optional>
#include <type_traits>

#include <Eigen/Core>

#include "sleipnir/autodiff/manifold/manifold_point.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/optimization/problem.hpp"
#include "sleipnir/util/assert.hpp"

namespace slp {

/// Returns an estimate's covariance at the last solve's solution.
///
/// Call this after solve() and before changing the problem or its parameters'
/// values.
///
/// The covariance is SΣSᵀ, where S is Problem::sensitivity() of the estimate to
/// the measurements. It's exact to first order in the measurement noise.
///
/// @tparam Scalar Scalar type.
/// @param problem The problem.
/// @param estimate The estimate, which is an expression of the decision
///     variables and parameters.
/// @param measurements The measurements, which are parameters.
/// @param Σ The measurements' noise covariance matrix.
/// @pre Σ is square with one row per measurement coordinate.
/// @return The covariance, or no value if Problem::sensitivity() returns no
///     value.
template <typename Scalar>
std::optional<Eigen::MatrixX<Scalar>> covariance(
    Problem<Scalar>& problem,
    const std::type_identity_t<RealMatrix<Scalar>>& estimate,
    const std::type_identity_t<RealMatrix<Scalar>>& measurements,
    std::type_identity_t<RealMatrix<Scalar>> Σ) {
  slp_assert(Σ.rows() == Σ.cols());

  if (auto S = problem.sensitivity(estimate, measurements)) {
    slp_assert(S->cols() == Σ.rows());
    return Eigen::MatrixX<Scalar>{*S * Σ.value() * S->transpose()};
  } else {
    return std::nullopt;
  }
}

/// Returns a manifold point estimate's covariance at the last solve's solution.
///
/// Call this after solve() and before changing the problem or its parameters'
/// values.
///
/// @tparam Scalar Scalar type.
/// @param problem The problem.
/// @param estimate The estimate, which is an expression of the decision
///     variables and parameters. A manifold point's covariance is over its
///     ManifoldPoint::tangent_displacement().
/// @param measurements The measurements, which are parameters.
/// @param Σ The measurements' noise covariance matrix.
/// @pre Σ is square with one row per measurement coordinate.
/// @return The covariance, or no value if Problem::sensitivity() returns no
///     value.
template <typename Scalar>
std::optional<Eigen::MatrixX<Scalar>> covariance(
    Problem<Scalar>& problem, const ManifoldPoint<Scalar>& estimate,
    const std::type_identity_t<RealMatrix<Scalar>>& measurements,
    std::type_identity_t<RealMatrix<Scalar>> Σ) {
  return covariance(problem, estimate.tangent_displacement(), measurements, Σ);
}

/// Returns an estimate's covariance from a measurement on a manifold at the
/// last solve's solution.
///
/// Call this after solve() and before changing the problem or its parameters'
/// values.
///
/// @tparam Scalar Scalar type.
/// @param problem The problem.
/// @param estimate The estimate, which is an expression of the decision
///     variables and parameters.
/// @param measurement The measurement, which is a parameter.
/// @param Σ The measurement's noise covariance matrix. A manifold point's
///     covariance is over its ManifoldPoint::tangent_variables().
/// @pre Σ is square with one row per measurement coordinate.
/// @return The covariance, or no value if Problem::sensitivity() returns no
///     value.
template <typename Scalar>
std::optional<Eigen::MatrixX<Scalar>> covariance(
    Problem<Scalar>& problem,
    const std::type_identity_t<RealMatrix<Scalar>>& estimate,
    const ManifoldPoint<Scalar>& measurement,
    std::type_identity_t<RealMatrix<Scalar>> Σ) {
  return covariance(problem, estimate, measurement.tangent_variables(), Σ);
}

/// Returns a manifold point estimate's covariance from a measurement on a
/// manifold at the last solve's solution.
///
/// Call this after solve() and before changing the problem or its parameters'
/// values.
///
/// @tparam Scalar Scalar type.
/// @param problem The problem.
/// @param estimate The estimate, which is an expression of the decision
///     variables and parameters. A manifold point's covariance is over its
///     ManifoldPoint::tangent_displacement().
/// @param measurement The measurement, which is a parameter.
/// @param Σ The measurement's noise covariance matrix. A manifold point's
///     covariance is over its ManifoldPoint::tangent_variables().
/// @pre Σ is square with one row per measurement coordinate.
/// @return The covariance, or no value if Problem::sensitivity() returns no
///     value.
template <typename Scalar>
std::optional<Eigen::MatrixX<Scalar>> covariance(
    Problem<Scalar>& problem, const ManifoldPoint<Scalar>& estimate,
    const ManifoldPoint<Scalar>& measurement,
    std::type_identity_t<RealMatrix<Scalar>> Σ) {
  return covariance(problem, estimate.tangent_displacement(),
                    measurement.tangent_variables(), Σ);
}

}  // namespace slp
