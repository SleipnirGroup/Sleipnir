// Copyright (c) Sleipnir contributors

#pragma once

#include <limits>
#include <utility>

#include <Eigen/Core>

#include "sleipnir/util/detail/consteval_math.hpp"

namespace slp::detail {

/// Applies iterative refinement to a solution of A x = b.
///
/// A stable factorization's rounding error is amplified in the solution by A's
/// conditioning. Each refinement step solves for the residual with the same
/// factorization and adds the correction to x.
///
/// @tparam Solver Factorization type with a solve() member function.
/// @tparam Matrix Dense or sparse matrix type, or a view of one.
/// @param[in] solver Factorization of A.
/// @param[in] A The system matrix.
/// @param[in,out] x The solution to refine.
/// @param[in] b Right-hand side.
/// @return The 2-norm of the refined solution's residual.
template <typename Solver, typename Matrix>
typename Matrix::Scalar iterative_refinement(
    const Solver& solver, const Matrix& A,
    Eigen::VectorX<typename Matrix::Scalar>& x,
    const Eigen::VectorX<typename Matrix::Scalar>& b) {
  using Scalar = typename Matrix::Scalar;

  constexpr int max_refinement_steps = 3;

  // Stop refinement once the relative residual is ε^(3/4), which is halfway (on
  // a log scale) between the solver's default tolerance of √ε and the
  // factorization's rounding error floor of a small multiple of ε
  const Scalar max_residual_norm =
      consteval_pow(std::numeric_limits<Scalar>::epsilon(), Scalar(0.75)) *
      b.norm();

  Eigen::VectorX<Scalar> r = b - A * x;
  Scalar r_norm = r.norm();
  for (int i = 0; i < max_refinement_steps; ++i) {
    if (r_norm <= max_residual_norm) {
      break;
    }

    Eigen::VectorX<Scalar> x_new = x + solver.solve(r);
    Eigen::VectorX<Scalar> r_new = b - A * x_new;
    const Scalar r_new_norm = r_new.norm();

    // A NaN residual fails this test
    if (!(r_new_norm < r_norm)) {
      break;
    }

    x = std::move(x_new);
    r = std::move(r_new);
    r_norm = r_new_norm;
  }

  return r_norm;
}

}  // namespace slp::detail
