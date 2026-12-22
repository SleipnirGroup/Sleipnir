// Copyright (c) Sleipnir contributors

#pragma once

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include "sleipnir/optimization/solver/detail/has_near_singular_pivot.hpp"

namespace slp::detail {

/// LDLT factorization of a symmetric dense matrix A stored as its lower
/// triangle.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class DenseLDLT {
 public:
  /// Type alias for dense matrix.
  using DenseMatrix = Eigen::MatrixX<Scalar>;
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;

  /// Computes the factorization of a matrix.
  ///
  /// @param lower The matrix's lower triangle.
  /// @return The factorization.
  DenseLDLT& compute(const DenseMatrix& lower) {
    m_solver.compute(lower);
    return *this;
  }

  /// Reports whether the previous factorization was successful.
  ///
  /// @return Whether the previous factorization was successful.
  Eigen::ComputationInfo info() const { return m_solver.info(); }

  /// Solves A x = b.
  ///
  /// @param b Right-hand side.
  /// @return The solution x.
  DenseVector solve(const DenseVector& b) const { return m_solver.solve(b); }

  /// Returns the number of positive eigenvalues of A.
  ///
  /// @return The number of positive eigenvalues of A.
  Eigen::Index num_positive() const { return m_solver.numPositive(); }

  /// Returns the number of negative eigenvalues of A.
  ///
  /// @return The number of negative eigenvalues of A.
  Eigen::Index num_negative() const { return m_solver.numNegative(); }

  /// Returns whether A's factorization has a 1x1 or 2x2 pivot with an
  /// eigenvalue whose magnitude is at most a threshold.
  ///
  /// A NaN eigenvalue counts as near-singular.
  ///
  /// @param threshold The threshold.
  /// @return Whether A's factorization has a near-singular pivot.
  bool has_near_singular_pivot(Scalar threshold) const {
    return detail::has_near_singular_pivot(m_solver.vectorD(),
                                           m_solver.subDiagonal(), threshold);
  }

 private:
  Eigen::BunchKaufman<DenseMatrix> m_solver;
};

}  // namespace slp::detail
