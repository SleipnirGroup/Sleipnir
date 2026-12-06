// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>
#include <limits>

#include <Eigen/Core>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include "sleipnir/optimization/solver/util/has_near_singular_pivot.hpp"
#include "sleipnir/optimization/solver/util/ruiz_equilibration.hpp"

namespace slp {

/// LDLT factorization of a symmetric sparse matrix A stored as its lower
/// triangle, computed as the factorization of S A S where S is a Ruiz
/// equilibration.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class EquilibratedLDLT {
 public:
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;
  /// Type alias for sparse matrix.
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;

  /// Constructs an EquilibratedLDLT instance.
  EquilibratedLDLT() {
    using std::sqrt;

    // A √ε threshold accepts the tiny pivots that occur in KKT matrices when
    // the Hessian is negligible relative to the constraint Jacobian. Each grows
    // entries of L by up to 1/√ε, so the factorization typically keeps about
    // half the digits. That's accurate enough for iterative refinement to
    // converge and recover the rest.
    m_solver.setPivotThreshold(sqrt(std::numeric_limits<Scalar>::epsilon()));
  }

  /// Computes the factorization of a matrix.
  ///
  /// The first call's symbolic factorization is reused in subsequent calls, so
  /// subsequent calls must be given a matrix with the same sparsity pattern.
  ///
  /// @param lower The matrix's lower triangle.
  /// @return The factorization.
  EquilibratedLDLT& compute(const SparseMatrix& lower) {
    if (!m_analyzed_pattern) {
      m_scaled = lower;
      m_solver.analyzePattern(m_scaled);
      m_analyzed_pattern = true;
    }

    m_equilibration.compute(lower);
    m_equilibration.apply(lower, m_scaled);
    m_solver.factorize(m_scaled);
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
  DenseVector solve(const DenseVector& b) const {
    const auto& S = m_equilibration.scale();
    DenseVector x = m_solver.solve(b.cwiseProduct(S));
    x.array() *= S.array();
    return x;
  }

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
    // The solver factorizes P S A S Pᵀ = L D Lᵀ, where S = diag(scale). Let s
    // be the scale in pivot order. Then
    //
    //   P A Pᵀ = (s⁻¹ L s)(s⁻¹ D s⁻¹)(s⁻¹ L s)ᵀ
    //
    // is an LDLᵀ factorization of A with the same pivot blocks, so A's pivots
    // are Dᵢⱼ/(sᵢsⱼ).
    const int n = m_solver.vectorD().size();
    const DenseVector s =
        m_equilibration.scale()(m_solver.permutationPinv().indices());

    // Dₖₖ /= sₖ²
    const DenseVector D = m_solver.vectorD().cwiseQuotient(s.cwiseAbs2());

    // Dₖ₊₁,ₖ /= sₖsₖ₊₁
    DenseVector D_sub = m_solver.subDiagonal();
    if (n > 1) {
      D_sub.head(n - 1).array() /=
          s.head(n - 1).array() * s.tail(n - 1).array();
    }

    return slp::has_near_singular_pivot(D, D_sub, threshold);
  }

 private:
  Eigen::MultifrontalLDLT<SparseMatrix, Eigen::Lower> m_solver;
  bool m_analyzed_pattern = false;

  /// The equilibration S.
  RuizEquilibration<Scalar> m_equilibration;

  /// The lower triangle of S A S.
  SparseMatrix m_scaled;
};

}  // namespace slp
