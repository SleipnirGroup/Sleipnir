// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <limits>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "sleipnir/optimization/solver/detail/dense_ldlt.hpp"
#include "sleipnir/optimization/solver/detail/iterative_refinement.hpp"
#include "sleipnir/optimization/solver/detail/sparse_ldlt.hpp"
#include "sleipnir/util/detail/consteval_math.hpp"

namespace slp::detail {

/// Solves a KKT system.
///
/// Applies regularization so the solution is a descent direction.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class KKTSolver {
 public:
  /// Type alias for dense matrix.
  using DenseMatrix = Eigen::MatrixX<Scalar>;
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;
  /// Type alias for sparse matrix.
  using SparseMatrix = Eigen::SparseMatrix<Scalar>;

  /// Constructs a KKTSolver instance.
  ///
  /// @param use_sparse_solver Whether to use sparse or dense solver.
  /// @param num_decision_variables The number of decision variables in the
  ///     system.
  /// @param num_equality_constraints The number of equality constraints in the
  ///     system.
  KKTSolver(bool use_sparse_solver, int num_decision_variables,
            int num_equality_constraints)
      : m_use_sparse_solver{use_sparse_solver},
        m_num_decision_variables{num_decision_variables},
        m_num_equality_constraints{num_equality_constraints} {}

  /// Reports whether previous computation was successful.
  ///
  /// @return Whether previous computation was successful.
  Eigen::ComputationInfo info() const { return m_info; }

  /// Computes the factorization of the KKT matrix.
  ///
  /// In sparse mode, the matrix's symbolic factorization is reused in
  /// subsequent calls, so subsequent calls must be given a matrix with the same
  /// sparsity pattern.
  ///
  /// @param lhs Left-hand side of the system.
  /// @return The factorization.
  KKTSolver& compute(const SparseMatrix& lhs) {
    if (m_use_sparse_solver) {
      // Regularization with zeros gives every regularized matrix the same
      // sparsity pattern, so all factorizations reuse the first pattern
      // analysis
      SparseMatrix lhs_with_diagonal = lhs;
      lhs_with_diagonal += DenseVector::Zero(lhs.rows()).asDiagonal();
      factorize(m_sparse_solver, m_sparse_lhs, lhs_with_diagonal);
    } else {
      factorize(m_dense_solver, m_dense_lhs, lhs.toDense());
    }

    return *this;
  }

  /// Solves the system of equations.
  ///
  /// @param rhs Right-hand side of the system.
  /// @return The solution.
  DenseVector solve(const DenseVector& rhs) const {
    if (m_use_sparse_solver) {
      DenseVector x = m_sparse_solver.solve(rhs);
      iterative_refinement(
          m_sparse_solver,
          m_sparse_lhs.template selfadjointView<Eigen::Lower>(), x, rhs);
      return x;
    } else {
      DenseVector x = m_dense_solver.solve(rhs);
      iterative_refinement(m_dense_solver,
                           m_dense_lhs.template selfadjointView<Eigen::Lower>(),
                           x, rhs);
      return x;
    }
  }

  /// Returns the Hessian regularization factor.
  ///
  /// @return Hessian regularization factor.
  Scalar hessian_regularization() const { return m_prev_δ; }

  /// Returns the constraint Jacobian regularization factor.
  ///
  /// @return Constraint Jacobian regularization factor.
  Scalar constraint_jacobian_regularization() const { return m_prev_γ; }

 private:
  /// The minimum nonzero Hessian regularization.
  ///
  /// This value keeps regularized pivots well above the near-singular pivot
  /// threshold.
  static constexpr Scalar δ_min =
      consteval_sqrt(std::numeric_limits<Scalar>::epsilon()) / Scalar(100);

  /// The minimum nonzero equality constraint Jacobian regularization.
  ///
  /// γ is bounded on both sides:
  ///
  ///   * From below by rounding. A dual pivot is −γ − aᵀD⁻¹a, where a is the
  ///     constraint's row of the Jacobian, so γ smaller than the rounding error
  ///     in aᵀD⁻¹a has no effect. Below about 100ε in double, nearly dependent
  ///     constraints produce exact zero pivots.
  ///   * From above by the distortion of the equality constraint Jacobian,
  ///     which degrades steps once γ is around 1e-7 to 1e-6 regardless of
  ///     Scalar.
  ///
  /// The upper bound doesn't scale with ε, so the window is narrow for float
  /// (about 0.25ε to 2.5ε) and wide for double (about 100ε to 1e-8). This value
  /// falls inside both windows.
  static constexpr Scalar γ_min =
      consteval_sqrt(std::numeric_limits<Scalar>::epsilon()) / Scalar(3000);

  /// The largest LDLT pivot magnitude counted as near-singular. A 2x2 pivot's
  /// magnitude is the smallest magnitude of its eigenvalues.
  ///
  /// The threshold must be below the regularized pivots, or the regularization
  /// can never fix the inertia. For float, ε exceeds γ_min.
  static constexpr Scalar near_singular_pivot_threshold =
      std::min(std::numeric_limits<Scalar>::epsilon(), γ_min / Scalar(100));

  /// The maximum equality constraint Jacobian regularization.
  ///
  /// Larger values than this distort the equality constraint Jacobian more than
  /// they help a rank-deficient one.
  static constexpr Scalar γ_max =
      consteval_sqrt(std::numeric_limits<Scalar>::epsilon());

  bool m_use_sparse_solver;

  SparseLDLT<Scalar> m_sparse_solver;
  DenseLDLT<Scalar> m_dense_solver;

  /// The most recently factorized KKT matrix's lower triangle in sparse mode.
  SparseMatrix m_sparse_lhs;

  /// The most recently factorized KKT matrix's lower triangle in dense mode.
  DenseMatrix m_dense_lhs;

  Eigen::ComputationInfo m_info = Eigen::Success;

  /// The number of decision variables in the system.
  int m_num_decision_variables = 0;

  /// The number of equality constraints in the system.
  int m_num_equality_constraints = 0;

  /// The Hessian regularization factor of the most recent factorization.
  Scalar m_prev_δ{0};

  /// The equality constraint Jacobian regularization factor of the most recent
  /// factorization.
  Scalar m_prev_γ{0};

  /// Factorizes lhs, regularizing it until it has the ideal inertia.
  ///
  /// @tparam Solver Factorization type.
  /// @tparam Matrix Dense or sparse matrix type.
  /// @param solver The factorization.
  /// @param factorized_lhs Receives the factorized matrix's lower triangle.
  /// @param lhs Left-hand side of the system. If it's sparse, it has explicit
  ///     zeros on any diagonal entries missing from its sparsity pattern.
  template <typename Solver, typename Matrix>
  void factorize(Solver& solver, Matrix& factorized_lhs, const Matrix& lhs) {
    // The factorization's pivoting is stable for indefinite matrices, so the
    // unregularized system is accepted whenever its inertia is ideal
    factorized_lhs = lhs;
    m_info = solver.compute(factorized_lhs).info();
    if (m_info == Eigen::Success && has_ideal_inertia(solver)) {
      m_prev_δ = Scalar(0);
      m_prev_γ = Scalar(0);
      return;
    }

    // If the previous δ was zero, attempt a small value. Otherwise, attempt a
    // smaller value than the previous δ so δ trends downward. δ has a floor
    // because when regularization is needed, δ is the only curvature in some
    // directions, so the KKT matrix's smallest eigenvalues shrink with δ. Too
    // small a δ makes the matrix ill-conditioned, which amplifies the
    // factorization's rounding error in the solution, and eventually makes the
    // factorization's pivots near-singular.
    Scalar δ = m_prev_δ == Scalar(0) ? Scalar(1e-4)
                                     : std::max(m_prev_δ / Scalar(2), δ_min);

    // Start γ at zero to avoid distorting the equality constraint Jacobian. It
    // only needs to be nonzero if the Jacobian turns out to be rank-deficient.
    Scalar γ(0);

    while (true) {
      // Regularize lhs by adding
      //
      //   [δI    0]
      //   [ 0  −γI]
      //
      // where δ regularizes the Hessian and γ regularizes the equality
      // constraint Jacobian
      factorized_lhs = lhs;
      factorized_lhs.diagonal().head(m_num_decision_variables).array() += δ;
      factorized_lhs.diagonal().tail(m_num_equality_constraints).array() -= γ;

      m_info = solver.compute(factorized_lhs).info();

      const bool singular =
          m_info != Eigen::Success ||
          solver.has_near_singular_pivot(near_singular_pivot_threshold);

      if (singular && γ == Scalar(0)) {
        // If the KKT matrix is singular and γ = 0, increase γ to potentially
        // compensate for a rank-deficient equality constraint Jacobian
        γ = γ_min;
      } else if (singular || solver.num_positive() > m_num_decision_variables) {
        // If the KKT matrix is singular or has too many positive eigenvalues,
        // increase δ and γ to drive all eigenvalues away from zero. The latter
        // can only come from rounding error when γ > 0 or Aₑ has full row
        // rank, since each equality constraint then contributes a negative
        // eigenvalue.
        δ *= Scalar(10);
        γ = γ == Scalar(0) ? γ_min : std::min(γ * Scalar(10), γ_max);
      } else if (solver.num_negative() > m_num_equality_constraints) {
        // If there's too many negative eigenvalues, increase δ to add more
        // positive eigenvalues
        δ *= Scalar(10);
      } else {
        // If the inertia is ideal, report success
        m_prev_δ = δ;
        m_prev_γ = γ;
        return;
      }

      // If the lhs perturbation is too high, report failure. This can be caused
      // by ill-conditioning.
      if (δ > Scalar(1e20) || γ > Scalar(1e20)) {
        m_info = Eigen::NumericalIssue;
        m_prev_δ = δ;
        m_prev_γ = γ;
        return;
      }
    }
  }

  /// Returns whether a factorization of the KKT matrix has the ideal inertia.
  ///
  /// @tparam Solver Factorization type.
  /// @param solver The factorization.
  /// @return Whether the factorization of the KKT matrix has the ideal inertia.
  template <typename Solver>
  bool has_ideal_inertia(const Solver& solver) const {
    return !solver.has_near_singular_pivot(near_singular_pivot_threshold) &&
           solver.num_positive() == m_num_decision_variables &&
           solver.num_negative() == m_num_equality_constraints;
  }
};

}  // namespace slp::detail
