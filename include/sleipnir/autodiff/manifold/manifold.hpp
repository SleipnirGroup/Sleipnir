// Copyright (c) Sleipnir contributors

#pragma once

#include <utility>

#include <Eigen/Core>

#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/util/assert.hpp"

namespace slp {

/// Base class for manifolds that decision variables can lie on.
///
/// Derive from this class to define a manifold, then create decision variables
/// on it with Problem::manifold_decision_variable().
///
/// @tparam Scalar_ Scalar type.
template <typename Scalar_>
class Manifold {
 public:
  /// Scalar type alias.
  using Scalar = Scalar_;

  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;

  /// Type alias for dense matrix.
  using DenseMatrix = Eigen::MatrixX<Scalar>;

  /// Constructs a manifold.
  ///
  /// @param initial_value The initial value of variables on the manifold. Every
  ///     point on the manifold is a matrix with this many rows and columns.
  /// @param tangent_size The number of entries in a tangent vector, which is
  ///     the manifold's number of degrees of freedom.
  /// @pre tangent_size ≥ 1.
  Manifold(DenseMatrix initial_value, int tangent_size)
      : m_initial_value{std::move(initial_value)},
        m_tangent_size{tangent_size} {
    slp_assert(tangent_size >= 1);
  }

  virtual ~Manifold() = default;

  /// Returns the number of rows in a point.
  ///
  /// @return The number of rows in a point.
  int rows() const { return m_initial_value.rows(); }

  /// Returns the number of columns in a point.
  ///
  /// @return The number of columns in a point.
  int cols() const { return m_initial_value.cols(); }

  /// Returns the number of entries in a tangent vector.
  ///
  /// @return The number of entries in a tangent vector.
  int tangent_size() const { return m_tangent_size; }

  /// Returns the initial value of variables on the manifold.
  ///
  /// @return The initial value of variables on the manifold.
  const DenseMatrix& initial_value() const { return m_initial_value; }

  /// Returns the point on the manifold nearest to a matrix.
  ///
  /// ManifoldVariable::set_value() uses it to keep values on the manifold.
  ///
  /// @param M The matrix.
  /// @return The nearest point.
  virtual DenseMatrix projection(Eigen::Ref<const DenseMatrix> M) const = 0;

  /// Returns the retraction Rₓ(αp), which maps a step back onto the manifold.
  ///
  /// It must satisfy Rₓ(0) = x, and its Jacobian ∂R/∂p at p = 0 must have full
  /// column rank. Rₓ(αp) should move x a distance proportional to α‖p‖, like an
  /// exponential map.
  ///
  /// @param x The point on the manifold.
  /// @param α The step size [0, 1].
  /// @param p The tangent vector.
  /// @return The retracted point.
  virtual DenseMatrix retraction(Eigen::Ref<const DenseMatrix> x, Scalar α,
                                 Eigen::Ref<const DenseVector> p) const = 0;

  /// Returns logₓ(y), a tangent vector at x that points from x toward y.
  ///
  /// It must satisfy logₓ(Rₓ(p)) = p for p near 0. ‖logₓ(y)‖ should be the
  /// geodesic distance from x to y.
  ///
  /// @param x The point on the manifold the tangent space is at.
  /// @param y The other point on the manifold.
  /// @return The tangent vector.
  virtual DenseVector log(Eigen::Ref<const DenseMatrix> x,
                          Eigen::Ref<const DenseMatrix> y) const = 0;

  /// Returns the second-order Taylor polynomial of Rₓ(p) about p = 0, as an
  /// expression of x and p.
  ///
  /// It must match retraction() to second order at p = 0.
  ///
  /// @param x The point on the manifold.
  /// @param p The tangent vector.
  /// @return The polynomial.
  virtual RealMatrix<Scalar> retraction_taylor(
      const RealMatrix<Scalar>& x, const RealVector<Scalar>& p) const = 0;

 private:
  DenseMatrix m_initial_value;
  int m_tangent_size;
};

}  // namespace slp
