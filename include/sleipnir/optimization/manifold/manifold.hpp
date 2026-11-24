// Copyright (c) Sleipnir contributors

#pragma once

#include <concepts>
#include <utility>

#include <Eigen/Core>

#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/optimization/manifold/manifold_point.hpp"

namespace slp {

/// Base class for manifolds that decision variables can lie on.
///
/// Derive from this class to define a manifold, then create decision variables
/// on it with Problem::manifold_decision_variable(). A derived class must
/// satisfy ManifoldLike.
///
/// A point x on the manifold is a rows × cols matrix, which the solver stores
/// as rows·cols entries in row-major order. Steps p are tangent vectors with
/// tangent_size(rows, cols) entries.
///
/// A derived class whose points always have the same number of rows and/or
/// columns should declare `static constexpr int ROWS` and/or
/// `static constexpr int COLS`. Problem::manifold_decision_variable() and
/// Problem::manifold_parameter() then fill in those dimensions instead of
/// taking them as arguments.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class Manifold {
 public:
  /// Type alias for dense vector.
  using DenseVector = Eigen::VectorX<Scalar>;

  virtual ~Manifold() = default;

  /// Returns the dimension of the tangent space at a point whose matrix is
  /// rows × cols.
  ///
  /// @param rows The number of rows in the point's matrix.
  /// @param cols The number of columns in the point's matrix.
  /// @return The dimension of the tangent space, which is at least 1.
  virtual int tangent_size(int rows, int cols) const = 0;

  /// Computes the retraction Rₓ(αp), which maps a step back onto the manifold.
  ///
  /// It must satisfy Rₓ(0) = x, and its Jacobian ∂R/∂p at p = 0 must have full
  /// column rank. Rₓ(αp) should move x a distance proportional to α‖p‖, like an
  /// exponential map.
  ///
  /// @param[in] rows The number of rows in the point's matrix.
  /// @param[in] cols The number of columns in the point's matrix.
  /// @param[in] x The point on the manifold.
  /// @param[in] α The step size [0, 1].
  /// @param[in] p The tangent vector.
  /// @param[out] result The retracted point.
  virtual void retraction(int rows, int cols, Eigen::Ref<const DenseVector> x,
                          Scalar α, Eigen::Ref<const DenseVector> p,
                          Eigen::Ref<DenseVector> result) const = 0;

  /// Computes logₓ(y), a tangent vector at x that points from x toward y.
  ///
  /// It must satisfy logₓ(Rₓ(p)) = p for p near 0. ‖logₓ(y)‖ should be the
  /// geodesic distance from x to y.
  ///
  /// @param[in] rows The number of rows in the point's matrix.
  /// @param[in] cols The number of columns in the point's matrix.
  /// @param[in] x The point on the manifold the tangent space is at.
  /// @param[in] y The other point on the manifold.
  /// @param[out] result The tangent vector.
  virtual void log(int rows, int cols, Eigen::Ref<const DenseVector> x,
                   Eigen::Ref<const DenseVector> y,
                   Eigen::Ref<DenseVector> result) const = 0;

  /// Returns the second-order Taylor polynomial of Rₓ(p) about p = 0, as an
  /// expression of x and p.
  ///
  /// It must match retraction() to second order at p = 0.
  ///
  /// @param x The point's decision variables as a rows × cols matrix.
  /// @param p The tangent variables.
  /// @return The polynomial as a rows × cols matrix.
  virtual RealMatrix<Scalar> retraction_taylor(
      const RealMatrix<Scalar>& x, const RealVector<Scalar>& p) const = 0;
};

/// A manifold type that Problem::manifold_decision_variable() and
/// Problem::manifold_parameter() accept: derived from Manifold<Scalar> and
/// copy constructible, with a Point type other than ManifoldPoint<Scalar>
/// that's constructible from const M& and ManifoldPoint<Scalar>.
///
/// Point holds the manifold's decision variables and parameters. Its
/// constructor must set an initial value on the manifold with
/// ManifoldPoint::set_value(), and its functions that set values must keep them
/// on the manifold.
///
/// @tparam M The manifold type.
/// @tparam Scalar Scalar type.
template <typename M, typename Scalar>
concept ManifoldLike =
    std::derived_from<M, Manifold<Scalar>> && std::copy_constructible<M> &&
    !std::same_as<typename M::Point, ManifoldPoint<Scalar>> &&
    std::constructible_from<typename M::Point, const M&, ManifoldPoint<Scalar>>;

/// A manifold type whose points have a fixed number of rows, given by its ROWS.
///
/// @tparam M The manifold type.
template <typename M>
concept FixedRowsManifold = requires { M::ROWS; };

/// A manifold type whose points have a fixed number of columns, given by its
/// COLS.
///
/// @tparam M The manifold type.
template <typename M>
concept FixedColsManifold = requires { M::COLS; };

namespace detail {

/// The number of point dimensions a manifold type doesn't fix.
///
/// @tparam M The manifold type.
template <typename M>
inline constexpr int FREE_DIMENSIONS =
    !FixedRowsManifold<M> + !FixedColsManifold<M>;

/// Returns the rows and columns of a point's matrix on a manifold.
///
/// @tparam M The manifold type.
/// @param dimensions The rows, then the columns, omitting any M fixes.
/// @return The rows and columns of the point's matrix.
template <typename M, std::same_as<int>... Dimensions>
  requires(sizeof...(Dimensions) == FREE_DIMENSIONS<M>)
constexpr std::pair<int, int> point_shape(Dimensions... dimensions) {
  if constexpr (FixedRowsManifold<M> && FixedColsManifold<M>) {
    return {M::ROWS, M::COLS};
  } else if constexpr (FixedRowsManifold<M>) {
    return {M::ROWS, dimensions...};
  } else if constexpr (FixedColsManifold<M>) {
    return {dimensions..., M::COLS};
  } else {
    return {dimensions...};
  }
}

}  // namespace detail

}  // namespace slp
