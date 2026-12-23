// Copyright (c) Sleipnir contributors

#pragma once

#include <concepts>
#include <utility>

#include <Eigen/Core>

#include "sleipnir/autodiff/manifold/manifold.hpp"
#include "sleipnir/autodiff/manifold/manifold_point.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/util/assert.hpp"

namespace slp {

template <typename Scalar>
class Problem;

/// A decision variable or parameter on a manifold, created by
/// Problem::manifold_decision_variable() or Problem::manifold_parameter().
///
/// Read and write the point with value() and set_value(). Build the cost and
/// constraints from expression().
///
/// @tparam M The manifold's type.
template <typename M>
  requires std::derived_from<M, Manifold<typename M::Scalar>>
class ManifoldVariable : public ManifoldPoint<typename M::Scalar> {
 public:
  /// Scalar type alias.
  using Scalar = typename M::Scalar;

  /// Returns the number of rows in the point.
  ///
  /// @return The number of rows in the point.
  int rows() const { return m_manifold.rows(); }

  /// Returns the number of columns in the point.
  ///
  /// @return The number of columns in the point.
  int cols() const { return m_manifold.cols(); }

  /// Sets the point's value to the manifold's projection of the values.
  ///
  /// @param values The values.
  /// @pre values has as many rows and columns as the point.
  template <typename Derived>
    requires std::same_as<typename Derived::Scalar, Scalar>
  void set_value(const Eigen::MatrixBase<Derived>& values) {
    slp_assert(rows() == values.rows() && cols() == values.cols());

    m_ambient_coordinates.set_value(m_manifold.projection(values));
  }

  /// Returns the point's value.
  ///
  /// @return The point's value.
  Eigen::MatrixX<Scalar> value() { return m_ambient_coordinates.value(); }

  /// Returns the point as an expression of its tangent variables.
  ///
  /// It's the retraction R(p) described in ManifoldPoint. Build the cost and
  /// constraints from it.
  ///
  /// @return The point as an expression of its tangent variables.
  const RealMatrix<Scalar>& expression() const { return m_expression; }

  RealVector<Scalar> tangent_displacement() const override {
    // The point is R(p) and p is zero at the current value, so p is the
    // displacement
    return m_tangent_variables;
  }

  RealVector<Scalar> tangent_variables() const override {
    return m_tangent_variables;
  }

 private:
  M m_manifold;

  // The ambient coordinates x, which hold the point's value
  RealMatrix<Scalar> m_ambient_coordinates;

  // The tangent variables p, which move the point along its manifold
  RealVector<Scalar> m_tangent_variables;

  // The expression Rₓ(p), expanded to second order about p = 0
  RealMatrix<Scalar> m_expression;

  // Problem::manifold_decision_variable() and Problem::manifold_parameter()
  // construct variables
  friend class Problem<Scalar>;

  ManifoldVariable(M manifold, RealMatrix<Scalar> ambient_coordinates,
                   RealVector<Scalar> tangent_variables)
      : m_manifold{std::move(manifold)},
        m_ambient_coordinates{std::move(ambient_coordinates)},
        m_tangent_variables{std::move(tangent_variables)},
        m_expression{m_manifold.retraction_taylor(m_ambient_coordinates,
                                                  m_tangent_variables)} {
    slp_assert(m_expression.rows() == rows() && m_expression.cols() == cols());

    set_value(m_manifold.initial_value());
  }
};

}  // namespace slp
