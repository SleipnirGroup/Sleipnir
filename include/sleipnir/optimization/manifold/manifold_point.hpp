// Copyright (c) Sleipnir contributors

#pragma once

#include <concepts>
#include <utility>

#include <Eigen/Core>

#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/util/assert.hpp"

namespace slp {

template <typename Scalar>
class Problem;

/// A point on a manifold, created by Problem::manifold_decision_variable() and
/// Problem::manifold_parameter() for the manifold's Point type to wrap.
///
/// Read and write the point with value() and set_value(). Build the cost and
/// constraints from local_parameterization().
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class ManifoldPoint {
 public:
  /// Returns the number of rows in the point's matrix.
  ///
  /// @return The number of rows in the point's matrix.
  int rows() const { return m_ambient_coordinates.rows(); }

  /// Returns the number of columns in the point's matrix.
  ///
  /// @return The number of columns in the point's matrix.
  int cols() const { return m_ambient_coordinates.cols(); }

  /// Sets the point's value.
  ///
  /// @param values The values.
  /// @pre values has as many rows and columns as the point.
  /// @pre values is on the manifold.
  template <typename Derived>
    requires std::same_as<typename Derived::Scalar, Scalar>
  void set_value(const Eigen::MatrixBase<Derived>& values) {
    slp_assert(rows() == values.rows() && cols() == values.cols());

    m_ambient_coordinates.set_value(values);
  }

  /// Returns the point's value.
  ///
  /// @return The point's value.
  Eigen::MatrixX<Scalar> value() { return m_ambient_coordinates.value(); }

  /// Returns the local parameterization around the point, in terms of a step
  /// along the manifold.
  ///
  /// Build the cost and constraints from it.
  ///
  /// @return The local parameterization around the point.
  const RealMatrix<Scalar>& local_parameterization() const {
    return m_local_parameterization;
  }

 private:
  // The variables x that hold the point's value. The solver updates them with
  // Manifold::retraction() after each step.
  RealMatrix<Scalar> m_ambient_coordinates;

  // Rₓ(p) expanded to second order about p = 0 in the tangent variables p. For
  // a parameter, this is m_ambient_coordinates.
  RealMatrix<Scalar> m_local_parameterization;

  // Problem::manifold_decision_variable() and Problem::manifold_parameter()
  // construct points
  friend class Problem<Scalar>;

  ManifoldPoint(RealMatrix<Scalar> ambient_coordinates,
                RealMatrix<Scalar> local_parameterization)
      : m_ambient_coordinates{std::move(ambient_coordinates)},
        m_local_parameterization{std::move(local_parameterization)} {
    slp_assert(m_local_parameterization.rows() ==
                   m_ambient_coordinates.rows() &&
               m_local_parameterization.cols() == m_ambient_coordinates.cols());
  }
};

}  // namespace slp
