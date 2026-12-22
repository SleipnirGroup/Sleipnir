// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>

#include <Eigen/Core>

namespace slp::detail {

/// Returns an orthonormal basis B for the tangent space of the unit sphere at
/// x.
///
/// @tparam Scalar Scalar type.
/// @param x The point on the unit sphere.
/// @return The basis as the columns of a d × (d − 1) matrix.
template <typename Scalar>
Eigen::MatrixX<Scalar> sphere_tangent_basis(
    Eigen::Ref<const Eigen::VectorX<Scalar>> x) {
  using std::abs;

  // Let v = x + sign(x₀)e₀, with sign(0) = 1, and P = I − vvᵀ/(1 + |x₀|).
  // Since ‖x‖ = 1,
  //
  //   ‖v‖² = ‖x‖² + 2sign(x₀)x₀ + 1 = 2(1 + |x₀|)
  //
  // so P = I − 2vvᵀ/‖v‖² is a Householder reflection, which is symmetric and
  // orthogonal. v₀ = x₀ + sign(x₀) = sign(x₀)(1 + |x₀|), so P's first column
  // is
  //
  //   Pe₀ = e₀ − v v₀/(1 + |x₀|) = e₀ − sign(x₀)v = −sign(x₀)x
  //
  // P's columns are orthonormal, so its other d − 1 columns are orthonormal
  // and orthogonal to x, and B = P[:, 1:d] is the basis.
  int d = x.rows();

  // v₀ = x₀ + sign(x₀) adds two numbers with the same sign, so it has no
  // cancellation
  Scalar sign = x[0] >= Scalar(0) ? Scalar(1) : Scalar(-1);
  Eigen::VectorX<Scalar> v = x;
  v[0] += sign;

  // B = P[:, 1:d] = I[:, 1:d] − v v[1:d]ᵀ/(1 + |x₀|)
  Eigen::MatrixX<Scalar> B =
      -v * v.segment(1, d - 1).transpose() / (Scalar(1) + abs(x[0]));
  B.bottomRows(d - 1).diagonal().array() += Scalar(1);
  return B;
}

}  // namespace slp::detail
