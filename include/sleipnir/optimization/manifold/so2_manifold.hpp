// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>

#include <Eigen/Core>

#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/rotation2.hpp"
#include "sleipnir/optimization/manifold/manifold.hpp"

// See docs/algorithms.md#Works_cited for citation definitions.

namespace slp {

/// Unit complex numbers (cos θ, sin θ), which represent SO(2), stored as 2 × 1
/// vectors.
///
/// The retraction is the exponential map R_z(p) = z exp(ip), which rotates z by
/// p radians. log() is its inverse, the logarithm map.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class SO2Manifold final : public Manifold<Scalar> {
 public:
  using typename Manifold<Scalar>::DenseVector;

  /// The type of decision variables and parameters on this manifold.
  using Point = Rotation2<Scalar>;

  /// The number of rows in a point's matrix.
  static constexpr int ROWS = 2;

  /// The number of columns in a point's matrix.
  static constexpr int COLS = 1;

  int tangent_size([[maybe_unused]] int rows,
                   [[maybe_unused]] int cols) const override {
    return 1;
  }

  void retraction([[maybe_unused]] int rows, [[maybe_unused]] int cols,
                  Eigen::Ref<const DenseVector> x, Scalar α,
                  Eigen::Ref<const DenseVector> p,
                  Eigen::Ref<DenseVector> result) const override {
    using std::cos;
    using std::sin;

    // R_z(αp) = z exp(iαp)
    //
    // See equations (25) and (114) of [4].
    Scalar c = cos(α * p[0]);
    Scalar s = sin(α * p[0]);
    result = Eigen::Vector<Scalar, 2>{c * x[0] - s * x[1], s * x[0] + c * x[1]}
                 .normalized();
  }

  void log([[maybe_unused]] int rows, [[maybe_unused]] int cols,
           Eigen::Ref<const DenseVector> x, Eigen::Ref<const DenseVector> y,
           Eigen::Ref<DenseVector> result) const override {
    using std::atan2;

    // R_z(p) = z exp(ip) = w gives exp(ip) = z⁻¹w = z̄w, so p is z̄w's angle
    result[0] = atan2(x[0] * y[1] - x[1] * y[0], x[0] * y[0] + x[1] * y[1]);
  }

  RealMatrix<Scalar> retraction_taylor(
      const RealMatrix<Scalar>& z, const RealVector<Scalar>& p) const override {
    // exp(ip) = cos p + i sin p = 1 − p²/2 + ip + O(p³), so
    //
    //   z exp(ip) = (z₀c − z₁s, z₀s + z₁c) + O(p³)
    //
    // with c = 1 − p²/2 and s = p.
    Real<Scalar> c = Scalar(1) - p[0] * p[0] / Scalar(2);
    const Real<Scalar>& s = p[0];
    return RealMatrix<Scalar>{{z[0] * c - z[1] * s}, {z[0] * s + z[1] * c}};
  }
};

}  // namespace slp
