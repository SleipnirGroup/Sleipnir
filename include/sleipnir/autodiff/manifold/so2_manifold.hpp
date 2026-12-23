// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>

#include <Eigen/Core>

#include "sleipnir/autodiff/manifold/manifold.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/util/assert.hpp"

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
  using typename Manifold<Scalar>::DenseMatrix;

  /// Constructs SO(2), whose variables have an initial value of the identity.
  SO2Manifold() : Manifold<Scalar>{DenseVector::Unit(2, 0), 1} {}

  DenseMatrix projection(Eigen::Ref<const DenseMatrix> M) const override {
    Scalar norm = M.norm();
    slp_assert(norm > Scalar(0));
    return M / norm;
  }

  DenseMatrix retraction(Eigen::Ref<const DenseMatrix> x, Scalar α,
                         Eigen::Ref<const DenseVector> p) const override {
    using std::cos;
    using std::sin;

    // R_z(αp) = z exp(iαp)
    //
    // See equations (25) and (114) of [4].
    Scalar c = cos(α * p[0]);
    Scalar s = sin(α * p[0]);
    return Eigen::Vector<Scalar, 2>{c * x(0, 0) - s * x(1, 0),
                                    s * x(0, 0) + c * x(1, 0)}
        .normalized();
  }

  DenseVector log(Eigen::Ref<const DenseMatrix> x,
                  Eigen::Ref<const DenseMatrix> y) const override {
    using std::atan2;

    // R_z(p) = z exp(ip) = w gives exp(ip) = z⁻¹w = z̄w, so p is z̄w's angle
    return DenseVector{{atan2(x(0, 0) * y(1, 0) - x(1, 0) * y(0, 0),
                              x(0, 0) * y(0, 0) + x(1, 0) * y(1, 0))}};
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
