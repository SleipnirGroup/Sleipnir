// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>
#include <limits>

#include <Eigen/Core>

#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/rotation3.hpp"
#include "sleipnir/optimization/manifold/manifold.hpp"

// See docs/algorithms.md#Works_cited for citation definitions.

namespace slp {

/// Unit quaternions (w, x, y, z), which represent SO(3), stored as 4 × 1
/// vectors.
///
/// The retraction is the exponential map R_q(p) = q exp(p/2), which rotates q
/// by the rotation vector p in the body frame. log() is its inverse, the
/// logarithm map.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class SO3Manifold final : public Manifold<Scalar> {
 public:
  using typename Manifold<Scalar>::DenseVector;

  /// The type of decision variables and parameters on this manifold.
  using Point = Rotation3<Scalar>;

  /// The number of rows in a point's matrix.
  static constexpr int ROWS = 4;

  /// The number of columns in a point's matrix.
  static constexpr int COLS = 1;

  int tangent_size([[maybe_unused]] int rows,
                   [[maybe_unused]] int cols) const override {
    return 3;
  }

  void retraction([[maybe_unused]] int rows, [[maybe_unused]] int cols,
                  Eigen::Ref<const DenseVector> x, Scalar α,
                  Eigen::Ref<const DenseVector> p,
                  Eigen::Ref<DenseVector> result) const override {
    using std::cos;
    using std::sin;
    using std::sqrt;

    // R_q(αp) = q exp(αp/2)
    //
    // exp(φ) = [cos‖φ‖, sin‖φ‖ φ/‖φ‖]
    //
    // See equations (25) and (132) of [4].
    Eigen::Vector<Scalar, 3> φ = α / Scalar(2) * p;
    Scalar θ = φ.norm();

    // sin(θ)/θ = 1 − θ²/6 + θ⁴/120 − …, so the first two terms are exact to
    // machine precision when θ⁴/120 < ε
    Scalar sinc;
    if (θ < sqrt(sqrt(std::numeric_limits<Scalar>::epsilon()))) {
      sinc = Scalar(1) - θ * θ / Scalar(6);
    } else {
      sinc = sin(θ) / θ;
    }

    Eigen::Vector<Scalar, 4> r{cos(θ), sinc * φ[0], sinc * φ[1], sinc * φ[2]};
    // ‖qr‖ = ‖q‖‖r‖ = 1, so normalization only removes rounding error
    result = (left_product_matrix(x) * r).normalized();
  }

  void log([[maybe_unused]] int rows, [[maybe_unused]] int cols,
           Eigen::Ref<const DenseVector> x, Eigen::Ref<const DenseVector> y,
           Eigen::Ref<DenseVector> result) const override {
    using std::atan2;
    using std::sqrt;

    // R_q(p) = q exp(p/2) = y gives exp(p/2) = q⁻¹y = r, so p is r's rotation
    // vector. In the hemisphere r_w ≥ 0, with n = ‖r_u‖ and θ = atan2(n, r_w),
    //
    //   p = 2θ/n r_u
    //
    // which is the geodesic distance 2θ times the unit rotation axis.
    Eigen::Vector<Scalar, 4> q = x;
    q.template tail<3>() = -q.template tail<3>();
    Eigen::Vector<Scalar, 4> r = left_product_matrix(q) * y;
    if (r[0] < Scalar(0)) {
      r = -r;
    }

    // 2θ/n = 2 atan2(n, r_w)/n = 2/r_w (1 − n²/(3r_w²) + …), so the first two
    // terms are exact to machine precision when n⁴/(5r_w⁴) < ε
    Scalar n = r.template tail<3>().norm();
    Scalar k;
    if (n < r[0] * sqrt(sqrt(std::numeric_limits<Scalar>::epsilon()))) {
      k = Scalar(2) / r[0] * (Scalar(1) - n * n / (Scalar(3) * r[0] * r[0]));
    } else {
      k = Scalar(2) * atan2(n, r[0]) / n;
    }
    result = k * r.template tail<3>();
  }

  RealMatrix<Scalar> retraction_taylor(
      const RealMatrix<Scalar>& q, const RealVector<Scalar>& p) const override {
    // R_q(p) = q exp(p/2), where
    //
    //   exp(p/2) = (cos(‖p‖/2), sin(‖p‖/2) p/‖p‖)
    //            = (1 − ‖p‖²/8, p/2) + O(‖p‖³)
    //
    // in (w, x, y, z) order.
    return hamilton_product(q, Scalar(1) - p.squared_norm() / Scalar(8),
                            p[0] / Scalar(2), p[1] / Scalar(2),
                            p[2] / Scalar(2));
  }

  /// Returns the Hamilton product of q and the quaternion (w, x, y, z), with
  /// both in (w, x, y, z) order.
  ///
  /// @param q The left quaternion as a 4 × 1 matrix.
  /// @param w The right quaternion's w component.
  /// @param x The right quaternion's x component.
  /// @param y The right quaternion's y component.
  /// @param z The right quaternion's z component.
  /// @return The product as a 4 × 1 matrix.
  static RealMatrix<Scalar> hamilton_product(const RealMatrix<Scalar>& q,
                                             const Real<Scalar>& w,
                                             const Real<Scalar>& x,
                                             const Real<Scalar>& y,
                                             const Real<Scalar>& z) {
    const auto& q_w = q[0];
    const auto& q_x = q[1];
    const auto& q_y = q[2];
    const auto& q_z = q[3];

    return RealMatrix<Scalar>{{q_w * w - q_x * x - q_y * y - q_z * z},
                              {q_w * x + q_x * w + q_y * z - q_z * y},
                              {q_w * y - q_x * z + q_y * w + q_z * x},
                              {q_w * z + q_x * y - q_y * x + q_z * w}};
  }

 private:
  /// Returns the matrix L(q) such that qr = L(q)r for quaternions in
  /// (w, x, y, z) order.
  ///
  /// With q = (w, u) and r = (r_w, r_u), the Hamilton product is
  ///
  /// ```
  ///   qr = (wr_w − uᵀr_u, r_w u + wr_u + u × r_u)
  /// ```
  ///
  /// so with u = (x, y, z) and [u]ₓ the cross product matrix,
  ///
  /// ```
  ///   L(q) = [w     −uᵀ   ] = [w  −x  −y  −z]
  ///          [u  wI + [u]ₓ]   [x   w  −z   y]
  ///                           [y   z   w  −x]
  ///                           [z  −y   x   w]
  /// ```
  static Eigen::Matrix<Scalar, 4, 4> left_product_matrix(
      Eigen::Ref<const DenseVector> q) {
    Scalar w = q[0];
    Scalar x = q[1];
    Scalar y = q[2];
    Scalar z = q[3];

    return Eigen::Matrix<Scalar, 4, 4>{
        {w, -x, -y, -z}, {x, w, -z, y}, {y, z, w, -x}, {z, -y, x, w}};
  }
};

}  // namespace slp
