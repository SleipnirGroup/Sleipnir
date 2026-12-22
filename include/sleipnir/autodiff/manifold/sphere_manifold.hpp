// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>
#include <limits>

#include <Eigen/Core>

#include "sleipnir/autodiff/manifold/detail/sphere_tangent_basis.hpp"
#include "sleipnir/autodiff/manifold/manifold.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/slice.hpp"
#include "sleipnir/util/assert.hpp"

// See docs/algorithms.md#Works_cited for citation definitions.

namespace slp {

/// The unit sphere Sⁿ⁻¹ in ℝⁿ, with points stored as n × 1 vectors.
///
/// The retraction is the exponential map Rₓ(p) = cos‖p‖ x + sin‖p‖ Bp/‖p‖,
/// where B = tangent_basis(x), which moves x along a great circle by the angle
/// ‖p‖. log() is its inverse, the logarithm map.
///
/// @tparam Scalar Scalar type.
template <typename Scalar>
class SphereManifold final : public Manifold<Scalar> {
 public:
  using typename Manifold<Scalar>::DenseVector;

  using typename Manifold<Scalar>::DenseMatrix;

  /// Constructs a unit sphere whose variables have an initial value of
  /// e₁ = [1, 0, …, 0]ᵀ.
  ///
  /// @param rows The dimension n of the space the sphere is in.
  /// @pre rows ≥ 2.
  explicit SphereManifold(int rows)
      : Manifold<Scalar>{DenseVector::Unit(rows, 0), rows - 1} {}

  DenseMatrix projection(Eigen::Ref<const DenseMatrix> M) const override {
    Scalar norm = M.norm();
    slp_assert(norm > Scalar(0));
    return M / norm;
  }

  DenseMatrix retraction(Eigen::Ref<const DenseMatrix> x, Scalar α,
                         Eigen::Ref<const DenseVector> p) const override {
    using std::cos;
    using std::sin;
    using std::sqrt;

    // Rₓ(αp) = cos‖αp‖ x + sin‖αp‖ Bαp/‖αp‖
    //
    // x and Bαp/‖αp‖ are orthonormal, so this moves along the great circle
    // through x in the direction Bαp by the angle ‖αp‖.
    Scalar θ = α * p.norm();

    // sin(θ)/θ = 1 − θ²/6 + θ⁴/120 − …, so the first two terms are exact to
    // machine precision when θ⁴/120 < ε
    Scalar sinc;
    if (θ < sqrt(sqrt(std::numeric_limits<Scalar>::epsilon()))) {
      sinc = Scalar(1) - θ * θ / Scalar(6);
    } else {
      sinc = sin(θ) / θ;
    }

    // The result has unit norm, so normalization only removes rounding error
    return (cos(θ) * x + α * sinc * (tangent_basis(x.col(0)) * p)).normalized();
  }

  DenseVector log(Eigen::Ref<const DenseMatrix> x,
                  Eigen::Ref<const DenseMatrix> y) const override {
    using std::atan2;
    using std::sqrt;

    // With c = xᵀy and n = ‖Bᵀy‖, unit y = cx + BBᵀy, so the geodesic from x to
    // y has length θ = atan2(n, c) and leaves x along BBᵀy/n. Rₓ(p) moves along
    // that geodesic by the angle ‖p‖ when
    //
    //   p = θ/n Bᵀy
    Scalar c = x.col(0).dot(y.col(0));
    DenseVector Bᵀy = tangent_basis(x.col(0)).transpose() * y;
    Scalar n = Bᵀy.norm();

    // θ/n = atan2(n, c)/n = 1/c (1 − n²/(3c²) + …), so the first two terms are
    // exact to machine precision when n⁴/(5c⁴) < ε
    Scalar k;
    if (n < c * sqrt(sqrt(std::numeric_limits<Scalar>::epsilon()))) {
      k = (Scalar(1) - n * n / (Scalar(3) * c * c)) / c;
    } else {
      k = atan2(n, c) / n;
    }
    return k * Bᵀy;
  }

  RealMatrix<Scalar> retraction_taylor(
      const RealMatrix<Scalar>& x, const RealVector<Scalar>& p) const override {
    // cos‖p‖ = 1 − ‖p‖²/2 + O(‖p‖⁴) and sin‖p‖/‖p‖ = 1 + O(‖p‖²), so
    //
    //   Rₓ(p) = x + Bp − x‖p‖²/2 + O(‖p‖³)
    //
    // B is tangent_basis(x) as an expression of x; see there for the
    // derivation. With d = rows, v = x + sign(x₀)e₀, and sign(0) = 1,
    //
    //   B = I[:, 1:d] − v v[1:d]ᵀ/(1 + |x₀|)
    int rows = x.rows();
    RealVector<Scalar> v = x;
    v[0] += if_else(x[0] >= Scalar(0), Real<Scalar>{Scalar(1)},
                    Real<Scalar>{Scalar(-1)});
    RealMatrix<Scalar> B =
        -v * v[slp::from(1), 0].T() / (Scalar(1) + abs(x[0]));
    for (int i = 0; i < rows - 1; ++i) {
      B[i + 1, i] += Scalar(1);
    }

    return x + B * p - x * (p.squared_norm() / Scalar(2));
  }

  /// Returns an orthonormal basis B for the tangent space of the unit sphere at
  /// x.
  ///
  /// The tangent coordinates p of Rₓ(p) are coordinates in this basis.
  ///
  /// @param x The point on the unit sphere.
  /// @return The basis as the columns of a d × (d − 1) matrix.
  static DenseMatrix tangent_basis(Eigen::Ref<const DenseVector> x) {
    return detail::sphere_tangent_basis<Scalar>(x);
  }
};

}  // namespace slp
