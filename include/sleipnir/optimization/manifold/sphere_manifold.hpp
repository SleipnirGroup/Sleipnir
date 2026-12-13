// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>
#include <limits>

#include <Eigen/Core>

#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/slice.hpp"
#include "sleipnir/autodiff/unit_vector.hpp"
#include "sleipnir/optimization/manifold/manifold.hpp"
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

  /// Type alias for dense matrix.
  using DenseMatrix = Eigen::MatrixX<Scalar>;

  /// The type of decision variables and parameters on this manifold.
  using Point = UnitVector<Scalar>;

  /// The number of columns in a point's matrix.
  static constexpr int COLS = 1;

  int tangent_size(int rows, [[maybe_unused]] int cols) const override {
    slp_assert(rows >= 2 && cols == COLS);
    return rows - 1;
  }

  void retraction([[maybe_unused]] int rows, [[maybe_unused]] int cols,
                  Eigen::Ref<const DenseVector> x, Scalar α,
                  Eigen::Ref<const DenseVector> p,
                  Eigen::Ref<DenseVector> result) const override {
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
    result = (cos(θ) * x + α * sinc * (tangent_basis(x) * p)).normalized();
  }

  void log([[maybe_unused]] int rows, [[maybe_unused]] int cols,
           Eigen::Ref<const DenseVector> x, Eigen::Ref<const DenseVector> y,
           Eigen::Ref<DenseVector> result) const override {
    using std::atan2;
    using std::sqrt;

    // With c = xᵀy and n = ‖Bᵀy‖, unit y = cx + BBᵀy, so the geodesic from x to
    // y has length θ = atan2(n, c) and leaves x along BBᵀy/n. Rₓ(p) moves along
    // that geodesic by the angle ‖p‖ when
    //
    //   p = θ/n Bᵀy
    Scalar c = x.dot(y);
    DenseVector Bᵀy = tangent_basis(x).transpose() * y;
    Scalar n = Bᵀy.norm();

    // θ/n = atan2(n, c)/n = 1/c (1 − n²/(3c²) + …), so the first two terms are
    // exact to machine precision when n⁴/(5c⁴) < ε
    Scalar k;
    if (n < c * sqrt(sqrt(std::numeric_limits<Scalar>::epsilon()))) {
      k = (Scalar(1) - n * n / (Scalar(3) * c * c)) / c;
    } else {
      k = atan2(n, c) / n;
    }
    result = k * Bᵀy;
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
    DenseVector v = x;
    v[0] += sign;

    // B = P[:, 1:d] = I[:, 1:d] − v v[1:d]ᵀ/(1 + |x₀|)
    DenseMatrix B =
        -v * v.segment(1, d - 1).transpose() / (Scalar(1) + abs(x[0]));
    B.bottomRows(d - 1).diagonal().array() += Scalar(1);
    return B;
  }
};

}  // namespace slp
