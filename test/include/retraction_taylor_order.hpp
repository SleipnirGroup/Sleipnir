// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/optimization/manifold/manifold.hpp>

/// Returns the order of the error between a manifold's retraction and its
/// retraction_taylor() at a point.
///
/// The error e(h) = ‖Rₓ(hd) − T(hd)‖_∞ between the retraction Rₓ and its
/// Taylor polynomial T along a tangent direction d is O(h³) when T matches Rₓ
/// to second order, so halving h divides it by about 2³. The order along d is
/// log₂(e(h)/e(h/2)), which is about 3 when T is correct and at most about 2
/// when it isn't.
///
/// The second-order terms of Rₓ and T are quadratic forms in d, and the
/// directions eᵢ and eᵢ + eⱼ determine a quadratic form, so this returns the
/// minimum order over those directions.
///
/// @tparam Scalar Scalar type.
/// @param manifold The manifold.
/// @param x The point, as a rows × cols matrix.
/// @param h The larger of the two step lengths.
/// @return The minimum order of the error.
template <typename Scalar>
Scalar retraction_taylor_order(const slp::Manifold<Scalar>& manifold,
                               const Eigen::MatrixX<Scalar>& x,
                               Scalar h = Scalar(0.1)) {
  using RowMajorMatrix =
      Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

  // retraction() takes entries in row-major order
  const int rows = x.rows();
  const int cols = x.cols();
  const RowMajorMatrix x_row_major = x;
  const Eigen::VectorX<Scalar> x_entries =
      Eigen::Map<const Eigen::VectorX<Scalar>>{x_row_major.data(), rows * cols};

  auto error = [&](const Eigen::VectorX<Scalar>& p) {
    Eigen::VectorX<Scalar> retracted{rows * cols};
    manifold.retraction(rows, cols, x_entries, Scalar(1), p, retracted);

    const RowMajorMatrix taylor =
        manifold
            .retraction_taylor(slp::RealMatrix<Scalar>{x},
                               slp::RealVector<Scalar>{p})
            .value();

    return (retracted - Eigen::Map<const Eigen::VectorX<Scalar>>{taylor.data(),
                                                                 rows * cols})
        .template lpNorm<Eigen::Infinity>();
  };

  using std::log2;
  using std::min;

  const int n = manifold.tangent_size(rows, cols);
  Scalar order = std::numeric_limits<Scalar>::infinity();
  for (int i = 0; i < n; ++i) {
    for (int j = i; j < n; ++j) {
      Eigen::VectorX<Scalar> d = Eigen::VectorX<Scalar>::Unit(n, i);
      if (j != i) {
        d[j] = Scalar(1);
      }
      order = min(order, log2(error(h * d) / error(h / Scalar(2) * d)));
    }
  }

  return order;
}
