// Copyright (c) Sleipnir contributors

#pragma once

#include <chrono>
#include <cmath>
#include <limits>

#include <Eigen/Core>
#include <Eigen/LU>  // IWYU pragma: keep
#include <sleipnir/autodiff/jacobian.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/slice.hpp>

/// Performs three-stage Radau IIA integration of dx/dt = f(x, u) for dt.
///
/// @param f The function to integrate. It must take two arguments x and u.
/// @param x The initial value of x.
/// @param u The value u held constant over the integration period.
/// @param dt The time over which to integrate.
template <typename Scalar, typename F>
Eigen::VectorX<Scalar> radau_iia(F&& f, const Eigen::VectorX<Scalar>& x,
                                 const Eigen::VectorX<Scalar>& u,
                                 std::chrono::duration<Scalar> dt) {
  using std::sqrt;

  const int n = x.rows();
  const auto h = dt.count();
  const Scalar s6 = sqrt(Scalar(6));

  // Butcher tableau coefficients from
  // https://en.wikipedia.org/wiki/List_of_Runge–Kutta_methods#Radau_IIA_methods
  const Eigen::Matrix3<Scalar> A{
      {(Scalar(88) - Scalar(7) * s6) / Scalar(360),
       (Scalar(296) - Scalar(169) * s6) / Scalar(1800),
       (Scalar(-2) + Scalar(3) * s6) / Scalar(225)},
      {(Scalar(296) + Scalar(169) * s6) / Scalar(1800),
       (Scalar(88) + Scalar(7) * s6) / Scalar(360),
       (Scalar(-2) - Scalar(3) * s6) / Scalar(225)},
      {(Scalar(16) - s6) / Scalar(36), (Scalar(16) + s6) / Scalar(36),
       Scalar(1) / Scalar(9)}};

  // Solve the stage equations Yᵢ = x + h Σⱼ aᵢⱼ f(Yⱼ) with Newton's method
  slp::RealVector<Scalar> Y{3 * n};
  Y.set_value(x.replicate(3, 1));

  slp::RealVector<Scalar> r{3 * n};
  for (int i = 0; i < 3; ++i) {
    slp::RealVector<Scalar> r_i = Y[slp::range(n * i, n * (i + 1))] - x;
    for (int j = 0; j < 3; ++j) {
      r_i -= h * A(i, j) * f(Y[slp::range(n * j, n * (j + 1))], u);
    }
    r[slp::range(n * i, n * (i + 1))] = r_i;
  }

  slp::Jacobian J{r, Y};

  for (int iter = 0; iter < 50; ++iter) {
    Eigen::VectorX<Scalar> r_value = r.value();
    if (r_value.template lpNorm<Eigen::Infinity>() <
        std::numeric_limits<Scalar>::epsilon() * Scalar(100)) {
      break;
    }

    Eigen::MatrixX<Scalar> J_value = J.value().toDense();
    Y.set_value(Y.value() - J_value.lu().solve(r_value));
  }

  return Y[slp::last(n)].value();
}
