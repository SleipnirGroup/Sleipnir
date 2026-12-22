// Copyright (c) Sleipnir contributors

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>

#include "sleipnir/autodiff/real.hpp"

// The exponential and logarithm maps of rotations and poses use functions of an
// angle θ, like sin θ/θ, that are 0/0 at θ = 0 and whose derivatives through
// √(θ²) are infinite there. These evaluate them as power series in s = θ² for
// s < 1 and in closed form otherwise, so their values and derivatives are
// accurate everywhere. With 11 terms, each series' truncation error is below ε
// for s < 1.

namespace slp::detail {

/// Number of series terms.
inline constexpr size_t trig_series_terms = 11;

/// Returns Σₖ cₖxᵏ for x² < 1 and closed_form(x) otherwise.
///
/// @param x The argument.
/// @param coeffs The series coefficients cₖ.
/// @param closed_form The closed form as a function of x.
/// @return The function's value.
template <typename Scalar, size_t N, typename ClosedForm>
Real<Scalar> power_series_or_closed_form(const Real<Scalar>& x,
                                         const std::array<Scalar, N>& coeffs,
                                         ClosedForm&& closed_form) {
  // Both branches are evaluated, and an unselected branch's infinite partial
  // derivatives would turn its zero adjoint into NaN, so each branch gets a
  // safe constant input when it's not selected
  const Real one{Scalar(1)};
  Real<Scalar> x_sq = x * x;
  auto select = [&](const Real<Scalar>& series_value,
                    const Real<Scalar>& closed_form_value) {
    return if_else(x_sq < one, series_value, closed_form_value);
  };

  Real<Scalar> series_x = select(x, Real{Scalar(0)});
  Real series{coeffs.back()};
  for (int k = static_cast<int>(N) - 2; k >= 0; --k) {
    series = coeffs[k] + series_x * series;
  }

  return select(series, std::forward<ClosedForm>(closed_form)(select(one, x)));
}

/// Returns Σₖ cₖsᵏ for s < 1 and closed_form(√s) otherwise.
///
/// @param s The argument s = θ².
/// @param coeffs The series coefficients cₖ.
/// @param closed_form The closed form as a function of θ.
/// @return The function's value.
template <typename Scalar, typename ClosedForm>
Real<Scalar> series_or_closed_form(
    const Real<Scalar>& s, const std::array<Scalar, trig_series_terms>& coeffs,
    ClosedForm&& closed_form) {
  return power_series_or_closed_form(
      s, coeffs, [&](const Real<Scalar>& closed_s) {
        return std::forward<ClosedForm>(closed_form)(sqrt(closed_s));
      });
}

/// Returns the coefficients (−1)ᵏ/(2k + m)!.
///
/// @param m The factorial's offset.
/// @return The coefficients.
template <typename Scalar>
consteval std::array<Scalar, trig_series_terms> alternating_factorial_coeffs(
    int m) {
  std::array<Scalar, trig_series_terms> coeffs;
  Scalar factorial(1);
  for (int i = 2; i <= m; ++i) {
    factorial *= Scalar(i);
  }
  for (int k = 0; k < static_cast<int>(trig_series_terms); ++k) {
    coeffs[k] = Scalar(k % 2 == 0 ? 1 : -1) / factorial;
    factorial *= Scalar(2 * k + m + 1) * Scalar(2 * k + m + 2);
  }
  return coeffs;
}

/// Returns the coefficients (−1)ᵏB₂ₖ/(2k)! of (θ/2) cot(θ/2), where B₂ₖ are the
/// Bernoulli numbers.
///
/// @return The coefficients for k = 0, 1, …, 11.
template <typename Scalar>
consteval std::array<Scalar, trig_series_terms + 1> half_cot_coeffs() {
  constexpr std::array<std::pair<double, double>, trig_series_terms + 1>
      bernoulli{{{1, 1},
                 {1, 6},
                 {-1, 30},
                 {1, 42},
                 {-1, 30},
                 {5, 66},
                 {-691, 2730},
                 {7, 6},
                 {-3617, 510},
                 {43867, 798},
                 {-174611, 330},
                 {854513, 138}}};

  std::array<Scalar, trig_series_terms + 1> coeffs;
  Scalar factorial(1);
  for (int k = 0; k < static_cast<int>(trig_series_terms) + 1; ++k) {
    if (k > 0) {
      factorial *= Scalar(2 * k - 1) * Scalar(2 * k);
    }
    coeffs[k] = Scalar(k % 2 == 0 ? 1 : -1) * Scalar(bernoulli[k].first) /
                Scalar(bernoulli[k].second) / factorial;
  }
  return coeffs;
}

/// Returns cos θ.
///
/// @param s θ².
/// @return cos θ.
template <typename Scalar>
Real<Scalar> cos_of_sqrt(const Real<Scalar>& s) {
  static constexpr auto coeffs = alternating_factorial_coeffs<Scalar>(0);
  return series_or_closed_form(s, coeffs,
                               [](const Real<Scalar>& θ) { return cos(θ); });
}

/// Returns sin θ/θ.
///
/// @param s θ².
/// @return sin θ/θ.
template <typename Scalar>
Real<Scalar> sin_over_theta(const Real<Scalar>& s) {
  static constexpr auto coeffs = alternating_factorial_coeffs<Scalar>(1);
  return series_or_closed_form(
      s, coeffs, [](const Real<Scalar>& θ) { return sin(θ) / θ; });
}

/// Returns (1 − cos θ)/θ².
///
/// @param s θ².
/// @return (1 − cos θ)/θ².
template <typename Scalar>
Real<Scalar> one_minus_cos_over_theta_sq(const Real<Scalar>& s) {
  static constexpr auto coeffs = alternating_factorial_coeffs<Scalar>(2);
  return series_or_closed_form(s, coeffs, [](const Real<Scalar>& θ) {
    return (Scalar(1) - cos(θ)) / (θ * θ);
  });
}

/// Returns (θ − sin θ)/θ³.
///
/// @param s θ².
/// @return (θ − sin θ)/θ³.
template <typename Scalar>
Real<Scalar> theta_minus_sin_over_theta_cubed(const Real<Scalar>& s) {
  static constexpr auto coeffs = alternating_factorial_coeffs<Scalar>(3);
  return series_or_closed_form(s, coeffs, [](const Real<Scalar>& θ) {
    return (θ - sin(θ)) / (θ * θ * θ);
  });
}

/// Returns (θ/2) cot(θ/2) = θ sin θ/(2(1 − cos θ)) for |θ| < 2π.
///
/// @param s θ².
/// @return (θ/2) cot(θ/2).
template <typename Scalar>
Real<Scalar> half_theta_cot_half_theta(const Real<Scalar>& s) {
  static constexpr auto coeffs = [] {
    auto all = half_cot_coeffs<Scalar>();
    std::array<Scalar, trig_series_terms> result;
    std::copy(all.begin(), all.end() - 1, result.begin());
    return result;
  }();
  return series_or_closed_form(s, coeffs, [](const Real<Scalar>& θ) {
    return θ * sin(θ) / (Scalar(2) * (Scalar(1) - cos(θ)));
  });
}

/// Returns (1 − (θ/2) cot(θ/2))/θ² for |θ| < 2π.
///
/// @param s θ².
/// @return (1 − (θ/2) cot(θ/2))/θ².
template <typename Scalar>
Real<Scalar> one_minus_half_theta_cot_half_theta_over_theta_sq(
    const Real<Scalar>& s) {
  // The series is (1 − Σₖ cₖsᵏ)/s = −Σₖ cₖ₊₁sᵏ
  static constexpr auto coeffs = [] {
    auto all = half_cot_coeffs<Scalar>();
    std::array<Scalar, trig_series_terms> result;
    for (size_t k = 0; k < trig_series_terms; ++k) {
      result[k] = -all[k + 1];
    }
    return result;
  }();
  return series_or_closed_form(s, coeffs, [](const Real<Scalar>& θ) {
    return (Scalar(1) - θ * sin(θ) / (Scalar(2) * (Scalar(1) - cos(θ)))) /
           (θ * θ);
  });
}

/// Returns the coefficients 1/(n + 1)! of (eˣ − 1)/x's power series.
///
/// With 20 terms, the series' truncation error is below ε for |x|² < 1.
///
/// @return The coefficients.
template <typename Scalar>
consteval std::array<Scalar, 20> expm1_over_x_coeffs() {
  std::array<Scalar, 20> coeffs;
  Scalar factorial(1);
  for (size_t n = 0; n < coeffs.size(); ++n) {
    factorial *= Scalar(n + 1);
    coeffs[n] = Scalar(1) / factorial;
  }
  return coeffs;
}

/// Returns (eˣ − 1)/x.
///
/// It's a power series in x for x² < 1 and the closed form otherwise.
///
/// @param x The argument.
/// @return (eˣ − 1)/x.
template <typename Scalar>
Real<Scalar> expm1_over_x(const Real<Scalar>& x) {
  static constexpr auto coeffs = expm1_over_x_coeffs<Scalar>();
  return power_series_or_closed_form(
      x, coeffs, [](const Real<Scalar>& closed_x) {
        return (exp(closed_x) - Scalar(1)) / closed_x;
      });
}

/// Returns (eᶻ − 1)/z for complex z = a + ib as its real and imaginary parts.
///
/// It's a power series in z for |z|² < 1 and the closed form otherwise.
///
/// @param a The argument's real part.
/// @param b The argument's imaginary part.
/// @return The real and imaginary parts of (eᶻ − 1)/z.
template <typename Scalar>
std::pair<Real<Scalar>, Real<Scalar>> expm1_over_x(const Real<Scalar>& a,
                                                   const Real<Scalar>& b) {
  static constexpr auto coeffs = expm1_over_x_coeffs<Scalar>();

  // Both branches are evaluated, and an unselected branch's infinite partial
  // derivatives would turn its zero adjoint into NaN, so each branch gets a
  // safe constant input when it's not selected
  const Real one{Scalar(1)};
  const Real zero{Scalar(0)};
  Real<Scalar> z_sq = a * a + b * b;
  auto select = [&](const Real<Scalar>& series_value,
                    const Real<Scalar>& closed_form_value) {
    return if_else(z_sq < one, series_value, closed_form_value);
  };

  // Horner's method with complex multiplication
  Real<Scalar> series_a = select(a, zero);
  Real<Scalar> series_b = select(b, zero);
  Real series_re{coeffs.back()};
  Real<Scalar> series_im = zero;
  for (int k = static_cast<int>(coeffs.size()) - 2; k >= 0; --k) {
    Real<Scalar> re = coeffs[k] + series_a * series_re - series_b * series_im;
    series_im = series_a * series_im + series_b * series_re;
    series_re = std::move(re);
  }

  // (eᶻ − 1)/z = (c + id)(a − ib)/|z|² with c + id = eᶻ − 1
  Real<Scalar> closed_a = select(one, a);
  Real<Scalar> closed_b = select(zero, b);
  Real<Scalar> exp_a = exp(closed_a);
  Real<Scalar> c = exp_a * cos(closed_b) - Scalar(1);
  Real<Scalar> d = exp_a * sin(closed_b);
  Real<Scalar> closed_z_sq = closed_a * closed_a + closed_b * closed_b;

  return {select(series_re, (c * closed_a + d * closed_b) / closed_z_sq),
          select(series_im, (d * closed_a - c * closed_b) / closed_z_sq)};
}

}  // namespace slp::detail
