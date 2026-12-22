// Copyright (c) Sleipnir contributors

#pragma once

namespace slp::detail {

/// Returns the square root of a number at compile time.
///
/// @tparam Scalar Scalar type.
/// @param x Number in (0, 1].
/// @return The square root of x, within one ulp of the correctly rounded
///     square root.
/// @throws const char* if x is out of range, which fails compilation.
template <typename Scalar>
consteval Scalar consteval_sqrt(Scalar x) {
  // TODO: Replace with constexpr std::sqrt() from C++26

  if (!(x > Scalar(0) && x <= Scalar(1))) {
    throw "consteval_sqrt() requires 0 < x ≤ 1";
  }

  // Start at 1 ≥ √x so Newton steps decrease monotonically
  Scalar y_k(1);

  // Take Newton steps until rounding stops them from decreasing yₖ
  while (true) {
    // √x is the positive root of f(y) = y² − x, so Newton's method gives
    //
    //   yₖ₊₁ = yₖ − f(yₖ)/f'(yₖ)
    //   yₖ₊₁ = yₖ − (yₖ² − x)/(2yₖ)
    //   yₖ₊₁ = yₖ − yₖ/2 + x/(2yₖ)
    //   yₖ₊₁ = yₖ/2 + x/(2yₖ)
    //   yₖ₊₁ = (yₖ + x/yₖ)/2
    Scalar y_k1 = (y_k + x / y_k) / Scalar(2);
    if (!(y_k1 < y_k)) {
      return y_k;
    }
    y_k = y_k1;
  }
}

/// Returns x raised to the power p at compile time.
///
/// @tparam Scalar Scalar type.
/// @param x Base in (0, 1].
/// @param p Exponent in [0, 1) with at most 3 binary digits (e.g., 0.75 or
///     0.625).
/// @return x raised to the power p, within a few ulps of the correctly rounded
///     power.
/// @throws const char* if x or p is out of range, which fails compilation.
template <typename Scalar>
consteval Scalar consteval_pow(Scalar x, Scalar p) {
  // TODO: Replace with constexpr std::pow() from C++26

  // p has at most 3 binary digits if and only if p·2³ is an integer
  if (!(p >= Scalar(0) && p < Scalar(1)) ||
      Scalar(static_cast<int>(p * Scalar(8))) != p * Scalar(8)) {
    throw "consteval_pow() requires p in [0, 1) with at most 3 binary digits";
  }

  // Writing p in binary as 0.b₁b₂b₃ gives
  //
  //   p = b₁/2 + b₂/4 + b₃/8
  //   x^p = x^(b₁/2) x^(b₂/4) x^(b₃/8)
  //
  // so x^p is the product of the roots x^(1/2ⁱ) whose digit bᵢ is 1. For
  // example, 0.625 = 0.101₂, so x^0.625 = x^(1/2) x^(1/8).
  Scalar result(1);

  // Each iteration handles one binary digit, from most to least significant
  while (p > Scalar(0)) {
    // Take the next root, so x now holds the original x^(1/2ⁱ)
    x = consteval_sqrt(x);

    // Shift bᵢ into p's ones place
    p *= Scalar(2);

    // If bᵢ is 1, multiply in x^(1/2ⁱ) and clear the digit
    if (p >= Scalar(1)) {
      result *= x;
      p -= Scalar(1);
    }
  }

  return result;
}

}  // namespace slp::detail
