// Copyright (c) Sleipnir contributors

#pragma once

#include <type_traits>

#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/util/assert.hpp"

namespace slp {

/// Returns the Cauchy loss of a squared residual, c² log(1 + r²/c²).
///
/// The loss is r² for r ≪ c, and residuals much larger than c barely affect
/// the solution. The loss isn't convex in r for r > c.
///
/// @htmlinclude robust-loss.svg
///
/// @tparam Scalar Scalar type.
/// @param r_sq The squared residual r², such as a vector residual's squared
///     norm.
/// @param c The scale.
/// @pre c > 0.
/// @return The loss.
template <typename Scalar>
Real<Scalar> cauchy_loss(const Real<Scalar>& r_sq,
                         std::type_identity_t<Scalar> c) {
  slp_assert(c > Scalar(0));
  return c * c * log(Scalar(1) + r_sq / (c * c));
}

/// Returns the Geman–McClure loss of a squared residual, c²r²/(c² + r²).
///
/// The loss is r² for r ≪ c, and residuals much larger than c have almost no
/// effect on the solution. The loss isn't convex in r for r > c/√3.
///
/// @htmlinclude robust-loss.svg
///
/// @tparam Scalar Scalar type.
/// @param r_sq The squared residual r², such as a vector residual's squared
///     norm.
/// @param c The scale.
/// @pre c > 0.
/// @return The loss.
template <typename Scalar>
Real<Scalar> geman_mcclure_loss(const Real<Scalar>& r_sq,
                                std::type_identity_t<Scalar> c) {
  slp_assert(c > Scalar(0));
  return c * c * r_sq / (c * c + r_sq);
}

/// Returns the pseudo-Huber loss of a squared residual,
/// 2δ²(√(1 + r²/δ²) − 1).
///
/// The loss is r² for r ≪ δ, and a large residual's pull on the solution, the
/// loss's derivative with respect to r, approaches 2δ. The loss is convex in r.
///
/// @htmlinclude robust-loss.svg
///
/// @tparam Scalar Scalar type.
/// @param r_sq The squared residual r², such as a vector residual's squared
///     norm.
/// @param δ The scale.
/// @pre δ > 0.
/// @return The loss.
template <typename Scalar>
Real<Scalar> pseudo_huber_loss(const Real<Scalar>& r_sq,
                               std::type_identity_t<Scalar> δ) {
  slp_assert(δ > Scalar(0));
  return Scalar(2) * δ * δ * (sqrt(Scalar(1) + r_sq / (δ * δ)) - Scalar(1));
}

}  // namespace slp
