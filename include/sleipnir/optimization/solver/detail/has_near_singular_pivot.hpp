// Copyright (c) Sleipnir contributors

#pragma once

#include <cmath>

#include <Eigen/Core>

namespace slp::detail {

/// Returns whether an LDLT factorization's block diagonal D has a 1x1 or 2x2
/// pivot with an eigenvalue whose magnitude is at most a threshold.
///
/// A NaN eigenvalue counts as near-singular.
///
/// @tparam DerivedD Eigen vector type of D's diagonal.
/// @tparam DerivedDSub Eigen vector type of D's subdiagonal.
/// @param[in] D D's diagonal.
/// @param[in] D_sub D's subdiagonal.
/// @param[in] threshold The threshold.
/// @return Whether D has a near-singular pivot.
template <typename DerivedD, typename DerivedDSub>
bool has_near_singular_pivot(const Eigen::MatrixBase<DerivedD>& D,
                             const Eigen::MatrixBase<DerivedDSub>& D_sub,
                             typename DerivedD::Scalar threshold) {
  using Scalar = typename DerivedD::Scalar;
  using std::abs;
  using std::hypot;

  auto is_near_zero = [&](Scalar λ) { return !(abs(λ) > threshold); };

  // Check each of D's 1x1 and 2x2 pivots for near-singularity
  for (int k = 0; k < D.size(); ++k) {
    if (D_sub[k] != Scalar(0)) {
      // The eigenvalues of the 2x2 block [a  b; b  c] are the roots of its
      // characteristic polynomial.
      //
      //   det([a − λ  b; b  c − λ]) = (a − λ)(c − λ) − b²
      //                             = λ² − (a + c)λ + (ac − b²)
      //
      //   λ = (a + c)/2 ± r where r = √(((a − c)/2)² + b²)
      //
      // Let λ₁ be the root farther from zero, so only the other root λ₂ needs
      // checking. λ₁'s two terms have the same sign, so it has no cancellation.
      // The two terms of λ₂ have opposite signs, so λ₂ loses accuracy if
      // |a| >> |c|. Instead, compute λ₂ from λ₁ and the product of the roots.
      //
      //   λ₁λ₂ = ((a + c)/2 + r)((a + c)/2 − r)
      //   λ₂ = (a/λ₁)c − (b/λ₁)b
      const Scalar a = D[k];
      const Scalar b = D_sub[k];
      const Scalar c = D[k + 1];
      const Scalar mid = (a + c) / Scalar(2);
      const Scalar r = hypot((a - c) / Scalar(2), abs(b));
      const Scalar λ = mid >= Scalar(0) ? mid + r : mid - r;
      if (is_near_zero((a / λ) * c - (b / λ) * b)) {
        return true;
      }
      ++k;
    } else if (is_near_zero(D[k])) {
      return true;
    }
  }

  return false;
}

}  // namespace slp::detail
