// Copyright (c) Sleipnir contributors

#pragma once

#include <type_traits>
#include <utility>

#include "sleipnir/autodiff/detail/sleipnir_base.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/matrix_fwd.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/slice.hpp"
#include "sleipnir/autodiff/submatrix.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/concepts.hpp"

namespace slp {

template <typename Scalar>
class Similarity2;

/// A 2D similarity twist of autodiff expressions.
///
/// A similarity twist is a velocity and log-scale rate, or the change in
/// similarity transform from moving at constant rates for some time. It has a
/// linear part (dx, dy), an angular part dθ, and a log-scale part dσ.
///
/// exp() treats the similarity twist as a change in similarity transform with
/// dθ in radians. It returns the similarity transform reached by moving along
/// the twist from the identity. Similarity2::log() is its inverse.
///
/// `similarity * twist.exp()` applies the twist intrinsically, in the
/// transform's own frame. `twist.exp() * similarity` applies it extrinsically,
/// in the world frame.
///
/// To integrate a constant velocity and log-scale rate, with the angular part
/// in rad/s, multiply them by a duration first:
/// `similarity * (velocity * dt).exp()`.
///
/// @tparam Scalar_ Scalar type.
template <typename Scalar_>
class SimilarityTwist2 : public detail::SleipnirBase {
 public:
  /// Scalar type alias.
  using Scalar = Scalar_;

  /// Constructs a similarity twist from its linear, angular, and log-scale
  /// parts.
  ///
  /// @param linear The linear part (dx, dy).
  /// @param angular The angular part dθ.
  /// @param log_scale The log-scale part dσ.
  /// @pre linear is 2x1.
  SimilarityTwist2(RealVector<Scalar> linear, Real<Scalar> angular,
                   Real<Scalar> log_scale)
      : m_linear{std::move(linear)},
        m_angular{std::move(angular)},
        m_log_scale{std::move(log_scale)} {
    slp_assert(m_linear.rows() == 2);
  }

  /// Returns the linear part (dx, dy).
  ///
  /// @return The linear part.
  Submatrix<RealVector<Scalar>, Dynamic, 1> linear() {
    return m_linear[slp::all];
  }

  /// Returns the linear part (dx, dy).
  ///
  /// @return The linear part.
  const RealVector<Scalar>& linear() const { return m_linear; }

  /// Returns the angular part dθ.
  ///
  /// @return The angular part.
  Real<Scalar>& angular() { return m_angular; }

  /// Returns the angular part dθ.
  ///
  /// @return The angular part.
  const Real<Scalar>& angular() const { return m_angular; }

  /// Returns the log-scale part dσ.
  ///
  /// @return The log-scale part.
  Real<Scalar>& log_scale() { return m_log_scale; }

  /// Returns the log-scale part dσ.
  ///
  /// @return The log-scale part.
  const Real<Scalar>& log_scale() const { return m_log_scale; }

  /// Returns the similarity transform reached by moving along this twist from
  /// the identity.
  ///
  /// This is the exponential map of Sim(2). Its value and derivatives are
  /// accurate for all twists, including those with zero angular or log-scale
  /// parts.
  ///
  /// @return The similarity transform.
  Similarity2<Scalar> exp() const;

 private:
  RealVector<Scalar> m_linear;
  Real<Scalar> m_angular;
  Real<Scalar> m_log_scale;
};

// @cond Suppress Doxygen
template <RealMatrixLike Linear>
SimilarityTwist2(const Linear&, Real<typename Linear::Scalar>,
                 Real<typename Linear::Scalar>)
    -> SimilarityTwist2<typename Linear::Scalar>;
// @endcond

/// Scales a similarity twist.
///
/// @param lhs The similarity twist.
/// @param rhs The factor.
/// @return The scaled similarity twist.
template <typename Scalar>
SimilarityTwist2<Scalar> operator*(
    const SimilarityTwist2<Scalar>& lhs,
    const std::type_identity_t<Real<Scalar>>& rhs) {
  return SimilarityTwist2{lhs.linear() * rhs, lhs.angular() * rhs,
                          lhs.log_scale() * rhs};
}

/// Scales a similarity twist.
///
/// @param lhs The factor.
/// @param rhs The similarity twist.
/// @return The scaled similarity twist.
template <typename Scalar>
SimilarityTwist2<Scalar> operator*(
    const std::type_identity_t<Real<Scalar>>& lhs,
    const SimilarityTwist2<Scalar>& rhs) {
  return rhs * lhs;
}

/// Adds two similarity twists.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The sum.
template <typename Scalar>
SimilarityTwist2<Scalar> operator+(const SimilarityTwist2<Scalar>& lhs,
                                   const SimilarityTwist2<Scalar>& rhs) {
  return SimilarityTwist2{lhs.linear() + rhs.linear(),
                          lhs.angular() + rhs.angular(),
                          lhs.log_scale() + rhs.log_scale()};
}

/// Subtracts two similarity twists.
///
/// @param lhs Operator left-hand side.
/// @param rhs Operator right-hand side.
/// @return The difference.
template <typename Scalar>
SimilarityTwist2<Scalar> operator-(const SimilarityTwist2<Scalar>& lhs,
                                   const SimilarityTwist2<Scalar>& rhs) {
  return SimilarityTwist2{lhs.linear() - rhs.linear(),
                          lhs.angular() - rhs.angular(),
                          lhs.log_scale() - rhs.log_scale()};
}

/// Negates a similarity twist.
///
/// @param twist The similarity twist.
/// @return The negated similarity twist.
template <typename Scalar>
SimilarityTwist2<Scalar> operator-(const SimilarityTwist2<Scalar>& twist) {
  return SimilarityTwist2{-twist.linear(), -twist.angular(),
                          -twist.log_scale()};
}

/// Equality operator that returns an equality constraint for two similarity
/// twists.
///
/// The constraint is that the linear parts are equal, the angular parts are
/// equal, and the log-scale parts are equal.
///
/// @param lhs Left-hand side.
/// @param rhs Right-hand side.
/// @return The equality constraint.
template <typename Scalar>
EqualityConstraints<Scalar> operator==(const SimilarityTwist2<Scalar>& lhs,
                                       const SimilarityTwist2<Scalar>& rhs) {
  return {lhs.linear() == rhs.linear(), lhs.angular() == rhs.angular(),
          lhs.log_scale() == rhs.log_scale()};
}

}  // namespace slp
