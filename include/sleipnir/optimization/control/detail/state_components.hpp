// Copyright (c) Sleipnir contributors

#pragma once

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/pose2.hpp"
#include "sleipnir/autodiff/pose3.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/rotation2.hpp"
#include "sleipnir/autodiff/rotation3.hpp"
#include "sleipnir/autodiff/twist2.hpp"
#include "sleipnir/autodiff/twist3.hpp"

namespace slp::detail {

/// The type of a state component's derivative.
///
/// This primary template is for scalars, vectors, and twists.
///
/// @tparam State The state component's type.
template <typename State>
struct ComponentDerivative {
  /// Derivative type alias.
  using type = State;
};

// @cond Suppress Doxygen

template <typename Scalar>
struct ComponentDerivative<Rotation2<Scalar>> {
  using type = Real<Scalar>;
};

template <typename Scalar>
struct ComponentDerivative<Rotation3<Scalar>> {
  using type = RealVector<Scalar>;
};

template <typename Scalar>
struct ComponentDerivative<Pose2<Scalar>> {
  using type = Twist2<Scalar>;
};

template <typename Scalar>
struct ComponentDerivative<Pose3<Scalar>> {
  using type = Twist3<Scalar>;
};

// @endcond

/// Moves a state component by a displacement in its own frame.
///
/// @param x The state component.
/// @param k The displacement, which is a derivative times a duration.
/// @return The moved state component.
template <typename State>
State displace(const State& x, const auto& k) {
  if constexpr (requires { x + k; }) {
    return x + k;
  } else if constexpr (requires { State{k}; }) {
    return x * State{k};
  } else {
    return x * k.exp();
  }
}

/// Returns the displacement from one state component to another in the first
/// one's frame.
///
/// This is the inverse of displace().
///
/// @param from The state component to start from.
/// @param to The state component to end at.
/// @return The displacement.
template <typename State>
typename ComponentDerivative<State>::type displacement(const State& from,
                                                       const State& to) {
  if constexpr (requires { to - from; }) {
    return to - from;
  } else if constexpr (requires { to.relative_to(from).angle(); }) {
    return to.relative_to(from).angle();
  } else if constexpr (requires { to.relative_to(from).to_vector(); }) {
    return to.relative_to(from).to_vector();
  } else {
    return to.relative_to(from).log();
  }
}

/// Returns the commutator of two derivatives of a rotation.
///
/// Only components whose displacements don't commute have an overload.
///
/// @param x The rotation, which selects the overload.
/// @param a The first derivative.
/// @param b The second derivative.
/// @return The commutator [a, b].
template <typename Scalar>
RealVector<Scalar> commutator(
    [[maybe_unused]] const Rotation3<Scalar>& x,
    const std::type_identity_t<RealVector<Scalar>>& a,
    const std::type_identity_t<RealVector<Scalar>>& b) {
  return cross(a, b);
}

/// Returns the commutator of two derivatives of a pose.
///
/// @param x The pose, which selects the overload.
/// @param a The first derivative.
/// @param b The second derivative.
/// @return The commutator [a, b].
template <typename Scalar>
Twist2<Scalar> commutator([[maybe_unused]] const Pose2<Scalar>& x,
                          const std::type_identity_t<Twist2<Scalar>>& a,
                          const std::type_identity_t<Twist2<Scalar>>& b) {
  const auto& v_a = a.linear();
  const auto& v_b = b.linear();
  const auto& ω_a = a.angular();
  const auto& ω_b = b.angular();

  return Twist2<Scalar>{RealVector<Scalar>{{ω_b * v_a[1] - ω_a * v_b[1]},
                                           {ω_a * v_b[0] - ω_b * v_a[0]}},
                        Real{Scalar(0)}};
}

/// Returns the commutator of two derivatives of a pose.
///
/// @param x The pose, which selects the overload.
/// @param a The first derivative.
/// @param b The second derivative.
/// @return The commutator [a, b].
template <typename Scalar>
Twist3<Scalar> commutator([[maybe_unused]] const Pose3<Scalar>& x,
                          const std::type_identity_t<Twist3<Scalar>>& a,
                          const std::type_identity_t<Twist3<Scalar>>& b) {
  return Twist3<Scalar>{
      cross(a.angular(), b.linear()) + cross(a.linear(), b.angular()),
      cross(a.angular(), b.angular())};
}

/// Returns the rate of change of a displacement k from a state component x,
/// given the derivative of displace(x, k).
///
/// The result is 4th-order accurate in k.
///
/// @param x The state component.
/// @param k The displacement.
/// @param xdot The derivative of displace(x, k), which is in its own frame.
/// @return The displacement's rate of change.
template <typename State, typename Derivative>
Derivative displacement_rate(const State& x, const Derivative& k,
                             const Derivative& xdot) {
  if constexpr (requires { commutator(x, k, xdot); }) {
    // This is the inverse of the right Jacobian of the exponential map
    //
    //   k̇ = ẋ + 1/2 [k, ẋ] + 1/12 [k, [k, ẋ]] + O(‖k‖⁴)
    //
    // The coefficients are |Bₙ|/n!, where Bₙ are the Bernoulli numbers
    using Scalar = typename State::Scalar;
    const Derivative k_xdot = commutator(x, k, xdot);
    return xdot + k_xdot * Real{Scalar(0.5)} +
           commutator(x, k, k_xdot) * Real{Scalar(1) / Scalar(12)};
  } else {
    // Displacements commute
    return xdot;
  }
}

/// Operations on a state, which is one component or a tuple of states.
///
/// This primary template is for one component.
///
/// @tparam State The state's type.
template <typename State>
struct StateComponents {
  /// Derivative type alias.
  using Derivative = typename ComponentDerivative<State>::type;

  /// Calls a function with each state component and the matching component of
  /// each derivative.
  ///
  /// @param f The function f(x, ks...) to call.
  /// @param x The state.
  /// @param ks The derivatives, which are tuples if the state is.
  /// @return The results, which are a tuple if the state is.
  static auto map(auto&& f, const State& x, const auto&... ks) {
    return f(x, ks...);
  }

  /// Returns the displacement from one state to another.
  ///
  /// @param from The state to start from.
  /// @param to The state to end at.
  /// @return The displacement, which is a tuple if the state is.
  static Derivative displacement(const State& from, const State& to) {
    return detail::displacement(from, to);
  }

  /// Returns equality constraints for two states.
  ///
  /// @param lhs Left-hand side.
  /// @param rhs Right-hand side.
  /// @return The equality constraints.
  static auto equal(const State& lhs, const State& rhs) { return lhs == rhs; }
};

// @cond Suppress Doxygen

template <typename... States>
struct StateComponents<std::tuple<States...>> {
  using Derivative =
      std::tuple<typename StateComponents<States>::Derivative...>;

  static auto map(auto&& f, const std::tuple<States...>& x, const auto&... ks) {
    auto map_component = [&]<size_t I, typename State> {
      return StateComponents<State>::map(f, std::get<I>(x), std::get<I>(ks)...);
    };
    return [&]<size_t... Is>(std::index_sequence<Is...>) {
      return std::tuple{map_component.template operator()<Is, States>()...};
    }(std::index_sequence_for<States...>{});
  }

  static Derivative displacement(const std::tuple<States...>& from,
                                 const std::tuple<States...>& to) {
    return [&]<size_t... Is>(std::index_sequence<Is...>) {
      return Derivative{StateComponents<States>::displacement(
          std::get<Is>(from), std::get<Is>(to))...};
    }(std::index_sequence_for<States...>{});
  }

  static auto equal(const std::tuple<States...>& lhs,
                    const std::tuple<States...>& rhs) {
    return [&]<size_t... Is>(std::index_sequence<Is...>) {
      return EqualityConstraints{StateComponents<States>::equal(
          std::get<Is>(lhs), std::get<Is>(rhs))...};
    }(std::index_sequence_for<States...>{});
  }
};

// @endcond

}  // namespace slp::detail
