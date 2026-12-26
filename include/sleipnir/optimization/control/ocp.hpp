// Copyright (c) Sleipnir contributors

#pragma once

#include <stdint.h>

#include <algorithm>
#include <chrono>
#include <concepts>
#include <tuple>
#include <type_traits>
#include <utility>

#include <gch/small_vector.hpp>

#include "sleipnir/autodiff/expression_type.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/optimization/control/detail/state_components.hpp"
#include "sleipnir/optimization/control/dynamics_type.hpp"
#include "sleipnir/optimization/control/rk4.hpp"
#include "sleipnir/optimization/control/timestep_method.hpp"
#include "sleipnir/optimization/control/transcription_method.hpp"
#include "sleipnir/optimization/problem.hpp"
#include "sleipnir/util/assert.hpp"
#include "sleipnir/util/concepts.hpp"
#include "sleipnir/util/detail/empty.hpp"
#include "sleipnir/util/function_ref.hpp"
#include "sleipnir/util/symbol_exports.hpp"

namespace slp {

/// This class allows the user to pose and solve a constrained optimal control
/// problem (OCP) in a variety of ways.
///
/// The system is transcribed by one of three methods (direct transcription,
/// direct collocation, or single-shooting) and additional constraints can be
/// added.
///
/// The trajectory is divided into num_steps timesteps. The num_steps+1 times at
/// their ends are called knot points. The state x and input u are defined at
/// each knot point.
///
/// In direct transcription, x at each knot point is made of decision variables
/// constrained to the integrated dynamics from the previous knot point. In
/// direct collocation, the trajectory is modeled as a series of cubic
/// polynomials where the centerpoint slope is constrained. In single-shooting,
/// x at each knot point is an explicit function of the initial state and all
/// previous inputs.
///
/// Explicit ODEs are integrated using rk4().
///
/// For explicit ODEs, the function must be in the form dx/dt = f(t, x, u).
/// For discrete dynamics, the function must be in the form xₖ₊₁ = f(t, xₖ, uₖ).
///
/// Direct collocation requires an explicit ODE. Direct transcription and
/// single-shooting can use either an explicit ODE or discrete dynamics.
///
/// https://underactuated.mit.edu/trajopt.html goes into more detail on each
/// transcription method.
///
/// @tparam Scalar Scalar type.
/// @tparam State The type of x.
template <typename Scalar, typename State = RealVector<Scalar>>
class OCP : public Problem<Scalar> {
 private:
  using Components = detail::StateComponents<State>;
  using Derivative = typename Components::Derivative;

 public:
  /// Builds an optimization problem using system dynamics (explicit ODE or
  /// discrete) where x is a vector.
  ///
  /// @param num_states The number of states, which is the number of rows in x.
  /// @param num_inputs The number of inputs, which is the number of rows in u.
  /// @param dt The timestep for fixed-step integration.
  /// @param num_steps The number of timesteps. There are num_steps+1 knot
  ///     points.
  /// @param dynamics Function representing explicit ODE or discrete dynamics.
  ///     <ul>
  ///       <li>Explicit ODE: dx/dt = f(x, u) or f(t, x, u, dt)</li>
  ///       <li>Discrete: xₖ₊₁ = f(xₖ, uₖ) or f(t, xₖ, uₖ, dt)</li>
  ///     </ul>
  /// @param dynamics_type The type of system dynamics.
  /// @param timestep_method The timestep method.
  /// @param transcription_method The transcription method.
  template <typename Dynamics>
    requires std::same_as<State, RealVector<Scalar>>
  OCP(int num_states, int num_inputs, std::chrono::duration<Scalar> dt,
      int num_steps, Dynamics&& dynamics,
      DynamicsType dynamics_type = DynamicsType::EXPLICIT_ODE,
      TimestepMethod timestep_method = TimestepMethod::FIXED,
      TranscriptionMethod transcription_method =
          TranscriptionMethod::DIRECT_TRANSCRIPTION)
      : OCP{[&](Problem<Scalar>& problem) {
              // In single-shooting, the initial state is a parameter
              if (transcription_method ==
                  TranscriptionMethod::SINGLE_SHOOTING) {
                return problem.real_parameter(num_states);
              } else {
                return problem.real_decision_variable(num_states);
              }
            },
            num_inputs,
            dt,
            num_steps,
            std::forward<Dynamics>(dynamics),
            dynamics_type,
            timestep_method,
            transcription_method} {}

  /// Builds an optimization problem using system dynamics (explicit ODE or
  /// discrete) where x can be a vector, rotation, pose, twist, or tuple of
  /// them.
  ///
  /// rk4() documents the derivative of each type.
  ///
  /// @param create_x Function that creates x at one knot point from new
  ///     decision variables in the given problem. It's called once per knot
  ///     point, except in single-shooting, where it's only called for the
  ///     initial state.
  /// @param num_inputs The number of inputs, which is the number of rows in u.
  /// @param dt The timestep for fixed-step integration.
  /// @param num_steps The number of timesteps. There are num_steps+1 knot
  ///     points.
  /// @param dynamics Function representing explicit ODE or discrete dynamics.
  ///     <ul>
  ///       <li>Explicit ODE: dx/dt = f(x, u) or f(t, x, u, dt)</li>
  ///       <li>Discrete: xₖ₊₁ = f(xₖ, uₖ) or f(t, xₖ, uₖ, dt)</li>
  ///     </ul>
  /// @param dynamics_type The type of system dynamics.
  /// @param timestep_method The timestep method.
  /// @param transcription_method The transcription method.
  template <typename Dynamics>
  OCP(function_ref<State(Problem<Scalar>&)> create_x, int num_inputs,
      std::chrono::duration<Scalar> dt, int num_steps, Dynamics&& dynamics,
      DynamicsType dynamics_type = DynamicsType::EXPLICIT_ODE,
      TimestepMethod timestep_method = TimestepMethod::FIXED,
      TranscriptionMethod transcription_method =
          TranscriptionMethod::DIRECT_TRANSCRIPTION)
      : m_num_steps{num_steps}, m_transcription_method{transcription_method} {
    // In single-shooting, only the initial state has decision variables. x at
    // the other knot points depends on the initial state and previous inputs.
    m_X.push_back(create_x(*this));
    if (transcription_method != TranscriptionMethod::SINGLE_SHOOTING) {
      for (int i = 0; i < m_num_steps; ++i) {
        m_X.push_back(create_x(*this));
      }
    }

    // The final knot point has an input so that the final constraint function
    // evaluation works
    for (int i = 0; i < m_num_steps + 1; ++i) {
      m_U.push_back(this->real_decision_variable(num_inputs));
    }

    create_timesteps(dt, timestep_method);

    constrain_dynamics(dynamics, dynamics_type);
  }

  /// Constrains the initial state.
  ///
  /// @param initial_state The initial state to constrain to.
  void constrain_initial_state(const State& initial_state) {
    auto& x_0 = m_X.front();

    // If the initial state is a parameter and the requested value is constant,
    // set the parameter's value instead of adding a constraint
    if constexpr (std::same_as<State, RealVector<Scalar>>) {
      if (std::ranges::all_of(x_0,
                              [](const auto& elem) {
                                return elem.type() == ExpressionType::PARAMETER;
                              }) &&
          std::ranges::all_of(initial_state, [](const auto& elem) {
            return elem.type() == ExpressionType::CONSTANT;
          })) {
        x_0.set_value(State{initial_state}.value());
        return;
      }
    }

    this->subject_to(Components::equal(x_0, initial_state));
  }

  /// Constrains the initial state.
  ///
  /// @param initial_state The initial state to constrain to. A scalar
  ///     constrains every element.
  template <typename T>
    requires std::same_as<State, RealVector<Scalar>> &&
             (RealScalarLike<T> || RealVectorLike<T>)
  void constrain_initial_state(const T& initial_state) {
    constrain_initial_state(to_state(initial_state));
  }

  /// Constrains the final state.
  ///
  /// @param final_state The final state to constrain to.
  void constrain_final_state(const State& final_state) {
    this->subject_to(Components::equal(m_X.back(), final_state));
  }

  /// Constrains the final state.
  ///
  /// @param final_state The final state to constrain to. A scalar constrains
  ///     every element.
  template <typename T>
    requires std::same_as<State, RealVector<Scalar>> &&
             (RealScalarLike<T> || RealVectorLike<T>)
  void constrain_final_state(const T& final_state) {
    constrain_final_state(to_state(final_state));
  }

  /// Sets the constraint evaluation function. This function is called
  /// `num_steps+1` times, once per knot point.
  ///
  /// @param callback The callback f(x, u) where x is the state and u is the
  ///     input vector at the knot point.
  void for_each_step(
      const function_ref<void(const State& x, const RealVector<Scalar>& u)>
          callback) {
    for (int i = 0; i < m_num_steps + 1; ++i) {
      callback(m_X[i], m_U[i]);
    }
  }

  /// Sets the constraint evaluation function. This function is called
  /// `num_steps+1` times, once per knot point.
  ///
  /// @param callback The callback f(t, x, u, dt) where t is the time, x is the
  ///     state, and u is the input vector at the knot point, and dt is the
  ///     timestep duration.
  void for_each_step(const function_ref<
                     void(const Real<Scalar>& t, const State& x,
                          const RealVector<Scalar>& u, const Real<Scalar>& dt)>
                         callback) {
    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps + 1; ++i) {
      auto dt = this->dt()[0, i];
      callback(time, m_X[i], m_U[i], dt);
      time += dt;
    }
  }

  /// Sets a lower bound on the input.
  ///
  /// @param lower_bound The lower bound that inputs must always be above. Must
  ///     be shaped (num_inputs)x1.
  template <typename T>
    requires RealScalarLike<T> || RealVectorLike<T>
  void set_lower_input_bound(const T& lower_bound) {
    for (const auto& u : m_U) {
      this->subject_to(u >= lower_bound);
    }
  }

  /// Sets an upper bound on the input.
  ///
  /// @param upper_bound The upper bound that inputs must always be below. Must
  ///     be shaped (num_inputs)x1.
  template <typename T>
    requires RealScalarLike<T> || RealVectorLike<T>
  void set_upper_input_bound(const T& upper_bound) {
    for (const auto& u : m_U) {
      this->subject_to(u <= upper_bound);
    }
  }

  /// Sets a lower bound on the timestep.
  ///
  /// @param min_timestep The minimum timestep.
  void set_min_timestep(std::chrono::duration<Scalar> min_timestep) {
    this->subject_to(dt() >= min_timestep.count());
  }

  /// Sets an upper bound on the timestep.
  ///
  /// @param max_timestep The maximum timestep.
  void set_max_timestep(std::chrono::duration<Scalar> max_timestep) {
    this->subject_to(dt() <= max_timestep.count());
  }

  /// Gets x at each knot point. After the problem is solved, this will contain
  /// the optimized trajectory.
  ///
  /// @return x at each of the num_steps+1 knot points.
  gch::small_vector<State>& X() { return m_X; }

  /// Gets u at each knot point. After the problem is solved, this will contain
  /// the inputs corresponding to the optimized trajectory.
  ///
  /// u at the last knot point only affects the trajectory with direct
  /// collocation.
  ///
  /// @return u at each of the num_steps+1 knot points.
  gch::small_vector<RealVector<Scalar>>& U() { return m_U; }

  /// Gets the timestep variables. After the problem is solved, this will
  /// contain the timesteps corresponding to the optimized trajectory.
  ///
  /// Shaped 1x(num_steps+1), although the last timestep is unused in the
  /// trajectory.
  ///
  /// @return The timestep variable row vector.
  RealRowVector<Scalar>& dt() { return m_DT; }

  /// Gets the initial state in the trajectory.
  ///
  /// @return The initial state of the trajectory.
  State initial_state() { return m_X.front(); }

  /// Gets the final state in the trajectory.
  ///
  /// @return The final state of the trajectory.
  State final_state() { return m_X.back(); }

 private:
  int m_num_steps;

  TranscriptionMethod m_transcription_method;

  gch::small_vector<State> m_X;
  gch::small_vector<RealVector<Scalar>> m_U;
  RealRowVector<Scalar> m_DT;

  /// Converts a vector to a state, or makes a state with every element set to a
  /// scalar.
  ///
  /// @param value The vector or scalar.
  /// @return The state.
  template <typename T>
  State to_state(const T& value) {
    if constexpr (RealScalarLike<T>) {
      RealVector<Scalar> x{detail::empty, m_X.front().rows(), 1};
      for (auto& elem : x) {
        elem = value;
      }
      return x;
    } else {
      return RealVector<Scalar>{value};
    }
  }

  /// Evaluates the dynamics.
  ///
  /// @tparam T The type to return, which is the state's type for discrete
  ///     dynamics or its derivative's type for an explicit ODE.
  /// @param dynamics The dynamics f(x, u) or f(t, x, u, dt).
  /// @param t The time.
  /// @param x The state.
  /// @param u The input.
  /// @param dt The timestep.
  /// @return The derivative or next state.
  template <typename T>
  static T evaluate(auto& dynamics, const Real<Scalar>& t, const State& x,
                    const RealVector<Scalar>& u, const Real<Scalar>& dt) {
    auto call = [&] {
      if constexpr (std::invocable<decltype(dynamics), const State&,
                                   const RealVector<Scalar>&>) {
        return dynamics(x, u);
      } else {
        return dynamics(t, x, u, dt);
      }
    };

    using Result = decltype(call());
    static_assert(std::convertible_to<Result, State> ||
                      std::convertible_to<Result, Derivative>,
                  "dynamics must return a state or a state's derivative");

    // A state and its derivative can be different types, so the dynamics may
    // only match one of the dynamics types
    if constexpr (std::convertible_to<Result, T>) {
      return call();
    } else {
      slp_assert(false && "dynamics_type doesn't match what dynamics returns");
      std::unreachable();
    }
  }

  /// Creates the timestep variables.
  ///
  /// @param dt The timestep.
  /// @param timestep_method The timestep method.
  void create_timesteps(std::chrono::duration<Scalar> dt,
                        TimestepMethod timestep_method) {
    if (timestep_method == TimestepMethod::FIXED) {
      m_DT = RealRowVector<Scalar>{m_num_steps + 1};
      for (int i = 0; i < m_num_steps + 1; ++i) {
        m_DT[0, i] = dt.count();
      }
    } else if (timestep_method == TimestepMethod::VARIABLE_SINGLE) {
      Real single_dt = this->real_decision_variable();
      single_dt.set_value(dt.count());

      // Set the member variable matrix to track the decision variable
      m_DT = RealRowVector<Scalar>{m_num_steps + 1};
      for (int i = 0; i < m_num_steps + 1; ++i) {
        m_DT[0, i] = single_dt;
      }
    } else if (timestep_method == TimestepMethod::VARIABLE) {
      m_DT = this->real_decision_variable(1, m_num_steps + 1);
      for (int i = 0; i < m_num_steps + 1; ++i) {
        m_DT[0, i].set_value(dt.count());
      }
    }
  }

  /// Applies the transcription method's dynamics constraints.
  ///
  /// @param dynamics The dynamics f(x, u) or f(t, x, u, dt).
  /// @param dynamics_type The type of system dynamics.
  void constrain_dynamics(auto& dynamics, DynamicsType dynamics_type) {
    if (m_transcription_method == TranscriptionMethod::DIRECT_TRANSCRIPTION) {
      constrain_direct_transcription(dynamics, dynamics_type);
    } else if (m_transcription_method ==
               TranscriptionMethod::DIRECT_COLLOCATION) {
      slp_assert(dynamics_type == DynamicsType::EXPLICIT_ODE);
      constrain_direct_collocation(dynamics);
    } else if (m_transcription_method == TranscriptionMethod::SINGLE_SHOOTING) {
      constrain_single_shooting(dynamics, dynamics_type);
    }
  }

  /// Returns the state at the end of a timestep.
  ///
  /// @param dynamics The dynamics f(x, u) or f(t, x, u, dt).
  /// @param dynamics_type The type of system dynamics.
  /// @param t The time at the start of the timestep.
  /// @param x The state at the start of the timestep.
  /// @param u The input, which is held constant over the timestep.
  /// @param dt The timestep.
  /// @return The state at the end of the timestep.
  static State next_state(auto& dynamics, DynamicsType dynamics_type,
                          const Real<Scalar>& t, const State& x,
                          const RealVector<Scalar>& u, const Real<Scalar>& dt) {
    if (dynamics_type == DynamicsType::DISCRETE) {
      return evaluate<State>(dynamics, t, x, u, dt);
    }

    // Integrate time alongside the state because the dynamics depend on it
    auto f = [&](const std::tuple<Real<Scalar>, State>& t_x,
                 const RealVector<Scalar>& u) {
      const auto& [t, x] = t_x;
      return std::tuple<Real<Scalar>, Derivative>{
          Scalar(1), evaluate<Derivative>(dynamics, t, x, u, dt)};
    };
    return std::get<1>(rk4(f, std::tuple{t, x}, u, dt));
  }

  /// Applies direct collocation dynamics constraints.
  ///
  /// @param dynamics The explicit ODE f(x, u) or f(t, x, u, dt).
  void constrain_direct_collocation(auto& dynamics) {
    Real<Scalar> time{0};

    auto displacement_rate = [](const auto& x, const auto& k,
                                const auto& xdot) {
      return detail::displacement_rate(x, k, xdot);
    };

    // Derivation at https://mec560sbu.github.io/2016/09/30/direct_collocation/
    //
    // The cubic polynomial is the displacement k(t) from the state at the start
    // of the timestep, so it also works for rotations and poses. k(t) is zero
    // at the start of the timestep.
    for (int i = 0; i < m_num_steps; ++i) {
      Real h = dt()[0, i];

      auto t_begin = time;
      auto t_end = t_begin + h;

      const auto& x_begin = m_X[i];
      const auto& x_end = m_X[i + 1];

      const auto& u_begin = m_U[i];
      const auto& u_end = m_U[i + 1];

      auto xdot_begin =
          evaluate<Derivative>(dynamics, t_begin, x_begin, u_begin, h);
      auto xdot_end = evaluate<Derivative>(dynamics, t_end, x_end, u_end, h);

      // k and its rate of change at the end of the timestep. The rate at the
      // start is ẋ because k is zero there.
      const Derivative k_end = Components::displacement(x_begin, x_end);
      const Derivative kdot_end =
          Components::map(displacement_rate, x_begin, k_end, xdot_end);

      // k and its rate of change at the centerpoint
      const Derivative k_c = Components::map(
          [&](const auto&, const auto& k_end, const auto& xdot_begin,
              const auto& kdot_end) {
            return k_end * Real{Scalar(0.5)} +
                   (xdot_begin - kdot_end) * (h / Scalar(8));
          },
          x_begin, k_end, xdot_begin, kdot_end);
      const Derivative kdot_c = Components::map(
          [&](const auto&, const auto& k_end, const auto& xdot_begin,
              const auto& kdot_end) {
            return k_end * (Scalar(3) / (Scalar(2) * h)) -
                   (xdot_begin + kdot_end) * Real{Scalar(0.25)};
          },
          x_begin, k_end, xdot_begin, kdot_end);

      auto t_c = t_begin + Scalar(0.5) * h;
      const State x_c = Components::map(
          [](const auto& x, const auto& k) { return detail::displace(x, k); },
          x_begin, k_c);
      auto u_c = Scalar(0.5) * (u_begin + u_end);
      const Derivative xdot_c =
          evaluate<Derivative>(dynamics, t_c, x_c, u_c, h);

      this->subject_to(detail::StateComponents<Derivative>::equal(
          kdot_c, Components::map(displacement_rate, x_begin, k_c, xdot_c)));

      time += h;
    }
  }

  /// Applies direct transcription dynamics constraints.
  ///
  /// @param dynamics The dynamics f(x, u) or f(t, x, u, dt).
  /// @param dynamics_type The type of system dynamics.
  void constrain_direct_transcription(auto& dynamics,
                                      DynamicsType dynamics_type) {
    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps; ++i) {
      Real dt = this->dt()[0, i];
      this->subject_to(Components::equal(
          m_X[i + 1],
          next_state(dynamics, dynamics_type, time, m_X[i], m_U[i], dt)));
      time += dt;
    }
  }

  /// Applies single shooting dynamics constraints.
  ///
  /// @param dynamics The dynamics f(x, u) or f(t, x, u, dt).
  /// @param dynamics_type The type of system dynamics.
  void constrain_single_shooting(auto& dynamics, DynamicsType dynamics_type) {
    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps; ++i) {
      Real dt = this->dt()[0, i];
      m_X.push_back(
          next_state(dynamics, dynamics_type, time, m_X[i], m_U[i], dt));
      time += dt;
    }
  }
};

// @cond Suppress Doxygen
template <typename CreateX, typename Scalar, typename... Args>
  requires std::invocable<CreateX, Problem<Scalar>&>
OCP(CreateX&&, int, std::chrono::duration<Scalar>, int, Args&&...)
    -> OCP<Scalar, std::invoke_result_t<CreateX, Problem<Scalar>&>>;

extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT) OCP<double>;
// @endcond

}  // namespace slp
