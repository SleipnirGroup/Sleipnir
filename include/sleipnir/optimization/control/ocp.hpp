// Copyright (c) Sleipnir contributors

#pragma once

#include <stdint.h>

#include <algorithm>
#include <chrono>

#include "sleipnir/autodiff/expression_type.hpp"
#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/optimization/control/dynamics_type.hpp"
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
/// In direct transcription, each state is a decision variable constrained to
/// the integrated dynamics of the previous state. In direct collocation, the
/// trajectory is modeled as a series of cubic polynomials where the centerpoint
/// slope is constrained. In single-shooting, states depend explicitly as a
/// function of all previous states and all previous inputs.
///
/// Explicit ODEs are integrated using RK4.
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
template <typename Scalar>
class OCP : public Problem<Scalar> {
 public:
  /// Builds an optimization problem using system dynamics (explicit ODE or
  /// discrete).
  ///
  /// @param num_states The number of system states.
  /// @param num_inputs The number of system inputs.
  /// @param dt The timestep for fixed-step integration.
  /// @param num_steps The number of control points.
  /// @param dynamics Function representing explicit ODE or discrete dynamics.
  ///     <ul>
  ///       <li>Explicit ODE: dx/dt = f(x, u)</li>
  ///       <li>Discrete: xₖ₊₁ = f(xₖ, uₖ)</li>
  ///     </ul>
  /// @param dynamics_type The type of system dynamics.
  /// @param timestep_method The timestep method.
  /// @param transcription_method The transcription method.
  OCP(int num_states, int num_inputs, std::chrono::duration<Scalar> dt,
      int num_steps,
      function_ref<RealVector<Scalar>(const RealVector<Scalar>& x,
                                      const RealVector<Scalar>& u)>
          dynamics,
      DynamicsType dynamics_type = DynamicsType::EXPLICIT_ODE,
      TimestepMethod timestep_method = TimestepMethod::FIXED,
      TranscriptionMethod transcription_method =
          TranscriptionMethod::DIRECT_TRANSCRIPTION)
      : OCP{num_states,
            num_inputs,
            dt,
            num_steps,
            [=]([[maybe_unused]] const Real<Scalar>& t,
                const RealVector<Scalar>& x, const RealVector<Scalar>& u,
                [[maybe_unused]] const Real<Scalar>& dt) -> RealVector<Scalar> {
              return dynamics(x, u);
            },
            dynamics_type,
            timestep_method,
            transcription_method} {}

  /// Builds an optimization problem using system dynamics (explicit ODE or
  /// discrete).
  ///
  /// @param num_states The number of system states.
  /// @param num_inputs The number of system inputs.
  /// @param dt The timestep for fixed-step integration.
  /// @param num_steps The number of control points.
  /// @param dynamics Function representing explicit ODE or discrete dynamics.
  ///     <ul>
  ///       <li>Explicit ODE: dx/dt = f(t, x, u, dt)</li>
  ///       <li>Discrete: xₖ₊₁ = f(t, xₖ, uₖ, dt)</li>
  ///     </ul>
  /// @param dynamics_type The type of system dynamics.
  /// @param timestep_method The timestep method.
  /// @param transcription_method The transcription method.
  OCP(int num_states, int num_inputs, std::chrono::duration<Scalar> dt,
      int num_steps,
      function_ref<RealVector<Scalar>(
          const Real<Scalar>& t, const RealVector<Scalar>& x,
          const RealVector<Scalar>& u, const Real<Scalar>& dt)>
          dynamics,
      DynamicsType dynamics_type = DynamicsType::EXPLICIT_ODE,
      TimestepMethod timestep_method = TimestepMethod::FIXED,
      TranscriptionMethod transcription_method =
          TranscriptionMethod::DIRECT_TRANSCRIPTION)
      : m_num_steps{num_steps}, m_transcription_method{transcription_method} {
    if (transcription_method == TranscriptionMethod::SINGLE_SHOOTING) {
      // The states aren't decision variables, but instead depend on the input
      // and previous states. The initial state is a parameter.
      m_X = RealMatrix<Scalar>{detail::empty, num_states, m_num_steps + 1};
      m_X.col(0) = this->real_parameter(num_states);
    } else {
      m_X = this->real_decision_variable(num_states, m_num_steps + 1);
    }

    // u is num_steps + 1 so that the final constraint function evaluation works
    m_U = this->real_decision_variable(num_inputs, m_num_steps + 1);

    create_timesteps(dt, timestep_method);

    constrain_dynamics(dynamics, dynamics_type);
  }

  /// Constrains the initial state.
  ///
  /// @param initial_state the initial state to constrain to.
  template <typename T>
    requires RealScalarLike<T> || RealVectorLike<T>
  void constrain_initial_state(const T& initial_state) {
    auto x_0 = this->initial_state();

    // Broadcast scalars to the initial state's shape
    RealVector<Scalar> x_0_value;
    if constexpr (RealScalarLike<T>) {
      x_0_value = RealVector<Scalar>{detail::empty, x_0.rows(), 1};
      for (auto& elem : x_0_value) {
        elem = initial_state;
      }
    } else {
      x_0_value = RealVector<Scalar>{initial_state};
    }

    auto all_have_type = [](const RealVector<Scalar>& x, ExpressionType type) {
      return std::ranges::all_of(
          x, [&](const auto& elem) { return elem.type() == type; });
    };

    // If the initial state is a parameter and the requested value is constant,
    // set the parameter's value instead of adding a constraint
    if (all_have_type(x_0, ExpressionType::PARAMETER) &&
        all_have_type(x_0_value, ExpressionType::CONSTANT)) {
      x_0.set_value(x_0_value.value());
    } else {
      this->subject_to(x_0 == x_0_value);
    }
  }

  /// Constrains the final state.
  ///
  /// @param final_state the final state to constrain to.
  template <typename T>
    requires RealScalarLike<T> || RealVectorLike<T>
  void constrain_final_state(const T& final_state) {
    this->subject_to(this->final_state() == final_state);
  }

  /// Sets the constraint evaluation function. This function is called
  /// `num_steps+1` times, with the corresponding state and input
  /// vectors.
  ///
  /// @param callback The callback f(x, u) where x is the state and u is the
  ///     input vector.
  void for_each_step(const function_ref<void(const RealVector<Scalar>& x,
                                             const RealVector<Scalar>& u)>
                         callback) {
    for (int i = 0; i < m_num_steps + 1; ++i) {
      auto x = X().col(i);
      auto u = U().col(i);
      callback(x, u);
    }
  }

  /// Sets the constraint evaluation function. This function is called
  /// `num_steps+1` times, with the corresponding state and input
  /// vectors.
  ///
  /// @param callback The callback f(t, x, u, dt) where t is time, x is the
  ///     state vector, u is the input vector, and dt is the timestep duration.
  void for_each_step(const function_ref<
                     void(const Real<Scalar>& t, const RealVector<Scalar>& x,
                          const RealVector<Scalar>& u, const Real<Scalar>& dt)>
                         callback) {
    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps + 1; ++i) {
      auto x = X().col(i);
      auto u = U().col(i);
      auto dt = this->dt()[0, i];
      callback(time, x, u, dt);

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
    for (int i = 0; i < m_num_steps + 1; ++i) {
      this->subject_to(U().col(i) >= lower_bound);
    }
  }

  /// Sets an upper bound on the input.
  ///
  /// @param upper_bound The upper bound that inputs must always be below. Must
  ///     be shaped (num_inputs)x1.
  template <typename T>
    requires RealScalarLike<T> || RealVectorLike<T>
  void set_upper_input_bound(const T& upper_bound) {
    for (int i = 0; i < m_num_steps + 1; ++i) {
      this->subject_to(U().col(i) <= upper_bound);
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

  /// Gets the state variables. After the problem is solved, this will contain
  /// the optimized trajectory.
  ///
  /// Shaped (num_states)x(num_steps+1).
  ///
  /// @return The state variable matrix.
  RealMatrix<Scalar>& X() { return m_X; }

  /// Gets the input variables. After the problem is solved, this will contain
  /// the inputs corresponding to the optimized trajectory.
  ///
  /// Shaped (num_inputs)x(num_steps+1), although the last input step is unused
  /// in the trajectory.
  ///
  /// @return The input variable matrix.
  RealMatrix<Scalar>& U() { return m_U; }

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
  RealVector<Scalar> initial_state() { return m_X.col(0); }

  /// Gets the final state in the trajectory.
  ///
  /// @return The final state of the trajectory.
  RealVector<Scalar> final_state() { return m_X.col(m_num_steps); }

 private:
  int m_num_steps;

  TranscriptionMethod m_transcription_method;

  RealMatrix<Scalar> m_X;
  RealMatrix<Scalar> m_U;
  RealRowVector<Scalar> m_DT;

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

  /// Performs 4th order Runge-Kutta integration of dx/dt = f(t, x, u) for dt.
  ///
  /// @param f The function to integrate. It must take two arguments x and u.
  /// @param x The initial value of x.
  /// @param u The value u held constant over the integration period.
  /// @param t0 The initial time.
  /// @param dt The time over which to integrate.
  template <typename F, typename State, typename Input, typename Time>
  State rk4(F&& f, State x, Input u, Time t0, Time dt) {
    auto halfdt = dt * Scalar(0.5);
    State k1 = f(t0, x, u, dt);
    State k2 = f(t0 + halfdt, x + k1 * halfdt, u, dt);
    State k3 = f(t0 + halfdt, x + k2 * halfdt, u, dt);
    State k4 = f(t0 + dt, x + k3 * dt, u, dt);

    return x + (k1 + k2 * Scalar(2) + k3 * Scalar(2) + k4) * (dt / Scalar(6));
  }

  /// Applies the transcription method's dynamics constraints.
  ///
  /// @param dynamics The dynamics f(t, x, u, dt).
  /// @param dynamics_type The type of system dynamics.
  void constrain_dynamics(const auto& dynamics, DynamicsType dynamics_type) {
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
  /// @param dynamics The dynamics f(t, x, u, dt).
  /// @param dynamics_type The type of system dynamics.
  /// @param t The time at the start of the timestep.
  /// @param x The state at the start of the timestep.
  /// @param u The input, which is held constant over the timestep.
  /// @param dt The timestep.
  /// @return The state at the end of the timestep.
  RealVector<Scalar> next_state(const auto& dynamics,
                                DynamicsType dynamics_type,
                                const Real<Scalar>& t,
                                const RealVector<Scalar>& x,
                                const RealVector<Scalar>& u,
                                const Real<Scalar>& dt) {
    if (dynamics_type == DynamicsType::EXPLICIT_ODE) {
      return rk4(dynamics, x, u, t, dt);
    } else {
      return dynamics(t, x, u, dt);
    }
  }

  /// Applies direct collocation dynamics constraints.
  ///
  /// @param f The explicit ODE f(t, x, u, dt).
  void constrain_direct_collocation(const auto& f) {
    Real<Scalar> time{0};

    // Derivation at https://mec560sbu.github.io/2016/09/30/direct_collocation/
    for (int i = 0; i < m_num_steps; ++i) {
      Real h = dt()[0, i];

      auto t_begin = time;
      auto t_end = t_begin + h;

      auto x_begin = X().col(i);
      auto x_end = X().col(i + 1);

      auto u_begin = U().col(i);
      auto u_end = U().col(i + 1);

      auto xdot_begin = f(t_begin, x_begin, u_begin, h);
      auto xdot_end = f(t_end, x_end, u_end, h);
      auto xdot_c = Scalar(-3) / (Scalar(2) * h) * (x_begin - x_end) -
                    Scalar(0.25) * (xdot_begin + xdot_end);

      auto t_c = t_begin + Scalar(0.5) * h;
      auto x_c = Scalar(0.5) * (x_begin + x_end) +
                 h / Scalar(8) * (xdot_begin - xdot_end);
      auto u_c = Scalar(0.5) * (u_begin + u_end);

      this->subject_to(xdot_c == f(t_c, x_c, u_c, h));

      time += h;
    }
  }

  /// Applies direct transcription dynamics constraints.
  ///
  /// @param dynamics The dynamics f(t, x, u, dt).
  /// @param dynamics_type The type of system dynamics.
  void constrain_direct_transcription(const auto& dynamics,
                                      DynamicsType dynamics_type) {
    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps; ++i) {
      Real dt = this->dt()[0, i];
      this->subject_to(X().col(i + 1) == next_state(dynamics, dynamics_type,
                                                    time, X().col(i),
                                                    U().col(i), dt));
      time += dt;
    }
  }

  /// Applies single shooting dynamics constraints.
  ///
  /// @param dynamics The dynamics f(t, x, u, dt).
  /// @param dynamics_type The type of system dynamics.
  void constrain_single_shooting(const auto& dynamics,
                                 DynamicsType dynamics_type) {
    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps; ++i) {
      Real dt = this->dt()[0, i];
      X().col(i + 1) =
          next_state(dynamics, dynamics_type, time, X().col(i), U().col(i), dt);
      time += dt;
    }
  }
};

// @cond Suppress Doxygen
extern template class EXPORT_TEMPLATE_DECLARE(SLEIPNIR_DLLEXPORT) OCP<double>;
// @endcond

}  // namespace slp
