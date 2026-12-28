// Copyright (c) Sleipnir contributors

#pragma once

#include <stdint.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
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
/// TranscriptionMethod determines how the system is transcribed into decision
/// variables and constraints. Additional constraints can be added. See
/// https://sleipnirgroup.github.io/Sleipnir/md_control.html#transcription for
/// how to choose a transcription method.
///
/// The trajectory is divided into num_steps timesteps. The num_steps+1 times at
/// their ends are called knot points. The state x and input u are defined at
/// each knot point.
///
/// For explicit ODEs, the function must be in the form dx/dt = f(t, x, u).
/// For discrete dynamics, the function must be in the form xₖ₊₁ = f(t, xₖ, uₖ).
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

    constrain_dynamics(dynamics, dynamics_type, timestep_method);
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
  /// With Radau collocation, it's also called at the two interior collocation
  /// points of each timestep, in time order, so state constraints also hold
  /// there.
  ///
  /// @param callback The callback f(x, u) where x is the state and u is the
  ///     input vector.
  void for_each_step(
      const function_ref<void(const State& x, const RealVector<Scalar>& u)>
          callback) {
    for (int i = 0; i < m_num_steps + 1; ++i) {
      callback(m_X[i], m_U[i]);

      if (m_transcription_method == TranscriptionMethod::RADAU_COLLOCATION &&
          i < m_num_steps) {
        for (int j = 0; j < 2; ++j) {
          callback(m_stage_X[2 * i + j], m_U[i]);
        }
      }
    }
  }

  /// Sets the constraint evaluation function. This function is called
  /// `num_steps+1` times, once per knot point.
  ///
  /// With Radau collocation, it's also called at the two interior collocation
  /// points of each timestep, in time order, so state constraints also hold
  /// there.
  ///
  /// @param callback The callback f(t, x, u, dt) where t is the time, x is the
  ///     state, u is the input vector, and dt is the timestep duration.
  void for_each_step(const function_ref<
                     void(const Real<Scalar>& t, const State& x,
                          const RealVector<Scalar>& u, const Real<Scalar>& dt)>
                         callback) {
    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps + 1; ++i) {
      auto dt = this->dt()[0, i];
      callback(time, m_X[i], m_U[i], dt);

      if (m_transcription_method == TranscriptionMethod::RADAU_COLLOCATION &&
          i < m_num_steps) {
        auto c = radau_collocation_points();
        for (int j = 0; j < 2; ++j) {
          callback(time + c[j] * dt, m_stage_X[2 * i + j], m_U[i], dt);
        }
      }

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
  /// u at the last knot point only affects the trajectory with
  /// Hermite-Simpson collocation.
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

  // x at the two interior collocation points of each timestep for Radau
  // collocation
  gch::small_vector<State> m_stage_X;

  /// Returns the three-stage Radau IIA collocation points on [0, 1].
  ///
  /// @return The collocation points.
  static std::array<Scalar, 3> radau_collocation_points() {
    // https://en.wikipedia.org/wiki/List_of_Runge–Kutta_methods#Radau_IIA_methods
    using std::sqrt;
    return {(Scalar(4) - sqrt(Scalar(6))) / Scalar(10),
            (Scalar(4) + sqrt(Scalar(6))) / Scalar(10), Scalar(1)};
  }

  /// Creates decision variables with the same type and shape as a displacement.
  ///
  /// @param k The displacement.
  /// @return The decision variables, which are initialized to zero.
  template <typename T>
  T decision_variable_like(const T& k) {
    if constexpr (requires { k.linear(); }) {
      return T{decision_variable_like(k.linear()),
               decision_variable_like(k.angular())};
    } else if constexpr (requires { k.rows(); }) {
      return this->real_decision_variable(k.rows());
    } else {
      return this->real_decision_variable();
    }
  }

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
  /// @param timestep_method The timestep method.
  void constrain_dynamics(auto& dynamics, DynamicsType dynamics_type,
                          TimestepMethod timestep_method) {
    if (m_transcription_method == TranscriptionMethod::DIRECT_TRANSCRIPTION) {
      constrain_direct_transcription(dynamics, dynamics_type);
    } else if (m_transcription_method ==
               TranscriptionMethod::HERMITE_SIMPSON_COLLOCATION) {
      slp_assert(dynamics_type == DynamicsType::EXPLICIT_ODE);
      constrain_hermite_simpson_collocation(dynamics, timestep_method);
    } else if (m_transcription_method ==
               TranscriptionMethod::RADAU_COLLOCATION) {
      slp_assert(dynamics_type == DynamicsType::EXPLICIT_ODE);
      constrain_radau_collocation(dynamics);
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

  /// Applies Hermite-Simpson collocation dynamics constraints.
  ///
  /// @param dynamics The explicit ODE f(x, u) or f(t, x, u, dt).
  /// @param timestep_method The timestep method.
  void constrain_hermite_simpson_collocation(auto& dynamics,
                                             TimestepMethod timestep_method) {
    Real<Scalar> time{0};

    // ẋ at the end of a timestep equals ẋ at the start of the next one unless
    // the dynamics depend on dt and dt differs between them
    const bool reuse_xdot = std::invocable<decltype(dynamics), const State&,
                                           const RealVector<Scalar>&> ||
                            timestep_method != TimestepMethod::VARIABLE;

    auto displacement_rate = [](const auto& x, const auto& k,
                                const auto& xdot) {
      return detail::displacement_rate(x, k, xdot);
    };

    // Derivation at https://mec560sbu.github.io/2016/09/30/direct_collocation/
    //
    // The cubic polynomial is the displacement k(t) from the state at the start
    // of the timestep, so it also works for rotations and poses. k(t) is zero
    // at the start of the timestep.
    auto xdot_begin =
        evaluate<Derivative>(dynamics, time, m_X[0], m_U[0], dt()[0, 0]);
    for (int i = 0; i < m_num_steps; ++i) {
      Real h = dt()[0, i];

      auto t_begin = time;
      auto t_end = t_begin + h;

      const auto& x_begin = m_X[i];
      const auto& x_end = m_X[i + 1];

      const auto& u_begin = m_U[i];
      const auto& u_end = m_U[i + 1];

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

      xdot_begin = reuse_xdot ? xdot_end
                              : evaluate<Derivative>(dynamics, time, x_end,
                                                     u_end, dt()[0, i + 1]);
    }
  }

  /// Applies Radau collocation dynamics constraints.
  ///
  /// @param dynamics The explicit ODE f(x, u) or f(t, x, u, dt).
  void constrain_radau_collocation(auto& dynamics) {
    // Derivation at
    // https://www.do-mpc.com/en/latest/theory_orthogonal_collocation.html
    //
    // The cubic polynomial is the displacement k(t) from the state at the start
    // of the timestep, so it also works for rotations and poses. k(t) is zero
    // at the start of the timestep.
    //
    // The polynomial through k at the start of the timestep and its three
    // collocation points has derivative Σₘ Dⱼₘ kₘ / h at collocation point j,
    // where D is the differentiation matrix of the Lagrange basis on the nodes
    // {0, c₁, c₂, c₃} computed from barycentric weights. See equations (3.2),
    // (9.4), and (9.5) of
    // https://people.maths.ox.ac.uk/trefethen/barycentric.pdf.
    auto c = radau_collocation_points();
    std::array<Scalar, 4> nodes{Scalar(0), c[0], c[1], c[2]};

    std::array<Scalar, 4> weights;
    for (int k = 0; k < 4; ++k) {
      weights[k] = Scalar(1);
      for (int m = 0; m < 4; ++m) {
        if (m != k) {
          weights[k] /= nodes[k] - nodes[m];
        }
      }
    }

    std::array<std::array<Scalar, 4>, 4> D;
    for (int j = 0; j < 4; ++j) {
      D[j][j] = Scalar(0);
      for (int k = 0; k < 4; ++k) {
        if (k != j) {
          D[j][k] = weights[k] / weights[j] / (nodes[j] - nodes[k]);
          D[j][j] -= D[j][k];
        }
      }
    }

    Real<Scalar> time{0};

    for (int i = 0; i < m_num_steps; ++i) {
      Real h = dt()[0, i];

      const auto& x_begin = m_X[i];
      const auto& x_end = m_X[i + 1];
      const auto& u = m_U[i];

      const Derivative k_end = Components::displacement(x_begin, x_end);

      // Each interior collocation point's displacement is a fraction of k_end
      // plus a decision variable offset, so its state starts between the
      // timestep's endpoint states when the offset starts at zero
      auto interior_displacement = [&](Scalar c_j) -> Derivative {
        return Components::map(
            [&](const auto&, const auto& k_end) {
              return k_end * Real{c_j} + decision_variable_like(k_end);
            },
            x_begin, k_end);
      };
      const std::array<Derivative, 3> k{interior_displacement(c[0]),
                                        interior_displacement(c[1]), k_end};

      for (int j = 0; j < 2; ++j) {
        m_stage_X.push_back(Components::map(
            [](const auto& x, const auto& k) { return detail::displace(x, k); },
            x_begin, k[j]));
      }

      for (int j = 0; j < 3; ++j) {
        const State& x = j < 2 ? m_stage_X[2 * i + j] : x_end;
        const Derivative xdot =
            evaluate<Derivative>(dynamics, time + c[j] * h, x, u, h);

        const auto& D_j = D[j + 1];
        const Derivative kdot = Components::map(
            [&](const auto&, const auto& k_1, const auto& k_2,
                const auto& k_3) {
              return k_1 * (D_j[1] / h) + k_2 * (D_j[2] / h) +
                     k_3 * (D_j[3] / h);
            },
            x_begin, k[0], k[1], k[2]);

        this->subject_to(detail::StateComponents<Derivative>::equal(
            kdot, Components::map(
                      [](const auto& x, const auto& k, const auto& xdot) {
                        return detail::displacement_rate(x, k, xdot);
                      },
                      x_begin, k[j], xdot)));
      }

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
