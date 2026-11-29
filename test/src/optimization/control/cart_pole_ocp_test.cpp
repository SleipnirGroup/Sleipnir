// Copyright (c) Sleipnir contributors

#include <chrono>
#include <format>
#include <fstream>
#include <numbers>
#include <string_view>

#include <Eigen/Core>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/control/dynamics_type.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/control/timestep_method.hpp>
#include <sleipnir/optimization/control/transcription_method.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "cart_pole_util.hpp"
#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "lerp.hpp"
#include "radau_iia.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

template <typename T>
void cart_pole_test(std::string_view test_name,
                    slp::TranscriptionMethod transcription_method) {
  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr std::chrono::duration<T> TOTAL_TIME{T(5)};
  constexpr std::chrono::duration<T> dt{T(0.05)};
  constexpr int N = static_cast<int>(TOTAL_TIME / dt);

  constexpr T u_max(20);  // N
  constexpr T d_max(2);   // m

  constexpr Eigen::Vector4<T> x_initial{{T(0), T(0), T(0), T(0)}};
  constexpr Eigen::Vector4<T> x_final{{T(1), T(std::numbers::pi), T(0), T(0)}};

  slp::OCP<T> problem(4, 1, dt, N, CartPoleUtil<T>::dynamics_variable,
                      slp::DynamicsType::EXPLICIT_ODE,
                      slp::TimestepMethod::FIXED, transcription_method);

  // x = [q, q̇]ᵀ = [x, θ, ẋ, θ̇]ᵀ
  auto X = problem.X();

  // Initial guess
  for (int k = 0; k < N + 1; ++k) {
    X[k][0].set_value(lerp(x_initial[0], x_final[0], T(k) / T(N)));
    X[k][1].set_value(lerp(x_initial[1], x_final[1], T(k) / T(N)));
  }

  // Initial conditions
  problem.constrain_initial_state(x_initial);

  // Final conditions
  problem.constrain_final_state(x_final);

  // Cart position constraints
  problem.for_each_step([&](const slp::RealVector<T>& x,
                            [[maybe_unused]]
                            const slp::RealVector<T>& u) {
    problem.subject_to(slp::bounds(T(0), x[0], d_max));
  });

  // Input constraints
  problem.set_lower_input_bound(-u_max);
  problem.set_upper_input_bound(u_max);

  // u = f_x
  auto U = problem.U();

  // Minimize sum squared inputs
  slp::Real J = T(0);
  for (int k = 0; k < N; ++k) {
    J += U[k].T() * U[k];
  }
  problem.minimize(J);

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify initial state
  CHECK_THAT(X[0].value(0), WithinAbs(x_initial[0], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(1), WithinAbs(x_initial[1], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(2), WithinAbs(x_initial[2], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(3), WithinAbs(x_initial[3], solution_tolerance<T>(1)));

  // Verify solution
  for (int k = 0; k < N; ++k) {
    INFO(std::format("  k = {}", k));

    // Cart position constraints
    CHECK(X[k].value(0) >= -solution_tolerance<T>(1));
    CHECK(X[k].value(0) <= d_max + solution_tolerance<T>(1));

    // Input constraints
    CHECK(U[k].value(0) >= -u_max - solution_tolerance<T>(1));
    CHECK(U[k].value(0) <= u_max + solution_tolerance<T>(1));

    if (transcription_method == slp::TranscriptionMethod::RADAU_COLLOCATION) {
      // Dynamics constraints
      //
      // Radau collocation's state at the end of a step equals one step of the
      // three-stage Radau IIA method with the step's input held constant.
      CHECK_THAT(
          X[k + 1].value(),
          WithinAbs(Eigen::MatrixX<T>{radau_iia<T>(
                        CartPoleUtil<T>::dynamics_variable, X[k].value(),
                        U[k].value(),
                        std::chrono::duration<T>{problem.dt().value(0, k)})},
                    solution_tolerance<T>(1)));

      continue;
    }

    // Dynamics constraints
    //
    // Hermite-Simpson collocation interpolates linearly between inputs. The
    // tolerance allows for its integration error.
    CHECK_THAT(X[k + 1].value(),
               WithinAbs(Eigen::MatrixX<T>{CartPoleUtil<T>::simulate(
                             X[k].value(), U[k].value(), U[k + 1].value(),
                             problem.dt().value(0, k))},
                         T(5e-4)));
  }

  // Verify final state
  CHECK_THAT(X[N].value(0),
             WithinAbs(x_final[0],
                       solution_tolerance<T>(1, SolutionType::DEGENERATE)));
  CHECK_THAT(X[N].value(1), WithinAbs(x_final[1], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(2), WithinAbs(x_final[2], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(3), WithinAbs(x_final[3], solution_tolerance<T>(1)));

  // Log states for offline viewing
  std::ofstream states{std::format("{} states.csv", test_name)};
  if (states.is_open()) {
    states << "Time (s),Cart position (m),Pole angle (rad),Cart velocity (m/s),"
              "Pole angular velocity (rad/s)\n";

    T time(0);
    for (int k = 0; k < N + 1; ++k) {
      states << std::format("{},{},{},{},{}\n", time, X[k].value(0),
                            X[k].value(1), X[k].value(2), X[k].value(3));

      time += problem.dt().value(0, k);
    }
  }

  // Log inputs for offline viewing
  std::ofstream inputs{std::format("{} inputs.csv", test_name)};
  if (inputs.is_open()) {
    inputs << "Time (s),Cart force (N)\n";

    T time(0);
    for (int k = 0; k < N + 1; ++k) {
      inputs << std::format("{},{}\n", time, U[k].value(0));

      time += problem.dt().value(0, k);
    }
  }
}

TEMPLATE_TEST_CASE("OCP - Cart-pole: Hermite-Simpson collocation", "[OCP]",
                   SCALAR_TYPES) {
  cart_pole_test<TestType>(
      "OCP - Cart-pole Hermite-Simpson collocation",
      slp::TranscriptionMethod::HERMITE_SIMPSON_COLLOCATION);
}

TEMPLATE_TEST_CASE("OCP - Cart-pole: Radau collocation", "[OCP]",
                   SCALAR_TYPES) {
  cart_pole_test<TestType>("OCP - Cart-pole Radau collocation",
                           slp::TranscriptionMethod::RADAU_COLLOCATION);
}
