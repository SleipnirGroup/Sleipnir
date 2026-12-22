// Copyright (c) Sleipnir contributors

#include <chrono>
#include <format>
#include <fstream>

#include <Eigen/Core>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "differential_drive_util.hpp"
#include "lerp.hpp"
#include "rk4.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Problem - Differential drive", "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr std::chrono::duration<T> TOTAL_TIME{T(5)};
  constexpr std::chrono::duration<T> dt{T(0.05)};
  constexpr int N = static_cast<int>(TOTAL_TIME / dt);

  constexpr T u_max(12);  // V

  constexpr Eigen::Vector<T, 5> x_initial{{T(0), T(0), T(0), T(0), T(0)}};
  constexpr Eigen::Vector<T, 5> x_final{{T(1), T(1), T(0), T(0), T(0)}};

  slp::Problem<T> problem;

  // x = [x, y, heading, left velocity, right velocity]ᵀ
  auto X = problem.real_decision_variable(5, N + 1);

  // Initial guess
  for (int k = 0; k < N; ++k) {
    X[0, k].set_value(lerp(x_initial[0], x_final[0], T(k) / T(N)));
    X[1, k].set_value(lerp(x_initial[1], x_final[1], T(k) / T(N)));
  }

  // u = [left voltage, right voltage]ᵀ
  auto U = problem.real_decision_variable(2, N);

  // Initial conditions
  problem.subject_to(X.col(0) == x_initial);

  // Final conditions
  problem.subject_to(X.col(N) == x_final);

  // Input constraints
  problem.subject_to(slp::bounds(-u_max, U, u_max));

  // Dynamics constraints - RK4 integration
  for (int k = 0; k < N; ++k) {
    problem.subject_to(
        X.col(k + 1) ==
        rk4<T, decltype(DifferentialDriveUtil<T>::dynamics_variable),
            slp::RealVector<T>, slp::RealVector<T>>(
            DifferentialDriveUtil<T>::dynamics_variable, X.col(k), U.col(k),
            dt));
  }

  // Minimize sum squared states and inputs
  slp::Real J = T(0);
  for (int k = 0; k < N; ++k) {
    J += X.col(k).T() * X.col(k) + U.col(k).T() * U.col(k);
  }
  problem.minimize(J);

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify initial state
  CHECK_THAT(X.value(0, 0), WithinAbs(x_initial[0], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(1, 0), WithinAbs(x_initial[1], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(2, 0), WithinAbs(x_initial[2], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(3, 0), WithinAbs(x_initial[3], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(4, 0), WithinAbs(x_initial[4], solution_tolerance<T>(1)));

  // Verify solution
  for (int k = 0; k < N; ++k) {
    INFO(std::format("  k = {}", k));

    // Input constraints
    CHECK(U[0, k].value() >= -u_max);
    CHECK(U[0, k].value() <= u_max);
    CHECK(U[1, k].value() >= -u_max);
    CHECK(U[1, k].value() <= u_max);

    // Dynamics constraints
    Eigen::Vector<T, 5> expected_x_k1 =
        rk4<T>(DifferentialDriveUtil<T>::dynamics_scalar, X.col(k).value(),
               U.col(k).value(), dt);
    Eigen::Vector<T, 5> actual_x_k1 = X.col(k + 1).value();
    for (int row = 0; row < actual_x_k1.rows(); ++row) {
      INFO(std::format("  x({}) @ k = {}", row, k));
      CHECK_THAT(actual_x_k1[row],
                 WithinAbs(expected_x_k1[row], solution_tolerance<T>(1)));
    }
  }

  // Verify final state
  CHECK_THAT(X.value(0, N), WithinAbs(x_final[0], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(1, N), WithinAbs(x_final[1], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(2, N), WithinAbs(x_final[2], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(3, N), WithinAbs(x_final[3], solution_tolerance<T>(1)));
  CHECK_THAT(X.value(4, N), WithinAbs(x_final[4], solution_tolerance<T>(1)));

  // Log states for offline viewing
  std::ofstream states{"Problem - Differential drive states.csv"};
  if (states.is_open()) {
    states << "Time (s),X position (m),Y position (m),Heading (rad),Left "
              "velocity (m/s),Right velocity (m/s)\n";

    for (int k = 0; k < N + 1; ++k) {
      states << std::format("{},{},{},{},{},{}\n", T(k) * dt.count(),
                            X.value(0, k), X.value(1, k), X.value(2, k),
                            X.value(3, k), X.value(4, k));
    }
  }

  // Log inputs for offline viewing
  std::ofstream inputs{"Problem - Differential drive inputs.csv"};
  if (inputs.is_open()) {
    inputs << "Time (s),Left voltage (V),Right voltage (V)\n";

    for (int k = 0; k < N + 1; ++k) {
      if (k < N) {
        inputs << std::format("{},{},{}\n", T(k) * dt.count(), U.value(0, k),
                              U.value(1, k));
      } else {
        inputs << std::format("{},{},{}\n", T(k) * dt.count(), T(0), T(0));
      }
    }
  }
}
