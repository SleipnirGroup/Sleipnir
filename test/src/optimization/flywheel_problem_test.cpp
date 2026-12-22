// Copyright (c) Sleipnir contributors

#include <chrono>
#include <cmath>
#include <format>
#include <fstream>

#include <Eigen/Core>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "flywheel_util.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Problem - Flywheel", "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr std::chrono::duration<T> TOTAL_TIME{T(5)};
  constexpr std::chrono::duration<T> dt{T(0.005)};
  constexpr int N = static_cast<int>(TOTAL_TIME / dt);

  // Flywheel model:
  // States: [velocity]
  // Inputs: [voltage]
  using std::exp;
  T A = exp(-dt.count());
  T B = T(1) - exp(-dt.count());

  slp::Problem<T> problem;
  auto X = problem.real_decision_variable(1, N + 1);
  auto U = problem.real_decision_variable(1, N);

  // Dynamics constraint
  for (int k = 0; k < N; ++k) {
    problem.subject_to(X.col(k + 1) == A * X.col(k) + B * U.col(k));
  }

  // State and input constraints
  problem.subject_to(X.col(0) == T(0));
  problem.subject_to(slp::bounds(T(-12), U, T(12)));

  // Cost function - minimize error
  constexpr Eigen::Matrix<T, 1, 1> r{{T(10)}};
  slp::Real J = T(0);
  for (int k = 0; k < N + 1; ++k) {
    J += (r - X.col(k)).T() * (r - X.col(k));
  }
  problem.minimize(J);

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::LINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  auto [X_ref, U_ref] = optimal_flywheel_trajectory(A, B, r[0], T(12), N);

  // The cost depends on uₖ only through the B·uₖ it adds to xₖ₊₁, so U is
  // determined 1/B times less precisely than X
  const T x_tolerance = solution_tolerance<T>(1000);
  const T u_tolerance = x_tolerance / B;

  // Verify initial state
  CHECK_THAT(X.value(0, 0), WithinAbs(T(0), solution_tolerance<T>(1)));

  // Verify solution
  for (int k = 0; k < N + 1; ++k) {
    INFO(std::format("  k = {}", k));

    CHECK_THAT(X.value(0, k), WithinAbs(X_ref(k), x_tolerance));
    if (k < N) {
      CHECK_THAT(U.value(0, k), WithinAbs(U_ref(k), u_tolerance));
    }
  }

  // Log states for offline viewing
  std::ofstream states{"Problem - Flywheel states.csv"};
  if (states.is_open()) {
    states << "Time (s),Velocity (rad/s)\n";

    for (int k = 0; k < N + 1; ++k) {
      states << std::format("{},{}\n", T(k) * dt.count(), X.value(0, k));
    }
  }

  // Log inputs for offline viewing
  std::ofstream inputs{"Problem - Flywheel inputs.csv"};
  if (inputs.is_open()) {
    inputs << "Time (s),Voltage (V)\n";

    for (int k = 0; k < N + 1; ++k) {
      if (k < N) {
        inputs << std::format("{},{}\n", T(k) * dt.count(), U.value(0, k));
      } else {
        inputs << std::format("{},{}\n", T(k) * dt.count(), T(0));
      }
    }
  }
}
