// Copyright (c) Sleipnir contributors

#include <format>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/optimization/control/rk4.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "attitude_util.hpp"
#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Problem - Attitude kinematics", "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  // Rotate from the identity to a target in N steps with the least angular
  // velocity effort, which is a constant angular velocity
  constexpr int N = 10;
  constexpr T dt(0.1);  // s
  const slp::Rotation3<T> initial{Eigen::Quaternion<T>::Identity()};
  const Eigen::Vector3<T> rvec{T(0.5), T(2), T(-1)};
  const slp::Rotation3<T> target{rvec};

  slp::Problem<T> problem;

  std::vector<slp::Rotation3<T>> R;
  for (int k = 0; k < N + 1; ++k) {
    R.push_back(problem.rotation3_decision_variable());
  }
  auto U = problem.real_decision_variable(3, N);

  // Initial and final states
  problem.subject_to(R[0] == initial);
  problem.subject_to(R[N] == target);

  // Dynamics
  for (int k = 0; k < N; ++k) {
    problem.subject_to(R[k + 1] == R[k] * slp::Rotation3<T>{U.col(k) * dt});
  }

  problem.minimize(U.squared_norm());

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::NONE);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify solution
  for (int k = 0; k < N; ++k) {
    INFO(std::format("  k = {}", k));
    CHECK_THAT(U.col(k).value(),
               WithinAbs(Eigen::MatrixX<T>{rvec / (T(N) * dt)},
                         solution_tolerance<T>(10)));
  }
}

TEMPLATE_TEST_CASE("Problem - Tumbling rigid body", "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr int N = 50;
  constexpr T dt(0.02);  // s

  const typename AttitudeUtil<T>::State x_initial{
      slp::Rotation3{Eigen::Quaternion<T>::Identity()},
      slp::RealVector<T>{AttitudeUtil<T>::ω_tumbling}};

  slp::Problem<T> problem;

  std::vector<typename AttitudeUtil<T>::State> x;
  for (int k = 0; k < N + 1; ++k) {
    x.emplace_back(problem.rotation3_decision_variable(),
                   problem.real_decision_variable(3));
  }
  auto U = problem.real_decision_variable(3, N);

  // Initial state
  problem.subject_to(std::get<0>(x[0]) == std::get<0>(x_initial));
  problem.subject_to(std::get<1>(x[0]) == std::get<1>(x_initial));

  // Dynamics
  for (int k = 0; k < N; ++k) {
    auto [R, ω] = slp::rk4(AttitudeUtil<T>::dynamics, x[k], U.col(k), dt);
    problem.subject_to(std::get<0>(x[k + 1]) == R);
    problem.subject_to(std::get<1>(x[k + 1]) == ω);
  }

  // Minimize torque effort. The optimal torque is zero because the final state
  // is free
  problem.minimize(U.squared_norm());

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::NONE);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify initial state
  CHECK_THAT(std::get<0>(x[0]).to_matrix().value(),
             WithinAbs(std::get<0>(x_initial).to_matrix().value(),
                       solution_tolerance<T>(2)));
  CHECK_THAT(std::get<1>(x[0]).value(),
             WithinAbs(Eigen::MatrixX<T>{AttitudeUtil<T>::ω_tumbling},
                       solution_tolerance<T>(1)));

  // Verify solution
  for (int k = 0; k < N; ++k) {
    INFO(std::format("  k = {}", k));

    const Eigen::Vector3<T> τ = U.col(k).value();
    CHECK_THAT(Eigen::MatrixX<T>{τ}, WithinAbs(Eigen::MatrixX<T>::Zero(3, 1),
                                               solution_tolerance<T>(10)));

    // Dynamics constraints
    auto [expected_R, expected_ω] = AttitudeUtil<T>::simulate(x[k], τ, dt);
    CHECK_THAT(std::get<0>(x[k + 1]).to_matrix().value(),
               WithinAbs(expected_R.to_matrix().value(), T(1e-4)));
    CHECK_THAT(std::get<1>(x[k + 1]).value(),
               WithinAbs(expected_ω.value(), T(1e-4)));
  }
}
