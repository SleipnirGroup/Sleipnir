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
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/twist3.hpp>
#include <sleipnir/optimization/control/rk4.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "quadrotor_util.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Problem - Quadrotor", "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr int N = 80;
  constexpr T dt(0.025);  // s
  constexpr T u_max(3);   // N

  const slp::Twist3<T> at_rest{Eigen::Vector3<T>::Zero(),
                               Eigen::Vector3<T>::Zero()};

  // Recover from being nearly upside down and move to a new position and
  // heading
  const Eigen::Vector3<T> p_initial{T(0), T(0), T(0)};
  const Eigen::Quaternion<T> q_initial{
      Eigen::AngleAxis<T>{T(2.5), Eigen::Vector3<T>::UnitX()}};
  const Eigen::Vector3<T> p_final{T(1), T(1), T(1)};
  const Eigen::Quaternion<T> q_final{
      Eigen::AngleAxis<T>{T(1.5), Eigen::Vector3<T>::UnitZ()}};

  slp::Problem<T> problem;

  std::vector<typename QuadrotorUtil<T>::State> x;
  for (int k = 0; k < N + 1; ++k) {
    x.emplace_back(problem.pose3_decision_variable(),
                   slp::Twist3{problem.real_decision_variable(3),
                               problem.real_decision_variable(3)});

    // Interpolate between the initial and final poses
    auto& pose = std::get<0>(x[k]);
    const T t = T(k) / T(N);
    pose.translation().set_value(p_initial + t * (p_final - p_initial));
    pose.rotation().set_value(q_initial.slerp(t, q_final));
  }
  auto U = problem.real_decision_variable(4, N);
  U.set_value(Eigen::Matrix<T, 4, N>::Constant(QuadrotorUtil<T>::hover_thrust));

  // Initial and final states
  problem.subject_to(std::get<0>(x[0]) == slp::Pose3{p_initial, q_initial});
  problem.subject_to(std::get<1>(x[0]) == at_rest);
  problem.subject_to(std::get<0>(x[N]) == slp::Pose3{p_final, q_final});
  problem.subject_to(std::get<1>(x[N]) == at_rest);

  // Dynamics
  for (int k = 0; k < N; ++k) {
    auto [pose, velocity] =
        slp::rk4(QuadrotorUtil<T>::dynamics, x[k], U.col(k), dt);
    problem.subject_to(std::get<0>(x[k + 1]) == pose);
    problem.subject_to(std::get<1>(x[k + 1]) == velocity);
  }

  // Rotor limits
  problem.subject_to(slp::bounds(T(0), U, u_max));

  // Minimize thrust effort relative to hovering
  slp::Real J{T(0)};
  for (auto& u : U) {
    J += pow(u - QuadrotorUtil<T>::hover_thrust, T(2));
  }
  problem.minimize(J);

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify initial and final states
  CHECK_THAT(std::get<0>(x[0]).to_matrix().value(),
             WithinAbs(slp::Pose3{p_initial, q_initial}.to_matrix().value(),
                       solution_tolerance<T>(2)));
  CHECK_THAT(
      std::get<1>(x[0]).linear().value(),
      WithinAbs(Eigen::MatrixX<T>::Zero(3, 1), solution_tolerance<T>(1)));
  CHECK_THAT(
      std::get<1>(x[0]).angular().value(),
      WithinAbs(Eigen::MatrixX<T>::Zero(3, 1), solution_tolerance<T>(1)));
  CHECK_THAT(std::get<0>(x[N]).to_matrix().value(),
             WithinAbs(slp::Pose3{p_final, q_final}.to_matrix().value(),
                       solution_tolerance<T>(2)));
  CHECK_THAT(
      std::get<1>(x[N]).linear().value(),
      WithinAbs(Eigen::MatrixX<T>::Zero(3, 1), solution_tolerance<T>(1)));
  CHECK_THAT(
      std::get<1>(x[N]).angular().value(),
      WithinAbs(Eigen::MatrixX<T>::Zero(3, 1), solution_tolerance<T>(1)));

  // Verify solution
  for (int k = 0; k < N; ++k) {
    INFO(std::format("  k = {}", k));

    // Input constraints
    const Eigen::Vector4<T> u = U.col(k).value();
    for (int row = 0; row < u.rows(); ++row) {
      CHECK(u[row] >= T(0));
      CHECK(u[row] <= u_max);
    }

    // Dynamics constraints
    auto [expected_pose, expected_velocity] =
        QuadrotorUtil<T>::simulate(x[k], u, u, dt);
    CHECK_THAT(std::get<0>(x[k + 1]).to_matrix().value(),
               WithinAbs(expected_pose.to_matrix().value(), T(1e-4)));
    CHECK_THAT(std::get<1>(x[k + 1]).linear().value(),
               WithinAbs(expected_velocity.linear().value(), T(1e-4)));
    CHECK_THAT(std::get<1>(x[k + 1]).angular().value(),
               WithinAbs(expected_velocity.angular().value(), T(1e-4)));
  }
}
