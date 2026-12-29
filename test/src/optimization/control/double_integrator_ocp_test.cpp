// Copyright (c) Sleipnir contributors

#include <chrono>
#include <format>
#include <tuple>

#include <Eigen/Core>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/slice.hpp>
#include <sleipnir/autodiff/twist2.hpp>
#include <sleipnir/optimization/control/dynamics_type.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/control/timestep_method.hpp>
#include <sleipnir/optimization/control/transcription_method.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

template <typename T>
void double_integrator_vector_state_test(
    slp::TranscriptionMethod transcription_method) {
  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr int N = 10;
  constexpr std::chrono::duration<T> dt{T(0.1)};

  const Eigen::Vector<T, 6> x_initial{T(0), T(0), T(0), T(0), T(0), T(0)};
  const Eigen::Vector<T, 6> x_final{T(1), T(-2), T(0.5), T(0), T(0), T(0)};

  slp::OCP<T> problem{
      6,
      3,
      dt,
      N,
      [](const slp::RealVector<T>& x, const slp::RealVector<T>& u) {
        return slp::RealVector<T>{slp::block<T>({{x[slp::last(3)]}, {u}})};
      },
      slp::DynamicsType::EXPLICIT_ODE,
      slp::TimestepMethod::FIXED,
      transcription_method};
  problem.constrain_initial_state(x_initial);
  problem.constrain_final_state(x_final);

  auto& X = problem.X();
  auto& U = problem.U();

  // Minimize sum squared inputs
  slp::Real J{T(0)};
  for (auto& u : U) {
    J += u.squared_norm();
  }
  problem.minimize(J);

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::LINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::NONE);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify initial state
  CHECK_THAT(X[0].value(0), WithinAbs(x_initial[0], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(1), WithinAbs(x_initial[1], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(2), WithinAbs(x_initial[2], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(3), WithinAbs(x_initial[3], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(4), WithinAbs(x_initial[4], solution_tolerance<T>(1)));
  CHECK_THAT(X[0].value(5), WithinAbs(x_initial[5], solution_tolerance<T>(1)));

  // Verify solution
  for (int k = 0; k < N; ++k) {
    // Dynamics constraints
    //
    // Over each timestep, the input is linear for Hermite-Simpson collocation
    // and constant for Radau collocation. The position is at most cubic, so
    // collocation is exact.
    constexpr T h = dt.count();
    Eigen::Vector<T, 6> x_k = X[k].value();
    Eigen::Vector3<T> p = x_k.template head<3>();
    Eigen::Vector3<T> v = x_k.template tail<3>();
    Eigen::Vector3<T> u_begin = U[k].value();
    Eigen::Vector3<T> u_end =
        transcription_method ==
                slp::TranscriptionMethod::HERMITE_SIMPSON_COLLOCATION
            ? Eigen::Vector3<T>{U[k + 1].value()}
            : u_begin;

    Eigen::Vector<T, 6> expected_x_k1;
    expected_x_k1 << p + h * v + h * h / T(6) * (T(2) * u_begin + u_end),
        v + h / T(2) * (u_begin + u_end);
    Eigen::Vector<T, 6> actual_x_k1 = X[k + 1].value();
    for (int row = 0; row < actual_x_k1.rows(); ++row) {
      INFO(std::format("  x({}) @ k = {}", row, k));
      CHECK_THAT(actual_x_k1[row],
                 WithinAbs(expected_x_k1[row], solution_tolerance<T>(1)));
    }
  }

  // Verify final state
  CHECK_THAT(X[N].value(0), WithinAbs(x_final[0], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(1), WithinAbs(x_final[1], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(2), WithinAbs(x_final[2], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(3), WithinAbs(x_final[3], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(4), WithinAbs(x_final[4], solution_tolerance<T>(1)));
  CHECK_THAT(X[N].value(5), WithinAbs(x_final[5], solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("OCP - Double integrator with vector state", "[OCP]",
                   SCALAR_TYPES) {
  using T = TestType;

  using enum slp::TranscriptionMethod;
  double_integrator_vector_state_test<T>(HERMITE_SIMPSON_COLLOCATION);
  double_integrator_vector_state_test<T>(RADAU_COLLOCATION);
}

template <typename T>
void double_integrator_tuple_state_test(
    slp::TranscriptionMethod transcription_method) {
  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr int N = 10;
  constexpr std::chrono::duration<T> dt{T(0.1)};

  const Eigen::Vector<T, 6> x_initial{T(0), T(0), T(0), T(0), T(0), T(0)};
  const Eigen::Vector<T, 6> x_final{T(1), T(-2), T(0.5), T(0), T(0), T(0)};

  // Position, heading, and velocity
  using State = std::tuple<slp::RealVector<T>, slp::Real<T>, slp::Twist2<T>>;

  slp::OCP problem{[](slp::Problem<T>& problem) {
                     return State{
                         problem.real_decision_variable(2),
                         problem.real_decision_variable(),
                         slp::Twist2<T>{problem.real_decision_variable(2),
                                        problem.real_decision_variable()}};
                   },
                   3,
                   dt,
                   N,
                   [](const State& x, const slp::RealVector<T>& u) {
                     const auto& v = std::get<2>(x);
                     return State{v.linear(), v.angular(),
                                  slp::Twist2<T>{u[slp::first(2)], u[2]}};
                   },
                   slp::DynamicsType::EXPLICIT_ODE,
                   slp::TimestepMethod::FIXED,
                   transcription_method};
  problem.constrain_initial_state(
      State{x_initial.template segment<2>(0), x_initial[2],
            slp::Twist2<T>{x_initial.template segment<2>(3), x_initial[5]}});
  problem.constrain_final_state(
      State{x_final.template segment<2>(0), x_final[2],
            slp::Twist2<T>{x_final.template segment<2>(3), x_final[5]}});

  auto& X = problem.X();
  auto& U = problem.U();

  // Minimize sum squared inputs
  slp::Real J{T(0)};
  for (auto& u : U) {
    J += u.squared_norm();
  }
  problem.minimize(J);

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::LINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::NONE);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify initial state
  CHECK_THAT(std::get<0>(X[0]).value(0),
             WithinAbs(x_initial[0], solution_tolerance<T>(1)));
  CHECK_THAT(std::get<0>(X[0]).value(1),
             WithinAbs(x_initial[1], solution_tolerance<T>(1)));
  CHECK_THAT(std::get<1>(X[0]).value(),
             WithinAbs(x_initial[2], solution_tolerance<T>(1)));
  CHECK_THAT(std::get<2>(X[0]).linear().value(0),
             WithinAbs(x_initial[3], solution_tolerance<T>(1)));
  CHECK_THAT(std::get<2>(X[0]).linear().value(1),
             WithinAbs(x_initial[4], solution_tolerance<T>(1)));
  CHECK_THAT(std::get<2>(X[0]).angular().value(),
             WithinAbs(x_initial[5], solution_tolerance<T>(1)));

  // Verify solution
  for (int k = 0; k < N; ++k) {
    // Dynamics constraints
    //
    // Over each timestep, the input is linear for Hermite-Simpson collocation
    // and constant for Radau collocation. The position is at most cubic, so
    // collocation is exact.
    constexpr T h = dt.count();
    Eigen::Vector<T, 6> x_k;
    x_k << std::get<0>(X[k]).value(), std::get<1>(X[k]).value(),
        std::get<2>(X[k]).linear().value(), std::get<2>(X[k]).angular().value();
    Eigen::Vector3<T> p = x_k.template head<3>();
    Eigen::Vector3<T> v = x_k.template tail<3>();
    Eigen::Vector3<T> u_begin = U[k].value();
    Eigen::Vector3<T> u_end =
        transcription_method ==
                slp::TranscriptionMethod::HERMITE_SIMPSON_COLLOCATION
            ? Eigen::Vector3<T>{U[k + 1].value()}
            : u_begin;

    Eigen::Vector<T, 6> expected_x_k1;
    expected_x_k1 << p + h * v + h * h / T(6) * (T(2) * u_begin + u_end),
        v + h / T(2) * (u_begin + u_end);
    Eigen::Vector<T, 6> actual_x_k1;
    actual_x_k1 << std::get<0>(X[k + 1]).value(), std::get<1>(X[k + 1]).value(),
        std::get<2>(X[k + 1]).linear().value(),
        std::get<2>(X[k + 1]).angular().value();
    for (int row = 0; row < actual_x_k1.rows(); ++row) {
      INFO(std::format("  x({}) @ k = {}", row, k));
      CHECK_THAT(actual_x_k1[row],
                 WithinAbs(expected_x_k1[row], solution_tolerance<T>(1)));
    }
  }

  // Verify final state
  CHECK_THAT(std::get<0>(X[N]).value(0),
             WithinAbs(x_final[0], solution_tolerance<T>(1)));
  CHECK_THAT(std::get<0>(X[N]).value(1),
             WithinAbs(x_final[1], solution_tolerance<T>(1)));
  CHECK_THAT(std::get<1>(X[N]).value(),
             WithinAbs(x_final[2], solution_tolerance<T>(1)));
  CHECK_THAT(std::get<2>(X[N]).linear().value(0),
             WithinAbs(x_final[3], solution_tolerance<T>(1)));
  CHECK_THAT(std::get<2>(X[N]).linear().value(1),
             WithinAbs(x_final[4], solution_tolerance<T>(1)));
  CHECK_THAT(std::get<2>(X[N]).angular().value(),
             WithinAbs(x_final[5], solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("OCP - Double integrator with tuple state", "[OCP]",
                   SCALAR_TYPES) {
  using T = TestType;

  using enum slp::TranscriptionMethod;
  double_integrator_tuple_state_test<T>(HERMITE_SIMPSON_COLLOCATION);
  double_integrator_tuple_state_test<T>(RADAU_COLLOCATION);
}

template <typename T>
void double_integrator_variable_timestep_test(
    slp::TranscriptionMethod transcription_method) {
  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr int N = 3;
  constexpr T velocity(2);  // m/s

  // Unevenly spaced, so each timestep has a different duration
  constexpr Eigen::Vector4<T> waypoints{T(0), T(1), T(4), T(6)};  // m

  slp::OCP<T> problem{
      2,
      1,
      std::chrono::duration<T>{T(1)},
      N,
      [](const slp::RealVector<T>& x, const slp::RealVector<T>& u) {
        return slp::RealVector<T>{{x[1]}, {u[0]}};
      },
      slp::DynamicsType::EXPLICIT_ODE,
      slp::TimestepMethod::VARIABLE,
      transcription_method};

  auto& X = problem.X();
  auto& U = problem.U();

  // Initial guess
  if (transcription_method != slp::TranscriptionMethod::SINGLE_SHOOTING) {
    for (int k = 0; k < N + 1; ++k) {
      X[k][0].set_value(waypoints[k]);
      X[k][1].set_value(velocity);
    }
  }

  // Pass through one waypoint per timestep at a constant velocity
  problem.constrain_initial_state(Eigen::Vector2<T>{waypoints[0], velocity});
  for (int k = 1; k < N + 1; ++k) {
    problem.subject_to(X[k] == Eigen::Vector2<T>{waypoints[k], velocity});
  }

  problem.set_min_timestep(std::chrono::duration<T>{T(0.1)});
  problem.set_max_timestep(std::chrono::duration<T>{T(5)});

  // Minimize sum squared inputs. The optimal input is zero because the velocity
  // is constant.
  slp::Real J{T(0)};
  for (auto& u : U) {
    J += u.squared_norm();
  }
  problem.minimize(J);

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify solution
  for (int k = 0; k < N + 1; ++k) {
    INFO(std::format("  k = {}", k));
    CHECK_THAT(X[k].value(0),
               WithinAbs(waypoints[k], solution_tolerance<T>(1)));
    CHECK_THAT(X[k].value(1), WithinAbs(velocity, solution_tolerance<T>(1)));
    CHECK_THAT(U[k].value(0), WithinAbs(T(0), solution_tolerance<T>(1)));
  }
  for (int k = 0; k < N; ++k) {
    INFO(std::format("  k = {}", k));
    CHECK_THAT(problem.dt().value(0, k),
               WithinAbs((waypoints[k + 1] - waypoints[k]) / velocity,
                         solution_tolerance<T>(1)));
  }
}

TEMPLATE_TEST_CASE("OCP - Double integrator with variable timestep", "[OCP]",
                   SCALAR_TYPES) {
  using T = TestType;

  // Hermite-Simpson collocation is omitted because its linear inputs allow
  // local minima
  using enum slp::TranscriptionMethod;
  double_integrator_variable_timestep_test<T>(DIRECT_TRANSCRIPTION);
  double_integrator_variable_timestep_test<T>(RADAU_COLLOCATION);
  double_integrator_variable_timestep_test<T>(SINGLE_SHOOTING);
}
