// Copyright (c) Sleipnir contributors

#include <chrono>
#include <format>
#include <fstream>
#include <string>

#include <Eigen/Core>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose2.hpp>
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
#include "differential_drive_util.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

template <typename T>
void differential_drive_test(std::string test_name,
                             slp::TranscriptionMethod transcription_method) {
  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr int N = 50;

  constexpr std::chrono::duration<T> min_timestep{T(0.05)};
  constexpr Eigen::Vector2<T> u_min{{T(-12), T(-12)}};
  constexpr Eigen::Vector2<T> u_max{{T(12), T(12)}};

  const slp::RealVector<T> at_rest{Eigen::Vector2<T>::Zero()};
  const typename DifferentialDriveUtil<T>::State x_initial{
      slp::Pose2{Eigen::Vector2<T>{T(0), T(0)}, T(0)}, at_rest};
  const typename DifferentialDriveUtil<T>::State x_final{
      slp::Pose2{Eigen::Vector2<T>{T(1), T(1)}, T(0)}, at_rest};

  slp::OCP problem{[](slp::Problem<T>& problem) {
                     return typename DifferentialDriveUtil<T>::State{
                         problem.pose2_decision_variable(),
                         problem.real_decision_variable(2)};
                   },
                   2,
                   min_timestep,
                   N,
                   DifferentialDriveUtil<T>::dynamics,
                   slp::DynamicsType::EXPLICIT_ODE,
                   slp::TimestepMethod::VARIABLE_SINGLE,
                   transcription_method};

  auto& X = problem.X();
  auto& U = problem.U();

  // Seed the min time formulation with lerp between waypoints
  for (int k = 0; k < N + 1; ++k) {
    std::get<0>(X[k]).translation().set_value(
        Eigen::Vector2<T>::Constant(T(k) / T(N + 1)));
  }

  problem.constrain_initial_state(x_initial);
  problem.constrain_final_state(x_final);

  problem.set_lower_input_bound(u_min);
  problem.set_upper_input_bound(u_max);

  problem.set_min_timestep(min_timestep);
  problem.set_max_timestep(std::chrono::duration<T>{T(3)});

  // Set up cost
  problem.minimize(problem.dt() * Eigen::Vector<T, N + 1>::Ones());

  CHECK(problem.cost_function_type() == slp::ExpressionType::LINEAR);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify initial and final states
  CHECK_THAT(std::get<0>(X[0]).to_matrix().value(),
             WithinAbs(std::get<0>(x_initial).to_matrix().value(),
                       solution_tolerance<T>(2)));
  CHECK_THAT(std::get<1>(X[0]).value(), WithinAbs(Eigen::MatrixX<T>::Zero(2, 1),
                                                  solution_tolerance<T>(1)));
  CHECK_THAT(std::get<0>(X[N]).to_matrix().value(),
             WithinAbs(std::get<0>(x_final).to_matrix().value(),
                       solution_tolerance<T>(2)));
  CHECK_THAT(std::get<1>(X[N]).value(), WithinAbs(Eigen::MatrixX<T>::Zero(2, 1),
                                                  solution_tolerance<T>(1)));

  // Verify solution
  for (int k = 0; k < N; ++k) {
    INFO(std::format("  k = {}", k));

    // Input constraints
    const Eigen::Vector2<T> u = U[k].value();
    for (int row = 0; row < u.rows(); ++row) {
      CHECK(u[row] >= u_min[row]);
      CHECK(u[row] <= u_max[row]);
    }

    // Dynamics constraints
    //
    // Hermite-Simpson collocation interpolates linearly between inputs. The
    // other transcription methods hold them constant. The tolerances allow for
    // each method's integration error.
    Eigen::Vector2<T> u_end = u;
    T tolerance(5e-3);
    if (transcription_method ==
        slp::TranscriptionMethod::HERMITE_SIMPSON_COLLOCATION) {
      u_end = U[k + 1].value();
      tolerance = T(5e-4);
    }
    auto [expected_pose, expected_velocity] =
        DifferentialDriveUtil<T>::simulate(X[k], u, u_end,
                                           problem.dt().value(0, k));
    CHECK_THAT(std::get<0>(X[k + 1]).to_matrix().value(),
               WithinAbs(expected_pose.to_matrix().value(), tolerance));
    CHECK_THAT(std::get<1>(X[k + 1]).value(),
               WithinAbs(expected_velocity.value(), tolerance));
  }

  // Log states for offline viewing
  std::ofstream states{std::format("{} states.csv", test_name)};
  if (states.is_open()) {
    states << "Time (s),X position (m),Y position (m),Heading (rad),Left "
              "velocity (m/s),Right velocity (m/s)\n";

    T time(0);
    for (int k = 0; k < N + 1; ++k) {
      auto& [pose, velocity] = X[k];
      states << std::format(
          "{},{},{},{},{},{}\n", time, pose.translation().value(0),
          pose.translation().value(1), pose.rotation().value(),
          velocity.value(0), velocity.value(1));

      time += problem.dt().value(0, k);
    }
  }

  // Log inputs for offline viewing
  std::ofstream inputs{std::format("{} inputs.csv", test_name)};
  if (inputs.is_open()) {
    inputs << "Time (s),Left voltage (V),Right voltage (V)\n";

    T time(0);
    for (int k = 0; k < N + 1; ++k) {
      if (k < N) {
        inputs << std::format("{},{},{}\n", time, U[k].value(0), U[k].value(1));
      } else {
        inputs << std::format("{},{},{}\n", time, T(0), T(0));
      }

      time += problem.dt().value(0, k);
    }
  }
}

TEMPLATE_TEST_CASE("OCP - Differential drive", "[OCP]", SCALAR_TYPES) {
  using T = TestType;

  differential_drive_test<T>("OCP - Differential drive direct transcription",
                             slp::TranscriptionMethod::DIRECT_TRANSCRIPTION);
  differential_drive_test<T>(
      "OCP - Differential drive Hermite-Simpson collocation",
      slp::TranscriptionMethod::HERMITE_SIMPSON_COLLOCATION);
  differential_drive_test<T>("OCP - Differential drive Radau collocation",
                             slp::TranscriptionMethod::RADAU_COLLOCATION);
}
