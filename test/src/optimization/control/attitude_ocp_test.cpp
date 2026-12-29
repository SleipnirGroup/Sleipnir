// Copyright (c) Sleipnir contributors

#include <chrono>
#include <cmath>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <gch/small_vector.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/optimization/control/dynamics_type.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/control/timestep_method.hpp>
#include <sleipnir/optimization/control/transcription_method.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/util/detail/pool.hpp>
#include <sleipnir/util/detail/scope_exit.hpp>

#include "attitude_util.hpp"
#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

template <typename T>
void attitude_kinematics_test(auto dynamics, slp::DynamicsType dynamics_type,
                              slp::TranscriptionMethod transcription_method) {
  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  // Rotate from the identity to a target in N steps with the least angular
  // velocity effort, which is a constant angular velocity
  constexpr int N = 10;
  constexpr std::chrono::duration<T> dt{T(0.1)};
  const slp::Rotation3<T> initial{Eigen::Quaternion<T>::Identity()};
  const Eigen::Vector3<T> rvec{T(0.5), T(2), T(-1)};
  const slp::Rotation3<T> target{rvec};

  slp::OCP problem{
      [](auto& problem) { return problem.rotation3_decision_variable(); },
      3,
      dt,
      N,
      dynamics,
      dynamics_type,
      slp::TimestepMethod::FIXED,
      transcription_method};
  problem.constrain_initial_state(initial);
  problem.constrain_final_state(target);

  auto& U = problem.U();

  // Hermite-Simpson collocation interpolates linearly between inputs, so
  // integrate the cost with the trapezoidal rule
  slp::Real J{T(0)};
  if (transcription_method ==
      slp::TranscriptionMethod::HERMITE_SIMPSON_COLLOCATION) {
    for (int k = 0; k < N; ++k) {
      J += T(0.5) * (U[k].squared_norm() + U[k + 1].squared_norm());
    }
  } else {
    for (auto& u : U) {
      J += u.squared_norm();
    }
  }
  problem.minimize(J);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  CHECK(problem.X().size() == N + 1);
  for (int k = 0; k < N; ++k) {
    CHECK_THAT(U[k].value(),
               WithinAbs(Eigen::MatrixX<T>{rvec / (T(N) * dt.count())},
                         solution_tolerance<T>(10)));
  }
}

TEMPLATE_TEST_CASE("OCP - Attitude kinematics", "[OCP]", SCALAR_TYPES) {
  using T = TestType;

  auto ode = [](const slp::Rotation3<T>&, const slp::RealVector<T>& u) {
    return u;
  };
  auto discrete = [](const slp::Real<T>&, const slp::Rotation3<T>& x,
                     const slp::RealVector<T>& u, const slp::Real<T>& dt) {
    return x * slp::Rotation3<T>{u * dt};
  };

  using enum slp::DynamicsType;
  using enum slp::TranscriptionMethod;
  attitude_kinematics_test<T>(ode, EXPLICIT_ODE, DIRECT_TRANSCRIPTION);
  attitude_kinematics_test<T>(ode, EXPLICIT_ODE, HERMITE_SIMPSON_COLLOCATION);
  attitude_kinematics_test<T>(ode, EXPLICIT_ODE, RADAU_COLLOCATION);
  attitude_kinematics_test<T>(ode, EXPLICIT_ODE, SINGLE_SHOOTING);
  attitude_kinematics_test<T>(discrete, DISCRETE, DIRECT_TRANSCRIPTION);
  attitude_kinematics_test<T>(discrete, DISCRETE, SINGLE_SHOOTING);
}

template <typename T>
void tumbling_rigid_body_test(slp::TranscriptionMethod transcription_method) {
  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  using State = typename AttitudeUtil<T>::State;

  const State x_initial{slp::Rotation3{Eigen::Quaternion<T>::Identity()},
                        slp::RealVector<T>{AttitudeUtil<T>::ω_tumbling}};
  const State x_final =
      AttitudeUtil<T>::simulate(x_initial, Eigen::Vector3<T>::Zero(), T(1));

  // Final state's error after N timesteps over 1 s. The timesteps are long
  // enough that truncation error dominates rounding error, even for Radau
  // collocation with float.
  gch::small_vector<T> errors;
  for (int N : {2, 4}) {
    slp::OCP problem{[](slp::Problem<T>& problem) {
                       return State{problem.rotation3_decision_variable(),
                                    problem.real_decision_variable(3)};
                     },
                     3,
                     std::chrono::duration<T>{T(1) / T(N)},
                     N,
                     AttitudeUtil<T>::dynamics,
                     slp::DynamicsType::EXPLICIT_ODE,
                     slp::TimestepMethod::FIXED,
                     transcription_method};
    problem.constrain_initial_state(x_initial);

    // Minimize torque effort. The optimal torque is zero because the final
    // state is free
    slp::Real J{T(0)};
    for (auto& u : problem.U()) {
      J += u.squared_norm();
    }
    problem.minimize(J);

    CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
    CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
    CHECK(problem.inequality_constraint_type() == slp::ExpressionType::NONE);

    REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

    auto [R, ω] = problem.final_state();
    auto R_error = R.relative_to(std::get<0>(x_final)).to_vector();
    slp::RealVector<T> ω_error = ω - std::get<1>(x_final);

    Eigen::Vector<T, 6> x_error;
    x_error << R_error.value(), ω_error.value();
    errors.push_back(x_error.template lpNorm<Eigen::Infinity>());
  }

  // Every transcription method is at least 4th-order accurate
  using std::log2;
  CHECK(log2(errors[0] / errors[1]) > T(3.5));
}

TEMPLATE_TEST_CASE("OCP - Tumbling rigid body", "[OCP]", SCALAR_TYPES) {
  using T = TestType;

  using enum slp::TranscriptionMethod;
  tumbling_rigid_body_test<T>(DIRECT_TRANSCRIPTION);
  tumbling_rigid_body_test<T>(HERMITE_SIMPSON_COLLOCATION);
  tumbling_rigid_body_test<T>(RADAU_COLLOCATION);
  tumbling_rigid_body_test<T>(SINGLE_SHOOTING);
}
