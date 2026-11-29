// Copyright (c) Sleipnir contributors

#include <chrono>
#include <cmath>
#include <cstddef>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <gch/small_vector.hpp>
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

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

template <typename T>
void single_integrator_time_varying_test(
    slp::TranscriptionMethod transcription_method) {
  slp::detail::scope_exit exit{
      [] { CHECK(slp::detail::global_pool_resource().blocks_in_use() == 0u); }};

  constexpr int N = 10;
  constexpr std::chrono::duration<T> dt{T(0.1)};

  // dx/dt = t + u
  slp::OCP<T> problem{
      1,
      1,
      dt,
      N,
      [&](slp::Real<T> t, [[maybe_unused]] const slp::RealVector<T>& x,
          const slp::RealVector<T>& u, slp::Real<T> h) {
        CHECK(h.value() == dt.count());
        slp::RealVector<T> xdot{1};
        xdot[0] = t + u[0];
        return xdot;
      },
      slp::DynamicsType::EXPLICIT_ODE,
      slp::TimestepMethod::FIXED,
      transcription_method};
  problem.constrain_initial_state(T(0));
  problem.constrain_final_state(T(2));

  // t contributes 1/2 to the final state, so a constant input of 3/2
  // contributes the rest. The cost is zero there for every transcription
  // method.
  slp::Real J{T(0)};
  for (auto& u : problem.U()) {
    J += dt.count() * pow(u[0] - T(1.5), T(2));
  }
  problem.minimize(J);

  gch::small_vector<T> expected_times;
  for (int k = 0; k < N + 1; ++k) {
    expected_times.push_back(T(k) * dt.count());
    if (transcription_method == slp::TranscriptionMethod::RADAU_COLLOCATION &&
        k < N) {
      // Add Radau collocation's interior points
      using std::sqrt;
      expected_times.push_back((T(k) + (T(4) - sqrt(T(6))) / T(10)) *
                               dt.count());
      expected_times.push_back((T(k) + (T(4) + sqrt(T(6))) / T(10)) *
                               dt.count());
    }
  }

  gch::small_vector<T> times;
  problem.for_each_step(
      [&](slp::Real<T> t, const slp::RealVector<T>&, const slp::RealVector<T>&,
          const slp::Real<T>&) { times.push_back(t.value()); });
  REQUIRE(times.size() == expected_times.size());
  for (size_t i = 0; i < times.size(); ++i) {
    CHECK_THAT(times[i],
               WithinAbs(expected_times[i], solution_tolerance<T>(1)));
  }

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::LINEAR);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::NONE);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // Verify solution
  auto& X = problem.X();
  auto& U = problem.U();
  for (int k = 0; k < N + 1; ++k) {
    const T t = T(k) * dt.count();
    CHECK_THAT(X[k].value(0),
               WithinAbs(t * t / T(2) + T(1.5) * t, solution_tolerance<T>(1)));
  }
  for (int k = 0; k < N + 1; ++k) {
    CHECK_THAT(U[k].value(0), WithinAbs(T(1.5), solution_tolerance<T>(1)));
  }
}

TEMPLATE_TEST_CASE("OCP - Single integrator with time-varying dynamics",
                   "[OCP]", SCALAR_TYPES) {
  using T = TestType;

  single_integrator_time_varying_test<T>(
      slp::TranscriptionMethod::DIRECT_TRANSCRIPTION);
  single_integrator_time_varying_test<T>(
      slp::TranscriptionMethod::HERMITE_SIMPSON_COLLOCATION);
  single_integrator_time_varying_test<T>(
      slp::TranscriptionMethod::RADAU_COLLOCATION);
  single_integrator_time_varying_test<T>(
      slp::TranscriptionMethod::SINGLE_SHOOTING);
}
