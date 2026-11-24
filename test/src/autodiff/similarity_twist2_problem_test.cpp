// Copyright (c) Sleipnir contributors

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/similarity2.hpp>
#include <sleipnir/autodiff/similarity_twist2.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE(
    "Problem - SimilarityTwist2 between two similarity transforms",
    "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Vector2<T> v_true{T(1), T(-2)};
  const T θ_true(2);
  const T σ_true(-0.4);

  const slp::Similarity2 start{Eigen::Vector2<T>{T(-1), T(0.5)}, T(1), T(1.5)};
  const auto end = start * slp::SimilarityTwist2{v_true, θ_true, σ_true}.exp();

  slp::Problem<T> problem;
  slp::SimilarityTwist2 twist{problem.real_decision_variable(2),
                              problem.real_decision_variable(),
                              problem.real_decision_variable()};
  problem.subject_to(start * twist.exp() == end);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  CHECK_THAT(twist.linear().value(),
             WithinAbs(Eigen::MatrixX<T>{v_true}, solution_tolerance<T>(1)));
  slp::Real<T> angular = twist.angular();
  CHECK_THAT(angular.value(), WithinAbs(θ_true, solution_tolerance<T>(1)));
  slp::Real<T> log_scale = twist.log_scale();
  CHECK_THAT(log_scale.value(), WithinAbs(σ_true, solution_tolerance<T>(1)));
}
