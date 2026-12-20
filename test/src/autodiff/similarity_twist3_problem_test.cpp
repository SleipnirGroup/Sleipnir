// Copyright (c) Sleipnir contributors

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/similarity3.hpp>
#include <sleipnir/autodiff/similarity_twist3.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE(
    "Problem - SimilarityTwist3 between two similarity transforms",
    "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Vector3<T> v_true{T(1), T(-2), T(0.5)};
  const Eigen::Vector3<T> ω_true{T(0.3), T(-1.2), T(2)};
  const T σ_true(-0.4);

  const slp::Similarity3 start{
      Eigen::Vector3<T>{T(-1), T(0.5), T(2)},
      Eigen::Quaternion<T>{Eigen::AngleAxis<T>{
          T(1), Eigen::Vector3<T>{T(0), T(1), T(1)}.normalized()}},
      T(1.5)};
  const auto end = start * slp::SimilarityTwist3{v_true, ω_true, σ_true}.exp();

  slp::Problem<T> problem;
  slp::SimilarityTwist3 twist{problem.real_decision_variable(3),
                              problem.real_decision_variable(3),
                              problem.real_decision_variable()};
  problem.subject_to(start * twist.exp() == end);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  CHECK_THAT(twist.linear().value(),
             WithinAbs(Eigen::MatrixX<T>{v_true}, solution_tolerance<T>(1)));
  CHECK_THAT(twist.angular().value(),
             WithinAbs(Eigen::MatrixX<T>{ω_true}, solution_tolerance<T>(1)));
  slp::Real<T> log_scale = twist.log_scale();
  CHECK_THAT(log_scale.value(), WithinAbs(σ_true, solution_tolerance<T>(1)));
}
