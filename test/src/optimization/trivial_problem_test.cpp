// Copyright (c) Sleipnir contributors

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_string_converters.hpp"
#include "scalar_types.hpp"

TEMPLATE_TEST_CASE("Problem - Empty", "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  CHECK(problem.cost_function_type() == slp::ExpressionType::NONE);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONE);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::NONE);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);
}

TEMPLATE_TEST_CASE("Problem - No cost unconstrained 1", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto X = problem.real_decision_variable(2, 3);

  CHECK(problem.cost_function_type() == slp::ExpressionType::NONE);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONE);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::NONE);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  for (int row = 0; row < X.rows(); ++row) {
    for (int col = 0; col < X.cols(); ++col) {
      CHECK(X.value(row, col) == T(0));
    }
  }
}

TEMPLATE_TEST_CASE("Problem - No cost unconstrained 2", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto X = problem.real_decision_variable(2, 3);
  X.set_value(Eigen::Matrix<T, 2, 3>::Ones());

  CHECK(problem.cost_function_type() == slp::ExpressionType::NONE);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONE);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::NONE);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  for (int row = 0; row < X.rows(); ++row) {
    for (int col = 0; col < X.cols(); ++col) {
      CHECK(X.value(row, col) == T(1));
    }
  }
}
