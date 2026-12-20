// Copyright (c) Sleipnir contributors

#include <array>
#include <concepts>
#include <tuple>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>

#include "catch_string_converters.hpp"
#include "scalar_types.hpp"

TEMPLATE_TEST_CASE("Real - Default constructor", "[Real]", SCALAR_TYPES) {
  using T = TestType;

  slp::Real<T> a;
  CHECK(a.value() == T(0));
  CHECK(a.type() == slp::ExpressionType::LINEAR);
}

TEMPLATE_TEST_CASE("Real - Constant constructor", "[Real]", SCALAR_TYPES) {
  using T = TestType;

  // float
  slp::Real<T> a{1.0};
  CHECK(a.value() == T(1));
  CHECK(a.type() == slp::ExpressionType::CONSTANT);

  // int
  slp::Real<T> b{2};
  CHECK(b.value() == T(2));
  CHECK(b.type() == slp::ExpressionType::CONSTANT);
}

TEMPLATE_TEST_CASE("Real - Set value", "[Real]", SCALAR_TYPES) {
  using T = TestType;

  slp::Real<T> a;

  a.set_value(T(1));
  CHECK(a.value() == T(1));

  a.set_value(T(2));
  CHECK(a.value() == T(2));
}

TEMPLATE_TEST_CASE("Real - Equality constraint", "[Real]", SCALAR_TYPES) {
  using T = TestType;

  constexpr std::array args{std::tuple{T(1), T(1)}, std::tuple{T(1), T(2)},
                            std::tuple{T(2), T(1)}};

  // T-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{T{lhs} == slp::Real{rhs}} == (lhs == rhs));
  }

  // Real-T
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real{lhs} == T{rhs}} == (lhs == rhs));
  }

  // Real-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real{lhs} == slp::Real{rhs}} == (lhs == rhs));
  }
}

// The solver treats a < constraint the same as a <= constraint, but the
// boolean conversion distinguishes them
TEMPLATE_TEST_CASE("Real - Inequality constraint", "[Real]", SCALAR_TYPES) {
  using T = TestType;

  constexpr std::array args{std::tuple{T(1), T(1)}, std::tuple{T(1), T(2)},
                            std::tuple{T(2), T(1)}};

  // T-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{T{lhs} < slp::Real<T>{rhs}} == (lhs < rhs));
    CHECK(bool{T{lhs} <= slp::Real{rhs}} == (lhs <= rhs));
    CHECK(bool{T{lhs} > slp::Real{rhs}} == (lhs > rhs));
    CHECK(bool{T{lhs} >= slp::Real{rhs}} == (lhs >= rhs));
  }

  // Real-T
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real{lhs} < T{rhs}} == (lhs < rhs));
    CHECK(bool{slp::Real{lhs} <= T{rhs}} == (lhs <= rhs));
    CHECK(bool{slp::Real{lhs} > T{rhs}} == (lhs > rhs));
    CHECK(bool{slp::Real{lhs} >= T{rhs}} == (lhs >= rhs));
  }

  // Real-Real
  for (const auto& [lhs, rhs] : args) {
    CHECK(bool{slp::Real{lhs} < slp::Real<T>{rhs}} == (lhs < rhs));
    CHECK(bool{slp::Real{lhs} <= slp::Real{rhs}} == (lhs <= rhs));
    CHECK(bool{slp::Real{lhs} > slp::Real{rhs}} == (lhs > rhs));
    CHECK(bool{slp::Real{lhs} >= slp::Real{rhs}} == (lhs >= rhs));
  }
}

TEMPLATE_TEST_CASE("Real - Equality constraint concatenation", "[Real]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::EqualityConstraints eq1 = slp::Real<T>{1} == slp::Real<T>{1};
  slp::EqualityConstraints eq2 = slp::Real<T>{1} == slp::Real<T>{2};
  slp::EqualityConstraints eqs{eq1, eq2};

  CHECK(eq1.constraints.size() == 1);
  CHECK(eq2.constraints.size() == 1);
  CHECK(eqs.constraints.size() == 2);

  CHECK(eqs.constraints[0].value() == eq1.constraints[0].value());
  CHECK(eqs.constraints[1].value() == eq2.constraints[0].value());

  CHECK(bool{eq1});
  CHECK_FALSE(bool{eq2});
  CHECK_FALSE(bool{eqs});
}

TEMPLATE_TEST_CASE("Real - Inequality constraint concatenation", "[Real]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::InequalityConstraints ineq1 = slp::Real<T>{2} < slp::Real<T>{1};
  slp::InequalityConstraints ineq2 = slp::Real<T>{1} < slp::Real<T>{2};
  slp::InequalityConstraints ineqs{ineq1, ineq2};

  CHECK(ineq1.constraints.size() == 1);
  CHECK(ineq2.constraints.size() == 1);
  CHECK(ineqs.constraints.size() == 2);

  CHECK(ineqs.constraints[0].value() == ineq1.constraints[0].value());
  CHECK(ineqs.constraints[1].value() == ineq2.constraints[0].value());

  CHECK_FALSE(bool{ineq1});
  CHECK(bool{ineq2});
  CHECK_FALSE(bool{ineqs});

  // Each constraint keeps its own strictness
  slp::InequalityConstraints strict = slp::Real<T>{1} < slp::Real<T>{1};
  slp::InequalityConstraints non_strict = slp::Real<T>{1} <= slp::Real<T>{1};
  CHECK_FALSE(bool{slp::InequalityConstraints{strict, non_strict}});
  CHECK_FALSE(bool{slp::InequalityConstraints{non_strict, strict}});
  CHECK(bool{slp::InequalityConstraints{non_strict, non_strict}});
  CHECK(bool{slp::InequalityConstraints{ineq2, non_strict}});
}

TEMPLATE_TEST_CASE("Real - Deduction", "[Real]", SCALAR_TYPES) {
  using T = TestType;

  slp::RealMatrix<T> mat{{T(1)}};
  static_assert(std::same_as<decltype(slp::Real{mat}), slp::Real<T>>);

  static_assert(std::same_as<decltype(slp::Real{1.0f}), slp::Real<float>>);
  static_assert(std::same_as<decltype(slp::Real{1.0}), slp::Real<double>>);
  static_assert(std::same_as<decltype(slp::Real{1}), slp::Real<int>>);
}
