// Copyright (c) Sleipnir contributors

// GCC reports the fixed-size 3x3 SelfAdjointEigenSolver's eigenvalues as
// maybe-uninitialized after construction, which computes them
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

#include <cmath>
#include <concepts>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

namespace {

/// Checks whether lhs == rhs is well-formed.
///
/// @tparam L Operator left-hand side type.
/// @tparam R Operator right-hand side type.
template <typename L, typename R>
concept EqualityComparable = requires(L lhs, R rhs) { lhs == rhs; };

/// Checks whether lhs <= rhs is well-formed.
///
/// @tparam L Operator left-hand side type.
/// @tparam R Operator right-hand side type.
template <typename L, typename R>
concept LessEqualComparable = requires(L lhs, R rhs) { lhs <= rhs; };

using UV = slp::UnitVector<double>;
using VM = slp::RealMatrix<double>;

// A unit vector equals only another unit vector or a constant direction
static_assert(EqualityComparable<UV, UV>);
static_assert(EqualityComparable<UV, Eigen::Vector3d>);
static_assert(EqualityComparable<Eigen::Vector3d, UV>);
static_assert(!EqualityComparable<UV, VM>);
static_assert(!EqualityComparable<VM, UV>);
static_assert(!EqualityComparable<UV, slp::Real<double>>);
static_assert(!EqualityComparable<slp::Real<double>, UV>);

// Inequalities are componentwise bounds
static_assert(LessEqualComparable<UV, VM>);
static_assert(LessEqualComparable<VM, UV>);

}  // namespace

TEMPLATE_TEST_CASE("UnitVector - Values and operators", "[UnitVector]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto n = problem.unit_vector_decision_variable(3);
  auto m = problem.unit_vector_decision_variable(3);

  CHECK(n.rows() == 3);
  CHECK(n.cols() == 1);
  CHECK(n.value() == Eigen::Vector3<T>{T(1), T(0), T(0)});

  // set_value() normalizes
  n.set_value(Eigen::Vector3<T>{T(0), T(3), T(4)});
  CHECK_THAT(n.value(), WithinAbs(Eigen::Vector3<T>{T(0), T(0.6), T(0.8)},
                                  rounding_tolerance<T>(20)));
  m.set_value(Eigen::Vector3<T>{T(0), T(0), T(1)});

  constexpr T tolerance = rounding_tolerance<T>(20);
  const Eigen::Vector3<T> n_value{T(0), T(0.6), T(0.8)};
  const Eigen::Vector3<T> m_value{T(0), T(0), T(1)};

  // Element access and iteration
  CHECK_THAT(n.value(1), WithinAbs(T(0.6), tolerance));
  int count = 0;
  for ([[maybe_unused]]
       const auto& elem : n) {
    ++count;
  }
  CHECK(count == 3);

  // Closed operations
  slp::UnitVector<T> neg_n = -n;
  CHECK_THAT(neg_n.value(), WithinAbs(-n_value, tolerance));

  // Operations that drop to RealMatrix
  const Eigen::Matrix3<T> A{
      {T(1), T(2), T(3)}, {T(4), T(5), T(6)}, {T(7), T(8), T(10)}};
  slp::Real s{T(2)};

  CHECK_THAT((A * n).value(), WithinAbs(A * n_value, tolerance));
  CHECK_THAT((slp::RealMatrix<T>{A} * n).value(),
             WithinAbs(A * n_value, tolerance));
  CHECK_THAT((n_value.asDiagonal() * n).value(),
             WithinAbs(n_value.asDiagonal() * n_value, tolerance));
  CHECK_THAT((T(2) * n).value(), WithinAbs(T(2) * n_value, tolerance));
  CHECK_THAT((n * T(2)).value(), WithinAbs(T(2) * n_value, tolerance));
  CHECK_THAT((s * n).value(), WithinAbs(T(2) * n_value, tolerance));
  CHECK_THAT((n * s).value(), WithinAbs(T(2) * n_value, tolerance));
  CHECK_THAT((n / T(2)).value(), WithinAbs(n_value / T(2), tolerance));
  CHECK_THAT((n + m).value(), WithinAbs(n_value + m_value, tolerance));
  CHECK_THAT((n - m).value(), WithinAbs(n_value - m_value, tolerance));
  CHECK_THAT((n + m_value).value(), WithinAbs(n_value + m_value, tolerance));
  CHECK_THAT((m_value - n).value(), WithinAbs(m_value - n_value, tolerance));
  CHECK_THAT((n - slp::RealMatrix<T>{m_value}).value(),
             WithinAbs(n_value - m_value, tolerance));
  CHECK_THAT((n.T() * m).value(0), WithinAbs(n_value.dot(m_value), tolerance));
  CHECK_THAT(n.dot(m).value(), WithinAbs(n_value.dot(m_value), tolerance));

  // Implicit conversion
  slp::RealMatrix<T> n_matrix = n;
  CHECK_THAT(n_matrix.value(), WithinAbs(n_value, tolerance));
}

TEMPLATE_TEST_CASE("UnitVector - Equality constraint", "[UnitVector]",
                   SCALAR_TYPES) {
  using T = TestType;
  using std::acos;
  using std::hypot;

  slp::Problem<T> problem;
  auto a = problem.unit_vector_decision_variable(3);
  auto b = problem.unit_vector_decision_variable(3);
  a.set_value(Eigen::Vector3<T>{T(0.6), T(0.8), T(0)});
  b.set_value(Eigen::Vector3<T>{T(0.6), T(0.8), T(0)});

  constexpr T tolerance = rounding_tolerance<T>(50);

  // Unit vectors in ℝ³ have two degrees of freedom
  auto c = a == b;
  CHECK(c.constraints.size() == 2);
  for (auto& constraint : c.constraints) {
    CHECK_THAT(constraint.value(), WithinAbs(T(0), tolerance));
  }

  // The components are the logarithm map, so their norm is the angle
  b.set_value(Eigen::Vector3<T>{T(0), T(0.8), T(0.6)});
  T expected_angle = acos(T(0.64));
  for (auto&& constraints : {a == b, a == Eigen::Vector3<T>{T(0), T(4), T(3)},
                             Eigen::Vector3<T>{T(0), T(4), T(3)} == a}) {
    REQUIRE(constraints.constraints.size() == 2);
    T norm = hypot(slp::Real{constraints.constraints[0]}.value(),
                   slp::Real{constraints.constraints[1]}.value());
    CHECK_THAT(norm, WithinAbs(expected_angle, tolerance));
  }

  // The opposite vector isn't a solution
  b.set_value(Eigen::Vector3<T>{T(-0.6), T(-0.8), T(0.01)});
  auto opposite = a == b;
  T norm = hypot(slp::Real{opposite.constraints[0]}.value(),
                 slp::Real{opposite.constraints[1]}.value());
  CHECK(norm > T(3));
}

TEMPLATE_TEST_CASE("UnitVector - Equality constraint with a constant direction",
                   "[UnitVector]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Matrix3<T> A{
      {T(2), T(-1), T(0.5)}, {T(-1), T(3), T(0.25)}, {T(0.5), T(0.25), T(1)}};

  // The direction is nearly opposite the initial value e₁
  const Eigen::Vector3<T> d{T(-1), T(0.2), T(-0.1)};

  slp::Problem<T> problem;
  auto n = problem.unit_vector_decision_variable(3);
  problem.minimize(n.T() * A * n);
  problem.subject_to(n == d);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  Eigen::Vector3<T> n_value = n.value();
  CHECK_THAT(n_value, WithinAbs(Eigen::Vector3<T>{d.normalized()},
                                solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE(
    "UnitVector - Equality constraint between two decision variables",
    "[UnitVector]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Matrix3<T> A{
      {T(2), T(-1), T(0.5)}, {T(-1), T(3), T(0.25)}, {T(0.5), T(0.25), T(1)}};

  slp::Problem<T> problem;
  auto a = problem.unit_vector_decision_variable(3);
  auto b = problem.unit_vector_decision_variable(3);
  a.set_value(Eigen::Vector3<T>{T(1), T(0.3), T(0)});
  b.set_value(Eigen::Vector3<T>{T(0.2), T(1), T(0.4)});
  problem.minimize(a.T() * A * a + b.T() * A * b);
  problem.subject_to(a == b);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3<T>> eigensolver{A};
  Eigen::Vector3<T> a_value = a.value();
  Eigen::Vector3<T> b_value = b.value();
  CHECK_THAT(a_value.dot(b_value), WithinAbs(T(1), solution_tolerance<T>(1)));
  CHECK_THAT(a_value.dot(A * a_value),
             WithinAbs(eigensolver.eigenvalues()[0], solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("UnitVector - Tolerance", "[UnitVector]", SCALAR_TYPES) {
  using T = TestType;

  using std::cos;

  // The cost pulls the vector toward e₃, and the constraint keeps it within
  // 0.3 rad of e₁
  slp::Problem<T> problem;
  auto n = problem.unit_vector_decision_variable(3);
  problem.minimize(-n[2]);
  problem.subject_to(n.dot(Eigen::Vector3<T>::UnitX()) >= cos(T(0.3)));

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  CHECK_THAT(n.value(0), WithinAbs(cos(T(0.3)), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("UnitVector - Parameter", "[UnitVector]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto n = problem.unit_vector_decision_variable(3);
  auto target = problem.unit_vector_parameter(3);

  CHECK(target.value() == Eigen::Vector3<T>{T(1), T(0), T(0)});
  CHECK(target[0].type() == slp::ExpressionType::PARAMETER);

  problem.minimize(-n.dot(target));

  // set_value() normalizes
  for (const auto& value : {Eigen::Vector3<T>{T(1), T(2), T(2)},
                            Eigen::Vector3<T>{T(-3), T(0), T(4)}}) {
    target.set_value(value);
    CHECK_THAT(Eigen::Vector3<T>{target.value()},
               WithinAbs(Eigen::Vector3<T>{value.normalized()},
                         rounding_tolerance<T>(20)));

    CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

    CHECK_THAT(Eigen::Vector3<T>{n.value()},
               WithinAbs(Eigen::Vector3<T>{value.normalized()},
                         solution_tolerance<T>(1)));
  }
}

TEMPLATE_TEST_CASE("UnitVector - Deduction from Eigen", "[UnitVector]",
                   SCALAR_TYPES) {
  using T = TestType;

  static_assert(std::same_as<decltype(slp::UnitVector{Eigen::Vector3<T>{}}),
                             slp::UnitVector<T>>);
}
