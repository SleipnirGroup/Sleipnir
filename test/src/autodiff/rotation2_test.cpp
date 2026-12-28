// Copyright (c) Sleipnir contributors

#include <cmath>
#include <numbers>

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/gradient.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation2.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Rotation2 - Default value and set_value", "[Rotation2]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto z = problem.rotation2_decision_variable();

  CHECK(z.value() == T(0));
  CHECK(z.angle().value() == T(0));

  constexpr T tolerance = rounding_tolerance<T>(10);

  z.set_value(T(0.5));
  CHECK_THAT(z.value(), WithinAbs(T(0.5), tolerance));
  CHECK_THAT(z.angle().value(), WithinAbs(T(0.5), tolerance));

  using std::cos;
  using std::sin;
  slp::Real<T> c = z.cos();
  slp::Real<T> s = z.sin();
  CHECK_THAT(c.value(), WithinAbs(cos(T(0.5)), tolerance));
  CHECK_THAT(s.value(), WithinAbs(sin(T(0.5)), tolerance));

  // Angles are reported in (−π, π]
  z.set_value(T(4));
  CHECK_THAT(z.value(), WithinAbs(T(4) - T(2 * std::numbers::pi), tolerance));
}

TEMPLATE_TEST_CASE("Rotation2 - Parameter", "[Rotation2]", SCALAR_TYPES) {
  using T = TestType;
  using enum slp::ExpressionType;

  slp::Problem<T> problem;
  auto z = problem.rotation2_parameter();

  CHECK(z.value() == T(0));
  CHECK(z.cos().type() == PARAMETER);
  CHECK(z.sin().type() == PARAMETER);

  z.set_value(T(0.5));
  CHECK_THAT(z.value(), WithinAbs(T(0.5), rounding_tolerance<T>(10)));
}

TEMPLATE_TEST_CASE("Rotation2 - Operations", "[Rotation2]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto z1 = problem.rotation2_decision_variable();
  auto v = problem.unit_vector_decision_variable(2);
  z1.set_value(T(0.7));
  v.set_value(Eigen::Vector2<T>{T(0.6), T(0.8)});
  slp::Rotation2 z2{T(-2.1)};

  constexpr T tolerance = rounding_tolerance<T>(50);

  // Composition adds angles, and inversion negates them
  CHECK_THAT((z1 * z2).value(), WithinAbs(T(0.7 - 2.1), tolerance));
  CHECK_THAT(z1.inverse().value(), WithinAbs(T(-0.7), tolerance));
  CHECK_THAT((z1 * z1.inverse()).value(), WithinAbs(T(0), tolerance));

  using std::cos;
  using std::sin;
  const Eigen::Matrix2<T> R{{cos(T(0.7)), -sin(T(0.7))},
                            {sin(T(0.7)), cos(T(0.7))}};
  CHECK_THAT(z1.to_matrix().value(), WithinAbs(R, tolerance));

  // Rotating a UnitVector returns a UnitVector
  slp::UnitVector<T> rotated_v = z1 * v;
  Eigen::VectorX<T> rotated_v_expected = R * Eigen::Vector2<T>{T(0.6), T(0.8)};
  CHECK_THAT(rotated_v.value(), WithinAbs(rotated_v_expected, tolerance));

  // Rotating a vector returns a vector
  const Eigen::Vector2<T> p{T(1.5), T(-2)};
  slp::RealVector<T> rotated_p = z1 * p;
  Eigen::Vector2<T> rotated_p_expected = R * p;
  CHECK_THAT(rotated_p.value(), WithinAbs(rotated_p_expected, tolerance));
}

TEMPLATE_TEST_CASE("Rotation2 - Equality constraint", "[Rotation2]",
                   SCALAR_TYPES) {
  using T = TestType;

  constexpr T tolerance = rounding_tolerance<T>(50);

  // The constraint is the relative angle, even across ±π
  slp::Rotation2 z1{T(3)};
  slp::Rotation2 z2{T(-3)};
  auto c = z1 == z2;
  REQUIRE(c.constraints.size() == 1);
  CHECK_THAT(c.constraints[0].value(),
             WithinAbs(T(6) - T(2 * std::numbers::pi), tolerance));
}

TEMPLATE_TEST_CASE("Rotation2 - Equality constraint from the opposite heading",
                   "[Rotation2]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto pose = problem.pose2_decision_variable();

  // The initial heading is 0, opposite the constrained heading
  problem.minimize(
      (pose.translation() - Eigen::Vector2<T>{T(1), T(2)}).squared_norm());
  problem.subject_to(pose.rotation() == slp::Rotation2{T(std::numbers::pi)});

  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONLINEAR);
  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  using std::abs;
  CHECK_THAT(abs(pose.rotation().value()),
             WithinAbs(T(std::numbers::pi), solution_tolerance<T>(1)));
  CHECK_THAT(pose.translation()[0].value(),
             WithinAbs(T(1), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Rotation2 - Tolerance wrapping past pi", "[Rotation2]",
                   SCALAR_TYPES) {
  using T = TestType;

  using std::cos;
  using std::sin;

  // The allowed headings are 3 ± 0.3 rad, which wraps past π. The cost pulls
  // the heading toward −2.5 rad, past the upper end at 3.3 rad.
  slp::Problem<T> problem;
  auto z = problem.rotation2_decision_variable();
  z.set_value(T(3));
  problem.minimize(-(z.cos() * cos(T(-2.5)) + z.sin() * sin(T(-2.5))));
  auto error = z.relative_to(slp::Rotation2{T(3)}).angle();
  problem.subject_to(slp::bounds(T(-0.3), error, T(0.3)));

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // The active bound's multiplier is |sin(3.3 + 2.5)| ≈ 0.46, so the
  // interior-point slack at convergence is about tolerance/0.46
  CHECK_THAT(z.value(), WithinAbs(T(3.3 - 2 * std::numbers::pi),
                                  solution_tolerance<T>(5)));
}

TEMPLATE_TEST_CASE("Rotation2 - relative_to()", "[Rotation2]", SCALAR_TYPES) {
  using T = TestType;

  constexpr T tolerance = rounding_tolerance<T>(50);

  // The relative angle wraps only when the rotations are opposite
  slp::Rotation2 z1{T(3)};
  slp::Rotation2 z2{T(-3)};
  CHECK_THAT(z1.relative_to(z2).value(),
             WithinAbs(T(6) - T(2 * std::numbers::pi), tolerance));
}

TEMPLATE_TEST_CASE("Rotation2 - angle() gradient", "[Rotation2]",
                   SCALAR_TYPES) {
  using T = TestType;
  using std::cos;
  using std::sin;

  slp::Problem<T> problem;
  auto z = problem.rotation2_decision_variable();
  slp::RealVector<T> wrt{{z.cos()}, {z.sin()}};
  slp::Gradient g{z.angle(), wrt};

  // ∂θ/∂(cos θ, sin θ) = (−sin θ, cos θ) on the unit circle
  for (T θ : {T(-3), T(-1), T(0), T(0.5), T(2)}) {
    z.set_value(θ);
    Eigen::VectorX<T> expected{{-sin(θ), cos(θ)}};
    CHECK_THAT(Eigen::VectorX<T>{g.value()},
               WithinAbs(expected, rounding_tolerance<T>(5)));
  }
}

TEMPLATE_TEST_CASE("Rotation2 - Constructor from a Real angle", "[Rotation2]",
                   SCALAR_TYPES) {
  using T = TestType;

  using std::cos;
  using std::sin;

  slp::Problem<T> problem;
  auto θ = problem.real_decision_variable();
  θ.set_value(T(2.5));
  slp::Rotation2 z{θ};

  constexpr T tolerance = rounding_tolerance<T>(10);
  CHECK_THAT(z.value(), WithinAbs(T(2.5), tolerance));
  CHECK_THAT(z.angle().value(), WithinAbs(T(2.5), tolerance));

  // The rotation depends on θ
  θ.set_value(T(-1));
  CHECK_THAT(z.value(), WithinAbs(T(-1), tolerance));
  slp::Real<T> c = z.cos();
  CHECK_THAT(c.value(), WithinAbs(cos(T(-1)), tolerance));

  // Constants still use the Scalar constructor
  CHECK_THAT(slp::Rotation2{T(0.5)}.value(), WithinAbs(T(0.5), tolerance));
}
