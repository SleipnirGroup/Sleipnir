// Copyright (c) Sleipnir contributors

// GCC 14 reports a 16-byte SSE packet read from a 12-byte VectorX<float> in a
// vectorized assignment loop branch that never executes for size 3
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wstringop-overread"
#endif

#include <cmath>
#include <limits>
#include <numbers>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/hessian.hpp>
#include <sleipnir/autodiff/jacobian.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Rotation3 - Default value and set_value", "[Rotation3]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto q = problem.rotation3_decision_variable();

  CHECK(q.value().w() == T(1));
  CHECK(q.value().vec().isZero());

  // set_value() normalizes
  q.set_value(Eigen::Quaternion<T>{T(2), T(0), T(0), T(0)});
  CHECK(q.value().w() == T(1));

  q.set_value(Eigen::Quaternion<T>{T(1), T(1), T(1), T(1)});
  CHECK_THAT(q.value().w(), WithinAbs(T(0.5), rounding_tolerance<T>(10)));
  CHECK_THAT(q.value().x(), WithinAbs(T(0.5), rounding_tolerance<T>(10)));
  CHECK_THAT(q.value().y(), WithinAbs(T(0.5), rounding_tolerance<T>(10)));
  CHECK_THAT(q.value().z(), WithinAbs(T(0.5), rounding_tolerance<T>(10)));
}

TEMPLATE_TEST_CASE("Rotation3 - Parameter", "[Rotation3]", SCALAR_TYPES) {
  using T = TestType;
  using std::sqrt;

  slp::Problem<T> problem;
  auto q = problem.rotation3_parameter();

  CHECK(q.value().coeffs() == Eigen::Quaternion<T>::Identity().coeffs());
  CHECK(q.w().type() == slp::ExpressionType::PARAMETER);

  // set_value() normalizes
  q.set_value(Eigen::Quaternion<T>{T(2), T(0), T(0), T(2)});
  CHECK_THAT(q.value().w(), WithinAbs(sqrt(T(0.5)), rounding_tolerance<T>(10)));
  CHECK_THAT(q.value().z(), WithinAbs(sqrt(T(0.5)), rounding_tolerance<T>(10)));
}

TEMPLATE_TEST_CASE("Rotation3 - Operations match Eigen", "[Rotation3]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto q1 = problem.rotation3_decision_variable();
  auto q2 = problem.rotation3_decision_variable();
  auto v = problem.unit_vector_decision_variable(3);

  const Eigen::Quaternion<T> q1_value{Eigen::AngleAxis<T>{
      T(0.7), Eigen::Vector3<T>{T(1), T(2), T(-1)}.normalized()}};
  const Eigen::Quaternion<T> q2_value{Eigen::AngleAxis<T>{
      T(-2.1), Eigen::Vector3<T>{T(0.5), T(-1), T(3)}.normalized()}};
  const Eigen::Vector3<T> v_value =
      Eigen::Vector3<T>{T(0.2), T(-0.9), T(0.4)}.normalized();
  const Eigen::Vector3<T> p_value{T(1.5), T(-2), T(0.5)};

  q1.set_value(q1_value);
  q2.set_value(q2_value);
  v.set_value(v_value);

  constexpr T tolerance = rounding_tolerance<T>(50);

  // Composition
  auto q12 = q1 * q2;
  auto q12_expected = q1_value * q2_value;
  CHECK_THAT(q12.value().coeffs(), WithinAbs(q12_expected.coeffs(), tolerance));

  // Inverse
  auto q1_inv = q1.inverse();
  CHECK_THAT(q1_inv.value().coeffs(),
             WithinAbs(q1_value.inverse().coeffs(), tolerance));
  CHECK_THAT((q1 * q1_inv).value().coeffs(),
             WithinAbs(Eigen::Quaternion<T>::Identity().coeffs(), tolerance));

  // Rotation matrix
  Eigen::Matrix3<T> R_expected = q1_value.toRotationMatrix();
  CHECK_THAT(q1.to_matrix().value(), WithinAbs(R_expected, tolerance));

  // Rotating a UnitVector returns a UnitVector
  slp::UnitVector<T> rotated_v = q1 * v;
  Eigen::VectorX<T> rotated_v_expected = q1_value * v_value;
  CHECK_THAT(rotated_v.value(), WithinAbs(rotated_v_expected, tolerance));

  // Rotating a vector returns a vector
  slp::RealVector<T> rotated_p = q1 * p_value;
  Eigen::Vector3<T> rotated_p_expected = q1_value * p_value;
  CHECK_THAT(rotated_p.value(), WithinAbs(rotated_p_expected, tolerance));
}

TEMPLATE_TEST_CASE("Rotation3 - Equality constraint", "[Rotation3]",
                   SCALAR_TYPES) {
  using T = TestType;

  constexpr T tolerance = rounding_tolerance<T>(50);

  // The constraint is the relative rotation vector, and q and −q are equal
  const Eigen::Quaternion<T> q{
      Eigen::AngleAxis<T>{T(0.5), Eigen::Vector3<T>::UnitZ()}};
  slp::Rotation3 q1{q};
  slp::Rotation3 q2{Eigen::Quaternion<T>{-q.coeffs()}};
  slp::Rotation3 q3{Eigen::Quaternion<T>::Identity()};
  auto c = q1 == q2;
  REQUIRE(c.constraints.size() == 3);
  for (auto& constraint : c.constraints) {
    CHECK_THAT(constraint.value(), WithinAbs(T(0), tolerance));
  }
  auto c_angle = q1 == q3;
  CHECK_THAT(c_angle.constraints[2].value(), WithinAbs(T(0.5), tolerance));
}

TEMPLATE_TEST_CASE("Rotation3 - Tolerance", "[Rotation3]", SCALAR_TYPES) {
  using T = TestType;

  using std::abs;
  using std::acos;

  // The cost pulls the rotation toward 2 rad about an axis, and the constraint
  // keeps it within 0.4 rad of the identity
  const Eigen::Quaternion<T> q_target{Eigen::AngleAxis<T>{
      T(2), Eigen::Vector3<T>{T(1), T(1), T(0)}.normalized()}};
  const slp::Rotation3 target{q_target};

  slp::Problem<T> problem;
  auto q = problem.rotation3_decision_variable();

  slp::Real<T> q_dot = q.w() * target.w() + q.x() * target.x() +
                       q.y() * target.y() + q.z() * target.z();
  problem.minimize(-q_dot * q_dot);
  auto error = q.relative_to(slp::Rotation3{Eigen::Quaternion<T>::Identity()})
                   .to_vector();
  problem.subject_to(error.squared_norm() <= T(0.4 * 0.4));

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  CHECK_THAT(T(2) * acos(abs(q.value().w())),
             WithinAbs(T(0.4), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Rotation3 - relative_to()", "[Rotation3]", SCALAR_TYPES) {
  using T = TestType;

  constexpr T tolerance = rounding_tolerance<T>(50);

  // other * this.relative_to(other) = this
  const Eigen::Quaternion<T> qa{Eigen::AngleAxis<T>{
      T(0.5), Eigen::Vector3<T>{T(1), T(2), T(0)}.normalized()}};
  const Eigen::Quaternion<T> qb{Eigen::AngleAxis<T>{
      T(-1.2), Eigen::Vector3<T>{T(0), T(-1), T(3)}.normalized()}};
  slp::Rotation3 q1{qa};
  slp::Rotation3 q2{qb};
  CHECK_THAT((q2 * q1.relative_to(q2)).value().coeffs(),
             WithinAbs(qa.coeffs(), tolerance));
  CHECK_THAT(q1.relative_to(slp::Rotation3{Eigen::Quaternion<T>::Identity()})
                 .value()
                 .coeffs(),
             WithinAbs(qa.coeffs(), tolerance));
}

TEMPLATE_TEST_CASE("Rotation3 - to_vector() value", "[Rotation3]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto q = problem.rotation3_decision_variable();
  auto r = q.to_vector();

  const Eigen::Vector3<T> axis =
      Eigen::Vector3<T>{T(1), T(-2), T(0.5)}.normalized();

  // Small angles use the series, and large angles use atan2
  auto angle = GENERATE(0.0, 1e-8, 1e-3, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0);

  for (T sign : {T(1), T(-1)}) {
    // q and −q give the same rotation vector
    Eigen::Quaternion<T> q_value{Eigen::AngleAxis<T>{T(angle), axis}};
    q_value.coeffs() *= sign;
    q.set_value(q_value);

    Eigen::MatrixX<T> expected = T(angle) * axis;
    CHECK_THAT(r.value(), WithinAbs(expected, rounding_tolerance<T>(50)));
  }
}

TEMPLATE_TEST_CASE("Rotation3 - to_vector() derivatives", "[Rotation3]",
                   SCALAR_TYPES) {
  using T = TestType;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  slp::Problem<T> problem;
  auto q = problem.rotation3_decision_variable();
  auto r = q.to_vector();
  slp::RealVector<T> wrt{{q.w()}, {q.x()}, {q.y()}, {q.z()}};

  // ‖r‖² = θ_sq, which is smooth near the identity
  slp::Real<T> θ_sq = r.squared_norm();

  slp::Jacobian J{r, wrt};
  slp::Hessian H{θ_sq, wrt};

  // At the identity, r ≈ 2u/w, so ∂r/∂u = 2I and ∂r/∂w = 0, and
  // θ_sq ≈ 4‖u‖²/w², so ∇²θ_sq = diag(0, 8, 8, 8)
  q.set_value(Eigen::Quaternion<T>::Identity());

  Eigen::MatrixX<T> J_expected{{T(0), T(2), T(0), T(0)},
                               {T(0), T(0), T(2), T(0)},
                               {T(0), T(0), T(0), T(2)}};
  CHECK_THAT(Eigen::MatrixX<T>{J.value()},
             WithinAbs(J_expected, rounding_tolerance<T>(1)));

  Eigen::MatrixX<T> H_expected =
      Eigen::Vector4<T>{T(0), T(8), T(8), T(8)}.asDiagonal();
  CHECK_THAT(Eigen::MatrixX<T>{H.value()},
             WithinAbs(H_expected, rounding_tolerance<T>(1)));

  // The series and atan2 branches agree on either side of the switch
  // t = ‖u‖²/w² = ε^(2/17)
  using std::atan;
  using std::pow;
  using std::sqrt;
  const T t_max = pow(ε, T(2) / T(17));
  const T half_angle_max = atan(sqrt(t_max));
  const Eigen::Vector3<T> axis =
      Eigen::Vector3<T>{T(1), T(-2), T(0.5)}.normalized();

  q.set_value(Eigen::Quaternion<T>{
      Eigen::AngleAxis<T>{T(2) * half_angle_max * (T(1) - T(4) * ε), axis}});
  Eigen::MatrixX<T> J_series = J.value();
  Eigen::MatrixX<T> H_series = H.value();

  q.set_value(Eigen::Quaternion<T>{
      Eigen::AngleAxis<T>{T(2) * half_angle_max * (T(1) + T(4) * ε), axis}});
  Eigen::MatrixX<T> J_atan2 = J.value();
  Eigen::MatrixX<T> H_atan2 = H.value();

  CHECK_THAT(J_series, WithinAbs(J_atan2, rounding_tolerance<T>(100)));
  CHECK_THAT(H_series, WithinAbs(H_atan2, rounding_tolerance<T>(1e4)));
  CHECK(J_series.allFinite());
  CHECK(H_series.allFinite());
}

TEMPLATE_TEST_CASE("Rotation3 - Constructor from a rotation vector",
                   "[Rotation3]", SCALAR_TYPES) {
  using T = TestType;

  constexpr T tolerance = rounding_tolerance<T>(10);

  const Eigen::Vector3<T> axis =
      Eigen::Vector3<T>{T(1), T(-2), T(0.5)}.normalized();

  // Angles on both sides of the series switch at θ = 2
  for (T angle : {T(0), T(1e-9), T(0.5), T(1.999), T(2.001), T(3), T(4)}) {
    slp::Rotation3<T> q{Eigen::Vector3<T>{angle * axis}};
    Eigen::Quaternion<T> expected{Eigen::AngleAxis<T>{angle, axis}};

    CAPTURE(angle);
    CHECK_THAT(q.value().coeffs(), WithinAbs(expected.coeffs(), tolerance));

    // to_vector() is the inverse for angles in [0, π]
    if (angle <= T(std::numbers::pi)) {
      CHECK_THAT(q.to_vector().value(),
                 WithinAbs(Eigen::MatrixX<T>{angle * axis}, tolerance));
    }
  }
}
