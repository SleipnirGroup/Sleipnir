// Copyright (c) Sleipnir contributors

#include <cmath>
#include <concepts>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Pose3 - Default value and set_value", "[Pose3]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto pose = problem.pose3_decision_variable();

  CHECK(pose.translation().value() == Eigen::Vector3<T>::Zero());
  CHECK(pose.rotation().value().coeffs() ==
        Eigen::Quaternion<T>::Identity().coeffs());

  pose.translation().set_value(Eigen::Vector3<T>{T(1), T(-2), T(3)});
  pose.rotation().set_value(Eigen::Quaternion<T>{T(2), T(0), T(0), T(0)});

  CHECK(pose.translation()[2].value() == T(3));
  CHECK(pose.rotation().value().w() == T(1));
}

TEMPLATE_TEST_CASE("Pose3 - Parameter", "[Pose3]", SCALAR_TYPES) {
  using T = TestType;
  using enum slp::ExpressionType;

  slp::Problem<T> problem;
  auto pose = problem.pose3_parameter();

  CHECK(pose.translation().value() == Eigen::Vector3<T>::Zero());
  CHECK(pose.rotation().value().coeffs() ==
        Eigen::Quaternion<T>::Identity().coeffs());
  CHECK(pose.translation()[2].type() == PARAMETER);
  CHECK(pose.rotation().w().type() == PARAMETER);

  pose.translation().set_value(Eigen::Vector3<T>{T(1), T(-2), T(3)});
  CHECK(pose.translation().value() == Eigen::Vector3<T>{T(1), T(-2), T(3)});
}

TEMPLATE_TEST_CASE("Pose3 - Operations", "[Pose3]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Quaternion<T> q1{Eigen::AngleAxis<T>{
      T(0.7), Eigen::Vector3<T>{T(1), T(2), T(-1)}.normalized()}};
  const Eigen::Quaternion<T> q2{Eigen::AngleAxis<T>{
      T(-2.1), Eigen::Vector3<T>{T(0), T(-1), T(3)}.normalized()}};
  const Eigen::Vector3<T> t1{T(1), T(2), T(3)};
  const Eigen::Vector3<T> t2{T(-0.5), T(0.25), T(1.5)};

  slp::Problem<T> problem;
  auto pose1 = problem.pose3_decision_variable();
  pose1.translation().set_value(t1);
  pose1.rotation().set_value(q1);
  const slp::Pose3 pose2{t2, q2};

  auto to_eigen = [](const Eigen::Vector3<T>& t,
                     const Eigen::Quaternion<T>& q) {
    Eigen::Matrix4<T> result = Eigen::Matrix4<T>::Identity();
    result.template topLeftCorner<3, 3>() = q.toRotationMatrix();
    result.template topRightCorner<3, 1>() = t;
    return result;
  };
  const Eigen::Matrix4<T> T1 = to_eigen(t1, q1);
  const Eigen::Matrix4<T> T2 = to_eigen(t2, q2);

  constexpr T tolerance = rounding_tolerance<T>(50);

  CHECK_THAT(pose1.to_matrix().value(), WithinAbs(T1, tolerance));
  CHECK_THAT((pose1 * pose2).to_matrix().value(),
             WithinAbs(Eigen::Matrix4<T>{T1 * T2}, tolerance));
  CHECK_THAT(pose1.inverse().to_matrix().value(),
             WithinAbs(Eigen::Matrix4<T>{T1.inverse()}, tolerance));
  CHECK_THAT((pose1 * pose1.inverse()).to_matrix().value(),
             WithinAbs(Eigen::Matrix4<T>::Identity(), tolerance));

  // Poses can also be made from a translation and a Rotation3
  const slp::Pose3 pose2_from_parts{slp::RealVector<T>{t2}, slp::Rotation3{q2}};
  CHECK_THAT(pose2_from_parts.to_matrix().value(), WithinAbs(T2, tolerance));

  const Eigen::Vector3<T> p{T(0.3), T(-1.2), T(0.8)};
  Eigen::Vector3<T> expected = (T1 * p.homogeneous()).head(3);
  CHECK_THAT((pose1 * p).value(), WithinAbs(expected, tolerance));
}

TEMPLATE_TEST_CASE("Pose3 - Equality constraint", "[Pose3]", SCALAR_TYPES) {
  using T = TestType;

  using std::abs;

  const Eigen::Quaternion<T> q_target{Eigen::AngleAxis<T>{
      T(2.9), Eigen::Vector3<T>{T(1), T(-2), T(0.5)}.normalized()}};
  const slp::Pose3 target{Eigen::Vector3<T>{T(1), T(-0.5), T(2)}, q_target};

  slp::Problem<T> problem;
  auto pose = problem.pose3_decision_variable();

  auto constraint = pose == target;
  CHECK(constraint.constraints.size() == 6);

  problem.subject_to(constraint);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  Eigen::Vector3<T> t = pose.translation().value();
  CHECK_THAT(t, WithinAbs(Eigen::Vector3<T>{T(1), T(-0.5), T(2)},
                          solution_tolerance<T>(1)));
  CHECK_THAT(abs(pose.rotation().value().dot(q_target)),
             WithinAbs(T(1), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Pose3 - relative_to()", "[Pose3]", SCALAR_TYPES) {
  using T = TestType;

  constexpr T tolerance = rounding_tolerance<T>(50);

  // other * this.relative_to(other) = this
  const Eigen::Quaternion<T> qa{Eigen::AngleAxis<T>{
      T(0.5), Eigen::Vector3<T>{T(1), T(2), T(0)}.normalized()}};
  const Eigen::Quaternion<T> qb{Eigen::AngleAxis<T>{
      T(-1.2), Eigen::Vector3<T>{T(0), T(-1), T(3)}.normalized()}};
  slp::Pose3 pose1{Eigen::Vector3<T>{T(1), T(2), T(3)}, qa};
  slp::Pose3 pose2{Eigen::Vector3<T>{T(-3), T(1), T(0.5)}, qb};
  CHECK_THAT((pose2 * pose1.relative_to(pose2)).to_matrix().value(),
             WithinAbs(pose1.to_matrix().value(), tolerance));
}

TEMPLATE_TEST_CASE("Pose3 - Deduction from Eigen", "[Pose3]", SCALAR_TYPES) {
  using T = TestType;

  static_assert(
      std::same_as<decltype(slp::Pose3{Eigen::Vector3<T>::Zero(),
                                       Eigen::Quaternion<T>::Identity()}),
                   slp::Pose3<T>>);
}
