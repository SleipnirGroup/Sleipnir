// Copyright (c) Sleipnir contributors

#include <cmath>
#include <concepts>
#include <limits>

#include <Eigen/Core>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/hessian.hpp>
#include <sleipnir/autodiff/jacobian.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/twist2.hpp>
#include <sleipnir/optimization/problem.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Twist2 - exp() and log()", "[Twist2]", SCALAR_TYPES) {
  using T = TestType;

  using std::sin;

  constexpr T tolerance = rounding_tolerance<T>(50);

  // Moving at speed v while turning at rate ω traces a circular arc of radius
  // v/ω
  for (T ω : {T(0), T(1e-9), T(0.5), T(1.5), T(3)}) {
    CAPTURE(ω);

    slp::Twist2 twist{Eigen::Vector2<T>{T(2), T(0)}, ω};
    auto pose = twist.exp();

    Eigen::Vector2<T> expected_translation =
        ω == T(0) ? Eigen::Vector2<T>{T(2), T(0)}
                  : Eigen::Vector2<T>{T(2) * sin(ω) / ω,
                                      T(4) * sin(ω / T(2)) * sin(ω / T(2)) / ω};
    CHECK_THAT(pose.translation().value(),
               WithinAbs(expected_translation, rounding_tolerance<T>(10)));
    CHECK_THAT(pose.rotation().value(),
               WithinAbs(ω, rounding_tolerance<T>(10)));
  }

  // exp() of a twist is a one-parameter subgroup, so exp(ξ) = exp(ξ/2)², and
  // log() inverts it for angular parts in (−π, π]
  slp::Twist2<T> ξ{Eigen::Vector2<T>{T(1), T(-2)}, T(2.5)};
  auto half = (ξ * T(0.5)).exp();
  CHECK_THAT((half * half).to_matrix().value(),
             WithinAbs(ξ.exp().to_matrix().value(), tolerance));

  auto log = ξ.exp().log();
  CHECK_THAT(
      log.linear().value(),
      WithinAbs(Eigen::MatrixX<T>{Eigen::Vector2<T>{T(1), T(-2)}}, tolerance));
  slp::Real<T> log_angular = log.angular();
  CHECK_THAT(log_angular.value(), WithinAbs(T(2.5), tolerance));

  // Twist arithmetic
  slp::Twist2<T> sum = ξ + ξ - (-ξ);
  CHECK_THAT(
      sum.linear().value(),
      WithinAbs(Eigen::MatrixX<T>{Eigen::Vector2<T>{T(3), T(-6)}}, tolerance));
  CHECK((ξ == T(2) * ξ).constraints.size() == 3);
}

TEMPLATE_TEST_CASE("Twist2 - Derivatives at zero and across the series switch",
                   "[Twist2]", SCALAR_TYPES) {
  using T = TestType;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  slp::Problem<T> problem;
  auto linear = problem.real_decision_variable(2);
  auto angular = problem.real_decision_variable();
  slp::RealVector<T> wrt{{linear[0]}, {linear[1]}, {angular}};

  slp::Twist2<T> ξ{linear, angular};
  auto pose = ξ.exp();
  auto twist = pose.log();

  // A function that depends on every series
  slp::RealVector<T> out{5};
  for (int i = 0; i < 2; ++i) {
    out[i] = pose.translation()[i];
    out[i + 2] = twist.linear()[i];
  }
  out[4] = twist.angular();
  slp::Real<T> f =
      pose.translation().squared_norm() + twist.linear().squared_norm();

  slp::Jacobian J{out, wrt};
  slp::Hessian H{f, wrt};

  // At zero, exp() is the identity to first order, so the translation's
  // Jacobian is [I 0], and log(exp(ξ)) = ξ has Jacobian I
  linear.set_value(Eigen::Vector2<T>::Zero());
  angular.set_value(T(0));
  Eigen::MatrixX<T> J_zero = J.value();
  Eigen::MatrixX<T> J_expected{5, 3};
  J_expected.setZero();
  J_expected.topLeftCorner(2, 2).setIdentity();
  J_expected.bottomRows(3).setIdentity();
  CHECK_THAT(J_zero, WithinAbs(J_expected, rounding_tolerance<T>(1)));
  CHECK(Eigen::MatrixX<T>{H.value()}.allFinite());

  // The series and closed forms agree on either side of the switch at θ = ±1
  linear.set_value(Eigen::Vector2<T>{T(0.3), T(-1)});
  for (T θ : {T(-1), T(1)}) {
    CAPTURE(θ);

    angular.set_value(θ * (T(1) - T(4) * ε));
    Eigen::MatrixX<T> J_series = J.value();
    Eigen::MatrixX<T> H_series = H.value();

    angular.set_value(θ * (T(1) + T(4) * ε));
    Eigen::MatrixX<T> J_closed = J.value();
    Eigen::MatrixX<T> H_closed = H.value();

    CHECK_THAT(J_series, WithinAbs(J_closed, rounding_tolerance<T>(100)));
    CHECK_THAT(H_series, WithinAbs(H_closed, rounding_tolerance<T>(500)));
  }
}

TEMPLATE_TEST_CASE("Twist2 - Deduction", "[Twist2]", SCALAR_TYPES) {
  using T = TestType;

  static_assert(
      std::same_as<decltype(slp::Twist2{Eigen::Vector2<T>::Zero(), T(0)}),
                   slp::Twist2<T>>);
  static_assert(std::same_as<decltype(slp::Twist2{
                                 slp::RealVector<T>{Eigen::Vector2<T>::Zero()},
                                 slp::Real{T(0)}}),
                             slp::Twist2<T>>);
}
