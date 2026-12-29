// Copyright (c) Sleipnir contributors

#include <concepts>
#include <limits>
#include <tuple>
#include <utility>

#include <Eigen/Core>
#include <catch2/catch_message.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/hessian.hpp>
#include <sleipnir/autodiff/jacobian.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/similarity2.hpp>
#include <sleipnir/autodiff/similarity_twist2.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <unsupported/Eigen/MatrixFunctions>  // IWYU pragma: keep

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("SimilarityTwist2 - exp() and log()", "[SimilarityTwist2]",
                   SCALAR_TYPES) {
  using T = TestType;

  constexpr T tolerance = rounding_tolerance<T>(50);

  // exp() is the matrix exponential of the generator
  //
  //   [σ  −θ  v₀]
  //   [θ   σ  v₁]
  //   [0   0  0 ]
  for (auto [σ, θ] : {std::pair{T(0), T(0)}, std::pair{T(1e-9), T(-1e-9)},
                      std::pair{T(0.3), T(0)}, std::pair{T(0), T(2)},
                      std::pair{T(0.6), T(-0.8)}, std::pair{T(-1.5), T(0.2)},
                      std::pair{T(2), T(3)}}) {
    CAPTURE(σ, θ);

    const Eigen::Vector2<T> v{T(1), T(-2)};
    slp::SimilarityTwist2 twist{v, θ, σ};
    Eigen::Matrix3<T> G{{σ, -θ, v[0]}, {θ, σ, v[1]}, {T(0), T(0), T(0)}};
    CHECK_THAT(twist.exp().to_matrix().value(),
               WithinAbs(
                   Eigen::Matrix3<T>{
                       G.template cast<double>().exp().template cast<T>()},
                   rounding_tolerance<T>(100)));

    auto log = twist.exp().log();
    CHECK_THAT(log.linear().value(),
               WithinAbs(Eigen::MatrixX<T>{v}, rounding_tolerance<T>(100)));
    slp::Real<T> log_angular = log.angular();
    CHECK_THAT(log_angular.value(), WithinAbs(θ, rounding_tolerance<T>(10)));
    slp::Real<T> log_log_scale = log.log_scale();
    CHECK_THAT(log_log_scale.value(), WithinAbs(σ, rounding_tolerance<T>(10)));
  }

  // exp() of a twist is a one-parameter subgroup, so exp(ξ) = exp(ξ/2)²
  slp::SimilarityTwist2<T> ξ{Eigen::Vector2<T>{T(1), T(-2)}, T(2.5), T(0.7)};
  auto half = (ξ * T(0.5)).exp();
  CHECK_THAT((half * half).to_matrix().value(),
             WithinAbs(ξ.exp().to_matrix().value(), tolerance));

  // exp(log(S)) = S
  const slp::Similarity2 similarity{Eigen::Vector2<T>{T(3), T(1)}, T(-2.9),
                                    T(0.2)};
  CHECK_THAT(similarity.log().exp().to_matrix().value(),
             WithinAbs(similarity.to_matrix().value(), tolerance));

  // Twist arithmetic
  slp::SimilarityTwist2<T> sum = ξ + ξ - (-ξ);
  CHECK_THAT(
      sum.linear().value(),
      WithinAbs(Eigen::MatrixX<T>{Eigen::Vector2<T>{T(3), T(-6)}}, tolerance));
  slp::Real<T> sum_log_scale = sum.log_scale();
  CHECK_THAT(sum_log_scale.value(), WithinAbs(T(2.1), tolerance));
  CHECK((ξ == T(2) * ξ).constraints.size() == 4);
}

TEMPLATE_TEST_CASE(
    "SimilarityTwist2 - Derivatives at zero and across the series switch",
    "[SimilarityTwist2]", SCALAR_TYPES) {
  using T = TestType;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  slp::Problem<T> problem;
  auto linear = problem.real_decision_variable(2);
  auto angular = problem.real_decision_variable();
  auto log_scale = problem.real_decision_variable();
  slp::RealVector<T> wrt{{linear[0]}, {linear[1]}, {angular}, {log_scale}};

  slp::SimilarityTwist2<T> ξ{linear, angular, log_scale};
  auto similarity = ξ.exp();
  auto twist = similarity.log();

  // A function that depends on the series
  slp::RealVector<T> out{6};
  for (int i = 0; i < 2; ++i) {
    out[i] = similarity.translation()[i];
    out[i + 2] = twist.linear()[i];
  }
  out[4] = twist.angular();
  out[5] = twist.log_scale();
  slp::Real<T> f =
      similarity.translation().squared_norm() + twist.linear().squared_norm();

  slp::Jacobian J{out, wrt};
  slp::Hessian H{f, wrt};

  // At zero, exp() is the identity to first order, so the translation's
  // Jacobian is [I 0], and log(exp(ξ)) = ξ has Jacobian I
  linear.set_value(Eigen::Vector2<T>::Zero());
  angular.set_value(T(0));
  log_scale.set_value(T(0));
  Eigen::MatrixX<T> J_expected{6, 4};
  J_expected.setZero();
  J_expected.topLeftCorner(2, 2).setIdentity();
  J_expected.bottomRows(4).setIdentity();
  CHECK_THAT(J.value().toDense(),
             WithinAbs(J_expected, rounding_tolerance<T>(1)));
  CHECK(Eigen::MatrixX<T>{H.value()}.allFinite());

  // The series and closed form agree on either side of σ² + θ² = 1
  linear.set_value(Eigen::Vector2<T>{T(0.3), T(-1)});
  for (auto [σ, θ, vary_θ] : {std::tuple{T(0.6), T(-0.8), true},
                              std::tuple{T(-0.8), T(0.6), false}}) {
    CAPTURE(σ, θ, vary_θ);

    auto set = [&](T factor) {
      angular.set_value(vary_θ ? θ * factor : θ);
      log_scale.set_value(vary_θ ? σ : σ * factor);
    };

    set(T(1) - T(4) * ε);
    Eigen::MatrixX<T> J_below = J.value();
    Eigen::MatrixX<T> H_below = H.value();

    set(T(1) + T(4) * ε);
    Eigen::MatrixX<T> J_above = J.value();
    Eigen::MatrixX<T> H_above = H.value();

    CHECK_THAT(J_below, WithinAbs(J_above, rounding_tolerance<T>(100)));
    CHECK_THAT(H_below, WithinAbs(H_above, rounding_tolerance<T>(500)));
  }
}

TEMPLATE_TEST_CASE("SimilarityTwist2 - Deduction", "[SimilarityTwist2]",
                   SCALAR_TYPES) {
  using T = TestType;

  static_assert(std::same_as<decltype(slp::SimilarityTwist2{
                                 Eigen::Vector2<T>::Zero(), T(0), T(0)}),
                             slp::SimilarityTwist2<T>>);
  static_assert(std::same_as<decltype(slp::SimilarityTwist2{
                                 slp::RealVector<T>{Eigen::Vector2<T>::Zero()},
                                 slp::Real{T(0)}, slp::Real{T(0)}}),
                             slp::SimilarityTwist2<T>>);
}
