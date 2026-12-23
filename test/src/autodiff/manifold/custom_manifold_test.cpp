// Copyright (c) Sleipnir contributors

// GCC reports a fixed-size 2x2 matrix converted from a dynamic-size one as
// maybe-uninitialized on aarch64
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

#include <cmath>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/manifold/manifold.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/optimization/solver/iteration_info.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "retraction_taylor_order.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

namespace {

/// 2D rotations, stored as 2 × 2 rotation matrices.
///
/// Variables have an initial value of the identity. The retraction is
/// R_R(p) = R [cos p, −sin p; sin p, cos p].
///
/// @tparam T Scalar type.
template <typename T>
class RotationMatrix2Manifold final : public slp::Manifold<T> {
 public:
  using typename slp::Manifold<T>::DenseVector;
  using typename slp::Manifold<T>::DenseMatrix;

  RotationMatrix2Manifold()
      : slp::Manifold<T>{DenseMatrix::Identity(2, 2), 1} {}

  DenseMatrix projection(Eigen::Ref<const DenseMatrix> M) const override {
    using std::atan2;

    // The nearest rotation to M has angle atan2(M₁₀ − M₀₁, M₀₀ + M₁₁)
    return rotation(atan2(M(1, 0) - M(0, 1), M(0, 0) + M(1, 1)));
  }

  DenseMatrix retraction(Eigen::Ref<const DenseMatrix> R, T α,
                         Eigen::Ref<const DenseVector> p) const override {
    return R * rotation(α * p[0]);
  }

  DenseVector log(Eigen::Ref<const DenseMatrix> R,
                  Eigen::Ref<const DenseMatrix> S) const override {
    using std::atan2;

    // The angle of RᵀS
    DenseMatrix relative = R.transpose() * S;
    return DenseVector{{atan2(relative(1, 0), relative(0, 0))}};
  }

  slp::RealMatrix<T> retraction_taylor(
      const slp::RealMatrix<T>& R, const slp::RealVector<T>& p) const override {
    // cos p = 1 − p²/2 + O(p⁴) and sin p = p + O(p³)
    slp::Real<T> c = T(1) - p[0] * p[0] / T(2);
    const slp::Real<T>& s = p[0];
    return R * slp::RealMatrix<T>{{c, -s}, {s, c}};
  }

 private:
  static DenseMatrix rotation(T θ) {
    using std::cos;
    using std::sin;

    return DenseMatrix{{cos(θ), -sin(θ)}, {sin(θ), cos(θ)}};
  }
};

}  // namespace

TEMPLATE_TEST_CASE(
    "Problem - Custom manifold retraction Taylor polynomial matches retraction",
    "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;
  using std::cos;
  using std::sin;

  Eigen::MatrixX<T> R{{cos(T(0.3)), -sin(T(0.3))}, {sin(T(0.3)), cos(T(0.3))}};

  CHECK(retraction_taylor_order(RotationMatrix2Manifold<T>{}, R) > T(2.5));
}

TEMPLATE_TEST_CASE("Problem - Custom manifold point set registration",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;

  using std::cos;
  using std::sin;

  // The true angle is near π, and the initial guess is on the other side of ±π,
  // where an angle decision variable would have to wrap
  const T θ_true(2.8);
  const Eigen::Matrix2<T> R_true{{cos(θ_true), -sin(θ_true)},
                                 {sin(θ_true), cos(θ_true)}};
  const Eigen::Vector2<T> t_true{T(1), T(-0.5)};

  const std::vector<Eigen::Vector2<T>> points{
      {T(1), T(0)}, {T(0), T(2)}, {T(-1), T(-1)}, {T(2), T(1)}};

  slp::Problem<T> problem;
  auto R = problem.manifold_decision_variable(RotationMatrix2Manifold<T>{});
  auto t = problem.real_decision_variable(2);
  R.set_value(Eigen::Matrix2<T>{{cos(T(-2.8)), -sin(T(-2.8))},
                                {sin(T(-2.8)), cos(T(-2.8))}});

  slp::Real cost{T(0)};
  for (const auto& p : points) {
    Eigen::Vector2<T> measured = R_true * p + t_true;
    cost += (R.expression() * p + t - measured).squared_norm();
  }
  problem.minimize(cost);

  // Each iterate is a rotation matrix
  problem.add_callback([](const slp::IterationInfo<T>& info) {
    Eigen::Matrix2<T> R_value{{info.x[0], info.x[2]}, {info.x[1], info.x[3]}};
    CHECK_THAT((R_value.transpose() * R_value - Eigen::Matrix2<T>::Identity())
                   .template lpNorm<Eigen::Infinity>(),
               WithinAbs(T(0), rounding_tolerance<T>(10)));
  });

  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONE);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::NONE);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  Eigen::Matrix2<T> R_value = R.value();
  CHECK_THAT((R_value - R_true).template lpNorm<Eigen::Infinity>(),
             WithinAbs(T(0), solution_tolerance<T>(1)));
  CHECK_THAT(t[0].value(), WithinAbs(t_true[0], solution_tolerance<T>(1)));
  CHECK_THAT(t[1].value(), WithinAbs(t_true[1], solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem - Custom manifold default initial value",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;
  auto R = problem.manifold_decision_variable(RotationMatrix2Manifold<T>{});

  Eigen::Matrix2<T> initial_value = R.value();
  CHECK(initial_value == Eigen::Matrix2<T>::Identity());

  // Rotate e₀ onto e₁, starting from the identity
  problem.minimize((R.expression() * Eigen::Vector2<T>{T(1), T(0)} -
                    Eigen::Vector2<T>{T(0), T(1)})
                       .squared_norm());

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  Eigen::Matrix2<T> R_value = R.value();
  CHECK_THAT((R_value - Eigen::Matrix2<T>{{T(0), T(-1)}, {T(1), T(0)}})
                 .template lpNorm<Eigen::Infinity>(),
             WithinAbs(T(0), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem - Custom manifold parameter", "[Problem][Manifold]",
                   SCALAR_TYPES) {
  using std::cos;
  using std::sin;
  using T = TestType;

  auto rotation = [](T θ) {
    return Eigen::Matrix2<T>{{cos(θ), -sin(θ)}, {sin(θ), cos(θ)}};
  };

  slp::Problem<T> problem;
  auto R = problem.manifold_parameter(RotationMatrix2Manifold<T>{});
  auto x = problem.real_decision_variable(2);

  // Find the rotated e₀
  problem.minimize(
      (x - R.expression() * Eigen::Vector2<T>{T(1), T(0)}).squared_norm());

  for (T θ : {T(0.5), T(-1)}) {
    // set_value() projects a scaled rotation onto the rotation
    R.set_value(T(2) * rotation(θ));

    Eigen::Matrix2<T> R_value = R.value();
    CHECK_THAT((R_value - rotation(θ)).template lpNorm<Eigen::Infinity>(),
               WithinAbs(T(0), rounding_tolerance<T>(4)));

    CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

    CHECK_THAT(x[0].value(), WithinAbs(cos(θ), solution_tolerance<T>(1)));
    CHECK_THAT(x[1].value(), WithinAbs(sin(θ), solution_tolerance<T>(1)));
  }
}

TEMPLATE_TEST_CASE("Problem - Custom manifold parameter sensitivity",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;
  using std::cos;
  using std::sin;

  slp::Problem<T> problem;
  auto R = problem.manifold_decision_variable(RotationMatrix2Manifold<T>{});
  auto Q = problem.manifold_parameter(RotationMatrix2Manifold<T>{});
  Q.set_value(Eigen::Matrix2<T>{{cos(T(0.5)), -sin(T(0.5))},
                                {sin(T(0.5)), cos(T(0.5))}});

  // R = Q
  problem.minimize((R.expression() - Q.expression()).squared_norm());

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // R follows Q, whose tangent coordinate is its angle, so R's first column
  // (cos θ, sin θ) has derivative (−sin θ, cos θ)
  const auto S =
      problem.sensitivity({{R.expression()[0, 0]}, {R.expression()[1, 0]}}, Q);
  REQUIRE(S);
  REQUIRE(S->rows() == 2);
  REQUIRE(S->cols() == 1);
  CHECK_THAT((*S)(0, 0), WithinAbs(-sin(T(0.5)), solution_tolerance<T>(1)));
  CHECK_THAT((*S)(1, 0), WithinAbs(cos(T(0.5)), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem - Custom manifold output sensitivity",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;
  using std::cos;
  using std::sin;

  slp::Problem<T> problem;
  auto R = problem.manifold_decision_variable(RotationMatrix2Manifold<T>{});
  auto Q = problem.manifold_parameter(RotationMatrix2Manifold<T>{});
  Q.set_value(Eigen::Matrix2<T>{{cos(T(0.5)), -sin(T(0.5))},
                                {sin(T(0.5)), cos(T(0.5))}});

  // R = Q
  problem.minimize((R.expression() - Q.expression()).squared_norm());

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // R follows Q, so R's angle follows Q's
  const auto S = problem.sensitivity(R, Q);
  REQUIRE(S);
  REQUIRE(S->rows() == 1);
  REQUIRE(S->cols() == 1);
  CHECK_THAT((*S)(0, 0), WithinAbs(T(1), solution_tolerance<T>(1)));
}
