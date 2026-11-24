// Copyright (c) Sleipnir contributors

// GCC reports a fixed-size 2x2 matrix converted from a dynamic-size one as
// maybe-uninitialized on aarch64
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

#include <cmath>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/manifold/manifold.hpp>
#include <sleipnir/optimization/manifold/manifold_point.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/optimization/solver/iteration_info.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "retraction_taylor_order.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

namespace {

/// A 2D rotation matrix of decision variables or parameters.
///
/// @tparam T Scalar type.
template <typename T>
class RotationMatrix2 {
 public:
  /// Constructs a rotation matrix with an initial value of the identity.
  ///
  /// @param manifold The manifold of 2D rotation matrices.
  /// @param point The point on the manifold.
  RotationMatrix2([[maybe_unused]]
                  const slp::Manifold<T>& manifold,
                  slp::ManifoldPoint<T> point)
      : m_point{std::move(point)} {
    set_value(Eigen::Matrix2<T>::Identity());
  }

  /// Returns the rotation matrix.
  ///
  /// @return The rotation matrix.
  const slp::RealMatrix<T>& matrix() const {
    return m_point.local_parameterization();
  }

  /// Returns the rotation matrix's value.
  ///
  /// @return The rotation matrix's value.
  Eigen::Matrix2<T> value() { return m_point.value(); }

  /// Sets the value to the rotation matrix nearest to a matrix.
  ///
  /// @param M The matrix.
  void set_value(const Eigen::Matrix2<T>& M) {
    using std::atan2;
    using std::cos;
    using std::sin;

    // The nearest rotation to M has angle atan2(M₁₀ − M₀₁, M₀₀ + M₁₁)
    T θ = atan2(M(1, 0) - M(0, 1), M(0, 0) + M(1, 1));
    m_point.set_value(Eigen::Matrix2<T>{{cos(θ), -sin(θ)}, {sin(θ), cos(θ)}});
  }

 private:
  slp::ManifoldPoint<T> m_point;
};

/// 2D rotations, stored as 2 × 2 rotation matrices.
///
/// The retraction is R_R(p) = R [cos p, −sin p; sin p, cos p].
///
/// @tparam T Scalar type.
template <typename T>
class RotationMatrix2Manifold final : public slp::Manifold<T> {
 public:
  using typename slp::Manifold<T>::DenseVector;

  /// The type of decision variables and parameters on this manifold.
  using Point = RotationMatrix2<T>;

  int tangent_size([[maybe_unused]] int rows,
                   [[maybe_unused]] int cols) const override {
    return 1;
  }

  void retraction([[maybe_unused]] int rows, [[maybe_unused]] int cols,
                  Eigen::Ref<const DenseVector> x, T α,
                  Eigen::Ref<const DenseVector> p,
                  Eigen::Ref<DenseVector> result) const override {
    using std::atan2;
    using std::cos;
    using std::sin;

    T θ = atan2(x[2], x[0]) + α * p[0];
    T c = cos(θ);
    T s = sin(θ);
    result = Eigen::Vector4<T>{c, -s, s, c};
  }

  void log([[maybe_unused]] int rows, [[maybe_unused]] int cols,
           Eigen::Ref<const DenseVector> x, Eigen::Ref<const DenseVector> y,
           Eigen::Ref<DenseVector> result) const override {
    using std::atan2;

    // The angle of RᵀS, from cos(b − a) and sin(b − a)
    result[0] = atan2(x[0] * y[2] - x[2] * y[0], x[0] * y[0] + x[2] * y[2]);
  }

  slp::RealMatrix<T> retraction_taylor(
      const slp::RealMatrix<T>& x, const slp::RealVector<T>& p) const override {
    // cos p = 1 − p²/2 + O(p⁴) and sin p = p + O(p³)
    slp::Real<T> c = T(1) - p[0] * p[0] / T(2);
    const slp::Real<T>& s = p[0];
    return x * slp::RealMatrix<T>{{c, -s}, {s, c}};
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
  auto R =
      problem.manifold_decision_variable(RotationMatrix2Manifold<T>{}, 2, 2);
  auto t = problem.real_decision_variable(2);
  R.set_value(Eigen::Matrix2<T>{{cos(T(-2.8)), -sin(T(-2.8))},
                                {sin(T(-2.8)), cos(T(-2.8))}});

  slp::Real cost{T(0)};
  for (const auto& p : points) {
    Eigen::Vector2<T> measured = R_true * p + t_true;
    cost += (R.matrix() * p + t - measured).squared_norm();
  }
  problem.minimize(cost);

  // Each iterate is a rotation matrix
  problem.add_callback([](const slp::IterationInfo<T>& info) {
    Eigen::Matrix2<T> R_value{{info.x[0], info.x[1]}, {info.x[2], info.x[3]}};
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
  auto R =
      problem.manifold_decision_variable(RotationMatrix2Manifold<T>{}, 2, 2);

  // Rotate e₀ onto e₁, starting from the identity
  problem.minimize((R.matrix() * Eigen::Vector2<T>{T(1), T(0)} -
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
  auto R = problem.manifold_parameter(RotationMatrix2Manifold<T>{}, 2, 2);
  auto x = problem.real_decision_variable(2);

  // Find the rotated e₀
  problem.minimize(
      (x - R.matrix() * Eigen::Vector2<T>{T(1), T(0)}).squared_norm());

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
