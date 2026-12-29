// Copyright (c) Sleipnir contributors

#include <cmath>

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/manifold/so3_manifold.hpp>
#include <sleipnir/optimization/solver/product_manifold.hpp>

#include "catch_matchers.hpp"
#include "retraction_taylor_order.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Manifold - SO(3) retraction is a rotation", "[Manifold]",
                   SCALAR_TYPES) {
  using T = TestType;

  // R_q(p) = q exp(p/2), so retracting the identity by θ about z gives the
  // rotation by θ about z
  slp::ProductManifold<T> manifold;
  manifold.append(slp::SO3Manifold<T>{});
  Eigen::VectorX<T> q{{T(1), T(0), T(0), T(0)}};
  Eigen::VectorX<T> p{{T(0), T(0), T(1)}};

  Eigen::VectorX<T> result = manifold.retraction(q, T(0.5), p);

  using std::cos;
  using std::sin;
  CHECK_THAT(result[0], WithinAbs(cos(T(0.25)), rounding_tolerance<T>(10)));
  CHECK_THAT(result[1], WithinAbs(T(0), rounding_tolerance<T>(10)));
  CHECK_THAT(result[2], WithinAbs(T(0), rounding_tolerance<T>(10)));
  CHECK_THAT(result[3], WithinAbs(sin(T(0.25)), rounding_tolerance<T>(10)));
}

TEMPLATE_TEST_CASE(
    "Manifold - SO(3) retraction Taylor polynomial matches retraction",
    "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  Eigen::MatrixX<T> q =
      Eigen::Vector4<T>{T(0.8), T(0.2), T(-0.4), T(0.4)}.normalized();

  CHECK(retraction_taylor_order(slp::SO3Manifold<T>{}, q) > T(2.5));
}
