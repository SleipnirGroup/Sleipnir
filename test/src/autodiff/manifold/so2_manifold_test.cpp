// Copyright (c) Sleipnir contributors

#include <cmath>

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/manifold/so2_manifold.hpp>
#include <sleipnir/optimization/solver/product_manifold.hpp>

#include "catch_matchers.hpp"
#include "retraction_taylor_order.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Manifold - SO(2) retraction is a rotation", "[Manifold]",
                   SCALAR_TYPES) {
  using T = TestType;

  // R_z(p) = z exp(ip), so retracting the rotation by 0.3 rad by 0.5 rad gives
  // the rotation by 0.8 rad
  using std::cos;
  using std::sin;
  slp::ProductManifold<T> manifold;
  manifold.append(slp::SO2Manifold<T>{});
  Eigen::VectorX<T> z{{cos(T(0.3)), sin(T(0.3))}};
  Eigen::VectorX<T> p{{T(1)}};

  Eigen::VectorX<T> result = manifold.retraction(z, T(0.5), p);

  CHECK_THAT(result[0], WithinAbs(cos(T(0.8)), rounding_tolerance<T>(10)));
  CHECK_THAT(result[1], WithinAbs(sin(T(0.8)), rounding_tolerance<T>(10)));
}

TEMPLATE_TEST_CASE(
    "Manifold - SO(2) retraction Taylor polynomial matches retraction",
    "[Manifold]", SCALAR_TYPES) {
  using T = TestType;
  using std::cos;
  using std::sin;

  Eigen::MatrixX<T> z{{cos(T(0.3))}, {sin(T(0.3))}};

  CHECK(retraction_taylor_order(slp::SO2Manifold<T>{}, z) > T(2.5));
}
