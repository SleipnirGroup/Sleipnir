// Copyright (c) Sleipnir contributors

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/manifold/so2_manifold.hpp>
#include <sleipnir/autodiff/manifold/so3_manifold.hpp>
#include <sleipnir/autodiff/manifold/sphere_manifold.hpp>
#include <sleipnir/optimization/solver/product_manifold.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

namespace {

/// Returns a product manifold of Euclidean, sphere S², Euclidean, SO(3), sphere
/// S¹, and SO(2) segments.
///
/// @tparam T Scalar type.
/// @return The product manifold.
template <typename T>
slp::ProductManifold<T> make_manifold() {
  slp::ProductManifold<T> manifold;
  manifold.append_euclidean(1);
  manifold.append(slp::SphereManifold<T>{3});
  manifold.append_euclidean(2);
  manifold.append(slp::SO3Manifold<T>{});
  manifold.append(slp::SphereManifold<T>{2});
  manifold.append(slp::SO2Manifold<T>{});
  return manifold;
}

/// Returns a point on the manifold from make_manifold().
///
/// @tparam T Scalar type.
/// @return The point.
template <typename T>
Eigen::VectorX<T> make_point() {
  Eigen::VectorX<T> x{{T(0.5), T(-0.3), T(0.8), T(0.2), T(1.5), T(-2), T(0.6),
                       T(-0.2), T(0.7), T(0.1), T(-0.9), T(-0.4), T(-0.6),
                       T(0.3)}};
  x.segment(1, 3).normalize();
  x.segment(6, 4).normalize();
  x.segment(10, 2).normalize();
  x.segment(12, 2).normalize();
  return x;
}

}  // namespace

TEMPLATE_TEST_CASE("ProductManifold - Dimensions", "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  slp::ProductManifold<T> euclidean;
  euclidean.append_euclidean(5);
  CHECK(euclidean.ambient_dimension() == 5);
  CHECK(euclidean.tangent_dimension() == 5);

  auto manifold = make_manifold<T>();
  CHECK(manifold.ambient_dimension() == 14);

  // 14 − (3 − 2) − (4 − 3) − (2 − 1) − (2 − 1)
  CHECK(manifold.tangent_dimension() == 10);
}

TEMPLATE_TEST_CASE("ProductManifold - Retraction stays on manifold",
                   "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  auto manifold = make_manifold<T>();
  auto x = make_point<T>();

  Eigen::VectorX<T> p{
      {T(1), T(2), T(-3), T(0.5), T(-1), T(4), T(0.25), T(-2), T(3), T(0.7)}};

  Eigen::VectorX<T> result = manifold.retraction(x, T(0.5), p);

  // Euclidean entries take the step
  CHECK(result[0] == x[0] + T(0.5) * p[0]);
  CHECK(result[4] == x[4] + T(0.5) * p[3]);
  CHECK(result[5] == x[5] + T(0.5) * p[4]);

  CHECK_THAT(result.segment(1, 3).norm(),
             WithinAbs(T(1), rounding_tolerance<T>(10)));
  CHECK_THAT(result.segment(6, 4).norm(),
             WithinAbs(T(1), rounding_tolerance<T>(10)));
  CHECK_THAT(result.segment(10, 2).norm(),
             WithinAbs(T(1), rounding_tolerance<T>(10)));
  CHECK_THAT(result.segment(12, 2).norm(),
             WithinAbs(T(1), rounding_tolerance<T>(10)));

  // Zero step leaves x unchanged
  result = manifold.retraction(x, T(0), p);
  CHECK_THAT((result - x).template lpNorm<Eigen::Infinity>(),
             WithinAbs(T(0), rounding_tolerance<T>(10)));
}

TEMPLATE_TEST_CASE("ProductManifold - Log inverts retraction", "[Manifold]",
                   SCALAR_TYPES) {
  using T = TestType;

  auto manifold = make_manifold<T>();
  auto x = make_point<T>();

  Eigen::VectorX<T> p{{T(1), T(0.2), T(-0.3), T(0.5), T(-1), T(0.4), T(0.25),
                       T(-0.2), T(0.3), T(0.7)}};

  Eigen::VectorX<T> y = manifold.retraction(x, T(1), p);
  Eigen::VectorX<T> log_y = manifold.log(x, y);

  CHECK_THAT((log_y - p).template lpNorm<Eigen::Infinity>(),
             WithinAbs(T(0), rounding_tolerance<T>(50)));

  // The log of a point is zero
  CHECK_THAT(manifold.log(x, x).template lpNorm<Eigen::Infinity>(),
             WithinAbs(T(0), rounding_tolerance<T>(10)));
}
