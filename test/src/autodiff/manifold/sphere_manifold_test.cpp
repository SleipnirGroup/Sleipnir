// Copyright (c) Sleipnir contributors

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/manifold/sphere_manifold.hpp>

#include "catch_matchers.hpp"
#include "retraction_taylor_order.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Manifold - Sphere tangent basis is orthonormal",
                   "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  // Includes points with negative and zero first coordinates
  Eigen::VectorX<T> x = GENERATE(Eigen::Vector3<T>{T(1), T(0), T(0)},
                                 Eigen::Vector3<T>{T(-1), T(0), T(0)},
                                 Eigen::Vector3<T>{T(0), T(1), T(0)},
                                 Eigen::Vector3<T>{T(0.3), T(-0.5), T(0.8)},
                                 Eigen::Vector3<T>{T(-0.3), T(-0.5), T(-0.8)})
                            .normalized();

  Eigen::MatrixX<T> B = slp::SphereManifold<T>::tangent_basis(x);
  CHECK_THAT((B.transpose() * B - Eigen::MatrixX<T>::Identity(2, 2))
                 .template lpNorm<Eigen::Infinity>(),
             WithinAbs(T(0), rounding_tolerance<T>(10)));
  CHECK_THAT((B.transpose() * x).template lpNorm<Eigen::Infinity>(),
             WithinAbs(T(0), rounding_tolerance<T>(10)));
}

TEMPLATE_TEST_CASE(
    "Manifold - Sphere retraction Taylor polynomial matches retraction",
    "[Manifold]", SCALAR_TYPES) {
  using T = TestType;

  // Includes points with negative and zero first coordinates
  Eigen::MatrixX<T> x = GENERATE(Eigen::Vector3<T>{T(1), T(0), T(0)},
                                 Eigen::Vector3<T>{T(-1), T(0), T(0)},
                                 Eigen::Vector3<T>{T(0), T(1), T(0)},
                                 Eigen::Vector3<T>{T(0.3), T(-0.5), T(0.8)},
                                 Eigen::Vector3<T>{T(-0.3), T(-0.5), T(-0.8)})
                            .normalized();

  CHECK(retraction_taylor_order(slp::SphereManifold<T>{3}, x) > T(2.5));
}
