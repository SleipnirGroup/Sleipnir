// Copyright (c) Sleipnir contributors

#include <cmath>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/estimation/covariance.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Covariance - Least squares", "[Covariance]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  // Fit the line y = at + b to measurements
  auto a = problem.real_decision_variable();
  auto b = problem.real_decision_variable();
  auto y = problem.real_parameter(4);
  y.set_value(Eigen::Vector<T, 4>{T(1), T(3), T(4), T(7)});

  Eigen::Matrix<T, 4, 2> A;
  A << T(0), T(1), T(1), T(1), T(2), T(1), T(3), T(1);

  slp::Real<T> J = T(0);
  for (int i = 0; i < 4; ++i) {
    auto r = A(i, 0) * a + A(i, 1) * b - y[i];
    J += r * r;
  }
  problem.minimize(J);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // The first two measurements are correlated, and the last two are
  // independent with different variances
  const Eigen::Matrix<T, 2, 2> Σ_01{{T(0.5), T(0.2)}, {T(0.2), T(0.3)}};
  Eigen::Matrix<T, 4, 4> Σ = Eigen::Matrix<T, 4, 4>::Zero();
  Σ.template topLeftCorner<2, 2>() = Σ_01;
  Σ(2, 2) = T(0.1);
  Σ(3, 3) = T(0.4);

  // The least squares solution is Sy with S = (AᵀA)⁻¹Aᵀ, so its covariance is
  // SΣSᵀ
  const Eigen::Matrix<T, 2, 4> S =
      (A.transpose() * A).inverse() * A.transpose();
  const Eigen::Matrix<T, 2, 2> expected = S * Σ * S.transpose();

  const slp::RealMatrix<T> estimate{{a}, {b}};
  for (const auto& covariance :
       {slp::covariance(problem, estimate, y, Σ),
        slp::covariance(
            problem, estimate, y,
            slp::block_diag(Σ_01, slp::Real{T(0.1)}, slp::Real{T(0.4)}))}) {
    REQUIRE(covariance);
    for (int row = 0; row < 2; ++row) {
      for (int col = 0; col < 2; ++col) {
        CHECK_THAT((*covariance)(row, col),
                   WithinAbs(expected(row, col), solution_tolerance<T>(1)));
      }
    }
  }
}

TEMPLATE_TEST_CASE("Covariance - Manifold estimate", "[Covariance]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto R = problem.rotation2_decision_variable();
  auto p = problem.real_parameter();
  p.set_value(T(0.5));

  // R is the rotation by p
  problem.minimize((R.cos() - slp::cos(p)) * (R.cos() - slp::cos(p)) +
                   (R.sin() - slp::sin(p)) * (R.sin() - slp::sin(p)));

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // R's angle follows p, so it has p's variance
  const Eigen::Matrix<T, 1, 1> Σ{T(0.3)};
  const auto covariance = slp::covariance(problem, R, p, Σ);
  REQUIRE(covariance);
  REQUIRE(covariance->rows() == 1);
  REQUIRE(covariance->cols() == 1);
  CHECK_THAT((*covariance)(0, 0), WithinAbs(Σ(0, 0), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Covariance - Manifold measurement", "[Covariance]",
                   SCALAR_TYPES) {
  using T = TestType;
  using std::cos;
  using std::sin;

  slp::Problem<T> problem;

  auto R = problem.rotation2_decision_variable();
  auto Q = problem.rotation2_parameter();
  Q.set_value(T(0.5));

  // R = Q
  problem.minimize((R.cos() - Q.cos()) * (R.cos() - Q.cos()) +
                   (R.sin() - Q.sin()) * (R.sin() - Q.sin()));

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // R's angle θ follows Q's, so (cos θ, sin θ) has sensitivity
  // S = (−sin θ, cos θ) and covariance SΣSᵀ
  const Eigen::Matrix<T, 1, 1> Σ{T(0.3)};
  const Eigen::Vector<T, 2> S{-sin(T(0.5)), cos(T(0.5))};
  const Eigen::Matrix<T, 2, 2> expected = S * Σ * S.transpose();

  const auto covariance =
      slp::covariance(problem, {{R.cos()}, {R.sin()}}, Q, Σ);
  REQUIRE(covariance);
  REQUIRE(covariance->rows() == 2);
  REQUIRE(covariance->cols() == 2);
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 2; ++col) {
      CHECK_THAT((*covariance)(row, col),
                 WithinAbs(expected(row, col), solution_tolerance<T>(1)));
    }
  }
}

TEMPLATE_TEST_CASE("Covariance - Manifold estimate and measurement",
                   "[Covariance]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto R = problem.rotation3_decision_variable();
  auto Q = problem.rotation3_parameter();
  Q.set_value(Eigen::Quaternion<T>{Eigen::AngleAxis<T>{
      T(0.5), Eigen::Vector3<T>{T(1), T(2), T(3)}.normalized()}});

  // R = Q
  problem.minimize(
      (R.w() - Q.w()) * (R.w() - Q.w()) + (R.x() - Q.x()) * (R.x() - Q.x()) +
      (R.y() - Q.y()) * (R.y() - Q.y()) + (R.z() - Q.z()) * (R.z() - Q.z()));

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // R's tangent coordinates move with Q's, so R has Q's covariance
  const Eigen::Matrix<T, 3, 3> Σ{{T(0.5), T(0.2), T(0.1)},
                                 {T(0.2), T(0.3), T(0.0)},
                                 {T(0.1), T(0.0), T(0.4)}};
  const auto covariance = slp::covariance(problem, R, Q, Σ);
  REQUIRE(covariance);
  REQUIRE(covariance->rows() == 3);
  REQUIRE(covariance->cols() == 3);
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      CHECK_THAT((*covariance)(row, col),
                 WithinAbs(Σ(row, col), solution_tolerance<T>(1)));
    }
  }
}

TEMPLATE_TEST_CASE("Covariance - No solution", "[Covariance]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.real_decision_variable();
  auto p = problem.real_parameter();

  problem.minimize((x - p) * (x - p));

  CHECK_FALSE(slp::covariance(problem, x, p, Eigen::Matrix<T, 1, 1>{T(1)}));
}
