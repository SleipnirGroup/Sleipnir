// Copyright (c) Sleipnir contributors

#include <cmath>
#include <functional>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/estimation/robust_loss.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Robust loss - Values", "[RobustLoss]", SCALAR_TYPES) {
  using T = TestType;
  using std::log;
  using std::sqrt;

  constexpr T c(2);
  constexpr T tolerance(1e-6);

  // Each loss is r² for small residuals
  const slp::Real<T> small{T(1e-4)};
  CHECK_THAT(slp::cauchy_loss(small, c).value(), WithinAbs(T(1e-4), tolerance));
  CHECK_THAT(slp::geman_mcclure_loss(small, c).value(),
             WithinAbs(T(1e-4), tolerance));
  CHECK_THAT(slp::pseudo_huber_loss(small, c).value(),
             WithinAbs(T(1e-4), tolerance));

  // Each loss at a residual equal to its scale
  const slp::Real<T> r_sq{c * c};
  CHECK_THAT(slp::cauchy_loss(r_sq, c).value(),
             WithinAbs(T(4) * log(T(2)), rounding_tolerance<T>(10)));
  CHECK_THAT(slp::geman_mcclure_loss(r_sq, c).value(),
             WithinAbs(T(2), rounding_tolerance<T>(10)));
  CHECK_THAT(slp::pseudo_huber_loss(r_sq, c).value(),
             WithinAbs(T(8) * (sqrt(T(2)) - T(1)), rounding_tolerance<T>(10)));
}

TEMPLATE_TEST_CASE("Robust loss - Outlier", "[RobustLoss]", SCALAR_TYPES) {
  using T = TestType;

  // The least squares estimate of these samples' mean is 2.8, pulled far from
  // the inliers by the outlier at 10
  constexpr T c(0.5);
  auto robust_mean =
      [&](std::function<slp::Real<T>(const slp::Real<T>&, T)> loss) {
        slp::Problem<T> problem;
        auto x = problem.real_decision_variable();

        slp::Real J = T(0);
        for (T y : {T(0.9), T(1), T(1.1), T(1), T(10)}) {
          J += loss((x - y) * (x - y), c);
        }
        problem.minimize(J);

        CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

        return x.value();
      };

  // The outlier's pull on the Cauchy and Geman–McClure losses is nearly zero,
  // so their estimates stay near the inliers' mean of 1
  CHECK_THAT(robust_mean(slp::cauchy_loss<T>), WithinAbs(T(1), T(0.01)));
  CHECK_THAT(robust_mean(slp::geman_mcclure_loss<T>), WithinAbs(T(1), T(1e-3)));

  // The pseudo-Huber loss bounds the outlier's pull, so the outlier shifts the
  // mean by about 2c/(2 · 4 inliers)
  CHECK_THAT(robust_mean(slp::pseudo_huber_loss<T>), WithinAbs(T(1), T(0.2)));
}
