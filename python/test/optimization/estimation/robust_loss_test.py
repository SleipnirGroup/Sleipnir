import math
from collections.abc import Callable

import pytest
from sleipnir.autodiff import Real
from sleipnir.optimization import (
    ExitStatus,
    Problem,
    cauchy_loss,
    geman_mcclure_loss,
    pseudo_huber_loss,
)
from tolerance import rounding_tolerance


def test_robust_loss_values() -> None:
    c = 2.0

    # Each loss is r² for small residuals
    small = Real(1e-4)
    assert cauchy_loss(small, c).value() == pytest.approx(1e-4, abs=1e-6)
    assert geman_mcclure_loss(small, c).value() == pytest.approx(1e-4, abs=1e-6)
    assert pseudo_huber_loss(small, c).value() == pytest.approx(1e-4, abs=1e-6)

    # Each loss at a residual equal to its scale
    r_sq = Real(c * c)
    assert cauchy_loss(r_sq, c).value() == pytest.approx(
        4.0 * math.log(2.0), abs=rounding_tolerance(10)
    )
    assert geman_mcclure_loss(r_sq, c).value() == pytest.approx(
        2.0, abs=rounding_tolerance(10)
    )
    assert pseudo_huber_loss(r_sq, c).value() == pytest.approx(
        8.0 * (math.sqrt(2.0) - 1.0), abs=rounding_tolerance(10)
    )


def test_robust_loss_outlier() -> None:
    # The least squares estimate of these samples' mean is 2.8, pulled far from
    # the inliers by the outlier at 10
    c = 0.5

    def robust_mean(loss: Callable[[Real, float], Real]) -> float:
        problem = Problem()
        x = problem.real_decision_variable()

        J = Real(0.0)
        for y in (0.9, 1.0, 1.1, 1.0, 10.0):
            J += loss((x - y) * (x - y), c)
        problem.minimize(J)

        assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

        return x.value()

    # The outlier's pull on the Cauchy and Geman–McClure losses is nearly zero,
    # so their estimates stay near the inliers' mean of 1
    assert robust_mean(cauchy_loss) == pytest.approx(1.0, abs=0.01)
    assert robust_mean(geman_mcclure_loss) == pytest.approx(1.0, abs=1e-3)

    # The pseudo-Huber loss bounds the outlier's pull, so the outlier shifts the
    # mean by about 2c/(2 · 4 inliers)
    assert robust_mean(pseudo_huber_loss) == pytest.approx(1.0, abs=0.2)
