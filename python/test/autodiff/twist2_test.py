import math
import sys

import numpy as np
import pytest
from sleipnir.autodiff import Hessian, Jacobian, RealMatrix, Twist2, block
from sleipnir.optimization import EqualityConstraints, Problem
from tolerance import rounding_tolerance


def test_twist2_exp_and_log() -> None:
    # Moving at speed v while turning at rate ω traces a circular arc of radius
    # v/ω
    for ω in [0.0, 1e-9, 0.5, 1.5, 3.0]:
        twist = Twist2(np.array([[2.0], [0.0]]), ω)
        pose = twist.exp()

        if ω == 0.0:
            expected_translation = np.array([[2.0], [0.0]])
        else:
            expected_translation = np.array(
                [[2 * math.sin(ω) / ω], [4 * math.sin(ω / 2) ** 2 / ω]]
            )
        assert pose.translation().value() == pytest.approx(
            expected_translation, abs=rounding_tolerance(10)
        )
        assert pose.rotation().value() == pytest.approx(ω, abs=rounding_tolerance(10))

    # exp() of a twist is a one-parameter subgroup, so exp(ξ) = exp(ξ/2)², and
    # log() inverts it for angular parts in (−π, π]
    ξ = Twist2(np.array([[1.0], [-2.0]]), 2.5)
    half = (ξ * 0.5).exp()
    assert (half * half).to_matrix().value() == pytest.approx(
        ξ.exp().to_matrix().value(), abs=rounding_tolerance(50)
    )

    log = ξ.exp().log()
    assert log.linear().value() == pytest.approx(
        np.array([[1.0], [-2.0]]), abs=rounding_tolerance(50)
    )
    assert log.angular().value() == pytest.approx(2.5, abs=rounding_tolerance(50))

    # Twist arithmetic
    sum = ξ + ξ - (-ξ)
    assert isinstance(sum, Twist2)
    assert sum.linear().value() == pytest.approx(
        np.array([[3.0], [-6.0]]), abs=rounding_tolerance(50)
    )
    assert isinstance(ξ == 2.0 * ξ, EqualityConstraints)


def test_twist2_derivatives_at_zero_and_across_the_series_switch() -> None:
    ε = sys.float_info.epsilon

    problem = Problem()
    linear = problem.real_decision_variable(2)
    angular = problem.real_decision_variable()
    wrt = RealMatrix([[linear[0]], [linear[1]], [angular]])

    ξ = Twist2(linear, angular)
    pose = ξ.exp()
    twist = pose.log()

    # A function that depends on every series
    out = block(
        [[pose.translation()], [twist.linear()], [RealMatrix([[twist.angular()]])]]
    )
    f = pose.translation().squared_norm() + twist.linear().squared_norm()

    J = Jacobian(out, wrt)
    H = Hessian(f, wrt)

    # At zero, exp() is the identity to first order, so the translation's
    # Jacobian is [I 0], and log(exp(ξ)) = ξ has Jacobian I
    linear.set_value(np.zeros((2, 1)))
    angular.set_value(0.0)
    J_expected = np.zeros((5, 3))
    J_expected[:2, :2] = np.identity(2)
    J_expected[2:, :] = np.identity(3)
    assert J.value().todense() == pytest.approx(J_expected, abs=rounding_tolerance(1))
    assert np.isfinite(H.value().todense()).all()

    # The series and closed forms agree on either side of the switch at θ = ±1
    linear.set_value(np.array([[0.3], [-1.0]]))
    for θ in [-1.0, 1.0]:
        angular.set_value(θ * (1 - 4 * ε))
        J_series = J.value().todense()
        H_series = H.value().todense()

        angular.set_value(θ * (1 + 4 * ε))
        J_closed = J.value().todense()
        H_closed = H.value().todense()

        assert J_series == pytest.approx(J_closed, abs=rounding_tolerance(100))
        assert H_series == pytest.approx(H_closed, abs=rounding_tolerance(500))
