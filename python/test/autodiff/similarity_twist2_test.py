import sys

import numpy as np
import pytest
import scipy.linalg
from sleipnir.autodiff import (
    Hessian,
    Jacobian,
    RealMatrix,
    Similarity2,
    SimilarityTwist2,
    block,
)
from sleipnir.optimization import EqualityConstraints, Problem
from tolerance import rounding_tolerance


def test_similarity_twist2_exp_and_log() -> None:
    # exp() is the matrix exponential of the generator
    #
    #   [σ  −θ  v₀]
    #   [θ   σ  v₁]
    #   [0   0  0 ]
    #
    # scipy.linalg.expm()'s error is up to a few hundred ε times the result's
    # largest entry.
    v = np.array([[1.0], [-2.0]])
    for σ, θ in [
        (0.0, 0.0),
        (1e-9, -1e-9),
        (0.3, 0.0),
        (0.0, 2.0),
        (0.6, -0.8),
        (-1.5, 0.2),
        (2.0, 3.0),
    ]:
        twist = SimilarityTwist2(v, θ, σ)
        G = np.array([[σ, -θ, v[0, 0]], [θ, σ, v[1, 0]], [0.0, 0.0, 0.0]])
        expected = scipy.linalg.expm(G)
        assert twist.exp().to_matrix().value() == pytest.approx(
            expected, abs=rounding_tolerance(1000) * np.abs(expected).max()
        )

        log = twist.exp().log()
        assert log.linear().value() == pytest.approx(v, abs=rounding_tolerance(100))
        assert log.angular().value() == pytest.approx(θ, abs=rounding_tolerance(10))
        assert log.log_scale().value() == pytest.approx(σ, abs=rounding_tolerance(10))

    # exp() of a twist is a one-parameter subgroup, so exp(ξ) = exp(ξ/2)²
    ξ = SimilarityTwist2(np.array([[1.0], [-2.0]]), 2.5, 0.7)
    half = (ξ * 0.5).exp()
    assert (half * half).to_matrix().value() == pytest.approx(
        ξ.exp().to_matrix().value(), abs=rounding_tolerance(50)
    )

    # exp(log(S)) = S
    similarity = Similarity2(np.array([[3.0], [1.0]]), -2.9, 0.2)
    assert similarity.log().exp().to_matrix().value() == pytest.approx(
        similarity.to_matrix().value(), abs=rounding_tolerance(50)
    )

    # Twist arithmetic
    sum = ξ + ξ - (-ξ)
    assert isinstance(sum, SimilarityTwist2)
    assert sum.linear().value() == pytest.approx(
        np.array([[3.0], [-6.0]]), abs=rounding_tolerance(50)
    )
    assert sum.log_scale().value() == pytest.approx(2.1, abs=rounding_tolerance(50))
    assert isinstance(ξ == 2.0 * ξ, EqualityConstraints)


def test_similarity_twist2_derivatives_at_zero_and_across_the_series_switch() -> None:
    ε = sys.float_info.epsilon

    problem = Problem()
    linear = problem.real_decision_variable(2)
    angular = problem.real_decision_variable()
    log_scale = problem.real_decision_variable()
    wrt = RealMatrix([[linear[0]], [linear[1]], [angular], [log_scale]])

    ξ = SimilarityTwist2(linear, angular, log_scale)
    similarity = ξ.exp()
    twist = similarity.log()

    # A function that depends on the series
    out = block(
        [
            [similarity.translation()],
            [twist.linear()],
            [RealMatrix([[twist.angular()], [twist.log_scale()]])],
        ]
    )
    f = similarity.translation().squared_norm() + twist.linear().squared_norm()

    J = Jacobian(out, wrt)
    H = Hessian(f, wrt)

    # At zero, exp() is the identity to first order, so the translation's
    # Jacobian is [I 0], and log(exp(ξ)) = ξ has Jacobian I
    linear.set_value(np.zeros((2, 1)))
    angular.set_value(0.0)
    log_scale.set_value(0.0)
    J_expected = np.zeros((6, 4))
    J_expected[:2, :2] = np.identity(2)
    J_expected[2:, :] = np.identity(4)
    assert J.value().todense() == pytest.approx(J_expected, abs=rounding_tolerance(1))
    assert np.isfinite(H.value().todense()).all()

    # The series and closed form agree on either side of σ² + θ² = 1
    linear.set_value(np.array([[0.3], [-1.0]]))
    for σ, θ, vary_θ in [(0.6, -0.8, True), (-0.8, 0.6, False)]:
        J_values = []
        H_values = []
        for factor in [1 - 4 * ε, 1 + 4 * ε]:
            angular.set_value(θ * factor if vary_θ else θ)
            log_scale.set_value(σ if vary_θ else σ * factor)
            J_values.append(J.value().todense())
            H_values.append(H.value().todense())

        J_below, J_above = J_values
        H_below, H_above = H_values
        assert J_below == pytest.approx(J_above, abs=rounding_tolerance(100))
        assert H_below == pytest.approx(H_above, abs=rounding_tolerance(500))
