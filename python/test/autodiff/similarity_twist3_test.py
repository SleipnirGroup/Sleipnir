import sys

import numpy as np
import pytest
import scipy.linalg
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import (
    Hessian,
    Jacobian,
    RealMatrix,
    Similarity3,
    SimilarityTwist3,
    block,
)
from sleipnir.optimization import EqualityConstraints, Problem
from tolerance import rounding_tolerance


def test_similarity_twist3_exp_and_log() -> None:
    # exp() is the matrix exponential of the generator
    #
    #   [σI + Ω  v]
    #   [  0     0]
    #
    # where Ω is the cross product matrix of ω. scipy.linalg.expm()'s error is
    # up to a few hundred ε times the result's largest entry.
    axis = np.array([[1.0], [-2.0], [0.5]]) / np.linalg.norm([1.0, -2.0, 0.5])
    v = np.array([[1.0], [-2.0], [0.5]])
    for σ, θ in [
        (0.0, 0.0),
        (1e-9, 1e-9),
        (0.3, 0.0),
        (0.0, 2.0),
        (0.6, 0.8),
        (-1.5, 0.2),
        (2.0, 3.0),
    ]:
        ω = θ * axis
        twist = SimilarityTwist3(v, ω, σ)
        ω_x, ω_y, ω_z = ω.ravel()
        G = np.zeros((4, 4))
        G[:3, :3] = σ * np.identity(3) + np.array(
            [[0.0, -ω_z, ω_y], [ω_z, 0.0, -ω_x], [-ω_y, ω_x, 0.0]]
        )
        G[:3, 3:] = v
        expected = scipy.linalg.expm(G)
        assert twist.exp().to_matrix().value() == pytest.approx(
            expected, abs=rounding_tolerance(1000) * np.abs(expected).max()
        )

        log = twist.exp().log()
        assert log.linear().value() == pytest.approx(v, abs=rounding_tolerance(100))
        assert log.angular().value() == pytest.approx(ω, abs=rounding_tolerance(100))
        assert log.log_scale().value() == pytest.approx(σ, abs=rounding_tolerance(10))

    # exp() of a twist is a one-parameter subgroup, so exp(ξ) = exp(ξ/2)²
    ξ = SimilarityTwist3(
        np.array([[1.0], [-2.0], [0.5]]), np.array([[0.3], [-1.2], [2.0]]), 0.7
    )
    half = (ξ * 0.5).exp()
    assert (half * half).to_matrix().value() == pytest.approx(
        ξ.exp().to_matrix().value(), abs=rounding_tolerance(50)
    )

    # exp(log(S)) = S
    q = Rotation.from_rotvec(2.9 * np.ones(3) / np.sqrt(3.0))
    similarity = Similarity3(
        np.array([[3.0], [1.0], [-2.0]]),
        q.as_quat(scalar_first=True),
        0.2,
    )
    assert similarity.log().exp().to_matrix().value() == pytest.approx(
        similarity.to_matrix().value(), abs=rounding_tolerance(50)
    )

    sum = ξ + ξ - (-ξ)
    assert isinstance(sum, SimilarityTwist3)
    assert sum.log_scale().value() == pytest.approx(2.1, abs=rounding_tolerance(50))
    assert isinstance(ξ == 2.0 * ξ, EqualityConstraints)


def test_similarity_twist3_derivatives_at_zero_and_across_the_series_switches() -> None:
    ε = sys.float_info.epsilon

    problem = Problem()
    linear = problem.real_decision_variable(3)
    angular = problem.real_decision_variable(3)
    log_scale = problem.real_decision_variable()
    wrt = block([[linear], [angular], [RealMatrix([[log_scale]])]])

    ξ = SimilarityTwist3(linear, angular, log_scale)
    similarity = ξ.exp()
    twist = similarity.log()

    # A function that depends on every series
    out = block(
        [
            [similarity.translation()],
            [twist.linear()],
            [twist.angular()],
            [RealMatrix([[twist.log_scale()]])],
        ]
    )
    f = similarity.translation().squared_norm() + twist.linear().squared_norm()

    J = Jacobian(out, wrt)
    H = Hessian(f, wrt)

    # At zero, exp() is the identity to first order, so the translation's
    # Jacobian is [I 0], and log(exp(ξ)) = ξ has Jacobian I
    linear.set_value(np.zeros((3, 1)))
    angular.set_value(np.zeros((3, 1)))
    log_scale.set_value(0.0)
    J_expected = np.zeros((10, 7))
    J_expected[:3, :3] = np.identity(3)
    J_expected[3:, :] = np.identity(7)
    assert J.value().todense() == pytest.approx(J_expected, abs=rounding_tolerance(1))
    assert np.isfinite(H.value().todense()).all()

    # The series and closed forms agree on either side of each switch:
    # σ² + θ² = 1, θ² = σ², and σ² = 1
    axis = np.array([[1.0], [-2.0], [0.5]])
    axis /= np.linalg.norm(axis)
    linear.set_value(np.array([[0.3], [-1.0], [2.0]]))
    for σ, θ, vary_θ in [
        (0.6, 0.8, True),
        (1.0, 1.0, True),
        (-1.0, 0.5, False),
        (1.0, 0.5, False),
    ]:
        J_values = []
        H_values = []
        for factor in [1 - 4 * ε, 1 + 4 * ε]:
            angular.set_value((θ * factor if vary_θ else θ) * axis)
            log_scale.set_value(σ if vary_θ else σ * factor)
            J_values.append(J.value().todense())
            H_values.append(H.value().todense())

        J_below, J_above = J_values
        H_below, H_above = H_values
        assert J_below == pytest.approx(J_above, abs=rounding_tolerance(100))
        assert H_below == pytest.approx(H_above, abs=rounding_tolerance(500))
