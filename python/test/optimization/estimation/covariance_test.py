import math

import numpy as np
import pytest
from sleipnir.autodiff import Real, RealMatrix, block_diag, cos, sin
from sleipnir.optimization import ExitStatus, Problem, covariance
from tolerance import solution_tolerance


def test_least_squares() -> None:
    problem = Problem()

    # Fit the line y = at + b to measurements
    a, b = problem.real_decision_variable(2)
    y = problem.real_parameter(4)
    y.set_value(np.array([[1.0], [3.0], [4.0], [7.0]]))

    A = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]])

    J = Real(0.0)
    for i in range(4):
        r = A[i, 0] * a + A[i, 1] * b - y[i, 0]
        J += r * r
    problem.minimize(J)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # The first two measurements are correlated, and the last two are
    # independent with different variances
    Σ_01 = np.array([[0.5, 0.2], [0.2, 0.3]])
    Σ = np.zeros((4, 4))
    Σ[:2, :2] = Σ_01
    Σ[2, 2] = 0.1
    Σ[3, 3] = 0.4

    # The least squares solution is Sy with S = (AᵀA)⁻¹Aᵀ, so its covariance is
    # SΣSᵀ
    S = np.linalg.inv(A.T @ A) @ A.T
    expected = S @ Σ @ S.T

    estimate = RealMatrix([[a], [b]])
    for result in (
        covariance(problem, estimate, y, Σ),
        covariance(problem, estimate, y, block_diag(Σ_01, 0.1, 0.4)),
    ):
        assert result is not None
        assert result == pytest.approx(expected, abs=solution_tolerance(1))


def test_manifold_estimate() -> None:
    problem = Problem()

    R = problem.rotation2_decision_variable()
    p = problem.real_parameter()
    p.set_value(0.5)

    # R is the rotation by p
    problem.minimize(
        (R.cos() - cos(p)) * (R.cos() - cos(p))
        + (R.sin() - sin(p)) * (R.sin() - sin(p))
    )

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # R's angle follows p, so it has p's variance
    Σ = np.array([[0.3]])
    result = covariance(problem, R, p, Σ)
    assert result is not None
    assert result == pytest.approx(Σ, abs=solution_tolerance(1))


def test_manifold_measurement() -> None:
    problem = Problem()

    R = problem.rotation2_decision_variable()
    Q = problem.rotation2_parameter()
    Q.set_value(0.5)

    # R = Q
    problem.minimize(
        (R.cos() - Q.cos()) * (R.cos() - Q.cos())
        + (R.sin() - Q.sin()) * (R.sin() - Q.sin())
    )

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # R's angle θ follows Q's, so (cos θ, sin θ) has sensitivity
    # S = (−sin θ, cos θ) and covariance SΣSᵀ
    Σ = np.array([[0.3]])
    S = np.array([[-math.sin(0.5)], [math.cos(0.5)]])
    expected = S @ Σ @ S.T

    result = covariance(problem, RealMatrix([[R.cos()], [R.sin()]]), Q, Σ)
    assert result is not None
    assert result == pytest.approx(expected, abs=solution_tolerance(1))


def test_manifold_estimate_and_measurement() -> None:
    problem = Problem()

    R = problem.rotation3_decision_variable()
    Q = problem.rotation3_parameter()
    axis = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    Q.set_value(math.cos(0.25), *(math.sin(0.25) * axis))

    # R = Q
    problem.minimize(
        (R.w() - Q.w()) ** 2
        + (R.x() - Q.x()) ** 2
        + (R.y() - Q.y()) ** 2
        + (R.z() - Q.z()) ** 2
    )

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # R's tangent coordinates move with Q's, so R has Q's covariance
    Σ = np.array([[0.5, 0.2, 0.1], [0.2, 0.3, 0.0], [0.1, 0.0, 0.4]])
    result = covariance(problem, R, Q, Σ)
    assert result is not None
    assert result == pytest.approx(Σ, abs=solution_tolerance(1))


def test_no_solution() -> None:
    problem = Problem()

    x = problem.real_decision_variable()
    p = problem.real_parameter()

    problem.minimize((x - p) * (x - p))

    assert covariance(problem, x, p, np.array([[1.0]])) is None
