import math
from typing import override

import numpy as np
import numpy.typing as npt
import pytest
from sleipnir.autodiff import ExpressionType, Manifold, Real, RealMatrix
from sleipnir.optimization import ExitStatus, IterationInfo, Problem
from tolerance import rounding_tolerance, solution_tolerance


def rotation(θ: float) -> npt.NDArray[np.float64]:
    """
    Returns a 2D rotation matrix.

    Args:
        θ: The angle in radians.
    """
    return np.array([[math.cos(θ), -math.sin(θ)], [math.sin(θ), math.cos(θ)]])


class RotationMatrix2Manifold(Manifold):
    """
    2D rotations, stored as 2 × 2 rotation matrices.

    Variables have an initial value of the identity. The retraction is
    R_R(p) = R [cos p, −sin p; sin p, cos p].
    """

    def __init__(self) -> None:
        super().__init__(np.eye(2), 1)

    @override
    def projection(self, M: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        # The nearest rotation to M has angle atan2(M₁₀ − M₀₁, M₀₀ + M₁₁)
        return rotation(math.atan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1]))

    @override
    def retraction(
        self, x: npt.NDArray[np.float64], α: float, p: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        return x @ rotation(α * p[0])

    @override
    def log(
        self, x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        # The angle of xᵀy
        relative = x.T @ y
        return np.array([math.atan2(relative[1, 0], relative[0, 0])])

    @override
    def retraction_taylor(self, x: RealMatrix, p: RealMatrix) -> RealMatrix:
        # cos p = 1 − p²/2 + O(p⁴) and sin p = p + O(p³)
        c = 1.0 - p[0] * p[0] / 2.0
        s = p[0]
        return x @ RealMatrix([[c, -s], [s, c]])


def test_custom_manifold_retraction_taylor_matches_retraction() -> None:
    manifold = RotationMatrix2Manifold()
    R = np.array([[math.cos(0.3), -math.sin(0.3)], [math.sin(0.3), math.cos(0.3)]])

    # The error between the retraction and its Taylor polynomial is O(h³) when
    # the polynomial matches the retraction to second order, so halving h
    # divides it by about 2³
    def error(h: float) -> float:
        p = np.array([h])
        retracted = manifold.retraction(R, 1.0, p)
        taylor = manifold.retraction_taylor(
            RealMatrix(R), RealMatrix(p.reshape(1, 1))
        ).value()
        return float(np.max(np.abs(retracted - taylor)))

    assert math.log2(error(0.1) / error(0.05)) > 2.5


def test_custom_manifold_point_set_registration() -> None:
    # The true angle is near π, and the initial guess is on the other side of
    # ±π, where an angle decision variable would have to wrap
    θ_true = 2.8
    R_true = np.array(
        [[math.cos(θ_true), -math.sin(θ_true)], [math.sin(θ_true), math.cos(θ_true)]]
    )
    t_true = np.array([1.0, -0.5])

    points = [
        np.array([[1.0], [0.0]]),
        np.array([[0.0], [2.0]]),
        np.array([[-1.0], [-1.0]]),
        np.array([[2.0], [1.0]]),
    ]

    problem = Problem()
    R = problem.manifold_decision_variable(RotationMatrix2Manifold())
    t = problem.real_decision_variable(2)
    R.set_value(
        np.array([[math.cos(-2.8), -math.sin(-2.8)], [math.sin(-2.8), math.cos(-2.8)]])
    )

    cost = Real(0.0)
    for p in points:
        measured = R_true @ p + t_true.reshape(2, 1)
        cost += (R.expression() @ p + t - measured).squared_norm()
    problem.minimize(cost)

    # Each iterate is a rotation matrix
    def callback(info: IterationInfo) -> None:
        R_value = info.x[:4].reshape(2, 2, order="F")
        assert R_value.T @ R_value == pytest.approx(
            np.eye(2), abs=rounding_tolerance(10)
        )

    problem.add_callback(callback)

    assert problem.equality_constraint_type() == ExpressionType.NONE
    assert problem.inequality_constraint_type() == ExpressionType.NONE

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert R.value() == pytest.approx(R_true, abs=solution_tolerance(1))
    assert t.value().ravel() == pytest.approx(t_true, abs=solution_tolerance(1))


def test_custom_manifold_default_initial_value() -> None:
    problem = Problem()
    R = problem.manifold_decision_variable(RotationMatrix2Manifold())

    assert np.array_equal(R.value(), np.eye(2))

    # Rotate e₀ onto e₁, starting from the identity
    problem.minimize(
        (
            R.expression() @ np.array([[1.0], [0.0]]) - np.array([[0.0], [1.0]])
        ).squared_norm()
    )

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert R.value() == pytest.approx(
        np.array([[0.0, -1.0], [1.0, 0.0]]), abs=solution_tolerance(1)
    )


def test_custom_manifold_parameter() -> None:
    problem = Problem()
    R = problem.manifold_parameter(RotationMatrix2Manifold())
    x = problem.real_decision_variable(2)

    # Find the rotated e₀
    problem.minimize((x - R.expression() @ np.array([[1.0], [0.0]])).squared_norm())

    for θ in [0.5, -1.0]:
        # set_value() projects a scaled rotation onto the rotation
        R.set_value(2.0 * rotation(θ))

        assert R.value() == pytest.approx(rotation(θ), abs=rounding_tolerance(4))

        assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS
        assert x.value().ravel() == pytest.approx(
            [math.cos(θ), math.sin(θ)], abs=solution_tolerance(1)
        )


def test_custom_manifold_parameter_sensitivity() -> None:
    problem = Problem()
    R = problem.manifold_decision_variable(RotationMatrix2Manifold())
    Q = problem.manifold_parameter(RotationMatrix2Manifold())
    Q.set_value(
        np.array([[math.cos(0.5), -math.sin(0.5)], [math.sin(0.5), math.cos(0.5)]])
    )

    # R = Q
    problem.minimize((R.expression() - Q.expression()).squared_norm())

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # R follows Q, whose tangent coordinate is its angle, so R's first column
    # (cos θ, sin θ) has derivative (−sin θ, cos θ)
    S = problem.sensitivity(
        RealMatrix([[R.expression()[0, 0]], [R.expression()[1, 0]]]), Q
    )
    assert S is not None
    assert S.shape == (2, 1)
    assert S[0, 0] == pytest.approx(-math.sin(0.5), abs=solution_tolerance(1))
    assert S[1, 0] == pytest.approx(math.cos(0.5), abs=solution_tolerance(1))


def test_custom_manifold_output_sensitivity() -> None:
    problem = Problem()
    R = problem.manifold_decision_variable(RotationMatrix2Manifold())
    Q = problem.manifold_parameter(RotationMatrix2Manifold())
    Q.set_value(
        np.array([[math.cos(0.5), -math.sin(0.5)], [math.sin(0.5), math.cos(0.5)]])
    )

    # R = Q
    problem.minimize((R.expression() - Q.expression()).squared_norm())

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # R follows Q, so R's angle follows Q's
    S = problem.sensitivity(R, Q)
    assert S is not None
    assert S.shape == (1, 1)
    assert S[0, 0] == pytest.approx(1.0, abs=solution_tolerance(1))


def test_custom_manifold_wrong_shape() -> None:
    class WrongShapeManifold(RotationMatrix2Manifold):
        @override
        def retraction(
            self, x: npt.NDArray[np.float64], α: float, p: npt.NDArray[np.float64]
        ) -> npt.NDArray[np.float64]:
            return np.eye(3)

    problem = Problem()
    R = problem.manifold_decision_variable(WrongShapeManifold())
    problem.minimize((R.expression() - rotation(0.5)).squared_norm())

    with pytest.raises(ValueError):
        problem.solve()
