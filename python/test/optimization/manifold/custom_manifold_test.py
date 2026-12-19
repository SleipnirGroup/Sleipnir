import math
from typing import override

import numpy as np
import numpy.typing as npt
from sleipnir.autodiff import ExpressionType, Real, RealMatrix
from sleipnir.optimization import (
    ExitStatus,
    IterationInfo,
    Manifold,
    ManifoldPoint,
    Problem,
)
from tolerance import rounding_tolerance, solution_tolerance


class RotationMatrix2:
    """
    A 2D rotation matrix of decision variables or parameters.
    """

    def __init__(self, manifold: Manifold, point: ManifoldPoint) -> None:
        """
        Constructs a rotation matrix with an initial value of the identity.

        Args:
            manifold: The manifold of 2D rotation matrices.
            point: The point on the manifold.
        """
        self._point = point
        self.set_value(np.eye(2))

    def matrix(self) -> RealMatrix:
        """
        Returns the rotation matrix.
        """
        return self._point.local_parameterization()

    def value(self) -> npt.NDArray[np.float64]:
        """
        Returns the rotation matrix's value.
        """
        return self._point.value()

    def set_value(self, M: npt.NDArray[np.float64]) -> None:
        """
        Sets the value to the rotation matrix nearest to a matrix.

        Args:
            M: The matrix.
        """
        # The nearest rotation to M has angle atan2(M₁₀ − M₀₁, M₀₀ + M₁₁)
        θ = math.atan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1])
        self._point.set_value(
            np.array([[math.cos(θ), -math.sin(θ)], [math.sin(θ), math.cos(θ)]])
        )


class RotationMatrix2Manifold(Manifold):
    """
    2D rotations, stored as 2 × 2 rotation matrices.

    The retraction is R_R(p) = R [cos p, −sin p; sin p, cos p].
    """

    point_type = RotationMatrix2

    @override
    def tangent_size(self, rows: int, cols: int) -> int:
        return 1

    @override
    def retraction(
        self,
        rows: int,
        cols: int,
        x: npt.NDArray[np.float64],
        α: float,
        p: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        θ = math.atan2(x[2], x[0]) + α * p[0]
        c = math.cos(θ)
        s = math.sin(θ)
        return np.array([[c, -s], [s, c]])

    @override
    def log(
        self,
        rows: int,
        cols: int,
        x: npt.NDArray[np.float64],
        y: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        # The angle of RᵀS, from cos(b − a) and sin(b − a)
        return np.array(
            [math.atan2(x[0] * y[2] - x[2] * y[0], x[0] * y[0] + x[2] * y[2])]
        )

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
        retracted = manifold.retraction(2, 2, R.ravel(), 1.0, p)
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
    R = problem.manifold_decision_variable(RotationMatrix2Manifold(), 2, 2)
    t = problem.real_decision_variable(2)
    R.set_value(
        np.array([[math.cos(-2.8), -math.sin(-2.8)], [math.sin(-2.8), math.cos(-2.8)]])
    )

    cost = Real(0.0)
    for p in points:
        measured = R_true @ p + t_true.reshape(2, 1)
        cost += (R.matrix() @ p + t - measured).squared_norm()
    problem.minimize(cost)

    # Each iterate is a rotation matrix
    def callback(info: IterationInfo) -> None:
        R_value = info.x[:4].reshape(2, 2)
        assert np.max(np.abs(R_value.T @ R_value - np.eye(2))) < rounding_tolerance(10)

    problem.add_callback(callback)

    assert problem.equality_constraint_type() == ExpressionType.NONE
    assert problem.inequality_constraint_type() == ExpressionType.NONE

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert np.max(np.abs(R.value() - R_true)) < solution_tolerance(1)
    assert np.max(np.abs(t.value().ravel() - t_true)) < solution_tolerance(1)


def test_custom_manifold_default_initial_value() -> None:
    problem = Problem()
    R = problem.manifold_decision_variable(RotationMatrix2Manifold(), 2, 2)

    # Rotate e₀ onto e₁, starting from the identity
    problem.minimize(
        (
            R.matrix() @ np.array([[1.0], [0.0]]) - np.array([[0.0], [1.0]])
        ).squared_norm()
    )

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert np.max(np.abs(R.value() - np.array([[0.0, -1.0], [1.0, 0.0]]))) < (
        solution_tolerance(1)
    )


def test_custom_manifold_parameter() -> None:
    def rotation(θ: float) -> npt.NDArray[np.float64]:
        return np.array([[math.cos(θ), -math.sin(θ)], [math.sin(θ), math.cos(θ)]])

    problem = Problem()
    R = problem.manifold_parameter(RotationMatrix2Manifold(), 2, 2)
    x = problem.real_decision_variable(2)

    # Find the rotated e₀
    problem.minimize((x - R.matrix() @ np.array([[1.0], [0.0]])).squared_norm())

    for θ in [0.5, -1.0]:
        # set_value() projects a scaled rotation onto the rotation
        R.set_value(2.0 * rotation(θ))

        assert np.max(np.abs(R.value() - rotation(θ))) < rounding_tolerance(4)

        assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS
        assert np.max(
            np.abs(x.value().ravel() - [math.cos(θ), math.sin(θ)])
        ) < solution_tolerance(1)
