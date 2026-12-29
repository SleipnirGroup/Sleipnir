import math

import numpy as np
import pytest
from sleipnir.autodiff import (
    ExpressionType,
    Gradient,
    RealMatrix,
    Rotation2,
    UnitVector,
)
from sleipnir.optimization import ExitStatus, Problem, bounds
from tolerance import rounding_tolerance, solution_tolerance


def test_rotation2_default_and_set_value() -> None:
    problem = Problem()
    z = problem.rotation2_decision_variable()

    assert isinstance(z, Rotation2)
    assert z.value() == 0.0
    assert z.angle().value() == 0.0

    z.set_value(0.5)
    assert z.value() == pytest.approx(0.5, abs=rounding_tolerance(10))
    assert z.angle().value() == pytest.approx(0.5, abs=rounding_tolerance(10))
    assert z.cos().value() == pytest.approx(math.cos(0.5), abs=rounding_tolerance(10))
    assert z.sin().value() == pytest.approx(math.sin(0.5), abs=rounding_tolerance(10))

    # Angles are reported in (−π, π]
    z.set_value(4.0)
    assert z.value() == pytest.approx(4.0 - 2 * math.pi, abs=rounding_tolerance(10))


def test_rotation2_parameter() -> None:
    problem = Problem()
    z = problem.rotation2_parameter()

    assert isinstance(z, Rotation2)
    assert z.value() == 0.0
    assert z.cos().type() == ExpressionType.PARAMETER
    assert z.sin().type() == ExpressionType.PARAMETER

    z.set_value(0.5)
    assert z.value() == pytest.approx(0.5, abs=rounding_tolerance(10))


def test_rotation2_operations() -> None:
    problem = Problem()
    z1 = problem.rotation2_decision_variable()
    v = problem.unit_vector_decision_variable(2)
    z1.set_value(0.7)
    v_value = np.array([[0.6], [0.8]])
    v.set_value(v_value)
    z2 = Rotation2(-2.1)

    # Composition adds angles, and inversion negates them
    assert (z1 * z2).value() == pytest.approx(0.7 - 2.1, abs=rounding_tolerance(50))
    assert z1.inverse().value() == pytest.approx(-0.7, abs=rounding_tolerance(50))
    assert (z1 * z1.inverse()).value() == pytest.approx(0.0, abs=rounding_tolerance(50))

    R = np.array([[math.cos(0.7), -math.sin(0.7)], [math.sin(0.7), math.cos(0.7)]])
    assert z1.to_matrix().value() == pytest.approx(R, abs=rounding_tolerance(50))

    # Rotating a UnitVector returns a UnitVector
    rotated_v = z1 @ v
    assert isinstance(rotated_v, UnitVector)
    assert rotated_v.value() == pytest.approx(R @ v_value, abs=rounding_tolerance(50))

    # Rotating a vector returns a vector
    p = np.array([[1.5], [-2.0]])
    rotated_p = z1 @ p
    assert isinstance(rotated_p, RealMatrix)
    assert rotated_p.value() == pytest.approx(R @ p, abs=rounding_tolerance(50))


def test_rotation2_equality_constraint_from_the_opposite_heading() -> None:
    problem = Problem()
    pose = problem.pose2_decision_variable()

    # The initial heading is 0, opposite the constrained heading
    problem.minimize((pose.translation() - np.array([[1.0], [2.0]])).squared_norm())
    problem.subject_to(pose.rotation() == Rotation2(math.pi))

    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert abs(pose.rotation().value()) == pytest.approx(
        math.pi, abs=solution_tolerance(1)
    )
    assert pose.translation()[0].value() == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )


def test_rotation2_tolerance_wrapping_past_pi() -> None:
    # The allowed headings are 3 ± 0.3 rad, which wraps past π. The cost pulls
    # the heading toward −2.5 rad, past the upper end at 3.3 rad.
    problem = Problem()
    z = problem.rotation2_decision_variable()
    z.set_value(3.0)
    problem.minimize(-(z.cos() * math.cos(-2.5) + z.sin() * math.sin(-2.5)))
    error = z.relative_to(Rotation2(3.0)).angle()
    problem.subject_to(bounds(-0.3, error, 0.3))

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # The active bound's multiplier is |sin(3.3 + 2.5)| ≈ 0.46, so the
    # interior-point slack at convergence is about tolerance/0.46
    assert z.value() == pytest.approx(3.3 - 2 * math.pi, abs=solution_tolerance(5))


def test_rotation2_relative_to() -> None:
    # The relative angle wraps only when the rotations are opposite
    z1 = Rotation2(3.0)
    z2 = Rotation2(-3.0)
    assert z1.relative_to(z2).value() == pytest.approx(
        6.0 - 2 * math.pi, abs=rounding_tolerance(50)
    )


def test_rotation2_angle_gradient() -> None:
    problem = Problem()
    z = problem.rotation2_decision_variable()
    wrt = RealMatrix([[z.cos()], [z.sin()]])
    g = Gradient(z.angle(), wrt)

    # ∂θ/∂(cos θ, sin θ) = (−sin θ, cos θ) on the unit circle
    for θ in [-3.0, -1.0, 0.0, 0.5, 2.0]:
        z.set_value(θ)
        assert g.value().todense() == pytest.approx(
            np.array([[-math.sin(θ)], [math.cos(θ)]]), abs=rounding_tolerance(5)
        )


def test_rotation2_from_variable_angle() -> None:
    problem = Problem()
    θ = problem.real_decision_variable()
    θ.set_value(2.5)
    z = Rotation2(θ)

    assert z.value() == pytest.approx(2.5, abs=rounding_tolerance(10))
    assert z.angle().value() == pytest.approx(2.5, abs=rounding_tolerance(10))

    # The rotation depends on θ
    θ.set_value(-1.0)
    assert z.value() == pytest.approx(-1.0, abs=rounding_tolerance(10))
    assert z.cos().value() == pytest.approx(math.cos(-1.0), abs=rounding_tolerance(10))

    # Constants still use the float constructor
    assert Rotation2(0.5).value() == pytest.approx(0.5, abs=rounding_tolerance(10))
