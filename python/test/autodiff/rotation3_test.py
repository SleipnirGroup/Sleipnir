import math
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import (
    ExpressionType,
    Hessian,
    Jacobian,
    RealMatrix,
    Rotation3,
    UnitVector,
)
from sleipnir.optimization import ExitStatus, Problem
from tolerance import rounding_tolerance, solution_tolerance


def test_rotation3_default_and_set_value() -> None:
    problem = Problem()
    q = problem.rotation3_decision_variable()

    assert isinstance(q, Rotation3)
    assert (q.value() == np.array([1.0, 0.0, 0.0, 0.0])).all()

    # set_value() normalizes
    q.set_value(2.0, 0.0, 0.0, 0.0)
    assert q.value()[0] == 1.0

    q.set_value(1.0, 1.0, 1.0, 1.0)
    assert q.value() == pytest.approx(np.full(4, 0.5), abs=rounding_tolerance(10))


def test_rotation3_parameter() -> None:
    problem = Problem()
    q = problem.rotation3_parameter()

    assert isinstance(q, Rotation3)
    assert (q.value() == np.array([1.0, 0.0, 0.0, 0.0])).all()
    assert q.w().type() == ExpressionType.PARAMETER

    # set_value() normalizes
    q.set_value(2.0, 0.0, 0.0, 2.0)
    assert q.value() == pytest.approx(
        np.array([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]), abs=rounding_tolerance(10)
    )


def test_rotation3_operations() -> None:
    problem = Problem()
    q1 = problem.rotation3_decision_variable()
    q2 = problem.rotation3_decision_variable()
    v = problem.unit_vector_decision_variable(3)

    q1_axis = np.array([1.0, 2.0, -1.0])
    q2_axis = np.array([0.5, -1.0, 3.0])
    q1_value = Rotation.from_rotvec(0.7 * q1_axis / np.linalg.norm(q1_axis))
    q2_value = Rotation.from_rotvec(-2.1 * q2_axis / np.linalg.norm(q2_axis))
    v_value = np.array([[0.2], [-0.9], [0.4]])
    v_value /= np.linalg.norm(v_value)
    p_value = np.array([[1.5], [-2.0], [0.5]])

    q1.set_value(*q1_value.as_quat(scalar_first=True))
    q2.set_value(*q2_value.as_quat(scalar_first=True))
    v.set_value(v_value)

    # Composition
    q12_expected = q1_value * q2_value
    assert (q1 * q2).value() == pytest.approx(
        q12_expected.as_quat(scalar_first=True), abs=rounding_tolerance(50)
    )

    # Inverse
    q1_inv = q1.inverse()
    assert q1_inv.value() == pytest.approx(
        q1_value.inv().as_quat(scalar_first=True), abs=rounding_tolerance(50)
    )
    assert (q1 * q1_inv).value() == pytest.approx(
        np.array([1.0, 0.0, 0.0, 0.0]), abs=rounding_tolerance(50)
    )

    # Rotation matrix
    assert q1.to_matrix().value() == pytest.approx(
        q1_value.as_matrix(), abs=rounding_tolerance(50)
    )

    # Rotating a UnitVector returns a UnitVector
    rotated_v = q1 @ v
    assert isinstance(rotated_v, UnitVector)
    assert rotated_v.value() == pytest.approx(
        q1_value.as_matrix() @ v_value, abs=rounding_tolerance(50)
    )

    # Rotating a vector returns a vector
    rotated_p = q1 @ p_value
    assert isinstance(rotated_p, RealMatrix)
    assert rotated_p.value() == pytest.approx(
        q1_value.as_matrix() @ p_value, abs=rounding_tolerance(50)
    )


def test_rotation3_tolerance() -> None:
    # The cost pulls the rotation toward 2 rad about an axis, and the constraint
    # keeps it within 0.4 rad of the identity
    q_target_axis = np.array([1.0, 1.0, 0.0])
    q_target = Rotation.from_rotvec(2.0 * q_target_axis / np.linalg.norm(q_target_axis))
    target = Rotation3(q_target.as_quat(scalar_first=True))

    problem = Problem()
    q = problem.rotation3_decision_variable()

    q_dot = (
        q.w() * target.w()
        + q.x() * target.x()
        + q.y() * target.y()
        + q.z() * target.z()
    )
    problem.minimize(-q_dot * q_dot)
    error = q.relative_to(Rotation3(1.0, 0.0, 0.0, 0.0)).to_vector()
    problem.subject_to(error.squared_norm() <= 0.4 * 0.4)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert 2 * math.acos(abs(q.value()[0])) == pytest.approx(
        0.4, abs=solution_tolerance(1)
    )


def test_rotation3_relative_to() -> None:
    # other * this.relative_to(other) = this
    qa_axis = np.array([1.0, 2.0, 0.0])
    qa = Rotation.from_rotvec(0.5 * qa_axis / np.linalg.norm(qa_axis))
    qb_axis = np.array([0.0, -1.0, 3.0])
    qb = Rotation.from_rotvec(-1.2 * qb_axis / np.linalg.norm(qb_axis))
    q1 = Rotation3(qa.as_quat(scalar_first=True))
    q2 = Rotation3(qb.as_quat(scalar_first=True))
    assert (q2 * q1.relative_to(q2)).value() == pytest.approx(
        qa.as_quat(scalar_first=True), abs=rounding_tolerance(50)
    )
    assert q1.relative_to(Rotation3(1.0, 0.0, 0.0, 0.0)).value() == pytest.approx(
        qa.as_quat(scalar_first=True), abs=rounding_tolerance(50)
    )


# Small angles use the series, and large angles use atan2
@pytest.mark.parametrize("angle", [0.0, 1e-8, 1e-3, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0])
def test_rotation3_to_vector_value(angle: float) -> None:
    problem = Problem()
    q = problem.rotation3_decision_variable()
    r = q.to_vector()

    axis = np.array([[1.0], [-2.0], [0.5]])
    axis /= np.linalg.norm(axis)

    # q and −q give the same rotation vector
    for sign in [1.0, -1.0]:
        q_value = Rotation.from_rotvec(angle * axis.ravel()).as_quat(scalar_first=True)
        q.set_value(*(sign * q_value))

        assert r.value() == pytest.approx(angle * axis, abs=rounding_tolerance(50))


def test_rotation3_to_vector_derivatives() -> None:
    ε = sys.float_info.epsilon

    problem = Problem()
    q = problem.rotation3_decision_variable()
    r = q.to_vector()
    wrt = RealMatrix([[q.w()], [q.x()], [q.y()], [q.z()]])

    # ‖r‖² = θ_sq, which is smooth near the identity
    θ_sq = r.squared_norm()

    J = Jacobian(r, wrt)
    H = Hessian(θ_sq, wrt)

    # At the identity, r ≈ 2u/w, so ∂r/∂u = 2I and ∂r/∂w = 0, and
    # θ_sq ≈ 4‖u‖²/w², so ∇²θ_sq = diag(0, 8, 8, 8)
    q.set_value(1.0, 0.0, 0.0, 0.0)

    J_expected = np.array(
        [[0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 2.0]]
    )
    assert J.value().todense() == pytest.approx(J_expected, abs=rounding_tolerance(1))

    H_expected = np.diag([0.0, 8.0, 8.0, 8.0])
    assert H.value().todense() == pytest.approx(H_expected, abs=rounding_tolerance(1))

    # The series and atan2 branches agree on either side of the switch
    # t = ‖u‖²/w² = ε^(2/17)
    t_max = ε ** (2 / 17)
    half_angle_max = math.atan(math.sqrt(t_max))
    axis = np.array([1.0, -2.0, 0.5])
    axis /= np.linalg.norm(axis)

    q.set_value(
        *Rotation.from_rotvec(2 * half_angle_max * (1 - 4 * ε) * axis).as_quat(
            scalar_first=True
        )
    )
    J_series = J.value().todense()
    H_series = H.value().todense()

    q.set_value(
        *Rotation.from_rotvec(2 * half_angle_max * (1 + 4 * ε) * axis).as_quat(
            scalar_first=True
        )
    )
    J_atan2 = J.value().todense()
    H_atan2 = H.value().todense()

    assert J_series == pytest.approx(J_atan2, abs=rounding_tolerance(100))
    assert H_series == pytest.approx(H_atan2, abs=rounding_tolerance(1e4))
    assert np.isfinite(J_series).all()
    assert np.isfinite(H_series).all()


def test_rotation3_from_rotation_vector() -> None:
    axis = np.array([[1.0], [-2.0], [0.5]])
    axis /= np.linalg.norm(axis)

    # Angles on both sides of the series switch at θ = 2
    for angle in [0.0, 1e-9, 0.5, 1.999, 2.001, 3.0, 4.0]:
        q = Rotation3(angle * axis)
        expected = Rotation.from_rotvec(angle * axis.ravel())

        assert q.value() == pytest.approx(
            expected.as_quat(scalar_first=True), abs=rounding_tolerance(10)
        )

        # to_vector() is the inverse for angles in [0, π]
        if angle <= math.pi:
            assert q.to_vector().value() == pytest.approx(
                angle * axis, abs=rounding_tolerance(10)
            )
