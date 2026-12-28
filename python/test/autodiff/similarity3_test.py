import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import ExpressionType, Real, RealMatrix, Rotation3, Similarity3
from sleipnir.optimization import ExitStatus, Problem
from tolerance import rounding_tolerance, solution_tolerance


def test_similarity3_default_and_set_value() -> None:
    problem = Problem()
    similarity = problem.similarity3_decision_variable()

    assert isinstance(similarity, Similarity3)
    assert isinstance(similarity.rotation(), Rotation3)
    assert (similarity.translation().value().ravel() == np.zeros(3)).all()
    assert (similarity.rotation().value() == [1.0, 0.0, 0.0, 0.0]).all()
    assert similarity.log_scale().value() == 0.0
    assert similarity.scale().value() == 1.0

    similarity.translation().set_value(np.array([[1.0], [-2.0], [3.0]]))
    similarity.rotation().set_value(2.0, 0.0, 0.0, 0.0)
    similarity.log_scale().set_value(math.log(3.0))

    assert similarity.translation()[2].value() == 3.0
    assert similarity.rotation().value()[0] == 1.0
    assert similarity.scale().value() == pytest.approx(3.0, abs=rounding_tolerance(10))


def test_similarity3_parameter() -> None:
    points = [
        np.array([[1.0], [0.0], [0.0]]),
        np.array([[0.0], [2.0], [0.0]]),
        np.array([[0.0], [0.0], [-1.0]]),
        np.array([[1.0], [1.0], [1.0]]),
    ]

    problem = Problem()
    similarity = problem.similarity3_decision_variable()
    target = problem.similarity3_parameter()

    assert isinstance(target, Similarity3)
    assert (target.translation().value().ravel() == np.zeros(3)).all()
    assert (target.rotation().value() == np.array([1.0, 0.0, 0.0, 0.0])).all()
    assert target.log_scale().value() == 0.0
    assert target.translation()[0].type() == ExpressionType.PARAMETER
    assert target.rotation().w().type() == ExpressionType.PARAMETER
    assert target.log_scale().type() == ExpressionType.PARAMETER

    cost = Real(0.0)
    for p in points:
        cost += (similarity @ p - target @ p).squared_norm()
    problem.minimize(cost)

    for t, angle, axis, log_scale in [
        (np.array([[1.0], [-0.5], [2.0]]), 0.7, [0.2, 1.0, -0.4], 0.3),
        (np.array([[-1.0], [2.0], [0.0]]), 2.5, [1.0, 0.0, 0.5], -0.2),
    ]:
        q = Rotation.from_rotvec(angle * np.array(axis) / np.linalg.norm(axis)).as_quat(
            scalar_first=True
        )
        target.translation().set_value(t)
        target.rotation().set_value(*q)
        target.log_scale().set_value(log_scale)

        assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

        assert similarity.translation().value() == pytest.approx(
            t, abs=solution_tolerance(1)
        )
        assert abs(similarity.rotation().value() @ q) == pytest.approx(
            1.0, abs=solution_tolerance(1)
        )
        assert similarity.log_scale().value() == pytest.approx(
            log_scale, abs=solution_tolerance(1)
        )


def test_similarity3_operations() -> None:
    q1_axis = np.array([1.0, 2.0, -1.0])
    q2_axis = np.array([0.0, -1.0, 3.0])
    q1 = Rotation.from_rotvec(0.7 * q1_axis / np.linalg.norm(q1_axis))
    q2 = Rotation.from_rotvec(-2.1 * q2_axis / np.linalg.norm(q2_axis))
    t1 = np.array([[1.0], [2.0], [3.0]])
    t2 = np.array([[-0.5], [0.25], [1.5]])
    s1 = 1.5
    s2 = 0.4

    problem = Problem()
    similarity1 = problem.similarity3_decision_variable()
    similarity1.translation().set_value(t1)
    similarity1.rotation().set_value(*q1.as_quat(scalar_first=True))
    similarity1.log_scale().set_value(math.log(s1))
    similarity2 = Similarity3(t2, q2.as_quat(scalar_first=True), s2)

    def to_numpy(t: np.ndarray, q: Rotation, s: float) -> np.ndarray:
        result = np.identity(4)
        result[:3, :3] = s * q.as_matrix()
        result[:3, 3:] = t
        return result

    T1 = to_numpy(t1, q1, s1)
    T2 = to_numpy(t2, q2, s2)

    assert similarity1.to_matrix().value() == pytest.approx(
        T1, abs=rounding_tolerance(50)
    )
    assert (similarity1 * similarity2).to_matrix().value() == pytest.approx(
        T1 @ T2, abs=rounding_tolerance(50)
    )
    assert similarity1.inverse().to_matrix().value() == pytest.approx(
        np.linalg.inv(T1), abs=rounding_tolerance(50)
    )
    assert (similarity1 * similarity1.inverse()).to_matrix().value() == pytest.approx(
        np.identity(4), abs=rounding_tolerance(50)
    )

    # Similarity transforms can also be made from a translation, a Rotation3,
    # and a log scale
    similarity2_from_parts = Similarity3(
        RealMatrix(t2), Rotation3(q2.as_quat(scalar_first=True)), math.log(s2)
    )
    assert similarity2_from_parts.to_matrix().value() == pytest.approx(
        T2, abs=rounding_tolerance(50)
    )

    p = np.array([[0.3], [-1.2], [0.8]])
    expected = (T1 @ np.vstack([p, [[1.0]]]))[:3]
    assert (similarity1 @ p).value() == pytest.approx(
        expected, abs=rounding_tolerance(50)
    )


def test_similarity3_equality_constraint() -> None:
    q_target_axis = np.array([0.2, 1.0, -0.4])
    q_target = Rotation.from_rotvec(
        2.5 * q_target_axis / np.linalg.norm(q_target_axis)
    ).as_quat(scalar_first=True)
    t_target = np.array([[1.0], [-0.5], [2.0]])
    target = Similarity3(t_target, q_target, 2.0)

    problem = Problem()
    similarity = problem.similarity3_decision_variable()
    problem.subject_to(similarity == target)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert similarity.translation().value() == pytest.approx(
        t_target, abs=solution_tolerance(1)
    )
    assert abs(similarity.rotation().value() @ q_target) == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )
    assert similarity.scale().value() == pytest.approx(2.0, abs=solution_tolerance(1))


def test_similarity3_relative_to() -> None:
    # other * this.relative_to(other) = this
    qa_axis = np.array([1.0, 2.0, 0.0])
    qa = Rotation.from_rotvec(0.5 * qa_axis / np.linalg.norm(qa_axis))
    qb_axis = np.array([0.0, -1.0, 3.0])
    qb = Rotation.from_rotvec(-1.2 * qb_axis / np.linalg.norm(qb_axis))
    similarity1 = Similarity3(
        np.array([[1.0], [2.0], [3.0]]),
        qa.as_quat(scalar_first=True),
        1.5,
    )
    similarity2 = Similarity3(
        np.array([[-3.0], [1.0], [0.5]]),
        qb.as_quat(scalar_first=True),
        0.4,
    )
    assert (
        similarity2 * similarity1.relative_to(similarity2)
    ).to_matrix().value() == pytest.approx(
        similarity1.to_matrix().value(), abs=rounding_tolerance(50)
    )
