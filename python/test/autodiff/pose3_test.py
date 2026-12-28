import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import ExpressionType, Pose3, RealMatrix, Rotation3
from sleipnir.optimization import ExitStatus, Problem
from tolerance import rounding_tolerance, solution_tolerance


def test_pose3_default_and_set_value() -> None:
    problem = Problem()
    pose = problem.pose3_decision_variable()

    assert isinstance(pose, Pose3)
    assert isinstance(pose.rotation(), Rotation3)
    assert (pose.translation().value().ravel() == np.zeros(3)).all()
    assert (pose.rotation().value() == [1.0, 0.0, 0.0, 0.0]).all()

    pose.translation().set_value(np.array([[1.0], [-2.0], [3.0]]))
    pose.rotation().set_value(2.0, 0.0, 0.0, 0.0)

    assert pose.translation()[2].value() == 3.0
    assert pose.rotation().value()[0] == 1.0


def test_pose3_parameter() -> None:
    problem = Problem()
    pose = problem.pose3_parameter()

    assert isinstance(pose, Pose3)
    assert (pose.translation().value().ravel() == np.zeros(3)).all()
    assert (pose.rotation().value() == np.array([1.0, 0.0, 0.0, 0.0])).all()
    assert pose.translation()[2].type() == ExpressionType.PARAMETER
    assert pose.rotation().w().type() == ExpressionType.PARAMETER

    pose.translation().set_value(np.array([[1.0], [-2.0], [3.0]]))
    assert (pose.translation().value().ravel() == np.array([1.0, -2.0, 3.0])).all()


def test_pose3_operations() -> None:
    q1_axis = np.array([1.0, 2.0, -1.0])
    q2_axis = np.array([0.0, -1.0, 3.0])
    q1 = Rotation.from_rotvec(0.7 * q1_axis / np.linalg.norm(q1_axis))
    q2 = Rotation.from_rotvec(-2.1 * q2_axis / np.linalg.norm(q2_axis))
    t1 = np.array([[1.0], [2.0], [3.0]])
    t2 = np.array([[-0.5], [0.25], [1.5]])

    problem = Problem()
    pose1 = problem.pose3_decision_variable()
    pose1.translation().set_value(t1)
    pose1.rotation().set_value(*q1.as_quat(scalar_first=True))
    pose2 = Pose3(t2, q2.as_quat(scalar_first=True))

    def to_numpy(t: np.ndarray, q: Rotation) -> np.ndarray:
        result = np.identity(4)
        result[:3, :3] = q.as_matrix()
        result[:3, 3:] = t
        return result

    T1 = to_numpy(t1, q1)
    T2 = to_numpy(t2, q2)

    assert pose1.to_matrix().value() == pytest.approx(T1, abs=rounding_tolerance(50))
    assert (pose1 * pose2).to_matrix().value() == pytest.approx(
        T1 @ T2, abs=rounding_tolerance(50)
    )
    assert pose1.inverse().to_matrix().value() == pytest.approx(
        np.linalg.inv(T1), abs=rounding_tolerance(50)
    )
    assert (pose1 * pose1.inverse()).to_matrix().value() == pytest.approx(
        np.identity(4), abs=rounding_tolerance(50)
    )

    # Poses can also be made from a translation and a Rotation3
    pose2_from_parts = Pose3(RealMatrix(t2), Rotation3(q2.as_quat(scalar_first=True)))
    assert pose2_from_parts.to_matrix().value() == pytest.approx(
        T2, abs=rounding_tolerance(50)
    )

    p = np.array([[0.3], [-1.2], [0.8]])
    expected = (T1 @ np.vstack([p, [[1.0]]]))[:3]
    assert (pose1 @ p).value() == pytest.approx(expected, abs=rounding_tolerance(50))


def test_pose3_equality_constraint() -> None:
    q_target_axis = np.array([1.0, -2.0, 0.5])
    q_target = Rotation.from_rotvec(
        2.9 * q_target_axis / np.linalg.norm(q_target_axis)
    ).as_quat(scalar_first=True)
    t_target = np.array([[1.0], [-0.5], [2.0]])
    target = Pose3(t_target, q_target)

    problem = Problem()
    pose = problem.pose3_decision_variable()
    problem.subject_to(pose == target)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert pose.translation().value() == pytest.approx(
        t_target, abs=solution_tolerance(1)
    )
    assert abs(pose.rotation().value() @ q_target) == pytest.approx(
        1.0, abs=solution_tolerance(1)
    )


def test_pose3_relative_to() -> None:
    # other * this.relative_to(other) = this
    qa_axis = np.array([1.0, 2.0, 0.0])
    qa = Rotation.from_rotvec(0.5 * qa_axis / np.linalg.norm(qa_axis))
    qb_axis = np.array([0.0, -1.0, 3.0])
    qb = Rotation.from_rotvec(-1.2 * qb_axis / np.linalg.norm(qb_axis))
    pose1 = Pose3(np.array([[1.0], [2.0], [3.0]]), qa.as_quat(scalar_first=True))
    pose2 = Pose3(np.array([[-3.0], [1.0], [0.5]]), qb.as_quat(scalar_first=True))
    assert (pose2 * pose1.relative_to(pose2)).to_matrix().value() == pytest.approx(
        pose1.to_matrix().value(), abs=rounding_tolerance(50)
    )
