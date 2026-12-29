import math

import numpy as np
import pytest
from sleipnir.autodiff import ExpressionType, RealMatrix, Rotation2, Similarity2
from sleipnir.optimization import ExitStatus, Problem
from tolerance import rounding_tolerance, solution_tolerance


def test_similarity2_default_and_set_value() -> None:
    problem = Problem()
    similarity = problem.similarity2_decision_variable()

    assert isinstance(similarity, Similarity2)
    assert isinstance(similarity.rotation(), Rotation2)
    assert (similarity.translation().value().ravel() == np.zeros(2)).all()
    assert similarity.rotation().value() == 0.0
    assert similarity.log_scale().value() == 0.0
    assert similarity.scale().value() == 1.0

    similarity.translation().set_value(np.array([[1.0], [-2.0]]))
    similarity.rotation().set_value(0.5)
    similarity.log_scale().set_value(math.log(3.0))

    assert similarity.translation()[0].value() == 1.0
    assert similarity.translation()[1].value() == -2.0
    assert similarity.rotation().value() == pytest.approx(
        0.5, abs=rounding_tolerance(10)
    )
    assert similarity.scale().value() == pytest.approx(3.0, abs=rounding_tolerance(10))


def test_similarity2_parameter() -> None:
    problem = Problem()
    similarity = problem.similarity2_parameter()

    assert isinstance(similarity, Similarity2)
    assert (similarity.translation().value().ravel() == np.zeros(2)).all()
    assert similarity.rotation().value() == 0.0
    assert similarity.log_scale().value() == 0.0
    assert similarity.translation()[0].type() == ExpressionType.PARAMETER
    assert similarity.rotation().sin().type() == ExpressionType.PARAMETER
    assert similarity.log_scale().type() == ExpressionType.PARAMETER


def test_similarity2_operations() -> None:
    problem = Problem()
    similarity1 = problem.similarity2_decision_variable()
    similarity1.translation().set_value(np.array([[1.0], [2.0]]))
    similarity1.rotation().set_value(0.7)
    similarity1.log_scale().set_value(math.log(1.5))
    similarity2 = Similarity2(np.array([[-0.5], [0.25]]), -2.1, 0.4)

    def to_numpy(x: float, y: float, θ: float, s: float) -> np.ndarray:
        return np.array(
            [
                [s * math.cos(θ), -s * math.sin(θ), x],
                [s * math.sin(θ), s * math.cos(θ), y],
                [0.0, 0.0, 1.0],
            ]
        )

    T1 = to_numpy(1.0, 2.0, 0.7, 1.5)
    T2 = to_numpy(-0.5, 0.25, -2.1, 0.4)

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
        np.identity(3), abs=rounding_tolerance(50)
    )

    # Similarity transforms can also be made from a translation, a Rotation2,
    # and a log scale
    similarity2_from_parts = Similarity2(
        RealMatrix([[-0.5], [0.25]]), Rotation2(-2.1), math.log(0.4)
    )
    assert similarity2_from_parts.to_matrix().value() == pytest.approx(
        T2, abs=rounding_tolerance(50)
    )

    p = np.array([[0.3], [-1.2]])
    expected = (T1 @ np.vstack([p, [[1.0]]]))[:2]
    assert (similarity1 @ p).value() == pytest.approx(
        expected, abs=rounding_tolerance(50)
    )


def test_similarity2_equality_constraint() -> None:
    t_target = np.array([[2.0], [-1.0]])
    target = Similarity2(t_target, 3.0, 0.5)

    problem = Problem()
    similarity = problem.similarity2_decision_variable()
    problem.subject_to(similarity == target)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert similarity.translation().value() == pytest.approx(
        t_target, abs=solution_tolerance(1)
    )
    assert similarity.rotation().value() == pytest.approx(
        3.0, abs=solution_tolerance(1)
    )
    assert similarity.scale().value() == pytest.approx(0.5, abs=solution_tolerance(1))


def test_similarity2_relative_to() -> None:
    # other * this.relative_to(other) = this
    similarity1 = Similarity2(np.array([[1.0], [2.0]]), 0.5, 1.5)
    similarity2 = Similarity2(np.array([[-3.0], [1.0]]), 2.5, 0.4)
    assert (
        similarity2 * similarity1.relative_to(similarity2)
    ).to_matrix().value() == pytest.approx(
        similarity1.to_matrix().value(), abs=rounding_tolerance(50)
    )
