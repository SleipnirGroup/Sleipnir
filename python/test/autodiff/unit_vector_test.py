import numpy as np
import pytest
from sleipnir.autodiff import ExpressionType, Real, RealMatrix, UnitVector
from sleipnir.optimization import ExitStatus, Problem
from tolerance import solution_tolerance


def test_unit_vector_values_and_operators() -> None:
    problem = Problem()
    n = problem.unit_vector_decision_variable(3)
    m = problem.unit_vector_decision_variable(3)

    assert isinstance(n, UnitVector)
    assert n.shape == (3, 1)
    assert len(n) == 3
    assert (n.value() == np.array([1.0, 0.0, 0.0])).all()

    # set_value() normalizes
    n.set_value(np.array([0.0, 3.0, 4.0]))
    assert n.value() == pytest.approx(np.array([0.0, 0.6, 0.8]))
    m.set_value(np.array([0.0, 0.0, 1.0]))

    n_value = np.array([[0.0], [0.6], [0.8]])
    m_value = np.array([[0.0], [0.0], [1.0]])

    # Element access and iteration
    assert n.value(1) == pytest.approx(0.6)
    assert n[-1].value() == pytest.approx(0.8)
    assert [elem.value() for elem in n] == pytest.approx([0.0, 0.6, 0.8])
    with pytest.raises(IndexError):
        n[3]

    # Closed operations
    assert isinstance(-n, UnitVector)
    assert (-n).value() == pytest.approx(-n_value.ravel())

    # Operations that drop to RealMatrix
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]])
    s = Real(2.0)
    for result, expected in [
        (A @ n, A @ n_value),
        (RealMatrix(A) @ n, A @ n_value),
        (2 * n, 2 * n_value),
        (n * 2.0, 2 * n_value),
        (s * n, 2 * n_value),
        (n * s, 2 * n_value),
        (n / 2, n_value / 2),
        (n + m, n_value + m_value),
        (n - m, n_value - m_value),
        (n + m_value, n_value + m_value),
        (m_value - n, m_value - n_value),
        (n - RealMatrix(m_value), n_value - m_value),
        (n.T @ m, n_value.T @ m_value),
    ]:
        assert isinstance(result, RealMatrix)
        assert result.value() == pytest.approx(expected)

    assert n.dot(m).value() == pytest.approx(0.8)

    # Implicit conversion
    assert RealMatrix(n).value() == pytest.approx(n_value)


def test_unit_vector_parameter() -> None:
    problem = Problem()
    n = problem.unit_vector_decision_variable(3)
    target = problem.unit_vector_parameter(3)

    assert isinstance(target, UnitVector)
    assert (target.value() == np.array([1.0, 0.0, 0.0])).all()
    assert target[0].type() == ExpressionType.PARAMETER

    problem.minimize(-n.dot(target))

    # set_value() normalizes
    for value in [np.array([1.0, 2.0, 2.0]), np.array([-3.0, 0.0, 4.0])]:
        target.set_value(value)
        assert target.value() == pytest.approx(value / np.linalg.norm(value))

        assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

        assert n.value() == pytest.approx(
            value / np.linalg.norm(value), abs=solution_tolerance(1)
        )
