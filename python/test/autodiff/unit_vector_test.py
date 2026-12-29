import math
import operator
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sleipnir.autodiff import ExpressionType, Real, RealMatrix, UnitVector
from sleipnir.optimization import ExitStatus, Problem
from tolerance import rounding_tolerance, solution_tolerance

A = np.array([[2.0, -1.0, 0.5], [-1.0, 3.0, 0.25], [0.5, 0.25, 1.0]])


def test_unit_vector_values_and_operators() -> None:
    problem = Problem()
    n = problem.unit_vector_decision_variable(3)
    m = problem.unit_vector_decision_variable(3)

    assert isinstance(n, UnitVector)
    assert n.shape == (3, 1)
    assert len(n) == 3
    assert (n.value() == np.array([[1.0], [0.0], [0.0]])).all()

    n_value = np.array([[0.0], [0.6], [0.8]])
    m_value = np.array([[0.0], [0.0], [1.0]])

    # set_value() normalizes
    n.set_value(np.array([[0.0], [3.0], [4.0]]))
    assert n.value() == pytest.approx(n_value, abs=rounding_tolerance(20))
    m.set_value(m_value)

    # Element access and iteration
    assert n.value(1) == pytest.approx(0.6, abs=rounding_tolerance(20))
    assert n[-1].value() == pytest.approx(0.8, abs=rounding_tolerance(20))
    assert [elem.value() for elem in n] == pytest.approx(
        [0.0, 0.6, 0.8], abs=rounding_tolerance(20)
    )
    with pytest.raises(IndexError):
        n[3]

    # Closed operations
    assert isinstance(-n, UnitVector)
    assert (-n).value() == pytest.approx(-n_value, abs=rounding_tolerance(20))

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
        assert result.value() == pytest.approx(expected, abs=rounding_tolerance(20))

    assert n.dot(m).value() == pytest.approx(0.8, abs=rounding_tolerance(20))

    # Implicit conversion
    assert RealMatrix(n).value() == pytest.approx(n_value, abs=rounding_tolerance(20))


def test_unit_vector_equality_constraint_with_a_constant_direction() -> None:
    # The direction is nearly opposite the initial value e₁
    d = np.array([[-1.0], [0.2], [-0.1]])

    problem = Problem()
    n = problem.unit_vector_decision_variable(3)
    problem.minimize(n.T @ A @ n)
    problem.subject_to(n == d)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert n.value() == pytest.approx(d / np.linalg.norm(d), abs=solution_tolerance(1))


def test_unit_vector_equality_with_matrix() -> None:
    # A unit vector equals only another unit vector or a constant column
    # direction
    problem = Problem()
    n = problem.unit_vector_decision_variable(3)
    x = problem.real_decision_variable(3)
    for compare in [
        lambda: n == x,
        lambda: x == n,
        lambda: n == 0,
        lambda: n == np.array([0.0, 0.0, 1.0]),
    ]:
        with pytest.raises(TypeError):
            compare()

    # Directions that need a conversion to a vector still work
    problem.subject_to(n == np.array([[0], [0], [1]]))

    # Inequalities are componentwise bounds
    problem.subject_to(n >= x)
    problem.subject_to(x <= n)


def test_unit_vector_numpy_operands() -> None:
    problem = Problem()
    n = problem.unit_vector_decision_variable(3)

    # Arrays and scalars of other real dtypes convert. The bindings' stubs only
    # accept float64 arrays and Python scalars.
    e_int: Any = np.array([[0], [0], [1]])
    M_int: Any = np.eye(3, dtype=np.int64)
    two_int: Any = np.int64(2)
    two_float32: Any = np.float32(2.0)
    n.set_value(e_int.astype(np.float32))
    assert n.value() == pytest.approx(e_int, abs=rounding_tolerance(20))
    assert n.dot(e_int).value() == pytest.approx(1.0, abs=rounding_tolerance(20))
    for result in [
        M_int @ n,
        n.T @ M_int,
        e_int + n,
        n - e_int,
        two_int * n,
        n / two_float32,
    ]:
        assert isinstance(result, RealMatrix)
    problem.subject_to(n == e_int)
    problem.subject_to(e_int == n)
    problem.subject_to(n <= np.float64(1.0))

    # NumPy ufuncs call the operators and autodiff functions. The ufuncs' stubs
    # don't accept Sleipnir types.
    n_any: Any = n
    assert isinstance(np.add(e_int, n_any), RealMatrix)
    assert isinstance(np.exp(n_any), RealMatrix)
    problem.subject_to(np.less_equal(n_any, 1))

    def call(op: Callable[[Any, Any], object], lhs: object, rhs: object) -> object:
        """
        Applies the operator and checks that it doesn't warn, since NumPy warns
        when it drops an imaginary part.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                return op(lhs, rhs)
            finally:
                assert not caught

    # Complex numbers raise instead of dropping their imaginary part
    ops: list[Callable[[Any, Any], object]] = [
        operator.mul,
        operator.truediv,
        operator.add,
        operator.sub,
        operator.lt,
        operator.eq,
    ]
    for a in [2 + 1j, np.complex128(2 + 1j), np.complex64(2 + 1j), np.array(2 + 1j)]:
        for op in ops:
            with pytest.raises(TypeError):
                call(op, n, a)
            if op is not operator.eq:
                with pytest.raises(TypeError):
                    call(op, a, n)
    for op in [operator.add, operator.eq]:
        with pytest.raises(TypeError):
            call(op, n, 1j * np.ones((3, 1)))


def test_unit_vector_equality_constraint_between_two_decision_variables() -> None:
    problem = Problem()
    a = problem.unit_vector_decision_variable(3)
    b = problem.unit_vector_decision_variable(3)
    a.set_value(np.array([[1.0], [0.3], [0.0]]))
    b.set_value(np.array([[0.2], [1.0], [0.4]]))
    problem.minimize(a.T @ A @ a + b.T @ A @ b)
    problem.subject_to(a == b)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    eigenvalues = np.linalg.eigvalsh(A)
    a_value = a.value()
    b_value = b.value()
    assert a_value.T @ b_value == pytest.approx(1.0, abs=solution_tolerance(1))
    assert a_value.T @ A @ a_value == pytest.approx(
        eigenvalues[0], abs=solution_tolerance(1)
    )


def test_unit_vector_tolerance() -> None:
    # The cost pulls the vector toward e₃, and the constraint keeps it within
    # 0.3 rad of e₁
    problem = Problem()
    n = problem.unit_vector_decision_variable(3)
    problem.minimize(-n[2])
    problem.subject_to(n.dot(RealMatrix([[1.0], [0.0], [0.0]])) >= math.cos(0.3))

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert n.value(0) == pytest.approx(math.cos(0.3), abs=solution_tolerance(1))


def test_unit_vector_parameter() -> None:
    problem = Problem()
    n = problem.unit_vector_decision_variable(3)
    target = problem.unit_vector_parameter(3)

    assert isinstance(target, UnitVector)
    assert (target.value() == np.array([[1.0], [0.0], [0.0]])).all()
    assert target[0].type() == ExpressionType.PARAMETER

    problem.minimize(-n.dot(target))

    # set_value() normalizes
    for value in [np.array([[1.0], [2.0], [2.0]]), np.array([[-3.0], [0.0], [4.0]])]:
        target.set_value(value)
        assert target.value() == pytest.approx(
            value / np.linalg.norm(value), abs=rounding_tolerance(20)
        )

        assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

        assert n.value() == pytest.approx(
            value / np.linalg.norm(value), abs=solution_tolerance(1)
        )
