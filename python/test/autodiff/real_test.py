import operator
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy_scalar_util import check_numpy_scalar_arithmetic
from sleipnir import autodiff
from sleipnir.autodiff import Complex, ExpressionType, Real, RealMatrix
from sleipnir.optimization import (
    EqualityConstraints,
    InequalityConstraints,
    Problem,
    bounds,
)
from tolerance import rounding_tolerance


def test_default_constructor() -> None:
    a = Real()
    assert a.value() == 0.0
    assert a.type() == ExpressionType.LINEAR


def test_constant_constructor() -> None:
    # float
    a = Real(1.0)
    assert a.value() == 1.0
    assert a.type() == ExpressionType.CONSTANT

    # int
    b = Real(2)
    assert b.value() == 2
    assert b.type() == ExpressionType.CONSTANT


def test_set_value() -> None:
    a = Real()

    # float
    a.set_value(1.0)
    assert a.value() == 1.0

    # int
    a.set_value(2)
    assert a.value() == 2


def test_equality_constraint() -> None:
    args = [(1.0, 1.0), (1.0, 2.0), (2.0, 1.0)]

    # double-Real
    for lhs, rhs in args:
        assert bool(float(lhs) == Real(rhs)) == (lhs == rhs)

    # Real-double
    for lhs, rhs in args:
        assert bool(Real(lhs) == float(rhs)) == (lhs == rhs)

    # Real-Real
    for lhs, rhs in args:
        assert bool(Real(lhs) == Real(rhs)) == (lhs == rhs)


# The solver treats a < constraint the same as a <= constraint, but the
# boolean conversion distinguishes them
def test_inequality_constraint() -> None:
    args = [(1.0, 1.0), (1.0, 2.0), (2.0, 1.0)]

    # double-Real
    for lhs, rhs in args:
        assert bool(float(lhs) < Real(rhs)) == (lhs < rhs)
        assert bool(float(lhs) <= Real(rhs)) == (lhs <= rhs)
        assert bool(float(lhs) > Real(rhs)) == (lhs > rhs)
        assert bool(float(lhs) >= Real(rhs)) == (lhs >= rhs)

    # Real-Real
    for lhs, rhs in args:
        assert bool(Real(lhs) < Real(rhs)) == (lhs < rhs)
        assert bool(Real(lhs) <= Real(rhs)) == (lhs <= rhs)
        assert bool(Real(lhs) > Real(rhs)) == (lhs > rhs)
        assert bool(Real(lhs) >= Real(rhs)) == (lhs >= rhs)


def test_equality_constraint_concatenation() -> None:
    eq1 = Real(1.0) == Real(1.0)
    eq2 = Real(1.0) == Real(2.0)
    eqs = EqualityConstraints([eq1, eq2])

    assert bool(eq1)
    assert not bool(eq2)
    assert not bool(eqs)


def test_inequality_constraint_concatenation() -> None:
    ineq1 = Real(2.0) < Real(1.0)
    ineq2 = Real(1.0) < Real(2.0)
    ineqs = InequalityConstraints([ineq1, ineq2])

    assert not bool(ineq1)
    assert bool(ineq2)
    assert not bool(ineqs)

    # Each constraint keeps its own strictness
    strict = Real(1.0) < Real(1.0)
    non_strict = Real(1.0) <= Real(1.0)
    assert not bool(InequalityConstraints([strict, non_strict]))
    assert not bool(InequalityConstraints([non_strict, strict]))
    assert bool(InequalityConstraints([non_strict, non_strict]))
    assert bool(InequalityConstraints([ineq2, non_strict]))


def test_numpy_array_operators() -> None:
    x = Real(2.0)
    A = np.array([[1.0, 2.0], [3.0, 4.0]])

    # float arrays
    for result, expected in [
        (x * A, [[2.0, 4.0], [6.0, 8.0]]),
        (A * x, [[2.0, 4.0], [6.0, 8.0]]),
        (A / x, [[0.5, 1.0], [1.5, 2.0]]),
    ]:
        assert isinstance(result, RealMatrix)
        assert np.array_equal(result.value(), expected)

    # int arrays
    B = np.array([[1, 2], [3, 4]])
    for result, expected in [
        (x * B, [[2.0, 4.0], [6.0, 8.0]]),
        (B * x, [[2.0, 4.0], [6.0, 8.0]]),
        (B / x, [[0.5, 1.0], [1.5, 2.0]]),
    ]:
        assert isinstance(result, RealMatrix)
        assert np.array_equal(result.value(), expected)

    # NumPy scalars
    a = np.float64(3.0)
    for result, expected in [
        (a + x, 5.0),
        (x + a, 5.0),
        (a - x, 1.0),
        (x - a, -1.0),
        (a * x, 6.0),
        (x * a, 6.0),
        (a / x, 1.5),
        (x / a, 2.0 / 3.0),
    ]:
        assert isinstance(result, Real)
        assert result.value() == pytest.approx(expected, abs=rounding_tolerance(1))
    # mypy rejects this because NumPy's stubs don't let np.integer defer to
    # Real.__rmul__, but at runtime NumPy defers to it
    assert isinstance(np.int64(3) * x, Real)  # type: ignore[operator]
    assert isinstance(a <= x, type(Real() <= 0.0))
    assert isinstance(x <= a, type(Real() <= 0.0))

    # Other operations with NumPy arrays raise TypeError
    with pytest.raises(TypeError):
        _ = A + x  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = A <= x  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = np.array([1.0, 2.0]) * x


def test_numpy_scalar_operators() -> None:
    check_numpy_scalar_arithmetic(Real(3.0))


def test_complex_numpy_scalars() -> None:
    problem = Problem()
    x = problem.real_decision_variable()
    A = RealMatrix([[1.0, 2.0]])
    A1 = RealMatrix([[1.0]])

    # Each function takes a scalar argument where a real number is expected
    functions: list[Callable[[Any], object]] = [
        lambda a: autodiff.atan2(a, 1.0),
        lambda a: autodiff.hypot(x, a, x),
        lambda a: Real(a),
        lambda a: Real(1.0).set_value(a),
        lambda a: A1[:, :].set_value(a),
        lambda a: RealMatrix([[a, 1.0]]),
        lambda a: bounds(a, x, 3.0),
        lambda a: bounds(0.0, x, a),
        lambda a: problem.minimize(a),
        lambda a: problem.maximize(a),
    ]
    # Each function also has an overload for complex numbers
    complex_functions: list[Callable[[Any], object]] = [
        lambda a: autodiff.sin(a),
        lambda a: autodiff.pow(a, x),
        lambda a: autodiff.pow(x, a),
    ]
    # Comparisons reject complex scalars
    ops: list[Callable[[Any, Any], object]] = [
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    ]

    def with_operand(
        op: Callable[[Any, Any], object], operand: object, scalar_on_left: bool
    ) -> Callable[[Any], object]:
        """
        Returns a function that applies the operator to the operand and a
        scalar.
        """
        if scalar_on_left:
            return lambda a: op(a, operand)
        else:
            return lambda a: op(operand, a)

    cases = list(functions)
    for operand in [x, A, A[:, :], A1, A1[:, :]]:
        for op in ops:
            cases.append(with_operand(op, operand, scalar_on_left=True))
            cases.append(with_operand(op, operand, scalar_on_left=False))

    def call(case: Callable[[Any], object], a: object) -> object:
        """
        Calls the case and checks that it doesn't warn, since NumPy warns when
        it drops an imaginary part.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                return case(a)
            finally:
                assert not caught, f"{a!r} warned"

    # Complex NumPy scalars raise like Python complex numbers instead of
    # dropping their imaginary part
    for a in [2 + 1j, np.complex128(2 + 1j), np.complex64(2 + 1j), np.array(2 + 1j)]:
        for case in cases:
            with pytest.raises(TypeError):
                call(case, a)

        # Functions with complex overloads keep the imaginary part
        for function in complex_functions:
            assert isinstance(call(function, a), Complex)

        # Equality with a complex number constrains the real and imaginary
        # parts
        for equal in [
            lambda a: x == a,
            lambda a: a == x,
            lambda a: A == a,
            lambda a: A[:, :] == a,
        ]:
            assert isinstance(call(equal, a), EqualityConstraints)

    # Real NumPy scalars still convert. Operators with them are tested in
    # real_matrix_test.py.
    for a in [np.float64(2.0), np.float32(2.0), np.int64(2), np.array(2.0)]:
        for function in functions + complex_functions:
            call(function, a)
