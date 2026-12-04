import numpy as np
from sleipnir.autodiff import Complex, ComplexMatrix, Real, RealMatrix
from sleipnir.optimization import EqualityConstraints, InequalityConstraints


def test_equality_constraint_boolean_comparisons() -> None:
    args = [(1.0, 1.0), (1.0, 2.0), (2.0, 1.0)]

    # double-Real
    for lhs, rhs in args:
        assert bool(float(lhs) == Real(rhs)) == (lhs == rhs)

    # double-RealMatrix
    for lhs, rhs in args:
        assert bool(float(lhs) == RealMatrix([[rhs]])) == (lhs == rhs)

    # Real-double
    for lhs, rhs in args:
        assert bool(Real(lhs) == float(rhs)) == (lhs == rhs)

    # Real-Real
    for lhs, rhs in args:
        assert bool(Real(lhs) == Real(rhs)) == (lhs == rhs)

    # Real-RealMatrix
    for lhs, rhs in args:
        assert bool(Real(lhs) == RealMatrix([[rhs]])) == (lhs == rhs)

    # RealMatrix-double
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs]]) == float(rhs)) == (lhs == rhs)

    # RealMatrix-Real
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs]]) == Real(rhs)) == (lhs == rhs)

    # RealMatrix-RealMatrix
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs]]) == RealMatrix([[rhs]])) == (lhs == rhs)

    # np.array-RealMatrix
    for lhs, rhs in args:
        assert bool(np.array([[lhs]]) == RealMatrix([[rhs]])) == (lhs == rhs)

    # np.array-RealSubmatrix
    for lhs, rhs in args:
        assert bool(np.array([[lhs]]) == RealMatrix([[rhs]])[:, :]) == (lhs == rhs)

    # RealMatrix-np.array
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs]]) == np.array([[rhs]])) == (lhs == rhs)

    # RealSubmatrix-np.array
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs]])[:, :] == np.array([[rhs]])) == (lhs == rhs)


def test_complex_equality_constraint_boolean_comparisons() -> None:
    args = [(1 + 1j, 1 + 1j), (1 + 1j, 1 + 2j), (2 + 1j, 1 + 1j)]

    # complex-Complex
    for lhs, rhs in args:
        assert bool(lhs == Complex(rhs)) == (lhs == rhs)

    # complex-Real
    for lhs, rhs in args:
        assert bool(lhs == Real(rhs.real)) == (lhs == rhs.real)

    # complex-ComplexMatrix
    for lhs, rhs in args:
        assert bool(lhs == ComplexMatrix([[rhs]])) == (lhs == rhs)

    # float-Complex
    for lhs, rhs in args:
        assert bool(lhs.real == Complex(rhs)) == (lhs.real == rhs)

    # float-ComplexMatrix
    for lhs, rhs in args:
        assert bool(lhs.real == ComplexMatrix([[rhs]])) == (lhs.real == rhs)

    # Complex-complex
    for lhs, rhs in args:
        assert bool(Complex(lhs) == rhs) == (lhs == rhs)

    # Complex-float
    for lhs, rhs in args:
        assert bool(Complex(lhs) == rhs.real) == (lhs == rhs.real)

    # Complex-Complex
    for lhs, rhs in args:
        assert bool(Complex(lhs) == Complex(rhs)) == (lhs == rhs)

    # Complex-Real
    for lhs, rhs in args:
        assert bool(Complex(lhs) == Real(rhs.real)) == (lhs == rhs.real)

    # Complex-ComplexMatrix
    for lhs, rhs in args:
        assert bool(Complex(lhs) == ComplexMatrix([[rhs]])) == (lhs == rhs)

    # Real-complex
    for lhs, rhs in args:
        assert bool(Real(lhs.real) == rhs) == (lhs.real == rhs)

    # Real-Complex
    for lhs, rhs in args:
        assert bool(Real(lhs.real) == Complex(rhs)) == (lhs.real == rhs)

    # Real-ComplexMatrix
    for lhs, rhs in args:
        assert bool(Real(lhs.real) == ComplexMatrix([[rhs]])) == (lhs.real == rhs)

    # ComplexMatrix-complex
    for lhs, rhs in args:
        assert bool(ComplexMatrix([[lhs]]) == rhs) == (lhs == rhs)

    # ComplexMatrix-float
    for lhs, rhs in args:
        assert bool(ComplexMatrix([[lhs]]) == rhs.real) == (lhs == rhs.real)

    # ComplexMatrix-Complex
    for lhs, rhs in args:
        assert bool(ComplexMatrix([[lhs]]) == Complex(rhs)) == (lhs == rhs)

    # ComplexMatrix-Real
    for lhs, rhs in args:
        assert bool(ComplexMatrix([[lhs]]) == Real(rhs.real)) == (lhs == rhs.real)

    # ComplexMatrix-ComplexMatrix
    for lhs, rhs in args:
        assert bool(ComplexMatrix([[lhs]]) == ComplexMatrix([[rhs]])) == (lhs == rhs)

    # ComplexMatrix-RealMatrix
    for lhs, rhs in args:
        assert bool(ComplexMatrix([[lhs]]) == RealMatrix([[rhs.real]])) == (
            lhs == rhs.real
        )

    # ComplexMatrix-ComplexSubmatrix
    for lhs, rhs in args:
        assert bool(ComplexMatrix([[lhs]]) == ComplexMatrix([[rhs]])[:, :]) == (
            lhs == rhs
        )

    # RealMatrix-complex
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs.real]]) == rhs) == (lhs.real == rhs)

    # RealMatrix-ComplexMatrix
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs.real]]) == ComplexMatrix([[rhs]])) == (
            lhs.real == rhs
        )

    # np.array-ComplexMatrix
    for lhs, rhs in args:
        assert bool(np.array([[lhs]]) == ComplexMatrix([[rhs]])) == (lhs == rhs)

    # np.array-ComplexSubmatrix
    for lhs, rhs in args:
        assert bool(np.array([[lhs]]) == ComplexMatrix([[rhs]])[:, :]) == (lhs == rhs)

    # ComplexMatrix-np.array
    for lhs, rhs in args:
        assert bool(ComplexMatrix([[lhs]]) == np.array([[rhs]])) == (lhs == rhs)

    # ComplexSubmatrix-np.array
    for lhs, rhs in args:
        assert bool(ComplexMatrix([[lhs]])[:, :] == np.array([[rhs]])) == (lhs == rhs)

    # RealMatrix-np.array
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs.real]]) == np.array([[rhs]])) == (lhs.real == rhs)


# The solver treats a < constraint the same as a <= constraint, but the
# boolean conversion distinguishes them
def test_inequality_constraint_boolean_comparisons() -> None:
    args = [(1.0, 1.0), (1.0, 2.0), (2.0, 1.0)]

    # double-Real
    for lhs, rhs in args:
        assert bool(float(lhs) < Real(rhs)) == (lhs < rhs)
        assert bool(float(lhs) <= Real(rhs)) == (lhs <= rhs)
        assert bool(float(lhs) > Real(rhs)) == (lhs > rhs)
        assert bool(float(lhs) >= Real(rhs)) == (lhs >= rhs)

    # double-RealMatrix
    for lhs, rhs in args:
        assert bool(float(lhs) < RealMatrix([[rhs]])) == (lhs < rhs)
        assert bool(float(lhs) <= RealMatrix([[rhs]])) == (lhs <= rhs)
        assert bool(float(lhs) > RealMatrix([[rhs]])) == (lhs > rhs)
        assert bool(float(lhs) >= RealMatrix([[rhs]])) == (lhs >= rhs)

    # Real-Real
    for lhs, rhs in args:
        assert bool(Real(lhs) < Real(rhs)) == (lhs < rhs)
        assert bool(Real(lhs) <= Real(rhs)) == (lhs <= rhs)
        assert bool(Real(lhs) > Real(rhs)) == (lhs > rhs)
        assert bool(Real(lhs) >= Real(rhs)) == (lhs >= rhs)

    # Real-RealMatrix
    for lhs, rhs in args:
        assert bool(Real(lhs) < RealMatrix([[rhs]])) == (lhs < rhs)
        assert bool(Real(lhs) <= RealMatrix([[rhs]])) == (lhs <= rhs)
        assert bool(Real(lhs) > RealMatrix([[rhs]])) == (lhs > rhs)
        assert bool(Real(lhs) >= RealMatrix([[rhs]])) == (lhs >= rhs)

    # RealMatrix-double
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs]]) < float(rhs)) == (lhs < rhs)
        assert bool(RealMatrix([[lhs]]) <= float(rhs)) == (lhs <= rhs)
        assert bool(RealMatrix([[lhs]]) > float(rhs)) == (lhs > rhs)
        assert bool(RealMatrix([[lhs]]) >= float(rhs)) == (lhs >= rhs)

    # RealMatrix-Real
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs]]) < Real(rhs)) == (lhs < rhs)
        assert bool(RealMatrix([[lhs]]) <= Real(rhs)) == (lhs <= rhs)
        assert bool(RealMatrix([[lhs]]) > Real(rhs)) == (lhs > rhs)
        assert bool(RealMatrix([[lhs]]) >= Real(rhs)) == (lhs >= rhs)

    # RealMatrix-RealMatrix
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs]]) < RealMatrix([[rhs]])) == (lhs < rhs)
        assert bool(RealMatrix([[lhs]]) <= RealMatrix([[rhs]])) == (lhs <= rhs)
        assert bool(RealMatrix([[lhs]]) > RealMatrix([[rhs]])) == (lhs > rhs)
        assert bool(RealMatrix([[lhs]]) >= RealMatrix([[rhs]])) == (lhs >= rhs)

    # np.array-RealMatrix
    for lhs, rhs in args:
        assert bool(np.array([[lhs]]) < RealMatrix([[rhs]])) == (lhs < rhs)
        assert bool(np.array([[lhs]]) <= RealMatrix([[rhs]])) == (lhs <= rhs)
        assert bool(np.array([[lhs]]) > RealMatrix([[rhs]])) == (lhs > rhs)
        assert bool(np.array([[lhs]]) >= RealMatrix([[rhs]])) == (lhs >= rhs)

    # np.array-RealSubmatrix
    for lhs, rhs in args:
        assert bool(np.array([[lhs]]) < RealMatrix([[rhs]])[:, :]) == (lhs < rhs)
        assert bool(np.array([[lhs]]) <= RealMatrix([[rhs]])[:, :]) == (lhs <= rhs)
        assert bool(np.array([[lhs]]) > RealMatrix([[rhs]])[:, :]) == (lhs > rhs)
        assert bool(np.array([[lhs]]) >= RealMatrix([[rhs]])[:, :]) == (lhs >= rhs)

    # RealMatrix-np.array
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs]]) < np.array([[rhs]])) == (lhs < rhs)
        assert bool(RealMatrix([[lhs]]) <= np.array([[rhs]])) == (lhs <= rhs)
        assert bool(RealMatrix([[lhs]]) > np.array([[rhs]])) == (lhs > rhs)
        assert bool(RealMatrix([[lhs]]) >= np.array([[rhs]])) == (lhs >= rhs)

    # RealSubmatrix-np.array
    for lhs, rhs in args:
        assert bool(RealMatrix([[lhs]])[:, :] < np.array([[rhs]])) == (lhs < rhs)
        assert bool(RealMatrix([[lhs]])[:, :] <= np.array([[rhs]])) == (lhs <= rhs)
        assert bool(RealMatrix([[lhs]])[:, :] > np.array([[rhs]])) == (lhs > rhs)
        assert bool(RealMatrix([[lhs]])[:, :] >= np.array([[rhs]])) == (lhs >= rhs)


def test_equality_constraint_concatenation() -> None:
    eq1 = Real(1.0) == Real(1.0)
    eq2 = Real(1.0) == Real(2.0)
    eqs = EqualityConstraints([eq1, eq2])

    assert bool(eq1)
    assert not bool(eq2)
    assert not bool(eqs)


def test_complex_equality_constraint_concatenation() -> None:
    eq1 = Complex(1 + 1j) == Complex(1 + 1j)
    eq2 = Complex(1 + 1j) == Complex(1 + 2j)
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
