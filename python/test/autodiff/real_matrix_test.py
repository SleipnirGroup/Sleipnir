import math
import operator
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import scipy.sparse
from numpy_scalar_util import check_numpy_scalar_arithmetic
from sleipnir import autodiff
from sleipnir.autodiff import ExpressionType, Real, RealMatrix, RealSubmatrix

# Machine epsilon for the binding's scalar type (double)
ε = sys.float_info.epsilon


def test_mixed_list_constructor() -> None:
    x = Real()
    x.set_value(3.0)

    # float and int elements are implicitly converted to constant Reals
    mat = RealMatrix([[x, 1.0], [2, x]])

    assert mat.shape == (2, 2)
    assert (mat.value() == np.array([[3.0, 1.0], [2.0, 3.0]])).all()
    assert mat[0, 0].type() == ExpressionType.LINEAR
    assert mat[0, 1].type() == ExpressionType.CONSTANT
    assert mat[1, 0].type() == ExpressionType.CONSTANT


def test_construct_from_numpy_array() -> None:
    expected = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.array_equal(RealMatrix(expected).value(), expected)


def test_assignment_to_default() -> None:
    mat = RealMatrix()

    assert mat.rows() == 0
    assert mat.cols() == 0
    assert mat.shape == (0, 0)

    mat = RealMatrix(2, 2)

    assert mat.rows() == 2
    assert mat.cols() == 2
    assert mat.shape == (2, 2)
    assert mat[0, 0].value() == 0.0
    assert mat[0, 1].value() == 0.0
    assert mat[1, 0].value() == 0.0
    assert mat[1, 1].value() == 0.0

    mat[0, 0].set_value(1.0)
    mat[0, 1].set_value(2.0)
    mat[1, 0].set_value(3.0)
    mat[1, 1].set_value(4.0)

    assert mat[0, 0].value() == 1.0
    assert mat[0, 1].value() == 2.0
    assert mat[1, 0].value() == 3.0
    assert mat[1, 1].value() == 4.0


def test_assignment_aliasing() -> None:
    A = RealMatrix([[1.0, 2.0], [3.0, 4.0]])
    B = RealMatrix([[5.0, 6.0], [7.0, 8.0]])

    # A and B initially contain different values
    expected_A = np.array([[1.0, 2.0], [3.0, 4.0]])
    expected_B = np.array([[5.0, 6.0], [7.0, 8.0]])
    assert (A.value() == expected_A).all()
    assert (B.value() == expected_B).all()

    # Make A point to B's storage
    A = B
    assert (A.value() == expected_B).all()
    assert (B.value() == expected_B).all()

    # Changes to B should be reflected in A
    B[0, 0].set_value(2.0)
    expected_B[0, 0] = 2.0
    assert (A.value() == expected_B).all()
    assert (B.value() == expected_B).all()


def test_slicing() -> None:
    mat = RealMatrix([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])
    assert mat.shape == (4, 4)

    # Single-arg index operator on full matrix
    for i in range(mat.shape[0] * mat.shape[1]):
        assert mat[i] == i + 1

    # Slice from start
    s = mat[1:, 2:]
    assert s.shape == (3, 2)
    # Single-arg index operator on forward slice
    assert s[0] == 7.0
    assert s[1] == 8.0
    assert s[2] == 11.0
    assert s[3] == 12.0
    assert s[4] == 15.0
    assert s[5] == 16.0
    # Double-arg index operator on forward slice
    assert s[0, 0] == 7.0
    assert s[0, 1] == 8.0
    assert s[1, 0] == 11.0
    assert s[1, 1] == 12.0
    assert s[2, 0] == 15.0
    assert s[2, 1] == 16.0

    # Slice from end
    s = mat[-1:, -2:]
    assert s.shape == (1, 2)
    # Single-arg index operator on reverse slice
    assert s[0] == 15.0
    assert s[1] == 16.0
    # Double-arg index operator on reverse slice
    assert s[0, 0] == 15.0
    assert s[0, 1] == 16.0

    # Slice from start with step of 2
    s = mat[:, ::2]
    assert s.shape == (4, 2)
    assert (
        s.value() == np.array([[1.0, 3.0], [5.0, 7.0], [9.0, 11.0], [13.0, 15.0]])
    ).all()

    # Slice from end with negative step for row and column
    s = mat[::-1, ::-2]
    assert s.shape == (4, 2)
    assert (
        s.value()
        == np.array(
            [
                [16.0, 14.0],
                [12.0, 10.0],
                [8.0, 6.0],
                [4.0, 2.0],
            ]
        )
    ).all()

    # Slice from start and column -1
    s = mat[1:, -1]
    assert s.shape == (3, 1)
    assert (s.value() == np.array([[8.0], [12.0], [16.0]])).all()

    # Slice from start and column -2
    s = mat[1:, -2]
    assert s.shape == (3, 1)
    assert (s.value() == np.array([[7.0], [11.0], [15.0]])).all()

    # Block assignment
    assert mat[::2, ::2].shape == (2, 2)
    mat[::2, ::2] = np.array([[17.0, 18.0], [19.0, 20.0]])
    assert (
        mat.value()
        == np.array(
            [
                [17.0, 2.0, 18.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
                [19.0, 10.0, 20.0, 12.0],
                [13.0, 14.0, 15.0, 16.0],
            ]
        )
    ).all()


def test_slicing_integer_indices() -> None:
    A = np.arange(1.0, 7.0).reshape(2, 3)
    mat = RealMatrix(A)

    # Negative indices count from the end
    assert np.array_equal(mat[-1, :].value(), A[-1:, :])
    assert np.array_equal(mat[:, -1].value(), A[:, -1:])
    assert np.array_equal(mat[:, :][-2, 1:].value(), A[-2:-1, 1:])

    # Out-of-range indices raise
    with pytest.raises(IndexError):
        mat[2, :]
    with pytest.raises(IndexError):
        mat[:, -4]
    with pytest.raises(IndexError):
        mat[:, :][0, 3]
    with pytest.raises(IndexError):
        mat[:, :][-3, :] = 1.0


def test_element_indices() -> None:
    A = np.arange(1.0, 7.0).reshape(2, 3)
    mat = RealMatrix(A)

    for m in (mat, mat[:, :]):
        # Negative indices count from the end
        assert m[-1].value() == 6.0
        assert m[-6].value() == 1.0
        assert m[-1, -1].value() == 6.0
        assert m[-2, -3].value() == 1.0

        # Out-of-range indices raise
        with pytest.raises(IndexError):
            m[6]
        with pytest.raises(IndexError):
            m[-7]
        with pytest.raises(IndexError):
            m[2, 0]
        with pytest.raises(IndexError):
            m[0, 3]
        with pytest.raises(IndexError):
            m[-3, 0]
        with pytest.raises(IndexError):
            m[0, -4]
        with pytest.raises(IndexError):
            m[6] = 1.0
        with pytest.raises(IndexError):
            m[-7] = 1.0

    assert np.array_equal(mat.value(), A)


def test_subslicing() -> None:
    # Block-of-block assignment (row skip forward)
    mat = RealMatrix(5, 5)
    assert mat[::2, ::1][1:3, 1:4].shape == (2, 3)
    mat[::2, ::1][1:3, 1:4] = np.array([[1, 2, 3], [4, 5, 6]])

    assert (
        mat.value()
        == np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 1, 2, 3, 0],
                [0, 0, 0, 0, 0],
                [0, 4, 5, 6, 0],
            ]
        )
    ).all()

    # Block-of-block assignment (row skip backward)
    mat = RealMatrix(5, 5)
    assert mat[::-2, ::-1][1:3, 1:4].shape == (2, 3)
    mat[::-2, ::-1][1:3, 1:4] = np.array([[1, 2, 3], [4, 5, 6]])

    assert (
        mat.value()
        == np.array(
            [
                [0, 6, 5, 4, 0],
                [0, 0, 0, 0, 0],
                [0, 3, 2, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        )
    ).all()

    # Block-of-block assignment (column skip forward)
    mat = RealMatrix(5, 5)
    assert mat[::1, ::2][1:4, 1:3].shape == (3, 2)
    mat[::1, ::2][1:4, 1:3] = np.array([[1, 2], [3, 4], [5, 6]])

    assert (
        mat.value()
        == np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 1, 0, 2],
                [0, 0, 3, 0, 4],
                [0, 0, 5, 0, 6],
                [0, 0, 0, 0, 0],
            ]
        )
    ).all()

    # Block-of-block assignment (column skip backward)
    mat = RealMatrix(5, 5)
    assert mat[::-1, ::-2][1:4, 1:3].shape == (3, 2)
    mat[::-1, ::-2][1:4, 1:3] = np.array([[1, 2], [3, 4], [5, 6]])

    assert (
        mat.value()
        == np.array(
            [
                [0, 0, 0, 0, 0],
                [6, 0, 5, 0, 0],
                [4, 0, 3, 0, 0],
                [2, 0, 1, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        )
    ).all()


def test_dense_matrix_multiplication() -> None:
    A_dense = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [-1.0, 0.0, 4.0]])
    A = RealMatrix(A_dense)
    B_dense = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    B = RealMatrix(B_dense)

    # RealMatrix-RealMatrix
    assert np.array_equal((A @ B).value(), A_dense @ B_dense)
    assert np.array_equal((B.T @ A).value(), B_dense.T @ A_dense)
    assert np.array_equal((A @ B[:, :1]).value(), A_dense @ B_dense[:, :1])

    # NumPy-RealMatrix
    assert np.array_equal((A_dense @ B).value(), A_dense @ B_dense)
    assert np.array_equal((A_dense @ B[:, :1]).value(), A_dense @ B_dense[:, :1])

    # RealMatrix-NumPy
    assert np.array_equal((A @ B_dense).value(), A_dense @ B_dense)
    assert np.array_equal((B.T @ A_dense).value(), B_dense.T @ A_dense)
    assert np.array_equal((A @ B_dense[:, :1]).value(), A_dense @ B_dense[:, :1])

    # RealMatrix-scalar
    assert np.array_equal((B * 2.0).value(), B_dense * 2.0)
    assert np.array_equal((2.0 * B).value(), 2.0 * B_dense)
    assert np.array_equal((B[:, :1] * 2.0).value(), B_dense[:, :1] * 2.0)

    # Coefficient-wise
    assert np.array_equal((A * A.T).value(), A_dense * A_dense.T)
    assert np.array_equal((A_dense * A.T).value(), A_dense * A_dense.T)
    assert np.array_equal((A * A_dense.T).value(), A_dense * A_dense.T)
    assert np.array_equal(
        (B[:, :1] * B[:, 1:]).value(), B_dense[:, :1] * B_dense[:, 1:]
    )
    assert np.array_equal(
        (B[:, :1] * B_dense[:, 1:]).value(), B_dense[:, :1] * B_dense[:, 1:]
    )


def test_sparse_matrix_multiplication() -> None:
    A_dense = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [-1.0, 0.0, 4.0]])
    B_dense = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    B = RealMatrix(B_dense)

    sparse: list[scipy.sparse.csc_matrix | scipy.sparse.csr_matrix] = [
        scipy.sparse.csc_matrix(A_dense),
        scipy.sparse.csr_matrix(A_dense),
    ]
    for A in sparse:
        assert np.array_equal((B.T @ A).value(), B_dense.T @ A_dense)
        assert np.array_equal((B[:, :1].T @ A).value(), B_dense[:, :1].T @ A_dense)

    # 1-D arrays aren't matrices
    v = np.array([1.0, 2.0])
    for lhs in [B, B[:, :]]:
        with pytest.raises(TypeError):
            _ = lhs @ v  # type: ignore[operator]


def test_compound_assignment_operators() -> None:
    A1 = RealMatrix([[1]])
    A2 = RealMatrix([[1, 2], [3, 4]])
    B = RealMatrix([[1, 2], [3, 4]])
    b = 2

    # RealMatrix matrix-matrix operators
    A2 += B
    assert (A2.value() == np.array([[2, 4], [6, 8]])).all()
    A2 -= B
    assert (A2.value() == np.array([[1, 2], [3, 4]])).all()
    A2 *= B
    assert (A2.value() == np.array([[1, 4], [9, 16]])).all()
    A2.set_value(np.array([[1, 2], [3, 4]]))
    A2 @= B
    assert (A2.value() == np.array([[7, 10], [15, 22]])).all()
    A2.set_value(np.array([[1, 2], [3, 4]]))

    # RealSubmatrix matrix-matrix operators
    A2[:, :] += B
    assert (A2.value() == np.array([[2, 4], [6, 8]])).all()
    A2[:, :] -= B
    assert (A2.value() == np.array([[1, 2], [3, 4]])).all()
    A2[:, :] *= B
    assert (A2.value() == np.array([[1, 4], [9, 16]])).all()
    A2.set_value(np.array([[1, 2], [3, 4]]))
    A2[:, :] @= B
    assert (A2.value() == np.array([[7, 10], [15, 22]])).all()
    A2.set_value(np.array([[1, 2], [3, 4]]))

    # RealMatrix matrix-scalar operators
    A1 += b
    assert A1.value() == 3
    A1 -= b
    assert A1.value() == 1
    A2 *= b
    assert (A2.value() == np.array([[2, 4], [6, 8]])).all()
    A2 /= b
    assert (A2.value() == np.array([[1, 2], [3, 4]])).all()

    # RealSubmatrix matrix-scalar operators
    A2[:1, :1] += b
    assert (A2.value() == np.array([[3, 2], [3, 4]])).all()
    A2[:1, :1] -= b
    assert (A2.value() == np.array([[1, 2], [3, 4]])).all()
    A2[:, :] *= b
    assert (A2.value() == np.array([[2, 4], [6, 8]])).all()
    A2[:, :] /= b
    assert (A2.value() == np.array([[1, 2], [3, 4]])).all()


def check_numpy_scalar_operators(
    M1: RealMatrix | RealSubmatrix, M2: RealMatrix | RealSubmatrix
) -> None:
    """
    Checks that NumPy scalars give the same results as the equivalent Python
    scalars.

    Args:
        M1: A 1x1 matrix, since matrix-scalar addition and subtraction require
            one.
        M2: A matrix with more than one element.
    """
    a = np.float64(2.0)
    cases: list[tuple[Real | RealMatrix, Real | RealMatrix]] = [
        (a + M1, 2.0 + M1),
        (M1 + a, M1 + 2.0),
        (a - M1, 2.0 - M1),
        (M1 - a, M1 - 2.0),
        (a * M2, 2.0 * M2),
        (M2 * a, M2 * 2.0),
        (M2 / a, M2 / 2.0),
    ]
    for result, expected in cases:
        assert type(result) is type(expected)
        assert np.array_equal(result.value(), expected.value())
    # np.int64 isn't a subclass of int, so mypy finds no matching
    # RealMatrix.__rmul__ overload, but at runtime NumPy defers to it
    int_result: RealMatrix = np.int64(2) * M2  # type: ignore[operator]
    assert np.array_equal(int_result.value(), (2.0 * M2).value())
    assert isinstance(a <= M2, type(2.0 <= M2))
    assert isinstance(M2 <= a, type(M2 <= 2.0))

    # A scalar divided by a matrix is undefined
    with pytest.raises(TypeError):
        _ = a / M2  # type: ignore[operator]


def test_numpy_scalar_operators() -> None:
    A1 = RealMatrix([[1]])
    A2 = RealMatrix([[1, 2], [3, 4]])
    check_numpy_scalar_operators(A1, A2)
    check_numpy_scalar_operators(A1[:, :], A2[:, :])
    for operand in [A1, A1[:, :], A2, A2[:, :]]:
        check_numpy_scalar_arithmetic(operand)


def test_numpy_array_dtypes() -> None:
    """
    Checks that NumPy arrays of other real dtypes give the same results as
    float64 arrays.
    """
    A = RealMatrix([[1.0, 2.0], [3.0, 4.0]])
    x = Real(3.0)
    B = np.array([[1.0, 2.0], [3.0, 5.0]])

    arithmetic = [operator.add, operator.sub, operator.mul, operator.matmul]
    comparisons: list[Callable[[Any, Any], object]] = [
        operator.eq,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
    ]

    for dtype in [np.float32, np.int64, np.int32]:
        # The bindings' stubs only accept float64 arrays
        arr: Any = B.astype(dtype)

        for M in [A, A[:, :]]:
            for op in arithmetic:
                for result, expected in [
                    (op(arr, M), op(B, M)),
                    (op(M, arr), op(M, B)),
                ]:
                    assert type(result) is type(expected)
                    assert np.array_equal(result.value(), expected.value())
            for op in comparisons:
                assert type(op(arr, M)) is type(op(B, M))
                assert type(op(M, arr)) is type(op(M, B))

        for result, expected in [
            (arr * x, B * x),
            (x * arr, x * B),
            (arr / x, B / x),
        ]:
            assert type(result) is type(expected)
            assert np.array_equal(result.value(), expected.value())


def test_numpy_in_place_operators() -> None:
    # NumPy in-place operators can't produce a RealMatrix in the array. mypy
    # already rejects this.
    a: Any = np.ones((2, 2))
    with pytest.raises(TypeError):
        a += RealMatrix([[1.0, 2.0], [3.0, 4.0]])


def test_numpy_ufuncs() -> None:
    # NumPy's stubs don't accept Sleipnir types as array-likes
    x: Any = Real(0.5)
    A: Any = RealMatrix([[0.1, 0.2], [0.3, 0.4]])

    unary: list[tuple[np.ufunc, Callable[[Any], Any]]] = [
        (np.absolute, autodiff.abs),
        (np.arccos, autodiff.acos),
        (np.arcsin, autodiff.asin),
        (np.arctan, autodiff.atan),
        (np.cbrt, autodiff.cbrt),
        (np.cos, autodiff.cos),
        (np.cosh, autodiff.cosh),
        (np.exp, autodiff.exp),
        (np.log, autodiff.log),
        (np.log10, autodiff.log10),
        (np.sign, autodiff.sign),
        (np.sin, autodiff.sin),
        (np.sinh, autodiff.sinh),
        (np.sqrt, autodiff.sqrt),
        (np.tan, autodiff.tan),
        (np.tanh, autodiff.tanh),
    ]
    for ufunc, function in unary:
        for operand in [x, A, A[:, :]]:
            result = ufunc(operand)
            assert type(result) is type(function(operand))
            assert np.array_equal(result.value(), function(operand).value())

    binary: list[tuple[np.ufunc, Callable[[Any, Any], Any]]] = [
        (np.arctan2, autodiff.atan2),
        (np.hypot, autodiff.hypot),
        (np.maximum, autodiff.max),
        (np.minimum, autodiff.min),
    ]
    for ufunc, function in binary:
        for lhs, rhs in [(x, np.float64(2.0)), (np.float64(2.0), x)]:
            assert ufunc(lhs, rhs).value() == function(lhs, rhs).value()

    # Ufuncs for Python operators call the operators
    assert np.array_equal(np.negative(A).value(), (-A).value())
    B = np.array([[1, 2], [3, 4]], dtype=np.int32)
    assert np.array_equal(np.add(B, A).value(), (B.astype(float) + A).value())
    assert np.array_equal(np.matmul(A, B).value(), (A @ B.astype(float)).value())
    assert isinstance(np.less(B, A), type(A > B.astype(float)))

    # Ufuncs without an equivalent, keyword arguments like out, and ufunc
    # methods other than __call__ raise
    for unsupported in [
        lambda: np.floor(x),
        lambda: np.arctan2(A, 1.0),
        lambda: np.add(np.ones((2, 2)), A, out=np.ones((2, 2))),
        lambda: np.add.reduce(A),
    ]:
        with pytest.raises(TypeError):
            unsupported()


def test_trace() -> None:
    A = RealMatrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])

    assert A.trace().value() == 15.0

    # Block
    assert A[1:3, 1:3].trace().value() == 14.0
    assert A[0:2, 1:3].trace().value() == 8.0


def test_norm_and_squared_norm() -> None:
    v = RealMatrix([[2.0], [-3.0], [6.0]])

    # 1x1
    assert v[1:2, 0:1].norm().value() == 3.0

    # Vector
    assert v.squared_norm().value() == 49.0
    assert v.norm().value() == pytest.approx(7.0, rel=2 * ε, abs=0.0)

    # Frobenius norm of a matrix
    A = RealMatrix([[3.0, 4.0], [0.0, 12.0]])
    assert A.squared_norm().value() == 169.0
    assert A.norm().value() == 13.0

    # Slice
    assert A[0:1, :].squared_norm().value() == 25.0
    assert A[0:1, :].norm().value() == 5.0
    assert A[:, 1:2].squared_norm().value() == 160.0


def test_dot() -> None:
    a = RealMatrix([[2.0], [1.0], [-1.0]])
    b = np.array([[-1.0], [3.0], [2.0]])

    assert a.dot(b).value() == -1.0
    assert a.dot(a).value() == a.squared_norm().value()

    # Slice
    assert a[0:2, :].dot(b[0:2, :]).value() == 1.0


def test_cross() -> None:
    a = RealMatrix([[2.0], [1.0], [-1.0]])
    b = np.array([[-1.0], [3.0], [2.0]])
    expected = np.array([[5.0], [-3.0], [7.0]])

    assert (autodiff.cross(a, RealMatrix(b)).value() == expected).all()
    assert (autodiff.cross(a, b).value() == expected).all()
    assert (autodiff.cross(b, a).value() == -expected).all()
    assert (autodiff.cross(a, a).value() == np.zeros((3, 1))).all()

    # Slice
    c = RealMatrix([[0.0], [2.0], [1.0], [-1.0]])
    assert (autodiff.cross(c[1:4, :], b).value() == expected).all()

    # 2D
    assert (autodiff.cross(a[0:2, :], b[0:2, :]).value() == np.array([[7.0]])).all()
    assert autodiff.cross(b[0:2, :], a[0:2, :])[0].value() == -7.0


def test_value() -> None:
    A = RealMatrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    expected = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])

    # Full matrix
    assert (A.value() == expected).all()
    assert A.value(3) == 4.0
    assert A.T.value(3) == 2.0

    # Slice
    assert (A[1:3, 1:3].value() == expected[1:3, 1:3]).all()
    assert A[1:3, 1:3].value(2) == 8.0
    assert A[1:3, 1:3].T.value(2) == 6.0

    # Slice-of-slice
    assert (A[1:3, 1:3][:, 1:].value() == expected[1:3, 1:3][:, 1:]).all()
    assert A[1:3, 1:3][:, 1:].value(1) == 9.0
    assert A[1:3, 1:3].T[:, 1:].value(1) == 9.0


def test_pow() -> None:
    # RealMatrix coefficient-wise power
    A = RealMatrix([[-2.0, -3.0, -4.0], [-5.0, -6.0, -7.0]])
    assert A**2 == np.array([[4.0, 9.0, 16.0], [25.0, 36.0, 49.0]])
    assert A**3 == np.array([[-8.0, -27.0, -64.0], [-125.0, -216.0, -343.0]])

    # RealSubmatrix coefficient-wise power
    sub_A = A[:2, :2]
    assert sub_A**2 == np.array([[4.0, 9.0], [25.0, 36.0]])
    assert sub_A**3 == np.array([[-8.0, -27.0], [-125.0, -216.0]])


def test_cwise_map() -> None:
    # RealMatrix cwise_map
    A = RealMatrix([[-2.0, -3.0, -4.0], [-5.0, -6.0, -7.0]])

    result1 = A.cwise_map(autodiff.abs)
    expected1 = np.array([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])

    # Don't modify original matrix
    assert (A.value() == -expected1).all()

    assert (result1.value() == expected1).all()

    # RealSubmatrix cwise_map
    sub_A = A[:2, :2]

    result2 = sub_A.cwise_map(autodiff.abs)
    expected2 = np.array([[2.0, 3.0], [5.0, 6.0]])

    # Don't modify original matrix
    assert (A.value() == -expected1).all()
    assert (sub_A.value() == -expected2).all()

    assert (result2.value() == expected2).all()


def test_unary_broadcast() -> None:
    # RealMatrix broadcast
    A = RealMatrix([[-2.0, -3.0, -4.0], [-5.0, -6.0, -7.0]])

    result1 = autodiff.abs(A)
    expected1 = np.array([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])

    # Don't modify original matrix
    assert (A.value() == -expected1).all()

    assert (result1.value() == expected1).all()

    # RealSubmatrix broadcast
    sub_A = A[:2, :2]

    result2 = autodiff.abs(sub_A)
    expected2 = np.array([[2.0, 3.0], [5.0, 6.0]])

    # Don't modify original matrix
    assert (A.value() == -expected1).all()
    assert (sub_A.value() == -expected2).all()

    assert (result2.value() == expected2).all()


def test_exp() -> None:
    # Scalar
    A1 = RealMatrix([[4.0]])
    np.testing.assert_allclose(
        A1.exp().value(), np.array([[math.exp(4.0)]]), rtol=16 * ε, atol=0
    )
    np.testing.assert_allclose(
        A1[:, :].exp().value(), np.array([[math.exp(4.0)]]), rtol=16 * ε, atol=0
    )

    # exp(A) exp(−A) = I cancels terms as large as ‖exp(A)‖‖exp(−A)‖, so the
    # rounding error scales with that product instead of with I
    def exp_product_margin(A: RealMatrix) -> float:
        return float(
            8 * ε * np.linalg.norm(A.exp().value()) * np.linalg.norm((-A).exp().value())
        )

    A2 = RealMatrix([[0.0, 1.0], [0.0, -0.5]])
    np.testing.assert_allclose(
        A2.exp().value() @ (-A2).exp().value(),
        np.identity(2),
        atol=exp_product_margin(A2),
    )
    np.testing.assert_allclose(
        A2[:, :].exp().value() @ (-A2[:, :]).exp().value(),
        np.identity(2),
        atol=exp_product_margin(A2),
    )

    A3 = RealMatrix([[0.0, 1.0], [0.0, 10.0]])
    np.testing.assert_allclose(
        A3.exp().value() @ (-A3).exp().value(),
        np.identity(2),
        atol=exp_product_margin(A3),
    )
    np.testing.assert_allclose(
        A3[:, :].exp().value() @ (-A3[:, :]).exp().value(),
        np.identity(2),
        atol=exp_product_margin(A3),
    )
    A4 = RealMatrix([[1.0, 10.0], [0.0, 0.0]])
    np.testing.assert_allclose(
        A4.exp().value() @ (-A4).exp().value(),
        np.identity(2),
        atol=exp_product_margin(A4),
    )
    np.testing.assert_allclose(
        A4[:, :].exp().value() @ (-A4[:, :]).exp().value(),
        np.identity(2),
        atol=exp_product_margin(A4),
    )

    A5 = RealMatrix([[2.0, 3.0], [4.0, 5.0]])
    np.testing.assert_allclose(
        A5.exp().value() @ (-A5).exp().value(),
        np.identity(2),
        atol=exp_product_margin(A5),
    )
    np.testing.assert_allclose(
        A5[:, :].exp().value() @ (-A5[:, :]).exp().value(),
        np.identity(2),
        atol=exp_product_margin(A5),
    )

    # Pascal matrix
    #
    #    ([0  0  0  0  0  0  0])   [1  0   0   0   0  0  0]
    #    ([1  0  0  0  0  0  0])   [1  1   0   0   0  0  0]
    #    ([0  2  0  0  0  0  0])   [1  2   1   0   0  0  0]
    # exp([0  0  3  0  0  0  0]) = [1  3   3   1   0  0  0]
    #    ([0  0  0  4  0  0  0])   [1  4   6   4   1  0  0]
    #    ([0  0  0  0  5  0  0])   [1  5  10  10   5  1  0]
    #    ([0  0  0  0  0  6  0])   [1  6  15  20  15  6  1]
    pascal = RealMatrix.zero(7, 7)
    for col in range(6):
        pascal[col + 1, col] = col + 1
    expected_pascal = np.zeros((7, 7))
    expected_pascal[:, 0] = 1.0
    for col in range(1, 7):
        for row in range(col, 7):
            expected_pascal[row, col] = (
                expected_pascal[row - 1, col - 1] + expected_pascal[row - 1, col]
            )
    np.testing.assert_allclose(
        pascal.exp().value(), expected_pascal, rtol=32 * ε, atol=0
    )
    np.testing.assert_allclose(
        pascal[:, :].exp().value(), expected_pascal, rtol=32 * ε, atol=0
    )


def test_iterators() -> None:
    A = RealMatrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    sub_A = A[2:3, 1:3]

    assert sum(1 for _ in A) == 9
    assert sum(1 for _ in sub_A) == 2

    i = 1
    for elem in A:
        assert elem.value() == i
        i += 1

    i = 8
    for elem in sub_A:
        assert elem.value() == i
        i += 1


def test_identity_static_function() -> None:
    A = RealMatrix.identity(3)

    assert A.shape == (3, 3)

    assert (A.value() == np.identity(3)).all()


def test_zero_static_function() -> None:
    A = RealMatrix.zero(2, 3)

    assert A.shape == (2, 3)

    for row in range(A.rows()):
        for col in range(A.cols()):
            assert A[row, col].value() == 0.0


def test_one_static_function() -> None:
    A = RealMatrix.one(2, 3)

    assert A.shape == (2, 3)

    for row in range(A.rows()):
        for col in range(A.cols()):
            assert A[row, col].value() == 1.0


def test_constant_static_function() -> None:
    A = RealMatrix.constant(2, 3, 2.0)

    assert A.shape == (2, 3)

    for row in range(A.rows()):
        for col in range(A.cols()):
            assert A[row, col].value() == 2.0


def test_equality_constraint() -> None:
    args = [(1.0, 1.0), (1.0, 2.0), (2.0, 1.0)]

    # double-RealMatrix
    for lhs, rhs in args:
        assert bool(float(lhs) == RealMatrix([[rhs]])) == (lhs == rhs)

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


# The solver treats a < constraint the same as a <= constraint, but the
# boolean conversion distinguishes them
def test_inequality_constraint() -> None:
    args = [(1.0, 1.0), (1.0, 2.0), (2.0, 1.0)]

    # double-RealMatrix
    for lhs, rhs in args:
        assert bool(float(lhs) < RealMatrix([[rhs]])) == (lhs < rhs)
        assert bool(float(lhs) <= RealMatrix([[rhs]])) == (lhs <= rhs)
        assert bool(float(lhs) > RealMatrix([[rhs]])) == (lhs > rhs)
        assert bool(float(lhs) >= RealMatrix([[rhs]])) == (lhs >= rhs)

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


def test_cwise_map_free_function() -> None:
    A_value = np.array([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
    B_value = np.array([[8.0, 9.0, 10.0], [11.0, 12.0, 13.0]])
    A = RealMatrix(A_value)
    B = RealMatrix(B_value)
    expected = np.array([[16.0, 27.0, 40.0], [55.0, 72.0, 91.0]])

    # RealMatrix-RealMatrix
    result1 = autodiff.cwise_map(A, B, lambda a, b: a * b)
    assert np.array_equal(result1.value(), expected)

    # RealMatrix-NumPy
    result2 = autodiff.cwise_map(A, B_value, lambda a, b: a * b)
    assert np.array_equal(result2.value(), expected)

    # NumPy-RealMatrix
    result3 = autodiff.cwise_map(A_value, B, lambda a, b: a * b)
    assert np.array_equal(result3.value(), expected)

    # RealSubmatrix-RealSubmatrix
    result4 = autodiff.cwise_map(A[:, :2], B[:, 1:], lambda a, b: a * b)
    assert np.array_equal(result4.value(), np.array([[18.0, 30.0], [60.0, 78.0]]))


def test_block_free_function() -> None:
    A = RealMatrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B = RealMatrix([[7.0], [8.0]])

    mat1 = autodiff.block([[A, B]])
    expected1 = np.array([[1.0, 2.0, 3.0, 7.0], [4.0, 5.0, 6.0, 8.0]])
    assert mat1.shape == (2, 4)
    assert (mat1.value() == expected1).all()

    C = RealMatrix([[9.0, 10.0, 11.0, 12.0]])

    mat2 = autodiff.block([[A, B], [C]])
    expected2 = np.array(
        [[1.0, 2.0, 3.0, 7.0], [4.0, 5.0, 6.0, 8.0], [9.0, 10.0, 11.0, 12.0]]
    )
    assert mat2.shape == (3, 4)
    assert (mat2.value() == expected2).all()

    mat3 = autodiff.block([])
    assert mat3.shape == (0, 0)


def test_block_diag_free_function() -> None:
    A = RealMatrix([[1.0, 2.0], [3.0, 4.0]])
    B = RealMatrix([[5.0, 6.0]])
    C = RealMatrix([[7.0]])

    mat1 = autodiff.block_diag(A, B, C)
    expected1 = np.array(
        [
            [1.0, 2.0, 0.0, 0.0, 0.0],
            [3.0, 4.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 6.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 7.0],
        ]
    )
    assert mat1.shape == (4, 5)
    assert isinstance(mat1, RealMatrix)
    assert np.array_equal(mat1.value(), expected1)

    # Constant blocks give a constant matrix
    for elem in mat1:
        assert elem.type() == ExpressionType.CONSTANT

    # Vector blocks
    mat2 = autodiff.block_diag(RealMatrix([[1.0], [2.0]]), B)
    expected2 = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 5.0, 6.0]])
    assert isinstance(mat2, RealMatrix)
    assert np.array_equal(mat2.value(), expected2)

    # Scalar, NumPy, and submatrix blocks
    mat3 = autodiff.block_diag(
        Real(8.0), np.diag([9.0, 10.0]), np.array([[11.0, 12.0]]), A[1:2, :]
    )
    expected3 = np.array(
        [
            [8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 11.0, 12.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0],
        ]
    )
    assert isinstance(mat3, RealMatrix)
    assert np.array_equal(mat3.value(), expected3)

    # Python scalar blocks
    mat4 = autodiff.block_diag(1.0, B)
    expected4 = np.array([[1.0, 0.0, 0.0], [0.0, 5.0, 6.0]])
    assert isinstance(mat4, RealMatrix)
    assert np.array_equal(mat4.value(), expected4)


def check_solve(A: RealMatrix, B: RealMatrix) -> None:
    print(f"solve(A, B) {A.shape[0]}x{A.shape[1]}")

    for X in (
        autodiff.solve(A, B),
        autodiff.solve(A, B.value()),
        autodiff.solve(A.value(), B),
    ):
        assert X.shape == (A.shape[1], B.shape[1])

        A_value = A.value()
        B_value = B.value()
        X_value = X.value()

        if A.shape[0] > A.shape[1]:
            # AX = B is overdetermined, so X minimizes ‖AX − B‖ and satisfies the
            # normal equations Aᵀ(AX − B) = 0
            residual = np.linalg.norm(A_value.T @ (A_value @ X_value - B_value))
            assert residual <= 16 * ε * np.linalg.norm(A_value) * (
                np.linalg.norm(A_value) * np.linalg.norm(X_value)
                + np.linalg.norm(B_value)
            )
        else:
            # AX = B is square or underdetermined, so X solves it exactly up to the
            # residual bound of a backward-stable solve
            residual = np.linalg.norm(A_value @ X_value - B_value)
            assert residual <= 8 * ε * np.linalg.norm(A_value) * np.linalg.norm(X_value)

        if A.shape[0] < A.shape[1]:
            # HouseholderQR solves an underdetermined system with R's leading
            # A.rows() x A.rows() block and sets the remaining entries to zero
            assert np.all(X_value[A.shape[0] :, :] == 0.0)


def test_solve_free_function() -> None:
    # 1x1 special case
    check_solve(RealMatrix([[2.0]]), RealMatrix([[5.0]]))

    # 2x2 special case
    check_solve(RealMatrix([[1.0, 2.0], [3.0, 4.0]]), RealMatrix([[5.0], [6.0]]))

    # 3x3 special case
    check_solve(
        RealMatrix([[1.0, 2.0, 3.0], [-4.0, -5.0, 6.0], [7.0, 8.0, 9.0]]),
        RealMatrix([[10.0], [11.0], [12.0]]),
    )

    # 4x4 special case
    check_solve(
        RealMatrix(
            [
                [1.0, 2.0, 3.0, -4.0],
                [-5.0, 6.0, 7.0, 8.0],
                [9.0, 10.0, 11.0, 12.0],
                [13.0, 14.0, 15.0, 16.0],
            ]
        ),
        RealMatrix([[17.0], [18.0], [19.0], [20.0]]),
    )

    # 5x5 general case
    check_solve(
        RealMatrix(
            [
                [1.0, 2.0, 3.0, -4.0, 5.0],
                [-5.0, 6.0, 7.0, 8.0, 9.0],
                [9.0, 10.0, 11.0, 12.0, 13.0],
                [13.0, 14.0, 15.0, 16.0, 17.0],
                [17.0, 18.0, 19.0, 20.0, 21.0],
            ]
        ),
        RealMatrix([[21.0], [22.0], [23.0], [24.0], [25.0]]),
    )

    # Overdetermined
    check_solve(
        RealMatrix(
            [
                [1.0, 2.0, 3.0],
                [-5.0, 6.0, 7.0],
                [9.0, 10.0, 11.0],
                [13.0, 14.0, -15.0],
                [17.0, 18.0, 19.0],
            ]
        ),
        RealMatrix([[21.0], [22.0], [23.0], [24.0], [25.0]]),
    )

    # Underdetermined
    check_solve(
        RealMatrix(
            [
                [1.0, 2.0, 3.0, -4.0, 5.0],
                [-5.0, 6.0, 7.0, 8.0, 9.0],
                [9.0, 10.0, 11.0, 12.0, 13.0],
            ]
        ),
        RealMatrix([[21.0], [22.0], [23.0]]),
    )
