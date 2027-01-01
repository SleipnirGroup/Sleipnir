import cmath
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
from sleipnir.autodiff import (
    Complex,
    ComplexMatrix,
    ComplexSubmatrix,
    ExpressionType,
    Real,
    RealMatrix,
)

# Machine epsilon for the binding's scalar type (double)
ε = sys.float_info.epsilon

# Entries of the test matrices are integer multiples of this
u = 1 - 1j


def test_mixed_list_constructor() -> None:
    z = Complex(Real(), Real())
    z.set_value(3 - 1j)

    # complex, float, and Real elements are implicitly converted to Complexes
    mat = ComplexMatrix([[1 + 2j, z], [3.0, Real(4.0)]])

    assert mat.shape == (2, 2)
    assert np.array_equal(mat.value(), np.array([[1 + 2j, 3 - 1j], [3, 4]]))
    assert mat[0, 0].real().type() == ExpressionType.CONSTANT
    assert mat[0, 1].real().type() == ExpressionType.LINEAR
    assert mat[1, 0].real().type() == ExpressionType.CONSTANT
    assert mat[1, 1].real().type() == ExpressionType.CONSTANT


def test_construct_from_numpy_array() -> None:
    # Complex entries
    expected = np.array([[1 + 2j, 3, -1j], [4 + 4j, 5 - 5j, 6 + 1j]])
    assert np.array_equal(ComplexMatrix(expected).value(), expected)

    # Real entries
    real = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.array_equal(ComplexMatrix(real).value(), real)

    # Real and imaginary parts
    mat = ComplexMatrix(RealMatrix(real), RealMatrix(-real))
    assert np.array_equal(mat.value(), real * u)


def test_assignment_to_default() -> None:
    mat = ComplexMatrix()

    assert mat.rows() == 0
    assert mat.cols() == 0
    assert mat.shape == (0, 0)

    mat = ComplexMatrix(2, 2)

    assert mat.rows() == 2
    assert mat.cols() == 2
    assert mat.shape == (2, 2)
    assert mat[0, 0].value() == 0j
    assert mat[0, 1].value() == 0j
    assert mat[1, 0].value() == 0j
    assert mat[1, 1].value() == 0j

    mat[0, 0] = 1 + 1j
    mat[0, 1] = 2 - 2j
    mat[1, 0] = 3.0
    mat[1, 1] = 4j

    assert mat[0, 0].value() == 1 + 1j
    assert mat[0, 1].value() == 2 - 2j
    assert mat[1, 0].value() == 3
    assert mat[1, 1].value() == 4j


def test_assignment_aliasing() -> None:
    expected_A = np.array([[1 + 1j, 2], [3 - 1j, 4j]])
    expected_B = np.array([[5, 6 + 6j], [-7j, 8 + 1j]])
    A = ComplexMatrix(expected_A)
    B = ComplexMatrix(expected_B)

    # A and B initially contain different values
    assert np.array_equal(A.value(), expected_A)
    assert np.array_equal(B.value(), expected_B)

    # Make A point to B's storage
    A = B
    assert np.array_equal(A.value(), expected_B)
    assert np.array_equal(B.value(), expected_B)

    # Changes to B should be reflected in A
    B[0, 0].set_value(2 - 2j)
    expected_B[0, 0] = 2 - 2j
    assert np.array_equal(A.value(), expected_B)
    assert np.array_equal(B.value(), expected_B)


def test_slicing() -> None:
    mat = ComplexMatrix(
        np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]) * u
    )
    assert mat.shape == (4, 4)

    # Single-arg index operator on full matrix
    for i in range(mat.shape[0] * mat.shape[1]):
        assert mat[i].value() == (i + 1) * u

    # Slice from start
    s = mat[1:, 2:]
    assert s.shape == (3, 2)
    # Single-arg index operator on forward slice
    assert s[0].value() == 7 * u
    assert s[1].value() == 8 * u
    assert s[2].value() == 11 * u
    assert s[3].value() == 12 * u
    assert s[4].value() == 15 * u
    assert s[5].value() == 16 * u
    # Double-arg index operator on forward slice
    assert s[0, 0].value() == 7 * u
    assert s[0, 1].value() == 8 * u
    assert s[1, 0].value() == 11 * u
    assert s[1, 1].value() == 12 * u
    assert s[2, 0].value() == 15 * u
    assert s[2, 1].value() == 16 * u

    # Slice from end
    s = mat[-1:, -2:]
    assert s.shape == (1, 2)
    # Single-arg index operator on reverse slice
    assert s[0].value() == 15 * u
    assert s[1].value() == 16 * u
    # Double-arg index operator on reverse slice
    assert s[0, 0].value() == 15 * u
    assert s[0, 1].value() == 16 * u

    # Slice from start with step of 2
    s = mat[:, ::2]
    assert s.shape == (4, 2)
    assert np.array_equal(s.value(), np.array([[1, 3], [5, 7], [9, 11], [13, 15]]) * u)

    # Slice from end with negative step for row and column
    s = mat[::-1, ::-2]
    assert s.shape == (4, 2)
    assert np.array_equal(s.value(), np.array([[16, 14], [12, 10], [8, 6], [4, 2]]) * u)

    # Slice from start and column -1
    s = mat[1:, -1]
    assert s.shape == (3, 1)
    assert np.array_equal(s.value(), np.array([[8], [12], [16]]) * u)

    # Slice from start and column -2
    s = mat[1:, -2]
    assert s.shape == (3, 1)
    assert np.array_equal(s.value(), np.array([[7], [11], [15]]) * u)

    # Block assignment
    assert mat[::2, ::2].shape == (2, 2)
    mat[::2, ::2] = np.array([[17, 18], [19, 20]]) * u
    assert np.array_equal(
        mat.value(),
        np.array(
            [
                [17, 2, 18, 4],
                [5, 6, 7, 8],
                [19, 10, 20, 12],
                [13, 14, 15, 16],
            ]
        )
        * u,
    )

    # Scalar assignment to a 1x1 slice
    mat[0:1, 1:2] = 2 - 2j
    assert mat.value(0, 1) == 2 - 2j

    # Assignment from other matrix types
    mat[0, 2:3] = RealMatrix(np.array([[4.0]]))
    assert mat.value(0, 2) == 4
    mat[:, 0] = mat[:, 3]
    assert np.array_equal(mat[:, 0].value(), mat[:, 3].value())

    # Assigning a scalar to a larger slice raises
    with pytest.raises(ValueError):
        mat[:, 0] = 1j


def test_slicing_integer_indices() -> None:
    A = np.array([[1, 2, 3], [4, 5, 6]]) * u
    mat = ComplexMatrix(A)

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
        mat[:, :][-3, :] = 1j


def test_element_indices() -> None:
    A = np.array([[1, 2, 3], [4, 5, 6]]) * u
    mat = ComplexMatrix(A)

    for m in (mat, mat[:, :]):
        # Negative indices count from the end
        assert m[-1].value() == 6 * u
        assert m[-6].value() == 1 * u
        assert m[-1, -1].value() == 6 * u
        assert m[-2, -3].value() == 1 * u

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
            m[6] = 1j
        with pytest.raises(IndexError):
            m[-7] = 1j

    assert np.array_equal(mat.value(), A)


def test_subslicing() -> None:
    # Block-of-block assignment (row skip forward)
    mat = ComplexMatrix(5, 5)
    assert mat[::2, ::1][1:3, 1:4].shape == (2, 3)
    mat[::2, ::1][1:3, 1:4] = np.array([[1, 2, 3], [4, 5, 6]]) * u

    assert np.array_equal(
        mat.value(),
        np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 1, 2, 3, 0],
                [0, 0, 0, 0, 0],
                [0, 4, 5, 6, 0],
            ]
        )
        * u,
    )

    # Block-of-block assignment (row skip backward)
    mat = ComplexMatrix(5, 5)
    assert mat[::-2, ::-1][1:3, 1:4].shape == (2, 3)
    mat[::-2, ::-1][1:3, 1:4] = np.array([[1, 2, 3], [4, 5, 6]]) * u

    assert np.array_equal(
        mat.value(),
        np.array(
            [
                [0, 6, 5, 4, 0],
                [0, 0, 0, 0, 0],
                [0, 3, 2, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        )
        * u,
    )

    # Block-of-block assignment (column skip forward)
    mat = ComplexMatrix(5, 5)
    assert mat[::1, ::2][1:4, 1:3].shape == (3, 2)
    mat[::1, ::2][1:4, 1:3] = np.array([[1, 2], [3, 4], [5, 6]]) * u

    assert np.array_equal(
        mat.value(),
        np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 1, 0, 2],
                [0, 0, 3, 0, 4],
                [0, 0, 5, 0, 6],
                [0, 0, 0, 0, 0],
            ]
        )
        * u,
    )

    # Block-of-block assignment (column skip backward)
    mat = ComplexMatrix(5, 5)
    assert mat[::-1, ::-2][1:4, 1:3].shape == (3, 2)
    mat[::-1, ::-2][1:4, 1:3] = np.array([[1, 2], [3, 4], [5, 6]]) * u

    assert np.array_equal(
        mat.value(),
        np.array(
            [
                [0, 0, 0, 0, 0],
                [6, 0, 5, 0, 0],
                [4, 0, 3, 0, 0],
                [2, 0, 1, 0, 0],
                [0, 0, 0, 0, 0],
            ]
        )
        * u,
    )


def test_dense_matrix_multiplication() -> None:
    A_dense = np.array([[1 + 1j, 0, 2], [0, 3 - 1j, 0], [-1, 0, 4 + 2j]])
    A = ComplexMatrix(A_dense)
    B_dense = np.array([[1, 2 + 1j], [3 - 2j, 4], [5j, 6]])
    B = ComplexMatrix(B_dense)

    # ComplexMatrix-ComplexMatrix
    assert np.array_equal((A @ B).value(), A_dense @ B_dense)
    assert np.array_equal((B.T @ A).value(), B_dense.T @ A_dense)
    assert np.array_equal((A @ B[:, :1]).value(), A_dense @ B_dense[:, :1])

    # NumPy-ComplexMatrix
    assert np.array_equal((A_dense @ B).value(), A_dense @ B_dense)
    assert np.array_equal((A_dense @ B[:, :1]).value(), A_dense @ B_dense[:, :1])

    # ComplexMatrix-NumPy
    assert np.array_equal((A @ B_dense).value(), A_dense @ B_dense)
    assert np.array_equal((B.T @ A_dense).value(), B_dense.T @ A_dense)
    assert np.array_equal((A @ B_dense[:, :1]).value(), A_dense @ B_dense[:, :1])

    # Real matrices
    R_dense = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0], [3.0, 0.0, 1.0]])
    R = RealMatrix(R_dense)
    assert np.array_equal((R @ B).value(), R_dense @ B_dense)
    assert np.array_equal((R_dense @ B).value(), R_dense @ B_dense)
    assert np.array_equal((R @ B_dense).value(), R_dense @ B_dense)
    assert np.array_equal((R[:, :] @ B_dense).value(), R_dense @ B_dense)
    assert np.array_equal((B_dense.T @ R).value(), B_dense.T @ R_dense)
    assert np.array_equal((B_dense.T @ R[:, :]).value(), B_dense.T @ R_dense)
    assert np.array_equal((B.T @ R).value(), B_dense.T @ R_dense)

    # ComplexMatrix-scalar
    w = 3 - 1j
    assert np.array_equal((B * w).value(), B_dense * w)
    assert np.array_equal((w * B).value(), w * B_dense)
    assert np.array_equal((B * 2.0).value(), B_dense * 2.0)
    assert np.array_equal((2.0 * B).value(), 2.0 * B_dense)
    assert np.array_equal((B[:, :1] * w).value(), B_dense[:, :1] * w)
    assert np.array_equal((R * w).value(), R_dense * w)
    assert np.array_equal((w * R).value(), w * R_dense)

    z = Complex(w)
    assert np.array_equal((B * z).value(), B_dense * w)
    assert np.array_equal((z * B).value(), w * B_dense)
    assert np.array_equal((z * R).value(), w * R_dense)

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
    assert np.array_equal((A * R).value(), A_dense * R_dense)
    assert np.array_equal((R * A).value(), R_dense * A_dense)
    assert np.array_equal((R_dense * A).value(), R_dense * A_dense)
    assert np.array_equal((A_dense * R).value(), A_dense * R_dense)
    assert np.array_equal((R * A_dense).value(), R_dense * A_dense)
    assert np.array_equal(
        (B[:, :1] * R[:, 1:2]).value(), B_dense[:, :1] * R_dense[:, 1:2]
    )


def test_sparse_matrix_multiplication() -> None:
    A_dense = np.array([[1 + 1j, 0, 2], [0, 3 - 1j, 0], [-1, 0, 4 + 2j]])
    B_dense = np.array([[1, 2 + 1j], [3 - 2j, 4], [5j, 6]])
    B = ComplexMatrix(B_dense)

    sparse: list[scipy.sparse.csc_matrix | scipy.sparse.csr_matrix] = [
        scipy.sparse.csc_matrix(A_dense),
        scipy.sparse.csr_matrix(A_dense),
    ]
    for A in sparse:
        assert np.array_equal((B.T @ A).value(), B_dense.T @ A_dense)
        assert np.array_equal((B[:, :1].T @ A).value(), B_dense[:, :1].T @ A_dense)

    # 1-D arrays aren't matrices
    v = np.array([1.0, 2j])
    for lhs in [B, B[:, :]]:
        with pytest.raises(TypeError):
            _ = lhs @ v  # type: ignore[operator]

    # Real sparse matrices
    R_dense = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0], [-1.0, 0.0, 4.0]])
    R = scipy.sparse.csc_matrix(R_dense)
    assert np.array_equal((B.T @ R).value(), B_dense.T @ R_dense)


def test_compound_assignment_operators() -> None:
    A_value = np.array([[1, 2], [3, 4]]) * u
    A = ComplexMatrix(A_value)
    B = ComplexMatrix(A_value)
    b = 2j

    # ComplexMatrix matrix-matrix operators
    A += B
    assert np.array_equal(A.value(), A_value + A_value)
    A -= B
    assert np.array_equal(A.value(), A_value)
    A *= B
    assert np.array_equal(A.value(), A_value * A_value)
    A.set_value(A_value)
    A @= B
    assert np.array_equal(A.value(), A_value @ A_value)
    A.set_value(A_value)

    # ComplexSubmatrix matrix-matrix operators
    A[:, :] += B
    assert np.array_equal(A.value(), A_value + A_value)
    A[:, :] -= B
    assert np.array_equal(A.value(), A_value)
    A[:, :] *= B
    assert np.array_equal(A.value(), A_value * A_value)
    A.set_value(A_value)
    A[:, :] @= B
    assert np.array_equal(A.value(), A_value @ A_value)
    A.set_value(A_value)

    # ComplexMatrix matrix-scalar operators
    A1 = ComplexMatrix([[u]])
    A1 += b
    assert A1.value() == u + b
    A1 -= b
    assert A1.value() == u
    A *= b
    assert np.array_equal(A.value(), A_value * b)
    A /= b
    assert np.array_equal(A.value(), A_value)

    # ComplexSubmatrix matrix-scalar operators
    A[:1, :1] += b
    assert A.value(0, 0) == A_value[0, 0] + b
    A[:1, :1] -= b
    assert np.array_equal(A.value(), A_value)
    A[:, :] *= b
    assert np.array_equal(A.value(), A_value * b)
    A[:, :] /= b
    assert np.array_equal(A.value(), A_value)


def test_numpy_scalar_operators() -> None:
    Z = ComplexMatrix([[1 + 1j, 2], [3, 4j]])
    for operand in [
        Z,
        Z[:, :],
        ComplexMatrix([[1 + 1j]]),
        ComplexMatrix([[1 + 1j]])[:, :],
    ]:
        check_numpy_scalar_arithmetic(operand)


def test_numpy_array_dtypes() -> None:
    """
    Checks that NumPy arrays of other dtypes give the same results as float64
    and complex128 arrays.
    """
    Z = ComplexMatrix([[1 + 1j, 2], [3, 4j]])
    z = Complex(3 + 1j)
    B = np.array([[1.0, 2.0], [3.0, 5.0]])

    arithmetic: list[Callable[[Any, Any], Any]] = [
        operator.add,
        operator.sub,
        operator.mul,
        operator.matmul,
    ]
    comparisons: list[Callable[[Any, Any], object]] = [operator.eq]
    for dtype, reference in [
        (np.float32, B),
        (np.int64, B),
        (np.int32, B),
        (np.complex64, B.astype(complex)),
    ]:
        # The bindings' stubs only accept float64 and complex128 arrays
        arr: Any = B.astype(dtype)

        for M in [Z, Z[:, :]]:
            for op in arithmetic:
                for result, expected in [
                    (op(arr, M), op(reference, M)),
                    (op(M, arr), op(M, reference)),
                ]:
                    assert type(result) is type(expected)
                    assert np.array_equal(result.value(), expected.value())
            for op in comparisons:
                assert type(op(arr, M)) is type(op(reference, M))
                assert type(op(M, arr)) is type(op(M, reference))

        for result, expected in [
            (arr * z, reference * z),
            (z * arr, z * reference),
            (arr / z, reference / z),
        ]:
            assert type(result) is type(expected)
            assert np.array_equal(result.value(), expected.value())

        assert np.array_equal(ComplexMatrix(arr).value(), reference)


def test_numpy_in_place_operators() -> None:
    # NumPy in-place operators can't produce a ComplexMatrix in the array. mypy
    # already rejects this.
    a: Any = np.ones((2, 2), dtype=complex)
    with pytest.raises(TypeError):
        a += ComplexMatrix([[1 + 1j, 2], [3, 4j]])


def test_numpy_ufuncs() -> None:
    # NumPy's stubs don't accept Sleipnir types as array-likes
    z: Any = Complex(0.5 + 0.25j)
    Z: Any = ComplexMatrix([[0.1 + 0.1j, 0.2], [0.3, 0.4j]])

    unary: list[tuple[np.ufunc, Callable[[Any], Any]]] = [
        (np.absolute, autodiff.abs),
        (np.arccos, autodiff.acos),
        (np.arcsin, autodiff.asin),
        (np.arctan, autodiff.atan),
        (np.conjugate, autodiff.conj),
        (np.cos, autodiff.cos),
        (np.cosh, autodiff.cosh),
        (np.exp, autodiff.exp),
        (np.log, autodiff.log),
        (np.log10, autodiff.log10),
        (np.sin, autodiff.sin),
        (np.sinh, autodiff.sinh),
        (np.sqrt, autodiff.sqrt),
        (np.tan, autodiff.tan),
        (np.tanh, autodiff.tanh),
    ]
    for ufunc, function in unary:
        for operand in [z, Z, Z[:, :]]:
            result = ufunc(operand)
            assert type(result) is type(function(operand))
            assert np.array_equal(result.value(), function(operand).value())

    # np.exp() is coefficient-wise, so it doesn't call the matrix exponential
    assert not np.array_equal(np.exp(Z).value(), Z.exp().value())

    # Ufuncs for Python operators call the operators
    assert np.array_equal(np.negative(Z).value(), (-Z).value())
    B = np.array([[1, 2], [3, 4]], dtype=np.int32)
    assert np.array_equal(np.add(B, Z).value(), (B.astype(float) + Z).value())
    assert np.array_equal(np.matmul(Z, B).value(), (Z @ B.astype(float)).value())
    assert np.array_equal(np.power(Z, 2).value(), (Z**2).value())
    assert isinstance(np.equal(B, Z), type(Z == B.astype(float)))

    # Ufuncs without an equivalent, keyword arguments like out, and ufunc
    # methods other than __call__ raise
    for unsupported in [
        lambda: np.cbrt(z),
        lambda: np.arctan2(Z, 1.0),
        lambda: np.multiply(Z, 2j, out=np.ones((2, 2), dtype=complex)),
        lambda: np.add.reduce(Z),
    ]:
        with pytest.raises(TypeError):
            unsupported()


def test_trace() -> None:
    A = ComplexMatrix(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) * u)

    assert A.trace().value() == 15 * u

    # 1x1
    assert A[2:3, 0:1].trace().value() == 7 * u

    # Block
    assert A[1:3, 1:3].trace().value() == 14 * u
    assert A[0:2, 1:3].trace().value() == 8 * u


def test_norm_and_squared_norm() -> None:
    v = ComplexMatrix(np.array([[2], [-3], [6]]) * u)

    # 1x1
    assert v[1:2, 0:1].norm().value() == math.hypot(-3.0, 3.0)

    # Vector
    assert v.squared_norm().value() == 98.0
    assert v.norm().value() == math.sqrt(98.0)

    # Frobenius norm of a matrix
    A = ComplexMatrix(np.array([[3, 4], [0, 12]]) * u)
    assert A.squared_norm().value() == 338.0
    assert A.norm().value() == math.sqrt(338.0)

    # Slice
    assert A[0:1, :].squared_norm().value() == 50.0
    assert A[0:1, :].norm().value() == math.sqrt(50.0)
    assert A[:, 1:2].squared_norm().value() == 320.0


def test_dot() -> None:
    w = 2 + 1j

    # conj(u)w = (1 + i)(2 + i) = 1 + 3i
    a = ComplexMatrix(np.array([[2], [1], [-1]]) * u)
    b = np.array([[-1], [3], [2]]) * w

    assert a.dot(b).value() == -1 - 3j

    # Conjugating this vector makes a ⋅ a its squared norm
    assert a.dot(a).value() == 12

    # Slice
    assert a[0:2, :].dot(b[0:2, :]).value() == 1 + 3j


def test_value() -> None:
    expected = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) * u
    A = ComplexMatrix(expected)

    # Full matrix
    assert np.array_equal(A.value(), expected)
    assert A.value(3) == 4 * u
    assert A.value(1, 2) == 6 * u
    assert A.T.value(3) == 2 * u

    # Slice
    assert np.array_equal(A[1:3, 1:3].value(), expected[1:3, 1:3])
    assert A[1:3, 1:3].value(2) == 8 * u
    assert A[1:3, 1:3].value(0, 1) == 6 * u
    assert A[1:3, 1:3].T.value(2) == 6 * u

    # Slice-of-slice
    assert np.array_equal(A[1:3, 1:3][:, 1:].value(), expected[1:3, 1:3][:, 1:])
    assert A[1:3, 1:3][:, 1:].value(1) == 9 * u
    assert A[1:3, 1:3].T[:, 1:].value(1) == 9 * u


def test_pow() -> None:
    value = np.array([[1 + 2j, 3 - 1j, 1j], [-2, 1 + 1j, 4 - 3j]])

    # ComplexMatrix coefficient-wise power
    A = ComplexMatrix(value)
    assert np.array_equal((A**2).value(), value * value)
    assert np.array_equal((A**3).value(), value * value * value)

    # ComplexSubmatrix coefficient-wise power
    sub_A = A[:2, :2]
    sub_value = value[:2, :2]
    assert np.array_equal((sub_A**2).value(), sub_value * sub_value)
    assert np.array_equal((sub_A**3).value(), sub_value * sub_value * sub_value)


def test_transposes_and_parts() -> None:
    value = np.array([[1 + 2j, 3 - 1j, 1j], [-2, 1 + 1j, 4 - 3j]])
    Z = ComplexMatrix(value)

    # ComplexMatrix
    assert np.array_equal(Z.T.value(), value.T)
    assert np.array_equal(Z.conj().value(), value.conj())
    assert np.array_equal(Z.H.value(), value.conj().T)
    assert np.array_equal(Z.real().value(), value.real)
    assert np.array_equal(Z.imag().value(), value.imag)

    # ComplexSubmatrix
    sub_Z = Z[:, 1:]
    assert isinstance(sub_Z, ComplexSubmatrix)
    sub_value = value[:, 1:]
    assert np.array_equal(sub_Z.T.value(), sub_value.T)
    assert np.array_equal(sub_Z.conj().value(), sub_value.conj())
    assert np.array_equal(sub_Z.H.value(), sub_value.conj().T)
    assert np.array_equal(sub_Z.real().value(), sub_value.real)
    assert np.array_equal(sub_Z.imag().value(), sub_value.imag)


def test_cwise_map() -> None:
    # ComplexMatrix cwise_map
    value = np.array([[1 + 2j, 3 - 1j, 1j], [-2, 1 + 1j, 4 - 3j]])
    A = ComplexMatrix(value)

    result1 = A.cwise_map(autodiff.conj)

    # Don't modify original matrix
    assert np.array_equal(A.value(), value)

    assert np.array_equal(result1.value(), value.conj())

    # ComplexSubmatrix cwise_map
    sub_A = A[:2, :2]

    result2 = sub_A.cwise_map(autodiff.conj)

    # Don't modify original matrix
    assert np.array_equal(A.value(), value)
    assert np.array_equal(sub_A.value(), value[:2, :2])

    assert np.array_equal(result2.value(), value[:2, :2].conj())

    # Element type follows the function's return type
    result3 = A.cwise_map(autodiff.real)
    assert isinstance(result3, RealMatrix)
    assert np.array_equal(result3.value(), value.real)


def test_unary_broadcast() -> None:
    # ComplexMatrix broadcast
    value = np.array([[1 + 2j, 3 - 1j, 1j], [-2, 1 + 1j, 4 - 3j]])
    A = ComplexMatrix(value)

    result1 = autodiff.conj(A)

    # Don't modify original matrix
    assert np.array_equal(A.value(), value)

    assert isinstance(result1, ComplexMatrix)
    assert np.array_equal(result1.value(), value.conj())

    # ComplexSubmatrix broadcast
    sub_A = A[:2, :2]

    result2 = autodiff.conj(sub_A)

    # Don't modify original matrix
    assert np.array_equal(A.value(), value)
    assert np.array_equal(sub_A.value(), value[:2, :2])

    assert isinstance(result2, ComplexMatrix)
    assert np.array_equal(result2.value(), value[:2, :2].conj())

    # Functions with real results return a RealMatrix
    real_parts: list[tuple[Callable[[Any], Any], Any]] = [
        (autodiff.real, np.real),
        (autodiff.imag, np.imag),
    ]
    for operand, expected in [(A, value), (sub_A, value[:2, :2])]:
        for function, part in real_parts:
            result = function(operand)
            assert isinstance(result, RealMatrix)
            assert np.array_equal(result.value(), part(expected))


def test_exp() -> None:
    # Scalar
    z = 1 + 2j
    A1 = ComplexMatrix([[z]])
    np.testing.assert_allclose(
        A1.exp().value(), np.array([[cmath.exp(z)]]), rtol=16 * ε, atol=0
    )
    np.testing.assert_allclose(
        A1[:, :].exp().value(), np.array([[cmath.exp(z)]]), rtol=16 * ε, atol=0
    )

    # exp(A) exp(−A) = I cancels terms as large as ‖exp(A)‖‖exp(−A)‖, so the
    # rounding error scales with that product instead of with I
    def exp_product_margin(A: ComplexMatrix) -> float:
        return float(
            8 * ε * np.linalg.norm(A.exp().value()) * np.linalg.norm((-A).exp().value())
        )

    for value in [
        np.array([[1j, 1], [0, -0.5 + 0.5j]]),
        np.array([[0, 1 - 1j], [0, 10]]),
        np.array([[2 + 1j, 3], [4j, 5 - 1j]]),
    ]:
        A = ComplexMatrix(value)
        np.testing.assert_allclose(
            A.exp().value() @ (-A).exp().value(),
            np.identity(2),
            atol=exp_product_margin(A),
        )
        np.testing.assert_allclose(
            A[:, :].exp().value() @ (-A[:, :]).exp().value(),
            np.identity(2),
            atol=exp_product_margin(A),
        )

    # Diagonal matrix
    d = np.array([1 + 2j, -1 + 0.5j])
    np.testing.assert_allclose(
        ComplexMatrix(np.diag(d)).exp().value(),
        np.diag(np.exp(d)),
        rtol=0,
        atol=16 * ε * float(np.linalg.norm(np.exp(d))),
    )

    # Real matrix
    R = np.array([[2.0, 3.0], [4.0, 5.0]])
    expected_R = RealMatrix(R).exp().value()
    np.testing.assert_allclose(
        ComplexMatrix(R).exp().value(),
        expected_R,
        rtol=0,
        atol=16 * ε * float(np.linalg.norm(expected_R)),
    )

    # Pascal matrix scaled by i
    #
    #    ([0   0   0   0   0   0   0])   [ 1    0    0    0    0   0  0]
    #    ([i   0   0   0   0   0   0])   [ i    1    0    0    0   0  0]
    #    ([0  2i   0   0   0   0   0])   [−1   2i    1    0    0   0  0]
    # exp([0   0  3i   0   0   0   0]) = [−i   −3   3i    1    0   0  0]
    #    ([0   0   0  4i   0   0   0])   [ 1  −4i   −6   4i    1   0  0]
    #    ([0   0   0   0  5i   0   0])   [ i    5 −10i  −10   5i   1  0]
    #    ([0   0   0   0   0  6i   0])   [−1   6i   15 −20i  −15  6i  1]
    pascal = ComplexMatrix.zero(7, 7)
    for col in range(6):
        pascal[col + 1, col] = (col + 1) * 1j
    expected_pascal = np.zeros((7, 7), dtype=complex)
    expected_pascal[:, 0] = 1.0
    for col in range(1, 7):
        for row in range(col, 7):
            expected_pascal[row, col] = (
                expected_pascal[row - 1, col - 1] + expected_pascal[row - 1, col]
            )
    for row in range(7):
        for col in range(row + 1):
            expected_pascal[row, col] *= [1, 1j, -1, -1j][(row - col) % 4]
    for actual in (pascal.exp().value(), pascal[:, :].exp().value()):
        np.testing.assert_allclose(
            actual.real, expected_pascal.real, rtol=32 * ε, atol=0
        )
        np.testing.assert_allclose(
            actual.imag, expected_pascal.imag, rtol=32 * ε, atol=0
        )


def test_iterators() -> None:
    A = ComplexMatrix(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) * u)
    sub_A = A[2:3, 1:3]

    assert sum(1 for _ in A) == 9
    assert sum(1 for _ in sub_A) == 2

    i = 1
    for elem in A:
        assert elem.value() == i * u
        i += 1

    i = 8
    for elem in sub_A:
        assert elem.value() == i * u
        i += 1


def test_identity_static_function() -> None:
    A = ComplexMatrix.identity(3)

    assert A.shape == (3, 3)

    assert np.array_equal(A.value(), np.identity(3))


def test_zero_static_function() -> None:
    A = ComplexMatrix.zero(2, 3)

    assert A.shape == (2, 3)

    for row in range(A.rows()):
        for col in range(A.cols()):
            assert A[row, col].value() == 0j


def test_one_static_function() -> None:
    A = ComplexMatrix.one(2, 3)

    assert A.shape == (2, 3)

    for row in range(A.rows()):
        for col in range(A.cols()):
            assert A[row, col].value() == 1 + 0j


def test_constant_static_function() -> None:
    A = ComplexMatrix.constant(2, 3, 2 - 1j)

    assert A.shape == (2, 3)

    for row in range(A.rows()):
        for col in range(A.cols()):
            assert A[row, col].value() == 2 - 1j


def test_complex_and_numpy_array_operators() -> None:
    z = Complex(2 + 1j)
    w = 2 + 1j
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    Z = np.array([[1 + 1j, 2], [3 - 1j, 4j]])

    # NumPy arrays
    assert np.array_equal((A * z).value(), A * w)
    assert np.array_equal((z * A).value(), w * A)
    assert np.array_equal((Z * z).value(), Z * w)
    assert np.array_equal((z * Z).value(), w * Z)
    np.testing.assert_allclose((A / z).value(), A / w, rtol=4 * ε, atol=0)
    np.testing.assert_allclose((Z / z).value(), Z / w, rtol=4 * ε, atol=0)


def test_equality_constraint() -> None:
    args = [(1 + 1j, 1 + 1j), (1 + 1j, 1 + 2j), (2 + 1j, 1 + 1j)]

    # complex-ComplexMatrix
    for lhs, rhs in args:
        assert bool(lhs == ComplexMatrix([[rhs]])) == (lhs == rhs)

    # float-ComplexMatrix
    for lhs, rhs in args:
        assert bool(lhs.real == ComplexMatrix([[rhs]])) == (lhs.real == rhs)

    # Complex-ComplexMatrix
    for lhs, rhs in args:
        assert bool(Complex(lhs) == ComplexMatrix([[rhs]])) == (lhs == rhs)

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


def test_cwise_map_free_function() -> None:
    A_value = np.array([[2 + 1j, 3, 4 - 1j], [5 + 2j, 6j, 7]])
    B_value = np.array([[8, 9 + 1j, 10 - 2j], [11, 12 + 3j, 13j]])
    R_value = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    A = ComplexMatrix(A_value)
    B = ComplexMatrix(B_value)
    R = RealMatrix(R_value)
    AB = A_value * B_value
    AR = A_value * R_value

    # ComplexMatrix-ComplexMatrix
    result1 = autodiff.cwise_map(A, B, lambda a, b: a * b)
    assert np.array_equal(result1.value(), AB)

    # ComplexMatrix-NumPy
    result2 = autodiff.cwise_map(A, B_value, lambda a, b: a * b)
    assert np.array_equal(result2.value(), AB)

    # NumPy-ComplexMatrix
    result3 = autodiff.cwise_map(A_value, B, lambda a, b: a * b)
    assert np.array_equal(result3.value(), AB)

    # ComplexMatrix-RealMatrix
    result4 = autodiff.cwise_map(A, R, lambda a, b: a * b)
    assert np.array_equal(result4.value(), AR)

    # RealMatrix-ComplexMatrix
    result5 = autodiff.cwise_map(R, A, lambda a, b: a * b)
    assert np.array_equal(result5.value(), AR)

    # RealMatrix-complex NumPy
    result6 = autodiff.cwise_map(R, A_value, lambda a, b: a * b)
    assert np.array_equal(result6.value(), AR)

    # Real NumPy-ComplexMatrix
    result7 = autodiff.cwise_map(R_value, A, lambda a, b: a * b)
    assert np.array_equal(result7.value(), AR)

    # ComplexSubmatrix-ComplexSubmatrix
    result8 = autodiff.cwise_map(A[:, :2], B[:, 1:], lambda a, b: a * b)
    assert np.array_equal(result8.value(), A_value[:, :2] * B_value[:, 1:])


def test_block_free_function() -> None:
    A = ComplexMatrix(np.array([[1, 2, 3], [4, 5, 6]]) * u)
    B = ComplexMatrix(np.array([[7], [8]]) * u)

    mat1 = autodiff.block([[A, B]])
    assert isinstance(mat1, ComplexMatrix)
    assert mat1.shape == (2, 4)
    assert np.array_equal(mat1.value(), np.array([[1, 2, 3, 7], [4, 5, 6, 8]]) * u)

    C = ComplexMatrix(np.array([[9, 10, 11, 12]]) * u)

    mat2 = autodiff.block([[A, B], [C]])
    assert mat2.shape == (3, 4)
    assert np.array_equal(
        mat2.value(),
        np.array([[1, 2, 3, 7], [4, 5, 6, 8], [9, 10, 11, 12]]) * u,
    )


def test_block_diag_free_function() -> None:
    A = ComplexMatrix(np.array([[1, 2], [3, 4]]) * u)
    B = ComplexMatrix(np.array([[5, 6]]) * u)
    C = ComplexMatrix(np.array([[7]]) * u)

    mat1 = autodiff.block_diag(A, B, C)
    expected1 = (
        np.array([[1, 2, 0, 0, 0], [3, 4, 0, 0, 0], [0, 0, 5, 6, 0], [0, 0, 0, 0, 7]])
        * u
    )
    assert mat1.shape == (4, 5)
    assert isinstance(mat1, ComplexMatrix)
    assert np.array_equal(mat1.value(), expected1)

    # Constant blocks give a constant matrix
    for elem in mat1:
        assert elem.type() == ExpressionType.CONSTANT

    # Vector blocks
    mat2 = autodiff.block_diag(ComplexMatrix(np.array([[1], [2]]) * u), B)
    expected2 = np.array([[1, 0, 0], [2, 0, 0], [0, 5, 6]]) * u
    assert isinstance(mat2, ComplexMatrix)
    assert np.array_equal(mat2.value(), expected2)

    # Scalar, NumPy, and submatrix blocks
    mat3 = autodiff.block_diag(
        Complex(8 * u), np.diag([9, 10]) * u, np.array([[11, 12]]) * u, A[1:2, :]
    )
    expected3 = (
        np.array(
            [
                [8, 0, 0, 0, 0, 0, 0],
                [0, 9, 0, 0, 0, 0, 0],
                [0, 0, 10, 0, 0, 0, 0],
                [0, 0, 0, 11, 12, 0, 0],
                [0, 0, 0, 0, 0, 3, 4],
            ]
        )
        * u
    )
    assert isinstance(mat3, ComplexMatrix)
    assert np.array_equal(mat3.value(), expected3)

    # Python scalar blocks
    mat4 = autodiff.block_diag(1 * u, B)
    expected4 = np.array([[1, 0, 0], [0, 5, 6]]) * u
    assert isinstance(mat4, ComplexMatrix)
    assert np.array_equal(mat4.value(), expected4)


def check_solve(A: ComplexMatrix, B: ComplexMatrix) -> None:
    print(f"solve(A, B) {A.shape[0]}x{A.shape[1]}")

    for X in (
        autodiff.solve(A, B),
        autodiff.solve(A, B.value()),
        autodiff.solve(A.value(), B),
    ):
        assert isinstance(X, ComplexMatrix)
        assert X.shape == (A.shape[1], B.shape[1])

        A_value = A.value()
        B_value = B.value()
        X_value = X.value()

        if A.shape[0] > A.shape[1]:
            # AX = B is overdetermined, so X minimizes ‖AX − B‖ and satisfies the
            # normal equations Aᴴ(AX − B) = 0
            residual = np.linalg.norm(A_value.conj().T @ (A_value @ X_value - B_value))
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
    check_solve(ComplexMatrix([[2 + 1j]]), ComplexMatrix([[5 - 3j]]))

    # 2x2 special case
    check_solve(
        ComplexMatrix(np.array([[1 + 1j, 2], [3 - 1j, 4 + 2j]])),
        ComplexMatrix(np.array([[5], [6 + 1j]])),
    )

    # 3x3 special case
    check_solve(
        ComplexMatrix(
            np.array([[1 + 2j, 2, 3 - 1j], [-4, -5 + 1j, 6], [7 + 1j, 8, 9 + 3j]])
        ),
        ComplexMatrix(np.array([[10 + 1j], [11], [12 - 2j]])),
    )

    # 4x4 special case
    check_solve(
        ComplexMatrix(
            np.array(
                [
                    [1 + 1j, 2, 3 - 2j, -4],
                    [-5, 6 + 1j, 7, 8 + 3j],
                    [9 - 1j, 10, 11 + 2j, 12],
                    [13, 14 - 3j, 15, 16 + 1j],
                ]
            )
        ),
        ComplexMatrix(np.array([[17], [18 + 1j], [19], [20 - 1j]])),
    )

    # 5x5 general case
    A5 = np.array(
        [
            [complex(4 * row + col + 1, (row + 2 * col) % 5 - 2) for col in range(5)]
            for row in range(5)
        ]
    ) + 10 * np.eye(5)
    B5 = np.array(
        [[complex(row + 21, row % 2), complex(0, row - 2)] for row in range(5)]
    )
    check_solve(ComplexMatrix(A5), ComplexMatrix(B5))

    # Overdetermined
    check_solve(ComplexMatrix(A5[:, :3]), ComplexMatrix(B5))

    # Underdetermined
    check_solve(ComplexMatrix(A5[:3, :]), ComplexMatrix(B5[:3, :]))

    # Real matrices
    check_solve(
        ComplexMatrix(
            RealMatrix(
                [
                    [1.0, 2.0, 3.0, -4.0, 5.0],
                    [-5.0, 6.0, 7.0, 8.0, 9.0],
                    [9.0, 10.0, 11.0, 12.0, 13.0],
                    [13.0, 14.0, 15.0, 16.0, 17.0],
                    [17.0, 18.0, 19.0, 20.0, 21.0],
                ]
            )
        ),
        ComplexMatrix(B5),
    )

    # Real left-hand side
    R = RealMatrix([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[5], [6 + 1j]])
    X = autodiff.solve(ComplexMatrix(R), ComplexMatrix(b))
    assert isinstance(X, ComplexMatrix)
    np.testing.assert_allclose(
        R.value() @ X.value(),
        b,
        rtol=0,
        atol=8 * ε * np.linalg.norm(R.value()) * np.linalg.norm(X.value()),
    )
