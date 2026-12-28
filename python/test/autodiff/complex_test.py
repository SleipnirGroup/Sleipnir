import cmath
import math
import sys
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from numpy_scalar_util import check_numpy_scalar_arithmetic
from sleipnir import autodiff
from sleipnir.autodiff import Complex, ComplexMatrix, ExpressionType, Gradient, Real
from sleipnir.optimization import EqualityConstraints

# Machine epsilon for the binding's scalar type (double)
ε = sys.float_info.epsilon


def test_default_constructor() -> None:
    a = Complex()
    assert a.value() == 0j
    assert a.type() == ExpressionType.LINEAR


def test_constant_constructor() -> None:
    # float
    a = Complex(1.0)
    assert a.value() == 1 + 0j
    assert a.type() == ExpressionType.CONSTANT

    # int
    b = Complex(2)
    assert b.value() == 2 + 0j
    assert b.type() == ExpressionType.CONSTANT

    # complex
    c = Complex(1 + 2j)
    assert c.value() == 1 + 2j
    assert c.type() == ExpressionType.CONSTANT

    # Real part only
    d = Complex(Real(3.0))
    assert d.value() == 3 + 0j
    assert d.type() == ExpressionType.CONSTANT

    # Real and imaginary parts
    e = Complex(Real(4.0), Real(5.0))
    assert e.value() == 4 + 5j
    assert e.type() == ExpressionType.CONSTANT


def test_set_value() -> None:
    a = Complex()

    a.set_value(1 + 2j)
    assert a.value() == 1 + 2j

    a.set_value(3 - 4j)
    assert a.value() == 3 - 4j


def test_arithmetic() -> None:
    z = Complex()
    z.set_value(1 + 2j)
    w = 3 - 1j

    # (1 + 2i)(3 − i) = 5 + 5i
    assert (z * w).value() == 5 + 5j
    assert (w * z).value() == 5 + 5j
    # (1 + 2i)/(3 − i) = (1 + 7i)/10
    assert (z / w).value() == pytest.approx(0.1 + 0.7j, rel=4 * ε, abs=0)
    # (3 − i)/(1 + 2i) = (1 − 7i)/5
    assert (w / z).value() == pytest.approx(0.2 - 1.4j, rel=4 * ε, abs=0)
    assert (z / z).value() == 1 + 0j
    assert (z + w).value() == 4 + 1j
    assert (z - w).value() == -2 + 3j
    assert (w - z).value() == 2 - 3j
    assert (+z).value() == 1 + 2j
    assert (-z).value() == -1 - 2j
    assert (z * 2.0).value() == 2 + 4j
    assert (2 * z).value() == 2 + 4j
    assert (z / 2.0).value() == 0.5 + 1j
    assert (z * z.real()).value() == 1 + 2j

    assert z.real().value() == 1.0
    assert z.imag().value() == 2.0

    # Real × constant complex
    x = Real()
    x.set_value(2.0)
    assert (x * w).value() == 6 - 2j
    assert (w * x).value() == 6 - 2j
    assert (x + w).value() == 5 - 1j
    assert (w + x).value() == 5 - 1j
    assert (x - w).value() == -1 + 1j
    assert (w - x).value() == 1 - 1j
    assert (x / w).value() == pytest.approx(0.6 + 0.2j, rel=4 * ε, abs=0)
    assert (w / x).value() == 1.5 - 0.5j

    # Real × Complex
    assert (x + z).value() == 3 + 2j
    assert (z - x).value() == -1 + 2j

    # Python floats still give a Real
    assert isinstance(x * 2.0, Real)
    assert isinstance(x * np.float64(2.0), Real)

    # Compound assignment
    a = z + 0
    a += w
    assert a.value() == 4 + 1j
    a -= w
    assert a.value() == 1 + 2j
    a *= w
    assert a.value() == 5 + 5j
    a /= w
    assert a.value() == pytest.approx(1 + 2j, rel=4 * ε, abs=0)


def test_gradient() -> None:
    z = Complex()
    z.set_value(1 + 2j)
    w = 3 - 1j

    # Re((a + bi)(c + di)) = ac − bd
    f = autodiff.real(z * w)
    assert Gradient(f, z.real()).value()[0, 0] == 3.0
    assert Gradient(f, z.imag()).value()[0, 0] == 1.0

    def check_derivative(h: Complex, dh: complex) -> None:
        def derivative(part: Real, wrt: Real) -> float:
            return Gradient(part, wrt).value()[0, 0]

        # A holomorphic function f(a + bi) = u + vi satisfies the Cauchy-Riemann
        # equations f'(z) = ∂u/∂a + i ∂v/∂a = ∂v/∂b − i ∂u/∂b
        assert derivative(autodiff.real(h), z.real()) == pytest.approx(
            dh.real, rel=8 * ε, abs=0
        )
        assert derivative(autodiff.imag(h), z.real()) == pytest.approx(
            dh.imag, rel=8 * ε, abs=0
        )
        assert derivative(autodiff.real(h), z.imag()) == pytest.approx(
            -dh.imag, rel=8 * ε, abs=0
        )
        assert derivative(autodiff.imag(h), z.imag()) == pytest.approx(
            dh.real, rel=8 * ε, abs=0
        )

    z_value = z.value()
    check_derivative(autodiff.exp(z), cmath.exp(z_value))
    check_derivative(autodiff.sin(z), cmath.cos(z_value))
    check_derivative(autodiff.log(z), 1 / z_value)
    check_derivative(autodiff.pow(z, 3), 3 * z_value * z_value)

    # Integral powers are differentiable at zero
    z.set_value(0j)
    h = autodiff.pow(z, 2)
    assert h.value() == 0j
    assert Gradient(autodiff.real(h), z.real()).value()[0, 0] == 0.0
    assert Gradient(autodiff.imag(h), z.imag()).value()[0, 0] == 0.0


def test_math_functions() -> None:
    tolerance = 32 * ε

    # Includes a point on the negative real axis, the branch cut of log(),
    # sqrt(), and pow()
    for value in [1 + 2j, -0.5 + 1.5j, 0.5 - 0.25j, -2 + 0j]:
        z = Complex()
        z.set_value(value)
        w = 0.5 - 1j

        assert autodiff.abs(z).value() == pytest.approx(
            abs(value), rel=tolerance, abs=0
        )
        assert autodiff.acos(z).value() == pytest.approx(
            cmath.acos(value), rel=tolerance, abs=0
        )
        assert autodiff.arg(z).value() == pytest.approx(
            cmath.phase(value), rel=tolerance, abs=0
        )
        assert autodiff.asin(z).value() == pytest.approx(
            cmath.asin(value), rel=tolerance, abs=0
        )
        assert autodiff.atan(z).value() == pytest.approx(
            cmath.atan(value), rel=tolerance, abs=0
        )
        assert autodiff.conj(z).value() == value.conjugate()
        assert autodiff.cos(z).value() == pytest.approx(
            cmath.cos(value), rel=tolerance, abs=0
        )
        assert autodiff.cosh(z).value() == pytest.approx(
            cmath.cosh(value), rel=tolerance, abs=0
        )
        assert autodiff.exp(z).value() == pytest.approx(
            cmath.exp(value), rel=tolerance, abs=0
        )
        assert autodiff.imag(z).value() == value.imag
        assert autodiff.log(z).value() == pytest.approx(
            cmath.log(value), rel=tolerance, abs=0
        )
        assert autodiff.log10(z).value() == pytest.approx(
            cmath.log10(value), rel=tolerance, abs=0
        )
        assert autodiff.polar(
            autodiff.abs(z), autodiff.arg(z)
        ).value() == pytest.approx(value, rel=tolerance, abs=0)
        assert autodiff.pow(z, Complex(w)).value() == pytest.approx(
            value**w, rel=tolerance, abs=0
        )
        assert autodiff.pow(z, w).value() == pytest.approx(
            value**w, rel=tolerance, abs=0
        )
        assert autodiff.pow(z, 0.5).value() == pytest.approx(
            value**0.5, rel=tolerance, abs=0
        )
        assert autodiff.pow(z, 0).value() == 1 + 0j
        assert autodiff.pow(z, 3).value() == pytest.approx(
            value * value * value, rel=tolerance, abs=0
        )
        assert autodiff.pow(z, -2).value() == pytest.approx(
            1 / (value * value), rel=tolerance, abs=0
        )
        assert (z**3).value() == pytest.approx(
            value * value * value, rel=tolerance, abs=0
        )
        assert autodiff.pow(w, z).value() == pytest.approx(
            w**value, rel=tolerance, abs=0
        )
        assert autodiff.pow(2.0, z).value() == pytest.approx(
            (2 + 0j) ** value, rel=tolerance, abs=0
        )
        assert autodiff.real(z).value() == value.real
        assert autodiff.sin(z).value() == pytest.approx(
            cmath.sin(value), rel=tolerance, abs=0
        )
        assert autodiff.sinh(z).value() == pytest.approx(
            cmath.sinh(value), rel=tolerance, abs=0
        )
        assert autodiff.sqrt(z).value() == pytest.approx(
            cmath.sqrt(value), rel=tolerance, abs=0
        )
        assert autodiff.tan(z).value() == pytest.approx(
            cmath.tan(value), rel=tolerance, abs=0
        )
        assert autodiff.tanh(z).value() == pytest.approx(
            cmath.tanh(value), rel=tolerance, abs=0
        )

        # Python complex numbers give a Complex
        assert isinstance(autodiff.exp(value), Complex)
        assert autodiff.exp(value).value() == pytest.approx(
            cmath.exp(value), rel=tolerance, abs=0
        )

    # polar() of constant magnitude and angle
    r = Real()
    r.set_value(2.0)
    assert autodiff.polar(r, math.pi / 3).value() == pytest.approx(
        cmath.rect(2.0, math.pi / 3), rel=tolerance, abs=0
    )


def test_if_else() -> None:
    x = Real()
    z = Complex()
    z.set_value(1 + 2j)
    w = 3 - 1j

    eq = autodiff.if_else(x == 0.0, z, w)
    ineq = autodiff.if_else(x < 1.0, w, z)
    mixed = autodiff.if_else(x == 0.0, z, 5.0)

    x.set_value(0.0)
    assert eq.value() == z.value()
    assert ineq.value() == w
    assert mixed.value() == z.value()

    x.set_value(2.0)
    assert eq.value() == w
    assert ineq.value() == z.value()
    assert mixed.value() == 5 + 0j


def test_expression_type() -> None:
    z = Complex()
    w = 3 - 1j

    assert Complex(w).type() == ExpressionType.CONSTANT
    assert z.type() == ExpressionType.LINEAR
    assert (z * w).type() == ExpressionType.LINEAR
    assert (z / w).type() == ExpressionType.LINEAR
    assert (z + w).type() == ExpressionType.LINEAR
    assert autodiff.conj(z).type() == ExpressionType.LINEAR
    assert (z * z).type() == ExpressionType.QUADRATIC
    assert autodiff.pow(z, 2).type() == ExpressionType.QUADRATIC
    assert (w / z).type() == ExpressionType.NONLINEAR
    assert autodiff.exp(z).type() == ExpressionType.NONLINEAR
    assert autodiff.abs(z).type() == ExpressionType.NONLINEAR

    # Mixed parts take the higher-order type
    assert Complex(z.real(), Real(1.0)).type() == ExpressionType.LINEAR
    assert Complex(z.real(), z.imag() * z.imag()).type() == ExpressionType.QUADRATIC


def test_equality_constraint() -> None:
    args = [(1 + 1j, 1 + 1j), (1 + 1j, 1 + 2j), (2 + 1j, 1 + 1j)]

    # complex-Complex
    for lhs, rhs in args:
        assert bool(lhs == Complex(rhs)) == (lhs == rhs)

    # complex-Real
    for lhs, rhs in args:
        assert bool(lhs == Real(rhs.real)) == (lhs == rhs.real)

    # float-Complex
    for lhs, rhs in args:
        assert bool(lhs.real == Complex(rhs)) == (lhs.real == rhs)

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

    # Real-complex
    for lhs, rhs in args:
        assert bool(Real(lhs.real) == rhs) == (lhs.real == rhs)

    # Real-Complex
    for lhs, rhs in args:
        assert bool(Real(lhs.real) == Complex(rhs)) == (lhs.real == rhs)


def test_equality_constraint_concatenation() -> None:
    eq1 = Complex(1 + 1j) == Complex(1 + 1j)
    eq2 = Complex(1 + 1j) == Complex(1 + 2j)
    eqs = EqualityConstraints([eq1, eq2])

    assert bool(eq1)
    assert not bool(eq2)
    assert not bool(eqs)


def test_numpy_array_operators() -> None:
    z = Complex(1 + 2j)

    # Real and complex arrays
    arrays: list[NDArray[np.float64] | NDArray[np.complex128]] = [
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([[1j, 2.0], [3.0, 4j]]),
    ]
    for A in arrays:
        for result, expected in [
            (z * A, (1 + 2j) * A),
            (A * z, A * (1 + 2j)),
            (A / z, A / (1 + 2j)),
        ]:
            assert isinstance(result, ComplexMatrix)
            assert result.value() == pytest.approx(expected, rel=4 * ε, abs=0)


def test_numpy_scalar_operators() -> None:
    check_numpy_scalar_arithmetic(Complex(1 + 2j))


def test_numpy_ufuncs() -> None:
    # NumPy's stubs don't accept Sleipnir types as array-likes
    z: Any = Complex(1 + 2j)

    assert np.conj(z).value() == autodiff.conj(z).value()
    assert np.abs(z).value() == autodiff.abs(z).value()
    assert np.negative(z).value() == (-z).value()
    assert np.sin(z).value() == autodiff.sin(z).value()
    assert np.arctan(z).value() == autodiff.atan(z).value()
    assert np.power(z, 2).value() == (z**2).value()

    # Ufuncs without an equivalent and keyword arguments like out raise
    for unsupported in [
        lambda: np.cbrt(z),
        lambda: np.multiply(z, 2j, out=np.ones(1, dtype=complex)),
    ]:
        with pytest.raises(TypeError):
            unsupported()
