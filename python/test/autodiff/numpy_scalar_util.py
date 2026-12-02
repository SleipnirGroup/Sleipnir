import operator
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np


def check_numpy_scalar_arithmetic(operand: object) -> None:
    """
    Checks that NumPy scalars give the same results as the equivalent Python
    scalars on either side of each arithmetic operator, so complex NumPy
    scalars keep their imaginary part.

    Args:
        operand: The non-scalar operand.
    """
    scalars: list[np.generic | np.ndarray] = [
        np.float64(2.0),
        np.float32(2.0),
        np.int64(2),
        np.complex128(2 + 1j),
        np.complex64(2 + 1j),
        np.array(2.0),
        np.array(2 + 1j),
    ]
    ops = [operator.add, operator.sub, operator.mul, operator.truediv]

    def evaluate(
        op: Callable[[object, object], Any], lhs: object, rhs: object
    ) -> tuple[type, Any]:
        """
        Returns the result's type and value, or the exception's type if the
        operator raises.
        """
        try:
            result = op(lhs, rhs)
        except (TypeError, ValueError) as e:
            return type(e), None
        return type(result), result.value()

    for a in scalars:
        for op in ops:
            for lhs, rhs, python_lhs, python_rhs in [
                (a, operand, a.item(), operand),
                (operand, a, operand, a.item()),
            ]:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result_type, value = evaluate(op, lhs, rhs)
                assert not caught, f"{op.__name__}({lhs!r}, {rhs!r}) warned"

                expected_type, expected_value = evaluate(op, python_lhs, python_rhs)
                assert result_type is expected_type, f"{op.__name__}({lhs!r}, {rhs!r})"
                assert np.array_equal(value, expected_value), (
                    f"{op.__name__}({lhs!r}, {rhs!r})"
                )
