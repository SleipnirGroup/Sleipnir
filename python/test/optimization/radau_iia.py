import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from sleipnir.autodiff import Jacobian, RealMatrix, RealSubmatrix


def radau_iia(
    f: Callable[[RealMatrix | RealSubmatrix, RealMatrix | RealSubmatrix], RealMatrix],
    x: npt.NDArray[np.float64],
    u: npt.NDArray[np.float64],
    dt: float,
) -> npt.NDArray[np.float64]:
    """
    Performs three-stage Radau IIA integration of dx/dt = f(x, u) for dt.

    Args:
        f: The function to integrate. It must take two arguments x and u.
        x: The initial value of x.
        u: The value u held constant over the integration period.
        dt: The time over which to integrate.
    """
    h = dt
    s6 = math.sqrt(6.0)

    # Butcher tableau coefficients from
    # https://en.wikipedia.org/wiki/List_of_Runge–Kutta_methods#Radau_IIA_methods
    A = np.array(
        [
            [
                (88.0 - 7.0 * s6) / 360.0,
                (296.0 - 169.0 * s6) / 1800.0,
                (-2.0 + 3.0 * s6) / 225.0,
            ],
            [
                (296.0 + 169.0 * s6) / 1800.0,
                (88.0 + 7.0 * s6) / 360.0,
                (-2.0 - 3.0 * s6) / 225.0,
            ],
            [(16.0 - s6) / 36.0, (16.0 + s6) / 36.0, 1.0 / 9.0],
        ]
    )
    n = x.shape[0]

    # Solve the stage equations Yᵢ = x + h Σⱼ aᵢⱼ f(Yⱼ) with Newton's method
    Y = RealMatrix(3 * n)
    Y.set_value(np.tile(x, (3, 1)))

    r = RealMatrix(3 * n)
    for i in range(3):
        r_i = Y[n * i : n * (i + 1), :] - x
        for j in range(3):
            r_i -= h * A[i, j] * f(Y[n * j : n * (j + 1), :], RealMatrix(u))
        r[n * i : n * (i + 1), :] = r_i

    J = Jacobian(r, Y)

    for _ in range(50):
        r_value = r.value()
        if np.max(np.abs(r_value)) < 100.0 * np.finfo(np.float64).eps:
            break

        Y.set_value(Y.value() - np.linalg.solve(J.value().todense(), r_value))

    return Y[2 * n : 3 * n, :].value()
