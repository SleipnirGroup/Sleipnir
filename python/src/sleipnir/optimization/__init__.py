import concurrent.futures
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from .._sleipnir.autodiff import ManifoldPoint, Real, RealMatrix, RealSubmatrix
from .._sleipnir.optimization import *


def covariance(
    problem: Problem,
    estimate: Real | RealMatrix | RealSubmatrix | ManifoldPoint,
    measurements: Real | RealMatrix | RealSubmatrix | ManifoldPoint,
    Σ: npt.NDArray[np.float64] | RealMatrix,
) -> npt.NDArray[np.float64] | None:
    """
    Returns an estimate's covariance at the last solve's solution.

    Call this after solve() and before changing the problem or its parameters'
    values.

    The covariance is SΣSᵀ, where S is Problem.sensitivity() of the estimate to
    the measurements. It's exact to first order in the measurement noise.

    Args:
        problem: The problem.
        estimate: The estimate, which is an expression of the decision variables
            and parameters. A manifold point's covariance is over its
            ManifoldPoint.tangent_displacement().
        measurements: The measurements, which are parameters.
        Σ: The measurements' noise covariance matrix. A manifold point's
            covariance is over its ManifoldPoint.tangent_variables().

    Returns:
        The covariance, or None if Problem.sensitivity() returns None.

    Precondition:
        Σ is square with one row per measurement coordinate.
    """
    if isinstance(Σ, RealMatrix):
        Σ = Σ.value()
    assert Σ.shape[0] == Σ.shape[1], "Σ must be square"

    S = problem.sensitivity(estimate, measurements)
    if S is None:
        return None
    assert S.shape[1] == Σ.shape[0], "Σ must have one row per measurement coordinate"

    return S @ Σ @ S.T


def multistart[T](
    solve: Callable[[T], tuple[ExitStatus, float, T]],
    initial_guesses: Sequence[T],
) -> tuple[ExitStatus, float, T]:
    """
    Solves an optimization problem from different starting points in parallel,
    then returns the solution with the lowest cost.

    Each solve is performed on a separate thread. Solutions from successful
    solves are always preferred over solutions from unsuccessful solves, and
    cost (lower is better) is the tiebreaker between successful solves.

    Args:
        solve: A user-provided function that takes a decision variable initial
            guess and returns a MultistartResult.
        initial_guesses: A list of decision variable initial guesses to try.

    Precondition:
        initial_guesses is non-empty.
    """
    assert initial_guesses, "initial_guesses must be non-empty"

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(initial_guesses)
    ) as executor:
        futures = [
            executor.submit(solve, initial_guess) for initial_guess in initial_guesses
        ]
        results = [
            future.result() for future in concurrent.futures.as_completed(futures)
        ]

    # Prioritize successful solve, otherwise prioritize solution with lower cost
    return min(results, key=lambda result: (result[0] != ExitStatus.SUCCESS, result[1]))
