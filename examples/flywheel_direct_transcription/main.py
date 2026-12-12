#!/usr/bin/env python

import math
import sys

import numpy as np
from sleipnir.optimization import ExitStatus, Problem, bounds


def main() -> None:
    T = 5.0  # s
    dt = 0.005  # s
    N = int(T / dt)

    # Flywheel model:
    # States: [velocity]
    # Inputs: [voltage]
    A = math.exp(-dt)
    B = 1.0 - math.exp(-dt)

    problem = Problem()
    X = problem.real_decision_variable(1, N + 1)
    U = problem.real_decision_variable(1, N)

    # Dynamics constraint
    for k in range(N):
        problem.subject_to(
            X[:, k + 1 : k + 2] == A * X[:, k : k + 1] + B * U[:, k : k + 1]
        )

    # State and input constraints
    problem.subject_to(X[0, 0] == 0.0)
    problem.subject_to(bounds(-12, U, 12))

    # Cost function - minimize error
    r = np.array([[10.0]])
    problem.minimize(
        sum((r - X[:, k : k + 1]).T @ (r - X[:, k : k + 1]) for k in range(N + 1))
    )

    if problem.solve() != ExitStatus.SUCCESS:
        sys.exit(1)

    # The first state
    print(f"x₀ = {X.value(0, 0)}")

    # The first input
    print(f"u₀ = {U.value(0, 0)}")


if __name__ == "__main__":
    main()
