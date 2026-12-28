import numpy as np
import pytest
from attitude_util import (
    attitude_dynamics,
    attitude_simulate,
    ω_tumbling,
)
from sleipnir.autodiff import ExpressionType, RealMatrix, Rotation3
from sleipnir.optimization import ExitStatus, Problem, rk4
from tolerance import solution_tolerance


def test_attitude_kinematics_problem() -> None:
    # Rotate from the identity to a target in N steps with the least angular
    # velocity effort, which is a constant angular velocity
    N = 10
    dt = 0.1  # s
    rvec = np.array([[0.5], [2.0], [-1.0]])

    problem = Problem()

    R = [problem.rotation3_decision_variable() for _ in range(N + 1)]
    U = problem.real_decision_variable(3, N)

    # Initial and final states
    problem.subject_to(R[0] == Rotation3(1.0, 0.0, 0.0, 0.0))
    problem.subject_to(R[N] == Rotation3(rvec))

    # Dynamics
    for k in range(N):
        problem.subject_to(R[k + 1] == R[k] * Rotation3(U[:, k : k + 1] * dt))

    problem.minimize(U.squared_norm())

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.inequality_constraint_type() == ExpressionType.NONE

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify solution
    for k in range(N):
        assert U[:, k : k + 1].value() == pytest.approx(
            rvec / (N * dt), abs=solution_tolerance(10)
        )


def test_tumbling_rigid_body_problem() -> None:
    N = 50
    dt = 0.02  # s

    x_initial = (Rotation3(1.0, 0.0, 0.0, 0.0), RealMatrix(ω_tumbling))

    problem = Problem()

    x = [
        (problem.rotation3_decision_variable(), problem.real_decision_variable(3))
        for _ in range(N + 1)
    ]
    U = problem.real_decision_variable(3, N)

    # Initial state
    problem.subject_to(x[0][0] == x_initial[0])
    problem.subject_to(x[0][1] == x_initial[1])

    # Dynamics
    for k in range(N):
        R, ω = rk4(attitude_dynamics, x[k], RealMatrix(U[:, k : k + 1]), dt)
        problem.subject_to(x[k + 1][0] == R)
        problem.subject_to(x[k + 1][1] == ω)

    # Minimize torque effort. The optimal torque is zero because the final state
    # is free
    problem.minimize(U.squared_norm())

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.inequality_constraint_type() == ExpressionType.NONE

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify initial state
    assert x[0][0].to_matrix().value() == pytest.approx(
        x_initial[0].to_matrix().value(), abs=solution_tolerance(2)
    )
    assert x[0][1].value() == pytest.approx(
        x_initial[1].value(), abs=solution_tolerance(1)
    )

    # Verify solution
    for k in range(N):
        τ = U[:, k : k + 1].value()
        assert τ == pytest.approx(np.zeros((3, 1)), abs=solution_tolerance(10))

        # Dynamics constraints
        expected_R, expected_ω = attitude_simulate(x[k], τ, dt)
        assert x[k + 1][0].to_matrix().value() == pytest.approx(
            expected_R.to_matrix().value(), abs=1e-4
        )
        assert x[k + 1][1].value() == pytest.approx(expected_ω.value(), abs=1e-4)
