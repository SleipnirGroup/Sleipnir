import numpy as np
import pytest
from quadrotor_util import (
    hover_thrust,
    quadrotor_dynamics,
    quadrotor_simulate,
)
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import ExpressionType, Pose3, Real, RealMatrix, Twist3
from sleipnir.optimization import ExitStatus, Problem, bounds, rk4
from tolerance import solution_tolerance


def test_quadrotor_problem() -> None:
    N = 80
    dt = 0.025  # s
    u_max = 3.0  # N

    at_rest = Twist3(np.zeros((3, 1)), np.zeros((3, 1)))

    # Recover from being nearly upside down and move to a new position and
    # heading
    p_initial = np.array([[0.0], [0.0], [0.0]])
    q_initial = Rotation.from_rotvec([2.5, 0.0, 0.0])
    p_final = np.array([[1.0], [1.0], [1.0]])
    q_final = Rotation.from_rotvec([0.0, 0.0, 1.5])

    problem = Problem()

    x = [
        (
            problem.pose3_decision_variable(),
            Twist3(
                problem.real_decision_variable(3), problem.real_decision_variable(3)
            ),
        )
        for _ in range(N + 1)
    ]

    # Interpolate between the initial and final poses
    q_delta = (q_initial.inv() * q_final).as_rotvec()
    for k in range(N + 1):
        pose = x[k][0]
        t = k / N
        pose.translation().set_value(p_initial + t * (p_final - p_initial))
        q = q_initial * Rotation.from_rotvec(t * q_delta)
        pose.rotation().set_value(*q.as_quat(scalar_first=True))
    U = problem.real_decision_variable(4, N)
    U.set_value(np.full((4, N), hover_thrust))

    # Initial and final states
    x_initial = (Pose3(p_initial, q_initial.as_quat(scalar_first=True)), at_rest)
    x_final = (Pose3(p_final, q_final.as_quat(scalar_first=True)), at_rest)
    problem.subject_to(x[0][0] == x_initial[0])
    problem.subject_to(x[0][1] == x_initial[1])
    problem.subject_to(x[N][0] == x_final[0])
    problem.subject_to(x[N][1] == x_final[1])

    # Dynamics
    for k in range(N):
        pose, velocity = rk4(quadrotor_dynamics, x[k], RealMatrix(U[:, k : k + 1]), dt)
        problem.subject_to(x[k + 1][0] == pose)
        problem.subject_to(x[k + 1][1] == velocity)

    # Rotor limits
    problem.subject_to(bounds(0.0, U, u_max))

    # Minimize thrust effort relative to hovering
    cost = Real(0.0)
    for k in range(N):
        for row in range(4):
            cost += (U[row, k] - hover_thrust) ** 2
    problem.minimize(cost)

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.inequality_constraint_type() == ExpressionType.LINEAR

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify initial and final states
    assert x[0][0].to_matrix().value() == pytest.approx(
        x_initial[0].to_matrix().value(), abs=solution_tolerance(2)
    )
    assert x[0][1].linear().value() == pytest.approx(
        x_initial[1].linear().value(), abs=solution_tolerance(1)
    )
    assert x[0][1].angular().value() == pytest.approx(
        x_initial[1].angular().value(), abs=solution_tolerance(1)
    )
    assert x[N][0].to_matrix().value() == pytest.approx(
        x_final[0].to_matrix().value(), abs=solution_tolerance(2)
    )
    assert x[N][1].linear().value() == pytest.approx(
        x_final[1].linear().value(), abs=solution_tolerance(1)
    )
    assert x[N][1].angular().value() == pytest.approx(
        x_final[1].angular().value(), abs=solution_tolerance(1)
    )

    # Verify solution
    for k in range(N):
        # Input constraints
        u = U[:, k : k + 1].value()
        assert np.all(u >= 0.0)
        assert np.all(u <= u_max)

        # Dynamics constraints
        expected_pose, expected_velocity = quadrotor_simulate(x[k], u, u, dt)
        assert x[k + 1][0].to_matrix().value() == pytest.approx(
            expected_pose.to_matrix().value(), abs=1e-4
        )
        assert x[k + 1][1].linear().value() == pytest.approx(
            expected_velocity.linear().value(), abs=1e-4
        )
        assert x[k + 1][1].angular().value() == pytest.approx(
            expected_velocity.angular().value(), abs=1e-4
        )
