import numpy as np
import pytest
from quadrotor_util import (
    hover_thrust,
    quadrotor_dynamics,
    quadrotor_simulate,
)
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import ExpressionType, Pose3, Real, Twist3
from sleipnir.optimization import OCP, ExitStatus, TranscriptionMethod
from tolerance import solution_tolerance


@pytest.mark.parametrize(
    "transcription_method",
    [
        TranscriptionMethod.DIRECT_TRANSCRIPTION,
        TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION,
        TranscriptionMethod.RADAU_COLLOCATION,
    ],
)
def test_quadrotor_ocp(transcription_method: TranscriptionMethod) -> None:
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

    problem = OCP(
        lambda problem: (
            problem.pose3_decision_variable(),
            Twist3(
                problem.real_decision_variable(3), problem.real_decision_variable(3)
            ),
        ),
        4,
        dt,
        N,
        quadrotor_dynamics,
        transcription_method=transcription_method,
    )

    X = problem.X()
    U = problem.U()

    # Interpolate between the initial and final poses
    q_delta = (q_initial.inv() * q_final).as_rotvec()
    for k in range(N + 1):
        pose = X[k][0]
        t = k / N
        pose.translation().set_value(p_initial + t * (p_final - p_initial))
        q = q_initial * Rotation.from_rotvec(t * q_delta)
        pose.rotation().set_value(*q.as_quat(scalar_first=True))
    for u in U:
        u.set_value(np.full((4, 1), hover_thrust))

    x_initial = (Pose3(p_initial, q_initial.as_quat(scalar_first=True)), at_rest)
    x_final = (Pose3(p_final, q_final.as_quat(scalar_first=True)), at_rest)
    problem.constrain_initial_state(x_initial)
    problem.constrain_final_state(x_final)

    problem.set_lower_input_bound(0.0)
    problem.set_upper_input_bound(u_max)

    # Minimize thrust effort relative to hovering
    cost = Real(0.0)
    for u in U:
        for thrust in u:
            cost += (thrust - hover_thrust) ** 2
    problem.minimize(cost)

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.inequality_constraint_type() == ExpressionType.LINEAR

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify initial and final states
    assert X[0][0].to_matrix().value() == pytest.approx(
        x_initial[0].to_matrix().value(), abs=solution_tolerance(2)
    )
    assert X[0][1].linear().value() == pytest.approx(
        x_initial[1].linear().value(), abs=solution_tolerance(1)
    )
    assert X[0][1].angular().value() == pytest.approx(
        x_initial[1].angular().value(), abs=solution_tolerance(1)
    )
    assert X[N][0].to_matrix().value() == pytest.approx(
        x_final[0].to_matrix().value(), abs=solution_tolerance(2)
    )
    assert X[N][1].linear().value() == pytest.approx(
        x_final[1].linear().value(), abs=solution_tolerance(1)
    )
    assert X[N][1].angular().value() == pytest.approx(
        x_final[1].angular().value(), abs=solution_tolerance(1)
    )

    # Verify solution
    for k in range(N):
        # Input constraints
        u_k = U[k].value()
        assert np.all(u_k >= 0.0)
        assert np.all(u_k <= u_max)

        # Dynamics constraints
        #
        # Hermite-Simpson collocation interpolates linearly between inputs.
        # The other transcription methods hold them constant.
        if transcription_method == TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION:
            u_end = U[k + 1].value()
        else:
            u_end = u_k
        expected_pose, expected_velocity = quadrotor_simulate(X[k], u_k, u_end, dt)
        assert X[k + 1][0].to_matrix().value() == pytest.approx(
            expected_pose.to_matrix().value(), abs=1e-4
        )
        assert X[k + 1][1].linear().value() == pytest.approx(
            expected_velocity.linear().value(), abs=1e-4
        )
        assert X[k + 1][1].angular().value() == pytest.approx(
            expected_velocity.angular().value(), abs=1e-4
        )
