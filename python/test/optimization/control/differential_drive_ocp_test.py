import numpy as np
import pytest
from differential_drive_util import (
    differential_drive_dynamics,
    differential_drive_simulate,
)
from sleipnir.autodiff import ExpressionType, Pose2, RealMatrix
from sleipnir.optimization import (
    OCP,
    DynamicsType,
    ExitStatus,
    TimestepMethod,
    TranscriptionMethod,
)
from tolerance import solution_tolerance


@pytest.mark.parametrize(
    "test_name, transcription_method",
    [
        (
            "OCP Differential drive direct transcription",
            TranscriptionMethod.DIRECT_TRANSCRIPTION,
        ),
        (
            "OCP Differential drive Hermite-Simpson collocation",
            TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION,
        ),
        (
            "OCP Differential drive Radau collocation",
            TranscriptionMethod.RADAU_COLLOCATION,
        ),
    ],
)
def test_differential_drive_ocp(
    test_name: str, transcription_method: TranscriptionMethod
) -> None:
    N = 50

    min_timestep = 0.05  # s
    u_min = np.array([[-12.0], [-12.0]])
    u_max = np.array([[12.0], [12.0]])

    at_rest = RealMatrix(np.zeros((2, 1)))
    x_initial = (Pose2(np.array([[0.0], [0.0]]), 0.0), at_rest)
    x_final = (Pose2(np.array([[1.0], [1.0]]), 0.0), at_rest)

    problem = OCP(
        lambda problem: (
            problem.pose2_decision_variable(),
            problem.real_decision_variable(2),
        ),
        2,
        min_timestep,
        N,
        differential_drive_dynamics,
        DynamicsType.EXPLICIT_ODE,
        TimestepMethod.VARIABLE_SINGLE,
        transcription_method,
    )

    X = problem.X()
    U = problem.U()

    # Seed the min time formulation with lerp between waypoints
    for k in range(N + 1):
        X[k][0].translation().set_value(np.full((2, 1), k / (N + 1)))

    problem.constrain_initial_state(x_initial)
    problem.constrain_final_state(x_final)

    problem.set_lower_input_bound(u_min)
    problem.set_upper_input_bound(u_max)

    problem.set_min_timestep(min_timestep)
    problem.set_max_timestep(3.0)

    # Set up cost
    problem.minimize(problem.dt() @ np.ones((N + 1, 1)))

    assert problem.cost_function_type() == ExpressionType.LINEAR
    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.inequality_constraint_type() == ExpressionType.LINEAR

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify initial and final states
    assert X[0][0].to_matrix().value() == pytest.approx(
        x_initial[0].to_matrix().value(), abs=solution_tolerance(2)
    )
    assert X[0][1].value() == pytest.approx(
        x_initial[1].value(), abs=solution_tolerance(1)
    )
    assert X[N][0].to_matrix().value() == pytest.approx(
        x_final[0].to_matrix().value(), abs=solution_tolerance(2)
    )
    assert X[N][1].value() == pytest.approx(
        x_final[1].value(), abs=solution_tolerance(1)
    )

    # Verify solution
    for k in range(N):
        # Input constraints
        u_k = U[k].value()
        assert np.all(u_k >= u_min)
        assert np.all(u_k <= u_max)

        # Dynamics constraints
        #
        # Hermite-Simpson collocation interpolates linearly between inputs.
        # The other transcription methods hold them constant. The tolerances
        # allow for each method's integration error.
        if transcription_method == TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION:
            u_end = U[k + 1].value()
            tolerance = 5e-4
        else:
            u_end = u_k
            tolerance = 5e-3
        expected_pose, expected_velocity = differential_drive_simulate(
            X[k], u_k, u_end, problem.dt().value(0, k)
        )
        assert X[k + 1][0].to_matrix().value() == pytest.approx(
            expected_pose.to_matrix().value(), abs=tolerance
        )
        assert X[k + 1][1].value() == pytest.approx(
            expected_velocity.value(), abs=tolerance
        )

    # Log states for offline viewing
    with open(f"{test_name} states.csv", "w") as f:
        f.write(
            "Time (s),X position (m),Y position (m),Heading (rad),Left velocity (m/s),Right velocity (m/s)\n"
        )

        time = 0.0
        for k in range(N + 1):
            pose, velocity = X[k]
            f.write(
                f"{time},{pose.translation().value(0)},{pose.translation().value(1)},{pose.rotation().value()},{velocity.value(0)},{velocity.value(1)}\n"
            )

            time += problem.dt().value(0, k)

    # Log inputs for offline viewing
    with open(f"{test_name} inputs.csv", "w") as f:
        f.write("Time (s),Left voltage (V),Right voltage (V)\n")

        time = 0.0
        for k in range(N + 1):
            if k < N:
                f.write(f"{time},{U[k].value(0)},{U[k].value(1)}\n")
            else:
                f.write(f"{time},0.0,0.0\n")

            time += problem.dt().value(0, k)
