import numpy as np
import pytest
from sleipnir.autodiff import ExpressionType, Real, RealMatrix, Twist2, block
from sleipnir.optimization import OCP, ExitStatus, TimestepMethod, TranscriptionMethod
from tolerance import solution_tolerance


@pytest.mark.parametrize(
    "transcription_method",
    [
        TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION,
        TranscriptionMethod.RADAU_COLLOCATION,
    ],
)
def test_double_integrator_ocp_with_vector_state(
    transcription_method: TranscriptionMethod,
) -> None:
    N = 10
    dt = 0.1

    x_initial = np.zeros((6, 1))
    x_final = np.array([[1.0], [-2.0], [0.5], [0.0], [0.0], [0.0]])

    def dynamics(x: RealMatrix, u: RealMatrix) -> RealMatrix:
        return block([[x[3:, :]], [u]])

    problem = OCP(
        6,
        3,
        dt,
        N,
        dynamics,
        transcription_method=transcription_method,
    )
    problem.constrain_initial_state(x_initial)
    problem.constrain_final_state(x_final)

    X = problem.X()
    U = problem.U()

    # Minimize sum squared inputs
    J = Real(0.0)
    for u in U:
        J += u.squared_norm()
    problem.minimize(J)

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.LINEAR
    assert problem.inequality_constraint_type() == ExpressionType.NONE

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify initial state
    assert X[0].value(0) == pytest.approx(x_initial[0, 0], abs=solution_tolerance(1))
    assert X[0].value(1) == pytest.approx(x_initial[1, 0], abs=solution_tolerance(1))
    assert X[0].value(2) == pytest.approx(x_initial[2, 0], abs=solution_tolerance(1))
    assert X[0].value(3) == pytest.approx(x_initial[3, 0], abs=solution_tolerance(1))
    assert X[0].value(4) == pytest.approx(x_initial[4, 0], abs=solution_tolerance(1))
    assert X[0].value(5) == pytest.approx(x_initial[5, 0], abs=solution_tolerance(1))

    # Verify solution
    for k in range(N):
        # Dynamics constraints
        #
        # Over each timestep, the input is linear for Hermite-Simpson collocation
        # and constant for Radau collocation. The position is at most cubic, so
        # collocation is exact.
        x_k = X[k].value()
        p = x_k[:3, :]
        v = x_k[3:, :]
        u_begin = U[k].value()
        if transcription_method == TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION:
            u_end = U[k + 1].value()
        else:
            u_end = u_begin

        expected_x_k1 = np.vstack(
            [
                p + dt * v + dt**2 / 6.0 * (2.0 * u_begin + u_end),
                v + dt / 2.0 * (u_begin + u_end),
            ]
        )
        actual_x_k1 = X[k + 1].value()
        for row in range(actual_x_k1.shape[0]):
            assert actual_x_k1[row, 0] == pytest.approx(
                expected_x_k1[row, 0], abs=solution_tolerance(1)
            )

    # Verify final state
    assert X[N].value(0) == pytest.approx(x_final[0, 0], abs=solution_tolerance(1))
    assert X[N].value(1) == pytest.approx(x_final[1, 0], abs=solution_tolerance(1))
    assert X[N].value(2) == pytest.approx(x_final[2, 0], abs=solution_tolerance(1))
    assert X[N].value(3) == pytest.approx(x_final[3, 0], abs=solution_tolerance(1))
    assert X[N].value(4) == pytest.approx(x_final[4, 0], abs=solution_tolerance(1))
    assert X[N].value(5) == pytest.approx(x_final[5, 0], abs=solution_tolerance(1))


@pytest.mark.parametrize(
    "transcription_method",
    [
        TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION,
        TranscriptionMethod.RADAU_COLLOCATION,
    ],
)
def test_double_integrator_ocp_with_tuple_state(
    transcription_method: TranscriptionMethod,
) -> None:
    N = 10
    dt = 0.1

    x_initial = np.zeros((6, 1))
    x_final = np.array([[1.0], [-2.0], [0.5], [0.0], [0.0], [0.0]])

    # Position, heading, and velocity
    State = tuple[RealMatrix, Real, Twist2]

    def dynamics(x: State, u: RealMatrix) -> State:
        v = x[2]
        return v.linear(), v.angular(), Twist2(RealMatrix(u[:2, :]), u[2])

    problem = OCP(
        lambda problem: (
            problem.real_decision_variable(2),
            problem.real_decision_variable(),
            Twist2(problem.real_decision_variable(2), problem.real_decision_variable()),
        ),
        3,
        dt,
        N,
        dynamics,
        transcription_method=transcription_method,
    )
    problem.constrain_initial_state(
        (
            RealMatrix(x_initial[:2, :]),
            Real(x_initial[2, 0]),
            Twist2(RealMatrix(x_initial[3:5, :]), Real(x_initial[5, 0])),
        )
    )
    problem.constrain_final_state(
        (
            RealMatrix(x_final[:2, :]),
            Real(x_final[2, 0]),
            Twist2(RealMatrix(x_final[3:5, :]), Real(x_final[5, 0])),
        )
    )

    X = problem.X()
    U = problem.U()

    # Minimize sum squared inputs
    J = Real(0.0)
    for u in U:
        J += u.squared_norm()
    problem.minimize(J)

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.LINEAR
    assert problem.inequality_constraint_type() == ExpressionType.NONE

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify initial state
    assert X[0][0].value(0) == pytest.approx(x_initial[0, 0], abs=solution_tolerance(1))
    assert X[0][0].value(1) == pytest.approx(x_initial[1, 0], abs=solution_tolerance(1))
    assert X[0][1].value() == pytest.approx(x_initial[2, 0], abs=solution_tolerance(1))
    assert X[0][2].linear().value(0) == pytest.approx(
        x_initial[3, 0], abs=solution_tolerance(1)
    )
    assert X[0][2].linear().value(1) == pytest.approx(
        x_initial[4, 0], abs=solution_tolerance(1)
    )
    assert X[0][2].angular().value() == pytest.approx(
        x_initial[5, 0], abs=solution_tolerance(1)
    )

    # Verify solution
    for k in range(N):
        # Dynamics constraints
        #
        # Over each timestep, the input is linear for Hermite-Simpson collocation
        # and constant for Radau collocation. The position is at most cubic, so
        # collocation is exact.
        x_k = np.vstack(
            [
                X[k][0].value(),
                X[k][1].value(),
                X[k][2].linear().value(),
                X[k][2].angular().value(),
            ]
        )
        p = x_k[:3, :]
        v = x_k[3:, :]
        u_begin = U[k].value()
        if transcription_method == TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION:
            u_end = U[k + 1].value()
        else:
            u_end = u_begin

        expected_x_k1 = np.vstack(
            [
                p + dt * v + dt**2 / 6.0 * (2.0 * u_begin + u_end),
                v + dt / 2.0 * (u_begin + u_end),
            ]
        )
        actual_x_k1 = np.vstack(
            [
                X[k + 1][0].value(),
                X[k + 1][1].value(),
                X[k + 1][2].linear().value(),
                X[k + 1][2].angular().value(),
            ]
        )
        for row in range(actual_x_k1.shape[0]):
            assert actual_x_k1[row, 0] == pytest.approx(
                expected_x_k1[row, 0], abs=solution_tolerance(1)
            )

    # Verify final state
    assert X[N][0].value(0) == pytest.approx(x_final[0, 0], abs=solution_tolerance(1))
    assert X[N][0].value(1) == pytest.approx(x_final[1, 0], abs=solution_tolerance(1))
    assert X[N][1].value() == pytest.approx(x_final[2, 0], abs=solution_tolerance(1))
    assert X[N][2].linear().value(0) == pytest.approx(
        x_final[3, 0], abs=solution_tolerance(1)
    )
    assert X[N][2].linear().value(1) == pytest.approx(
        x_final[4, 0], abs=solution_tolerance(1)
    )
    assert X[N][2].angular().value() == pytest.approx(
        x_final[5, 0], abs=solution_tolerance(1)
    )


# Hermite-Simpson collocation is omitted because its linear inputs allow local
# minima
@pytest.mark.parametrize(
    "transcription_method",
    [
        TranscriptionMethod.DIRECT_TRANSCRIPTION,
        TranscriptionMethod.RADAU_COLLOCATION,
        TranscriptionMethod.SINGLE_SHOOTING,
    ],
)
def test_double_integrator_ocp_with_variable_timestep(
    transcription_method: TranscriptionMethod,
) -> None:
    N = 3
    velocity = 2.0  # m/s

    # Unevenly spaced, so each timestep has a different duration
    waypoints = [0.0, 1.0, 4.0, 6.0]  # m

    def dynamics(x: RealMatrix, u: RealMatrix) -> RealMatrix:
        return RealMatrix([[x[1]], [u[0]]])

    problem = OCP(
        2,
        1,
        1.0,
        N,
        dynamics,
        timestep_method=TimestepMethod.VARIABLE,
        transcription_method=transcription_method,
    )

    X = problem.X()
    U = problem.U()

    # Initial guess
    if transcription_method != TranscriptionMethod.SINGLE_SHOOTING:
        for k in range(N + 1):
            X[k][0].set_value(waypoints[k])
            X[k][1].set_value(velocity)

    # Pass through one waypoint per timestep at a constant velocity
    problem.constrain_initial_state(np.array([[waypoints[0]], [velocity]]))
    for k in range(1, N + 1):
        problem.subject_to(X[k] == np.array([[waypoints[k]], [velocity]]))

    problem.set_min_timestep(0.1)
    problem.set_max_timestep(5.0)

    # Minimize sum squared inputs. The optimal input is zero because the velocity
    # is constant.
    J = Real(0.0)
    for u in U:
        J += u.squared_norm()
    problem.minimize(J)

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.inequality_constraint_type() == ExpressionType.LINEAR

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify solution
    for k in range(N + 1):
        assert X[k].value(0) == pytest.approx(waypoints[k], abs=solution_tolerance(1))
        assert X[k].value(1) == pytest.approx(velocity, abs=solution_tolerance(1))
        assert U[k].value(0) == pytest.approx(0.0, abs=solution_tolerance(1))
    for k in range(N):
        assert problem.dt().value(0, k) == pytest.approx(
            (waypoints[k + 1] - waypoints[k]) / velocity, abs=solution_tolerance(1)
        )
