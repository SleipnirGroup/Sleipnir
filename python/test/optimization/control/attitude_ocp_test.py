import math
from collections.abc import Callable

import numpy as np
import pytest
from attitude_util import (
    attitude_dynamics,
    attitude_simulate,
    ω_tumbling,
)
from sleipnir.autodiff import ExpressionType, Real, RealMatrix, Rotation3
from sleipnir.optimization import (
    OCP,
    DynamicsType,
    ExitStatus,
    Problem,
    TimestepMethod,
    TranscriptionMethod,
)
from tolerance import solution_tolerance


def attitude_kinematics_test(
    dynamics: Callable[..., RealMatrix | Rotation3],
    dynamics_type: DynamicsType,
    transcription_method: TranscriptionMethod,
) -> None:
    # Rotate from the identity to a target in N steps with the least angular
    # velocity effort, which is a constant angular velocity
    N = 10
    dt = 0.1
    rvec = np.array([[0.5], [2.0], [-1.0]])

    problem = OCP(
        lambda problem: problem.rotation3_decision_variable(),
        3,
        dt,
        N,
        dynamics,
        dynamics_type,
        TimestepMethod.FIXED,
        transcription_method,
    )
    problem.constrain_initial_state(Rotation3(1.0, 0.0, 0.0, 0.0))
    problem.constrain_final_state(Rotation3(rvec))

    U = problem.U()

    # Hermite-Simpson collocation interpolates linearly between inputs, so
    # integrate the cost with the trapezoidal rule
    J = Real(0.0)
    if transcription_method == TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION:
        for k in range(N):
            J += 0.5 * (U[k].squared_norm() + U[k + 1].squared_norm())
    else:
        for u in U:
            J += u.squared_norm()
    problem.minimize(J)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    assert len(problem.X()) == N + 1
    for k in range(N):
        assert U[k].value() == pytest.approx(
            rvec / (N * dt), abs=solution_tolerance(10)
        )


def test_attitude_kinematics_ocp() -> None:
    def ode(x: Rotation3, u: RealMatrix) -> RealMatrix:
        return u

    def discrete(t: Real, x: Rotation3, u: RealMatrix, dt: Real) -> Rotation3:
        return x * Rotation3(u * dt)

    attitude_kinematics_test(
        ode, DynamicsType.EXPLICIT_ODE, TranscriptionMethod.DIRECT_TRANSCRIPTION
    )
    attitude_kinematics_test(
        ode, DynamicsType.EXPLICIT_ODE, TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION
    )
    attitude_kinematics_test(
        ode, DynamicsType.EXPLICIT_ODE, TranscriptionMethod.RADAU_COLLOCATION
    )
    attitude_kinematics_test(
        ode, DynamicsType.EXPLICIT_ODE, TranscriptionMethod.SINGLE_SHOOTING
    )
    attitude_kinematics_test(
        discrete, DynamicsType.DISCRETE, TranscriptionMethod.DIRECT_TRANSCRIPTION
    )
    attitude_kinematics_test(
        discrete, DynamicsType.DISCRETE, TranscriptionMethod.SINGLE_SHOOTING
    )


@pytest.mark.parametrize(
    "transcription_method",
    [
        TranscriptionMethod.DIRECT_TRANSCRIPTION,
        TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION,
        TranscriptionMethod.RADAU_COLLOCATION,
        TranscriptionMethod.SINGLE_SHOOTING,
    ],
)
def test_tumbling_rigid_body_ocp(
    transcription_method: TranscriptionMethod,
) -> None:
    x_initial = (Rotation3(1.0, 0.0, 0.0, 0.0), RealMatrix(ω_tumbling))
    x_final = attitude_simulate(x_initial, np.zeros((3, 1)), 1.0)

    # Final state's error after N timesteps over 1 s. The timesteps are long
    # enough that truncation error dominates rounding error.
    errors = []
    for N in (2, 4):
        problem = OCP(
            lambda problem: (
                problem.rotation3_decision_variable(),
                problem.real_decision_variable(3),
            ),
            3,
            1.0 / N,
            N,
            attitude_dynamics,
            transcription_method=transcription_method,
        )
        problem.constrain_initial_state(x_initial)

        # Minimize torque effort. The optimal torque is zero because the final
        # state is free
        J = Real(0.0)
        for u in problem.U():
            J += u.squared_norm()
        problem.minimize(J)

        assert problem.cost_function_type() == ExpressionType.QUADRATIC
        assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
        assert problem.inequality_constraint_type() == ExpressionType.NONE

        assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

        R, ω = problem.final_state()
        R_error = R.relative_to(x_final[0]).to_vector()
        ω_error = ω - x_final[1]
        errors.append(max(np.abs(R_error.value()).max(), np.abs(ω_error.value()).max()))

    # Every transcription method is at least 4th-order accurate
    assert math.log2(errors[0] / errors[1]) > 3.5


def test_ocp_errors() -> None:
    # Derivative doesn't match the state
    with pytest.raises(TypeError, match=r"Expected a .*RealMatrix, got a tuple"):
        OCP(
            lambda problem: problem.rotation3_decision_variable(),
            3,
            0.1,
            10,
            lambda x, u: (u, u),
        )

    # Exceptions in the callback propagate
    def fail(problem: Problem) -> Rotation3:
        raise RuntimeError("create_x failed")

    with pytest.raises(RuntimeError, match="create_x failed"):
        OCP(fail, 3, 0.1, 10, lambda x, u: u)
