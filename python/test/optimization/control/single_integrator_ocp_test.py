import math

import pytest
from sleipnir.autodiff import ExpressionType, Real, RealMatrix
from sleipnir.optimization import OCP, ExitStatus, TranscriptionMethod
from tolerance import solution_tolerance


@pytest.mark.parametrize(
    "transcription_method",
    [
        TranscriptionMethod.DIRECT_TRANSCRIPTION,
        TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION,
        TranscriptionMethod.RADAU_COLLOCATION,
        TranscriptionMethod.SINGLE_SHOOTING,
    ],
)
def test_single_integrator_ocp_with_time_varying_dynamics(
    transcription_method: TranscriptionMethod,
) -> None:
    N = 10
    dt = 0.1

    # dx/dt = t + u
    def dynamics(t: Real, x: RealMatrix, u: RealMatrix, h: Real) -> RealMatrix:
        assert h.value() == dt
        return RealMatrix([[t + u[0]]])

    problem = OCP(1, 1, dt, N, dynamics, transcription_method=transcription_method)
    problem.constrain_initial_state(0.0)
    problem.constrain_final_state(2.0)

    # t contributes 1/2 to the final state, so a constant input of 3/2 contributes
    # the rest. The cost is zero there for every transcription method.
    J = Real(0.0)
    for u in problem.U():
        J += dt * (u[0] - 1.5) ** 2
    problem.minimize(J)

    expected_times: list[float] = []
    for k in range(N + 1):
        expected_times.append(k * dt)
        if transcription_method == TranscriptionMethod.RADAU_COLLOCATION and k < N:
            # Add Radau collocation's interior points
            expected_times.append((k + (4.0 - math.sqrt(6.0)) / 10.0) * dt)
            expected_times.append((k + (4.0 + math.sqrt(6.0)) / 10.0) * dt)

    times: list[float] = []
    problem.for_each_step(lambda t, x, u, h: times.append(t.value()))
    assert times == pytest.approx(expected_times, abs=solution_tolerance(1))

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.LINEAR
    assert problem.inequality_constraint_type() == ExpressionType.NONE

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify solution
    X = problem.X()
    U = problem.U()
    for k in range(N + 1):
        t = k * dt
        assert X[k].value(0) == pytest.approx(
            t**2 / 2.0 + 1.5 * t, abs=solution_tolerance(1)
        )
    for k in range(N + 1):
        assert U[k].value(0) == pytest.approx(1.5, abs=solution_tolerance(1))
