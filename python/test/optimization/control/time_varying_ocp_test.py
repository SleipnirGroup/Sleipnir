import pytest
from sleipnir.autodiff import ExpressionType, Real, RealMatrix
from sleipnir.optimization import OCP, ExitStatus
from tolerance import solution_tolerance


def test_time_varying_ocp() -> None:
    N = 10
    dt = 0.1

    # dx/dt = t + u
    def dynamics(t: Real, x: RealMatrix, u: RealMatrix, h: Real) -> RealMatrix:
        assert h.value() == dt
        return RealMatrix([[t + u[0]]])

    problem = OCP(1, 1, dt, N, dynamics)
    problem.constrain_initial_state(0.0)
    problem.constrain_final_state(2.0)

    # Minimize sum squared inputs
    J = Real(0.0)
    times = []

    def add_cost(t: Real, x: RealMatrix, u: RealMatrix, h: Real) -> None:
        nonlocal J
        J += h * u[0] ** 2
        times.append(t.value())

    problem.for_each_step(add_cost)
    problem.minimize(J)

    assert times == pytest.approx([k * dt for k in range(N + 1)])

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.LINEAR
    assert problem.inequality_constraint_type() == ExpressionType.NONE

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # t contributes 1/2 to the final state, so a constant input contributes the
    # other 3/2
    X = problem.X()
    U = problem.U()
    for k in range(N + 1):
        t = k * dt
        assert X[k].value(0) == pytest.approx(
            t**2 / 2.0 + 1.5 * t, abs=solution_tolerance(1)
        )
    for k in range(N):
        assert U[k].value(0) == pytest.approx(1.5, abs=solution_tolerance(1))
