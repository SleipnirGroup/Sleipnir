import math

import numpy as np
import pytest
from cart_pole_util import (
    cart_pole_dynamics_variable,
    cart_pole_simulate,
)
from radau_iia import radau_iia
from sleipnir.autodiff import ExpressionType, RealMatrix
from sleipnir.optimization import (
    OCP,
    DynamicsType,
    ExitStatus,
    TimestepMethod,
    TranscriptionMethod,
    bounds,
)
from tolerance import SolutionType, solution_tolerance


def lerp(a: float, b: float, t: float) -> float:
    return a + t * (b - a)


def cart_pole_test(test_name: str, transcription_method: TranscriptionMethod) -> None:
    TOTAL_TIME = 5  # s
    dt = 0.05  # s
    N = int(TOTAL_TIME / dt)

    u_max = 20.0  # N
    d_max = 2.0  # m

    x_initial = np.zeros((4, 1))
    x_final = np.array([[1.0], [math.pi], [0.0], [0.0]])

    problem = OCP(
        4,
        1,
        dt,
        N,
        cart_pole_dynamics_variable,
        DynamicsType.EXPLICIT_ODE,
        TimestepMethod.FIXED,
        transcription_method,
    )

    # x = [q, q̇]ᵀ = [x, θ, ẋ, θ̇]ᵀ
    X = problem.X()

    # Initial guess
    for k in range(N + 1):
        X[k][0].set_value(lerp(x_initial[0, 0], x_final[0, 0], k / N))
        X[k][1].set_value(lerp(x_initial[1, 0], x_final[1, 0], k / N))

    # Initial conditions
    problem.constrain_initial_state(x_initial)

    # Final conditions
    problem.constrain_final_state(x_final)

    # Cart position constraints
    def each(x: RealMatrix, u: RealMatrix) -> None:
        problem.subject_to(bounds(0.0, x[0], d_max))

    problem.for_each_step(each)

    # Input constraints
    problem.set_lower_input_bound(-u_max)
    problem.set_upper_input_bound(u_max)

    # u = f_x
    U = problem.U()

    # Minimize sum squared inputs
    problem.minimize(sum(U[k].T @ U[k] for k in range(N)))

    assert problem.cost_function_type() == ExpressionType.QUADRATIC
    assert problem.equality_constraint_type() == ExpressionType.NONLINEAR
    assert problem.inequality_constraint_type() == ExpressionType.LINEAR

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    # Verify initial state
    assert X[0].value(0) == pytest.approx(x_initial[0, 0], abs=solution_tolerance(1))
    assert X[0].value(1) == pytest.approx(x_initial[1, 0], abs=solution_tolerance(1))
    assert X[0].value(2) == pytest.approx(x_initial[2, 0], abs=solution_tolerance(1))
    assert X[0].value(3) == pytest.approx(x_initial[3, 0], abs=solution_tolerance(1))

    # Verify solution
    for k in range(N):
        # Cart position constraints
        assert X[k].value(0) >= -solution_tolerance(1)
        assert X[k].value(0) <= d_max + solution_tolerance(1)

        # Input constraints
        assert U[k].value(0) >= -u_max - solution_tolerance(1)
        assert U[k].value(0) <= u_max + solution_tolerance(1)

        if transcription_method == TranscriptionMethod.RADAU_COLLOCATION:
            # Dynamics constraints
            #
            # Radau collocation's state at the end of a step equals one step of
            # the three-stage Radau IIA method with the step's input held
            # constant.
            expected_x_end = radau_iia(
                cart_pole_dynamics_variable,
                X[k].value(),
                U[k].value(),
                problem.dt().value(0, k),
            )
            assert X[k + 1].value() == pytest.approx(
                expected_x_end, abs=solution_tolerance(1)
            )
            continue

        # Dynamics constraints
        #
        # Hermite-Simpson collocation interpolates linearly between inputs. The
        # tolerance allows for its integration error.
        expected_x_k1 = cart_pole_simulate(
            X[k].value(), U[k].value(), U[k + 1].value(), problem.dt().value(0, k)
        )
        assert X[k + 1].value() == pytest.approx(expected_x_k1, abs=5e-4)

    # Verify final state
    assert X[N].value(0) == pytest.approx(
        x_final[0, 0], abs=solution_tolerance(1, SolutionType.DEGENERATE)
    )
    assert X[N].value(1) == pytest.approx(x_final[1, 0], abs=solution_tolerance(1))
    assert X[N].value(2) == pytest.approx(x_final[2, 0], abs=solution_tolerance(1))
    assert X[N].value(3) == pytest.approx(x_final[3, 0], abs=solution_tolerance(1))

    # Log states for offline viewing
    with open(f"{test_name} states.csv", "w") as f:
        f.write(
            "Time (s),Cart position (m),Pole angle (rad),Cart velocity (m/s),Pole angular velocity (rad/s)\n"
        )

        time = 0.0
        for k in range(N + 1):
            f.write(
                f"{time},{X[k].value(0)},{X[k].value(1)},{X[k].value(2)},{X[k].value(3)}\n"
            )

            time += problem.dt().value(0, k)

    # Log inputs for offline viewing
    with open(f"{test_name} inputs.csv", "w") as f:
        f.write("Time (s),Cart force (N)\n")

        time = 0.0
        for k in range(N + 1):
            f.write(f"{time},{U[k].value(0)}\n")

            time += problem.dt().value(0, k)


def test_cart_pole_ocp_hermite_simpson_collocation() -> None:
    cart_pole_test(
        "Cart-pole Hermite-Simpson Collocation",
        TranscriptionMethod.HERMITE_SIMPSON_COLLOCATION,
    )


def test_cart_pole_ocp_radau_collocation() -> None:
    cart_pole_test("Cart-pole Radau Collocation", TranscriptionMethod.RADAU_COLLOCATION)
