import numpy as np
import pytest
from sleipnir.optimization import ExitStatus, Problem
from tolerance import solution_tolerance


def test_ac_optimal_power_flow() -> None:
    # Three buses with generators at buses 0 and 1 and a load at bus 2. Every
    # pair of buses is connected by a line with impedance 0.01 + 0.1i p.u., so
    # swapping buses 0 and 1 leaves the problem unchanged.
    buses = 3
    y = 1 / (0.01 + 0.1j)
    Y = np.zeros((buses, buses), dtype=complex)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        Y[i, i] += y
        Y[j, j] += y
        Y[i, j] -= y
        Y[j, i] -= y

    S_load = 1 + 0.3j

    problem = Problem()

    V = problem.complex_decision_variable(buses)
    S_gen = problem.complex_decision_variable(2)
    V.set_value(np.ones((buses, 1)))

    # Complex power injected at each bus
    S = V * (Y @ V).conj()

    problem.minimize(S_gen[0].real() ** 2 + S_gen[1].real() ** 2)

    # Reference angle
    problem.subject_to(V[0].imag() == 0)

    # Power balance
    problem.subject_to(S[:2, :] == S_gen)
    problem.subject_to(S[2] == -S_load)

    # Voltage magnitude limits
    V_abs2 = V.cwise_map(lambda z: z.real() * z.real() + z.imag() * z.imag())
    problem.subject_to(V_abs2 >= 0.95**2)
    problem.subject_to(V_abs2 <= 1.05**2)

    problem.subject_to(S_gen.real() >= 0)

    assert problem.solve(diagnostics=True) == ExitStatus.SUCCESS

    V_value = V.value()
    S_gen_value = S_gen.value()
    S_value = V_value * (Y @ V_value).conj()

    # Reference angle
    assert V_value[0, 0].imag == pytest.approx(0.0, abs=solution_tolerance(1))

    # Power balance
    for i in range(2):
        assert S_value[i, 0].real == pytest.approx(
            S_gen_value[i, 0].real, abs=solution_tolerance(1)
        )
        assert S_value[i, 0].imag == pytest.approx(
            S_gen_value[i, 0].imag, abs=solution_tolerance(1)
        )
    assert S_value[2, 0].real == pytest.approx(-S_load.real, abs=solution_tolerance(1))
    assert S_value[2, 0].imag == pytest.approx(-S_load.imag, abs=solution_tolerance(1))

    # The symmetric network splits the load evenly
    assert S_gen_value[0, 0].real == pytest.approx(
        S_gen_value[1, 0].real, abs=solution_tolerance(10)
    )

    # Line losses are positive and small
    losses = S_gen_value[0, 0].real + S_gen_value[1, 0].real - S_load.real
    assert 0.0 < losses < 0.05

    # Voltage magnitude limits
    V_abs2_value = V_abs2.value()
    for i in range(buses):
        assert V_abs2_value[i, 0] >= 0.95**2 - solution_tolerance(1)
        assert V_abs2_value[i, 0] <= 1.05**2 + solution_tolerance(1)
