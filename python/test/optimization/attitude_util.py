import numpy as np
import numpy.typing as npt
from rk4 import rk4
from sleipnir.autodiff import RealMatrix, Rotation3, cross

# R = rotation from the body frame to the world frame
# ω = angular velocity in the body frame
# τ = torque in the body frame
#
# Euler's equation in the body frame, where J is the moment of inertia, is
#
# ω̇ = J⁻¹(τ − ω × Jω)

# Moment of inertia (kg-m²)
J = np.diag([1.0, 2.0, 3.0])
J_inv = np.linalg.inv(J)

# Spins mostly around the intermediate axis, which is unstable, so the body
# tumbles and its rotation axis changes
ω_tumbling = np.array([[0.8], [4.0], [0.8]])  # rad/s

# x = (R, ω)
type AttitudeState = tuple[Rotation3, RealMatrix]


def attitude_dynamics(x: AttitudeState, τ: RealMatrix) -> tuple[RealMatrix, RealMatrix]:
    """
    Returns ẋ = (ω, ω̇).
    """
    ω = x[1]
    return ω, J_inv @ (τ - cross(ω, J @ ω))


def attitude_dynamics_double(
    x: npt.NDArray[np.float64], τ: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """
    Returns ẋ for x = [q, ω]ᵀ, where q is the quaternion (w, x, y, z) of R.
    """
    q_w = x[0, 0]
    q_v = x[1:4, 0]
    ω = x[4:, 0]

    # q̇ = 1/2 q ⊗ (0, ω)
    q_dot = 0.5 * np.concatenate([[-q_v @ ω], q_w * ω + np.cross(q_v, ω)])

    # ω̇ = J⁻¹(τ − ω × Jω)
    ω_dot = J_inv @ (τ[:, 0] - np.cross(ω, J @ ω))

    return np.concatenate([q_dot, ω_dot]).reshape(7, 1)


def attitude_simulate(
    x: AttitudeState, τ: npt.NDArray[np.float64], dt: float
) -> AttitudeState:
    """
    Integrates the dynamics from x for dt with many small timesteps. It stores
    the rotation as a quaternion in a plain vector, so it's independent of
    sleipnir.optimization.rk4().
    """
    R, ω = x
    y = np.vstack([R.value().reshape(4, 1), ω.value()])

    steps = 100
    for _ in range(steps):
        y = rk4(attitude_dynamics_double, y, τ, dt / steps)

    return Rotation3(*y[:4, 0]), RealMatrix(y[4:, :])
