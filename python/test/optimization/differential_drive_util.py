import math

import numpy as np
import numpy.typing as npt
from rk4 import rk4
from sleipnir import autodiff
from sleipnir.autodiff import Pose2, RealMatrix, RealSubmatrix, Twist2

# x = (pose, [left velocity, right velocity]ᵀ)
type DifferentialDriveState = tuple[Pose2, RealMatrix]

# x = [x, y, heading, left velocity, right velocity]ᵀ
# u = [left voltage, right voltage]ᵀ
trackwidth = 0.699  # m
Kv_linear = 3.02  # V/(m/s)
Ka_linear = 0.642  # V/(m/s²)
Kv_angular = 1.382  # V/(m/s)
Ka_angular = 0.08495  # V/(m/s²)

A1 = -(Kv_linear / Ka_linear + Kv_angular / Ka_angular) / 2.0
A2 = -(Kv_linear / Ka_linear - Kv_angular / Ka_angular) / 2.0
B1 = 0.5 / Ka_linear + 0.5 / Ka_angular
B2 = 0.5 / Ka_linear - 0.5 / Ka_angular
A = np.array([[A1, A2], [A2, A1]])
B = np.array([[B1, B2], [B2, B1]])


def differential_drive_dynamics_double(
    x: npt.NDArray[np.float64], u: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    xdot = np.empty((5, 1))

    v = (x[3, 0] + x[4, 0]) / 2.0
    xdot[0, :] = v * math.cos(x[2, 0])
    xdot[1, :] = v * math.sin(x[2, 0])
    xdot[2, :] = (x[4, 0] - x[3, 0]) / trackwidth
    xdot[3:5, :] = A @ x[3:5, :] + B @ u

    return xdot


def differential_drive_dynamics_variable(
    x: RealMatrix | RealSubmatrix, u: RealMatrix | RealSubmatrix
) -> RealMatrix:
    xdot = RealMatrix(5, 1)

    v = (x[3, 0] + x[4, 0]) / 2.0
    xdot[0, :] = v * autodiff.cos(x[2, 0])
    xdot[1, :] = v * autodiff.sin(x[2, 0])
    xdot[2, :] = (x[4, 0] - x[3, 0]) / trackwidth
    xdot[3:5, :] = A @ x[3:5, :] + B @ u

    return xdot


def differential_drive_dynamics(
    x: DifferentialDriveState, u: RealMatrix
) -> tuple[Twist2, RealMatrix]:
    """
    Returns ẋ = (pose velocity, [left acceleration, right acceleration]ᵀ).
    """
    velocity = x[1]

    # The wheels can't slip sideways, so the velocity in the pose's frame has no
    # y component
    twist = Twist2(
        RealMatrix([[(velocity[0] + velocity[1]) / 2.0], [0.0]]),
        (velocity[1] - velocity[0]) / trackwidth,
    )

    return twist, A @ velocity + B @ u


def differential_drive_simulate(
    x: DifferentialDriveState,
    u_begin: npt.NDArray[np.float64],
    u_end: npt.NDArray[np.float64],
    dt: float,
) -> DifferentialDriveState:
    """
    Integrates the dynamics from x for dt with many small timesteps. The input
    changes linearly from u_begin to u_end. It stores the heading as an angle in
    a plain vector, so it's independent of sleipnir.optimization.rk4().
    """
    pose, velocity = x
    y = np.vstack(
        [pose.translation().value(), [[pose.rotation().value()]], velocity.value()]
    )

    steps = 20
    for i in range(steps):
        u = u_begin + (i + 0.5) / steps * (u_end - u_begin)
        y = rk4(differential_drive_dynamics_double, y, u, dt / steps)

    return Pose2(y[:2, :], y[2, 0]), RealMatrix(y[3:, :])
