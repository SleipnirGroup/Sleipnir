#!/usr/bin/env python

"""
FRC 2022 shooter trajectory optimization.

This program finds the initial velocity, pitch, and yaw for a game piece to hit
the 2022 FRC game's target that minimizes either time-to-target or initial
velocity (see minimize() calls below).

This optimization problem formulation uses direct transcription of the flight
dynamics, including air resistance.
"""

import math
import sys
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from mpl_toolkits.mplot3d import Axes3D
from numpy.linalg import norm
from sleipnir import autodiff
from sleipnir.autodiff import RealMatrix, RealSubmatrix, block, sqrt
from sleipnir.optimization import ExitStatus, Problem

field_width = 8.2296  # 27 ft -> m
field_length = 16.4592  # 54 ft -> m
target_wrt_field = np.array(
    [[field_length / 2.0], [field_width / 2.0], [2.64], [0.0], [0.0], [0.0]]
)
target_radius = 0.61  # m
cone_angle = math.pi / 4  # rad
g = np.array([[0], [0], [9.806]])  # m/s²


def lerp(a: float, b: float, t: float) -> float:
    return a + t * (b - a)


def cross(a: RealMatrix | RealSubmatrix, b: npt.NDArray[np.float64]) -> RealMatrix:
    return RealMatrix(
        [
            [a[1, 0] * b[2, 0] - a[2, 0] * b[1, 0]],
            [a[2, 0] * b[0, 0] - a[0, 0] * b[2, 0]],
            [a[0, 0] * b[1, 0] - a[1, 0] * b[0, 0]],
        ]
    )


def f(x: RealMatrix | RealSubmatrix) -> RealMatrix:
    # x' = x'
    # y' = y'
    # z' = z'
    # [x"]   [ 0]
    # [y"] = [ 0] − F_D(v)/m v̂ − F_L(v)/m (ω x v)
    # [z"]   [−g]

    # ρ is the fluid density in kg/m³
    # v is the linear velocity in m/s
    # v̂ is the velocity direction unit vector
    # ω is the angular velocity in rad/s
    # A is the cross-sectional area of a circle in m²
    # m is the object mass in kg
    ρ = 1.204  # kg/m³
    v = x[3:6, :]  # m/s
    v2 = (v.T @ v)[0, 0]
    v_norm = sqrt(v2)
    v_hat = v / v_norm
    ω = np.array([[0.0], [-2.0], [0.0]])  # rad/s
    r = 0.15  # m
    A = math.pi * r**2  # m²
    m = 0.283  # kg

    # Per https://en.wikipedia.org/wiki/Drag_(physics)#The_drag_equation:
    #   F_D(v) = ½ρ|v|²C_D A
    #   C_D is the drag coefficient (dimensionless)
    C_D = 0.5
    F_D = 0.5 * ρ * v2 * C_D * A

    # Magnus force:
    #   F_L(v) = ½ρ|v|C_L A
    #   C_L is the lift coefficient (dimensionless)
    C_L = 0.5
    F_L = 0.5 * ρ * v_norm * C_L * A

    return block([[v], [-g - F_D / m * v_hat - F_L / m * cross(v, ω)]])


def main() -> None:
    # Robot initial state
    robot_wrt_field = np.array(
        [[field_length / 4.0], [field_width / 4.0], [0.0], [1.524], [-1.524], [0.0]]
    )

    max_initial_velocity = 10.0  # m/s

    shooter_wrt_robot = np.array([[0.0], [0.0], [1.2], [0.0], [0.0], [0.0]])
    shooter_wrt_field = robot_wrt_field + shooter_wrt_robot

    problem = Problem()

    # Set up duration decision variables
    N = 50
    T = problem.real_decision_variable()
    problem.subject_to(T >= 0)
    T.set_value(1)
    dt = T / N

    # Ball state in field frame
    #
    #     [x position]
    #     [y position]
    #     [z position]
    # x = [x velocity]
    #     [y velocity]
    #     [z velocity]
    X = problem.real_decision_variable(6, N)

    p = X[:3, :]
    p_x = X[0, :]
    p_y = X[1, :]
    p_z = X[2, :]

    v = X[3:, :]
    v_x = X[3, :]
    v_y = X[4, :]
    v_z = X[5, :]

    v0_wrt_shooter = X[3:, :1] - shooter_wrt_field[3:, :]

    # Position initial guess is linear interpolation between start and end position
    for k in range(N):
        p_x[k].set_value(lerp(shooter_wrt_field[0, 0], target_wrt_field[0, 0], k / N))
        p_y[k].set_value(lerp(shooter_wrt_field[1, 0], target_wrt_field[1, 0], k / N))
        p_z[k].set_value(lerp(shooter_wrt_field[2, 0], target_wrt_field[2, 0], k / N))

    # Velocity initial guess is max initial velocity toward target
    uvec_shooter_to_target = target_wrt_field[:3, :] - shooter_wrt_field[:3, :]
    uvec_shooter_to_target /= norm(uvec_shooter_to_target)
    for k in range(N):
        v[:, k].set_value(
            robot_wrt_field[3:, :] + max_initial_velocity * uvec_shooter_to_target
        )

    # Shooter initial position
    problem.subject_to(p[:, :1] == shooter_wrt_field[:3, :])

    # Require initial velocity is below max
    #
    #   √(v_x² + v_y² + v_z²) ≤ vₘₐₓ
    #   v_x² + v_y² + v_z² ≤ vₘₐₓ²
    problem.subject_to(
        (v_x[0] - robot_wrt_field[3, 0]) ** 2
        + (v_y[0] - robot_wrt_field[4, 0]) ** 2
        + (v_z[0] - robot_wrt_field[5, 0]) ** 2
        <= max_initial_velocity**2
    )

    # Keep-out region (cylinder with conic bowl)
    #
    #            r_t
    #           |----|
    #   ___ ___  ____
    #    |   |  |   /
    #    |  h|  |  /
    # z_t|   |  |γ/    z
    #    |  ___ |/     ^
    #    |      |      |
    #   ___     |      ⋅-> x
    #
    # (x_c, y_c, z_c) is the tip of the cone, r_t is target radius, z_t is
    # target height.
    #
    #   tan(γ) = r_t/h
    #   h = r_t/tan(γ)
    #
    #   z_c = z_t - h
    #   z_c = z_t - r_t/tan(γ)
    #
    # Constrain ball to be either outside cylinder or inside cone.
    # First, get cylindrical coordinates with respect to cone origin.
    #
    #   r' = hypot(x - x_c, y - y_c)
    #   z' = z - z_c
    #
    # Cylinder:
    #   r' ≥ r_t
    #   (x - x_c)² + (y - y_c)² ≥ r_t²
    #   (x - x_c)² + (y - y_c)² - r_t² ≥ 0
    #
    # Cone:
    #   z' ≥ r'/tan(γ)
    #   z - z_c ≥ r'/tan(γ)
    #   (z - z_c) tan(γ) ≥ r'
    #   (z - z_c)² tan²(γ) ≥ (x - x_c)² + (y - y_c)²
    #   (z - z_c)² tan²(γ) - (x - x_c)² - (y - y_c)² ≥ 0
    #
    # Ball is in keep-out region if both constraints are violated.
    #
    #   max((x - x_c)² + (y - y_c)² - r_t²,
    #       (z - z_c)² tan²(γ) - (x - x_c)² - (y - y_c)²) ≥ 0
    x_c = target_wrt_field[0, 0]
    y_c = target_wrt_field[1, 0]
    z_c = target_wrt_field[2, 0] - target_radius / math.tan(cone_angle)
    for k in range(N):
        x = p_x[k]
        y = p_y[k]
        z = p_z[k]

        x2 = (x - x_c) ** 2
        y2 = (y - y_c) ** 2
        z2 = (z - z_c) ** 2
        cylinder = x2 + y2 - target_radius**2
        cone = z2 * math.tan(cone_angle) ** 2 - x2 - y2

        problem.subject_to(autodiff.max(cylinder, cone) >= 0)

    # Dynamics constraints - RK4 integration
    h = dt
    for k in range(N - 1):
        x_k = X[:, k]
        x_k1 = X[:, k + 1]

        k1 = f(x_k)
        k2 = f(x_k + h / 2 * k1)
        k3 = f(x_k + h / 2 * k2)
        k4 = f(x_k + h * k3)
        problem.subject_to(x_k1 == x_k + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))

    # Require final position is in center of target circle
    problem.subject_to(p[:, -1] == target_wrt_field[:3, :])

    # Require the final velocity is down
    problem.subject_to(v_z[-1] < 0.0)

    # Minimize time-to-target
    # problem.minimize(T)

    # Minimize initial velocity
    problem.minimize(v0_wrt_shooter.T @ v0_wrt_shooter)

    if problem.solve(diagnostics=True) != ExitStatus.SUCCESS:
        sys.exit(1)

    # Initial velocity vector with respect to shooter
    v0 = v0_wrt_shooter.value()

    velocity = norm(v0)
    print(f"Velocity = {velocity:.03f} m/s")

    pitch = math.atan2(v0[2, 0], math.hypot(v0[0, 0], v0[1, 0]))
    print(f"Pitch = {np.rad2deg(pitch):.03f}°")

    yaw = math.atan2(v0[1, 0], v0[0, 0])
    print(f"Yaw = {np.rad2deg(yaw):.03f}°")

    print(f"Total time = {T.value():.03f} s")
    print(f"dt = {dt.value() * 1e3:.03f} ms")

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    def plot_wireframe(
        ax: Axes3D,
        f: Callable[[float, float], float],
        x_range: list[float],
        y_range: list[float],
        color: str,
    ) -> None:
        x, y = np.mgrid[x_range[0] : x_range[1] : 25j, y_range[0] : y_range[1] : 25j]

        # Need an (N, 2) array of (x, y) pairs.
        xy = np.column_stack([x.flat, y.flat])

        z = np.zeros(xy.shape[0])
        for i, pair in enumerate(xy):
            z[i] = f(pair[0], pair[1])
        z = z.reshape(x.shape)

        ax.plot_wireframe(x, y, z, color=color)

    # Ground
    plot_wireframe(ax, lambda x, y: 0.0, [0, field_length], [0, field_width], "grey")

    # Target
    ax.plot(
        target_wrt_field[0, 0],
        target_wrt_field[1, 0],
        target_wrt_field[2, 0],
        color="black",
        marker="x",
    )
    xs = []
    ys = []
    zs = []
    for angle in np.arange(0.0, 2.0 * math.pi, 0.1):
        xs.append(target_wrt_field[0, 0] + target_radius * math.cos(angle))
        ys.append(target_wrt_field[1, 0] + target_radius * math.sin(angle))
        zs.append(target_wrt_field[2, 0])
    ax.plot(xs, ys, zs, color="black")

    # Conic bowl
    θs, Rs = np.meshgrid(
        np.linspace(0, 2 * math.pi, 100),
        np.linspace(0, target_radius, 100),
    )
    ax.plot_surface(
        target_wrt_field[0, 0] + Rs * np.cos(θs),  # x
        target_wrt_field[1, 0] + Rs * np.sin(θs),  # y
        target_wrt_field[2, 0] + (Rs - target_radius) / math.tan(cone_angle),  # z
        alpha=0.2,
    )

    # Trajectory
    trajectory_x = p_x.value()[0, :]
    trajectory_y = p_y.value()[0, :]
    trajectory_z = p_z.value()[0, :]
    ax.plot(trajectory_x, trajectory_y, trajectory_z, color="orange")

    ax.set_box_aspect((field_length, field_width, np.max(trajectory_z)))

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_zlabel("Z position (m)")

    plt.show()


if __name__ == "__main__":
    main()
