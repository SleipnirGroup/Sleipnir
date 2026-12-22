#!/usr/bin/env python

"""
Determines a robot pose from the corner pixel locations of several AprilTags.

The robot pose is constrained to be on the floor (z = 0).

The pixel locations are parameters, so after the solve, covariance() gives the
pose's uncertainty from the pixel noise. The robot is on the floor, so its
position's uncertainty is plotted as an ellipse instead of an ellipsoid.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.stats import chi2
from sleipnir.autodiff import Pose2, RealMatrix, block
from sleipnir.optimization import ExitStatus, Problem, covariance


def project(robot2field: Pose2, field2corner: np.ndarray) -> RealMatrix:
    """
    Projects a tag corner onto the camera's image.

    Args:
        robot2field: The field's pose in the robot frame.
        field2corner: The corner in field space.

    Returns:
        The corner's pixel location (u, v) as a row vector.
    """
    # Camera calibration
    fx = 600
    fy = 600
    cx = 300
    cy = 150

    # Robot is ENU, cameras are SDE
    robot2camera = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])

    # Corner's coordinates in robot frame. The robot is on the floor, so only the
    # corner's x and y change.
    robot2corner_xy = robot2field @ field2corner[:2]
    robot2corner = RealMatrix(
        [[robot2corner_xy[0]], [robot2corner_xy[1]], [field2corner[2, 0]]]
    )

    # Corner's coordinates in camera frame
    camera2corner = robot2camera.T @ robot2corner
    x = camera2corner[0]
    y = camera2corner[1]
    z = camera2corner[2]

    return RealMatrix([[fx * x / z + cx, fy * y / z + cy]])


def main() -> None:
    problem = Problem()

    # Robot pose. The robot is on the floor, so its pose is 2D.
    field2robot = problem.pose2_decision_variable()

    # Corners of each AprilTag in field space. The tags face the robot (−x). Each
    # tag's corners are in the AprilTag library's order: bottom-left, bottom-right,
    # top-right, then top-left in the image.
    field2tags = [
        [
            np.array([[2.0], [0.08255], [0.2349]]),
            np.array([[2.0], [-0.08255], [0.2349]]),
            np.array([[2.0], [-0.08255], [0.4]]),
            np.array([[2.0], [0.08255], [0.4]]),
        ],
        [
            np.array([[2.4], [0.58255], [0.31745]]),
            np.array([[2.4], [0.41745], [0.31745]]),
            np.array([[2.4], [0.41745], [0.48255]]),
            np.array([[2.4], [0.58255], [0.48255]]),
        ],
    ]

    # The robot's true pose
    true_field2robot = Pose2(np.array([[0.0], [0.0]]), 0.0)
    true_robot2field = true_field2robot.inverse()

    # Pixel locations the camera sees each tag's corners at from the true pose.
    # Each row is a corner's (u, v).
    tag_observations = [problem.real_parameter(4, 2) for _ in field2tags]
    for field2corners, observations in zip(field2tags, tag_observations):
        for i, field2corner in enumerate(field2corners):
            observations.row(i).set_value(
                project(true_robot2field, field2corner).value()
            )

    # Initial guess at robot pose. We expect the robot to converge to its true pose.
    field2robot.translation().set_value(np.array([[-0.1], [0.0]]))
    field2robot.rotation().set_value(0.2)

    robot2field = field2robot.inverse()

    # Cost
    J = 0
    for field2corners, observations in zip(field2tags, tag_observations):
        for i, field2corner in enumerate(field2corners):
            expected = project(robot2field, field2corner)
            observed = observations.row(i)

            print(
                f"Expected (u, v) {expected.value().ravel()}, "
                f"saw {observed.value().ravel()}"
            )

            # Cost function is square of reprojection error
            error = expected - observed
            J += error.squared_norm()

    problem.minimize(J)

    if problem.solve(diagnostics=True) != ExitStatus.SUCCESS:
        sys.exit(1)

    x, y = field2robot.translation().value().ravel()
    print(f"x = {x} m")
    print(f"y = {y} m")
    print(f"θ = {field2robot.rotation().value()} rad")

    # The pixel noise is independent with a standard deviation of σ pixels, so the
    # observations' covariance is σ²I
    σ = 1.0
    observations = block([[tag] for tag in tag_observations])
    Σ = σ**2 * np.eye(observations.rows() * observations.cols())

    # The pose's tangent coordinates are its position in the field frame, then
    # its angle
    pose_covariance = covariance(problem, field2robot, observations, Σ)
    if pose_covariance is None:
        sys.exit(1)

    std_dev = np.sqrt(np.diag(pose_covariance))
    print(f"position σ = ({std_dev[0]}, {std_dev[1]}) m")
    print(f"rotation σ = {std_dev[2]} rad")

    # The squared distance from the mean in standard deviations is χ²-distributed
    # with 2 degrees of freedom, so 95% of position errors are within r standard
    # deviations. The covariance's Cholesky factor maps the circle of radius r to
    # the ellipse's boundary.
    r = np.sqrt(chi2.ppf(0.95, df=2))
    L = np.linalg.cholesky(pose_covariance[:2, :2])
    φ = np.linspace(0, 2 * np.pi, 100)
    ex, ey = r * L @ np.array([np.cos(φ), np.sin(φ)])

    fig = plt.figure(figsize=(12, 6))

    # Robot and AprilTags to scale. Each tag's first corner is repeated to close
    # its outline.
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for i, field2corners in enumerate(field2tags):
        ax.plot(
            *np.hstack([*field2corners, field2corners[0]]),
            color="black",
            label="AprilTags" if i == 0 else None,
        )
    ax.add_collection3d(
        Poly3DCollection(
            [np.column_stack([x + ex, y + ey, np.zeros_like(φ)])],
            alpha=0.4,
            label="Robot position (95% confidence)",
        )
    )
    ax.set_title("Field")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.locator_params(nbins=4)
    ax.set_aspect("equal")
    ax.legend()

    # Close-up of the ellipse
    ax = fig.add_subplot(1, 2, 2)
    ax.fill(100 * ex, 100 * ey, alpha=0.4)
    ax.set_title("Robot position error (95% confidence)")
    ax.set_xlabel("x error (cm)")
    ax.set_ylabel("y error (cm)")
    ax.set_aspect("equal")

    plt.show()


if __name__ == "__main__":
    main()
