#!/usr/bin/env python

"""
Determines a robot pose from the corner pixel locations of several AprilTags.

The robot pose is constrained to be on the floor (z = 0).
"""

import sys

import numpy as np
from sleipnir.autodiff import Pose2, RealMatrix
from sleipnir.optimization import ExitStatus, Problem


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
    tag_observations = [
        np.vstack([project(true_robot2field, corner).value() for corner in corners])
        for corners in field2tags
    ]

    # Initial guess at robot pose. We expect the robot to converge to its true pose.
    field2robot.translation().set_value(np.array([[-0.1], [0.0]]))
    field2robot.rotation().set_value(0.2)

    robot2field = field2robot.inverse()

    # Cost
    J = 0
    for field2corners, observations in zip(field2tags, tag_observations):
        for field2corner, observation in zip(field2corners, observations):
            expected = project(robot2field, field2corner)

            print(f"Expected (u, v) {expected.value().ravel()}, saw {observation}")

            # Cost function is square of reprojection error
            error = expected - observation.reshape(1, 2)
            J += error.squared_norm()

    problem.minimize(J)

    if problem.solve(diagnostics=True) != ExitStatus.SUCCESS:
        sys.exit(1)

    x, y = field2robot.translation().value().ravel()
    print(f"x = {x} m")
    print(f"y = {y} m")
    print(f"θ = {field2robot.rotation().value()} rad")


if __name__ == "__main__":
    main()
