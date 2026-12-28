#!/usr/bin/env python

"""
Determines a robot's 6-DOF pose from the corner pixel locations of several
AprilTags when one corner was misdetected.

Glare on a tag moved one detected corner 30 px from where it really is. A least
squares fit of the reprojection error lets that one corner pull the whole pose
off. A Huber loss grows only linearly for large errors, so the misdetected
corner's pull on the pose is bounded, but it still biases the pose. A
Geman-McClure loss levels off for large errors, so a corner far from the fit
has almost no pull, and the other seven corners determine the pose.

The Geman-McClure loss isn't convex, so a poor initial guess can converge to a
wrong pose: far from the fit every corner looks like an outlier. The Huber loss
is convex in the reprojection error, so its fit is solved first and used as the
initial guess (a two-step version of graduated non-convexity; Yang et al.,
"Graduated Non-Convexity for Robust Spatial Perception", RA-L 2020).
"""

import math
from enum import Enum

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from sleipnir.autodiff import Pose3, RealMatrix, Rotation3
from sleipnir.optimization import (
    ExitStatus,
    Problem,
    geman_mcclure_loss,
    pseudo_huber_loss,
)


class Loss(Enum):
    """A loss function of a corner's squared reprojection error."""

    LEAST_SQUARES = 0
    PSEUDO_HUBER = 1
    GEMAN_MCCLURE = 2


def project(camera2field: Pose3, field2corner: np.ndarray) -> RealMatrix:
    """
    Projects a tag corner onto the camera's image.

    Args:
        camera2field: The field's pose in the camera frame.
        field2corner: The corner in field space.

    Returns:
        The corner's pixel location (u, v) as a row vector.
    """
    # Camera calibration
    fx = 600
    fy = 600
    cx = 300
    cy = 150

    # Corner's coordinates in camera frame
    camera2corner = camera2field @ field2corner
    x = camera2corner[0]
    y = camera2corner[1]
    z = camera2corner[2]

    return RealMatrix([[fx * x / z + cx, fy * y / z + cy]])


def solve(
    robot2camera: Pose3,
    field2tags: list[list[np.ndarray]],
    tag_observations: list[np.ndarray],
    loss: Loss,
    initial_field2robot: Pose3,
) -> Pose3:
    """
    Finds the robot pose that minimizes the sum of a loss function of the
    corners' squared reprojection errors, starting from the given initial guess.

    Args:
        robot2camera: The camera's pose in the robot frame.
        field2tags: Each tag's corners in field space.
        tag_observations: The pixel locations each tag's corners were seen at. Each
            row is a corner's (u, v).
        loss: The loss function.
        initial_field2robot: The initial guess of the robot pose.

    Returns:
        The robot pose.

    Raises:
        RuntimeError: The solver failed.
    """
    problem = Problem()

    # Robot pose
    field2robot = problem.pose3_decision_variable()
    field2robot.translation().set_value(initial_field2robot.translation().value())
    field2robot.rotation().set_value(*initial_field2robot.rotation().value())

    camera2field = (field2robot * robot2camera).inverse()

    # The pseudo-Huber loss's scale is at least the detection noise, which is
    # about 1 px for AprilTags
    δ = 1.0

    # The Geman-McClure loss's scale is a few times the detection noise
    c = 2.0

    J = 0
    for field2corners, observations in zip(field2tags, tag_observations):
        for field2corner, observation in zip(field2corners, observations):
            error = project(camera2field, field2corner) - observation.reshape(1, 2)
            r_sq = error.squared_norm()
            if loss == Loss.LEAST_SQUARES:
                J += r_sq
            elif loss == Loss.PSEUDO_HUBER:
                J += pseudo_huber_loss(r_sq, δ)
            else:
                J += geman_mcclure_loss(r_sq, c)

    problem.minimize(J)

    if problem.solve() != ExitStatus.SUCCESS:
        raise RuntimeError("Solver failed.")

    return Pose3(
        field2robot.translation().value(),
        field2robot.rotation().value(),
    )


def main() -> None:
    # Robot is ENU, cameras are SDE. This is the rotation matrix
    # [[0, 0, 1], [-1, 0, 0], [0, -1, 0]].
    robot2camera = Pose3(np.zeros((3, 1)), Rotation3(0.5, -0.5, 0.5, -0.5))

    # Corners of each AprilTag in field space. The tags face the robot (−x). Each
    # tag's corners are in the AprilTag library's order: bottom-left, bottom-right,
    # top-right, then top-left in the image.
    field2tags = [
        [
            np.array([[2.0], [-0.31745], [0.51745]]),
            np.array([[2.0], [-0.48255], [0.51745]]),
            np.array([[2.0], [-0.48255], [0.68255]]),
            np.array([[2.0], [-0.31745], [0.68255]]),
        ],
        [
            np.array([[2.4], [0.58255], [0.91745]]),
            np.array([[2.4], [0.41745], [0.91745]]),
            np.array([[2.4], [0.41745], [1.08255]]),
            np.array([[2.4], [0.58255], [1.08255]]),
        ],
    ]

    # The robot's true pose, with yaw 10°, pitch −5°, and roll 3°
    true_position = np.array([0.2, -0.1, 0.5])
    true_rotation = Rotation.from_euler("ZYX", [10.0, -5.0, 3.0], degrees=True)
    true_field2robot = Pose3(
        true_position.reshape(3, 1),
        Rotation3(*true_rotation.as_quat(scalar_first=True)),
    )
    true_camera2field = (true_field2robot * robot2camera).inverse()

    # Pixel locations the camera sees each tag's corners at from the true pose.
    # Each row is a corner's (u, v).
    tag_observations = [
        np.vstack([project(true_camera2field, corner).value() for corner in corners])
        for corners in field2tags
    ]

    # Glare moves the second tag's top-left corner detection 30 px
    tag_observations[1][3] += [24.0, 18.0]

    # The least squares and Huber fits start from the field origin with no
    # rotation. The Geman-McClure fit starts from the Huber fit.
    field_origin = Pose3(np.zeros((3, 1)), Rotation3(1.0, 0.0, 0.0, 0.0))
    least_squares_field2robot = solve(
        robot2camera, field2tags, tag_observations, Loss.LEAST_SQUARES, field_origin
    )
    huber_field2robot = solve(
        robot2camera, field2tags, tag_observations, Loss.PSEUDO_HUBER, field_origin
    )
    geman_mcclure_field2robot = solve(
        robot2camera,
        field2tags,
        tag_observations,
        Loss.GEMAN_MCCLURE,
        huber_field2robot,
    )

    for name, field2robot in [
        ("Least squares", least_squares_field2robot),
        ("Huber", huber_field2robot),
        ("Geman-McClure", geman_mcclure_field2robot),
    ]:
        robot_position = field2robot.translation().value().ravel()
        q = field2robot.rotation().value()

        position_error = np.linalg.norm(robot_position - true_position)

        # SciPy quaternions are (x, y, z, w)
        rotation = Rotation.from_quat([q[1], q[2], q[3], q[0]])
        rotation_error = (rotation * true_rotation.inv()).magnitude()

        x, y, z = robot_position
        print(name)
        print(f"  x = {x} m")
        print(f"  y = {y} m")
        print(f"  z = {z} m")
        print(f"  q = ({q[0]}, {q[1]}, {q[2]}, {q[3]})")
        print(f"  position error = {100.0 * position_error} cm")
        print(f"  rotation error = {math.degrees(rotation_error)}°")

    # Plot each tag's detected corners and reprojected outlines
    for tag, (field2corners, observations) in enumerate(
        zip(field2tags, tag_observations)
    ):
        fig = plt.figure()
        ax = plt.gca()
        ax.set_title(f"Tag {tag + 1} Reprojected Corners")
        ax.set_xlabel("u (px)")
        ax.set_ylabel("v (px)")

        ax.plot(observations[:, 0], observations[:, 1], "x", label="Detected")
        for name, field2robot in [
            ("Least squares", least_squares_field2robot),
            ("Huber", huber_field2robot),
            ("Geman-McClure", geman_mcclure_field2robot),
        ]:
            camera2field = (field2robot * robot2camera).inverse()
            pixels = np.vstack(
                [
                    project(camera2field, corner).value()
                    for corner in [*field2corners, field2corners[0]]
                ]
            )
            ax.plot(pixels[:, 0], pixels[:, 1], label=name)
        if tag == 1:
            u, v = project(true_camera2field, field2corners[3]).value().ravel()
            ax.plot(u, v, "o", label="True corner")

        # The image's v axis points down
        ax.invert_yaxis()

        # Leave room for the legend beside the axes so it doesn't cover the
        # misdetected corner
        ax.set_aspect("equal", anchor="W")
        fig.legend()

    plt.show()


if __name__ == "__main__":
    main()
