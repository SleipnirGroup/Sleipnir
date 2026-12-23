#!/usr/bin/env python

"""
Determines a robot's 6-DOF pose from the corner pixel locations of several
AprilTags.

The robot's pose is an SE(3) decision variable, whose rotation the solver keeps
unit length.

The pixel locations are parameters, so after the solve, covariance() gives the
pose's uncertainty from the pixel noise. The position's uncertainty is plotted
as an ellipsoid.

See robust_multitag for when some detections are wrong.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2
from sleipnir.autodiff import Pose3, RealMatrix, Rotation3, block
from sleipnir.optimization import ExitStatus, Problem, covariance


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


def main() -> None:
    problem = Problem()

    # Robot pose. Its initial guess is the default, the field origin with no
    # rotation.
    field2robot = problem.pose3_decision_variable()

    # Robot is ENU, cameras are SDE. This is the rotation matrix
    # [[0, 0, 1], [-1, 0, 0], [0, -1, 0]].
    robot2camera = Pose3(np.zeros((3, 1)), Rotation3(0.5, -0.5, 0.5, -0.5))

    camera2field = (field2robot * robot2camera).inverse()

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
    true_rotation = Rotation.from_euler("ZYX", [10.0, -5.0, 3.0], degrees=True)
    true_field2robot = Pose3(
        np.array([[0.2], [-0.1], [0.5]]),
        Rotation3(*true_rotation.as_quat(scalar_first=True)),
    )
    true_camera2field = (true_field2robot * robot2camera).inverse()

    # Pixel locations the camera sees each tag's corners at from the true pose.
    # Each row is a corner's (u, v).
    tag_observations = [problem.real_parameter(4, 2) for _ in field2tags]
    for field2corners, observations in zip(field2tags, tag_observations):
        for i, field2corner in enumerate(field2corners):
            observations.row(i).set_value(
                project(true_camera2field, field2corner).value()
            )

    # Cost
    J = 0
    for field2corners, observations in zip(field2tags, tag_observations):
        for i, field2corner in enumerate(field2corners):
            # Cost function is square of reprojection error
            error = project(camera2field, field2corner) - observations.row(i)
            J += error.squared_norm()

    problem.minimize(J)

    if problem.solve(diagnostics=True) != ExitStatus.SUCCESS:
        sys.exit(1)

    x, y, z = field2robot.translation().value().ravel()
    print(f"x = {x} m")
    print(f"y = {y} m")
    print(f"z = {z} m")

    w, qx, qy, qz = field2robot.rotation().value()
    print(f"q = ({w}, {qx}, {qy}, {qz})")

    # The pixel noise is independent with a standard deviation of σ pixels, so the
    # observations' covariance is σ²I
    σ = 1.0
    observations = block([[tag] for tag in tag_observations])
    Σ = σ**2 * np.eye(observations.rows() * observations.cols())

    # The pose's tangent coordinates are its position in the field frame, then
    # its rotation vector in the robot's frame
    pose_covariance = covariance(problem, field2robot, observations, Σ)
    if pose_covariance is None:
        sys.exit(1)

    std_dev = np.sqrt(np.diag(pose_covariance))
    print(f"position σ = ({std_dev[0]}, {std_dev[1]}, {std_dev[2]}) m")
    print(f"rotation σ = ({std_dev[3]}, {std_dev[4]}, {std_dev[5]}) rad")

    # The squared distance from the mean in standard deviations is χ²-distributed
    # with 3 degrees of freedom, so 95% of position errors are within r standard
    # deviations. The covariance's Cholesky factor maps the sphere of radius r to
    # the ellipsoid's surface.
    r = np.sqrt(chi2.ppf(0.95, df=3))
    L = np.linalg.cholesky(pose_covariance[:3, :3])
    θ, φ = np.mgrid[0 : 2 * np.pi : 40j, 0 : np.pi : 20j]
    sphere = np.array([np.cos(θ) * np.sin(φ), np.sin(θ) * np.sin(φ), np.cos(φ)])
    ex, ey, ez = r * np.tensordot(L, sphere, axes=1)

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
    ax.plot_surface(
        x + ex, y + ey, z + ez, alpha=0.4, label="Robot position (95% confidence)"
    )
    ax.set_title("Field")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.locator_params(nbins=4)
    ax.set_aspect("equal")
    ax.legend()

    # Close-up of the ellipsoid
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    ax.plot_surface(100 * ex, 100 * ey, 100 * ez, alpha=0.4)
    ax.set_title("Robot position error (95% confidence)")
    ax.set_xlabel("x error (cm)")
    ax.set_ylabel("y error (cm)")
    ax.set_zlabel("z error (cm)")
    ax.locator_params(nbins=4)
    ax.set_aspect("equal")

    plt.show()


if __name__ == "__main__":
    main()
