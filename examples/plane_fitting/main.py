#!/usr/bin/env python

"""
Finds the floor plane in a depth camera's point cloud that also contains points
on top of a box sitting on the floor.

The plane is nᵀp = d, where n is the unit normal and d is the signed distance
from the camera to the plane. n is a sphere decision variable, which the solver
keeps unit length. A robust cost ignores the box's points, and a constraint
keeps the normal near vertical so the fit can't pick a wall.
"""

import math
import sys

import numpy as np
from sleipnir.autodiff import Real
from sleipnir.optimization import ExitStatus, Problem, cauchy_loss


def main() -> None:
    problem = Problem()

    # Points in the camera frame (x forward, y left, z up) in meters. The first
    # 16 are on the floor with 5 mm of noise. The last 5 are on top of a 0.25 m
    # tall box.
    #
    # The floor's true normal is (0.0498, −0.0796, 0.9956) and d = −0.4 m. A
    # least squares fit of every point gets (0.0648, −0.1279, 0.9897), 2.9° off,
    # and d = −0.322 m, because the box's points pull the plane up toward them.
    points = [
        np.array([[0.417], [-0.953], [-0.497]]),
        np.array([[0.516], [-0.381], [-0.459]]),
        np.array([[0.496], [0.232], [-0.412]]),
        np.array([[0.423], [0.878], [-0.354]]),
        np.array([[0.986], [-0.882], [-0.527]]),
        np.array([[1.091], [-0.343], [-0.485]]),
        np.array([[1.039], [0.259], [-0.433]]),
        np.array([[1.095], [0.860], [-0.390]]),
        np.array([[1.579], [-0.884], [-0.542]]),
        np.array([[1.555], [-0.394], [-0.506]]),
        np.array([[1.475], [0.218], [-0.460]]),
        np.array([[1.586], [0.841], [-0.413]]),
        np.array([[1.960], [-0.852], [-0.563]]),
        np.array([[1.944], [-0.234], [-0.516]]),
        np.array([[2.036], [0.364], [-0.480]]),
        np.array([[2.052], [0.975], [-0.419]]),
        np.array([[1.100], [0.250], [-0.182]]),
        np.array([[1.300], [0.250], [-0.195]]),
        np.array([[1.100], [0.450], [-0.164]]),
        np.array([[1.300], [0.450], [-0.181]]),
        np.array([[1.200], [0.350], [-0.187]]),
    ]

    # Plane normal and offset. The initial guess is a level floor at the points'
    # mean height.
    n = problem.unit_vector_decision_variable(3)
    n.set_value(np.array([[0.0], [0.0], [1.0]]))

    d = problem.real_decision_variable()
    d.set_value(np.mean([p[2, 0] for p in points]))

    # Cauchy loss of each point's distance from the plane. Points much farther
    # than c from the plane barely affect the cost, so the box's points don't
    # pull the fit toward them.
    c = 0.02
    J = Real(0.0)
    for p in points:
        r = n.dot(p) - d
        J += cauchy_loss(r * r, c)
    problem.minimize(J)

    # The normal is within 15° of vertical
    problem.subject_to(n[2] >= math.cos(math.radians(15)))

    if problem.solve(diagnostics=True) != ExitStatus.SUCCESS:
        sys.exit(1)

    nx, ny, nz = n.value().ravel()
    print(f"n = ({nx}, {ny}, {nz})")
    print(f"d = {d.value()} m")


if __name__ == "__main__":
    main()
