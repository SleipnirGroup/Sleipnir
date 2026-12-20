#!/usr/bin/env python

"""
Finds the 2D subspace of ℝ⁴ that best fits a set of samples, some of which are
outliers.

Four sensors measure a system driven by two independent sources, so noise-free
readings lie in a 2D subspace. The cost depends only on the subspace, not on the
basis that represents it, so the subspace is a decision variable on a
user-defined Grassmann manifold that steps only in directions that change the
subspace.
"""

import sys
from typing import override

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm
from sleipnir.autodiff import Real, RealMatrix, RealSubmatrix
from sleipnir.optimization import (
    ExitStatus,
    Manifold,
    ManifoldPoint,
    Problem,
    cauchy_loss,
)


class Subspace:
    """
    A k-dimensional subspace of decision variables or parameters, stored as an
    orthogonal matrix whose first k columns span it. It starts at the span of
    the first k standard basis vectors.
    """

    def __init__(self, manifold: "GrassmannManifold", point: ManifoldPoint) -> None:
        self._k = manifold.k
        self._point = point
        self._point.set_value(np.eye(point.rows(), point.cols()))

    def basis(self) -> RealSubmatrix:
        """
        Returns an orthonormal basis of the subspace.
        """
        return self._point.local_parameterization()[:, : self._k]

    def set_value(self, M: NDArray[np.float64]) -> None:
        """
        Sets the value to the orthogonal matrix nearest to M, whose first k
        columns span the subspace.
        """
        # The nearest orthogonal matrix to M = UΣVᵀ is UVᵀ
        U, _, Vt = np.linalg.svd(M)
        self._point.set_value(U @ Vt)


class GrassmannManifold(Manifold):
    """
    The k-dimensional subspaces of ℝⁿ.

    A point is an n × n orthogonal matrix Q whose first k columns span the
    subspace. A step p holds the entries of a (n − k) × k matrix K and rotates Q
    by the skew-symmetric matrix

      S = [0  −Kᵀ]
          [K   0 ]

    which mixes the subspace with its complement. Rotations within the subspace
    or within its complement don't change the subspace, so steps omit them.
    """

    point_type = Subspace

    def __init__(self, k: int) -> None:
        super().__init__()
        self.k = k

    @override
    def tangent_size(self, rows: int, cols: int) -> int:
        return self.k * (rows - self.k)

    @override
    def retraction(
        self,
        rows: int,
        cols: int,
        x: NDArray[np.float64],
        α: float,
        p: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        # Q exp(αS), which rotates the subspace toward its complement by angles
        # equal to K's singular values
        return (x.reshape(rows, cols) @ expm(α * self.skew(p, rows))).ravel()

    @override
    def log(
        self,
        rows: int,
        cols: int,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        # Let X and X⊥ be the first k and last n − k columns of Q, and X' be
        # the first k columns of Q' = Q exp(S). With the SVD K = UΣVᵀ, the
        # first k columns of exp(S) give
        #
        #   A = XᵀX' = V cos(Σ)Vᵀ + I − VVᵀ
        #   B = X⊥ᵀX' = U sin(Σ)Vᵀ
        #   BA⁻¹ = U tan(Σ)Vᵀ
        #
        # BA⁻¹ doesn't depend on which basis of the subspace X' is, so its SVD
        # UΛVᵀ gives K = U atan(Λ)Vᵀ.
        k = self.k
        Q = x.reshape(rows, cols)
        X_prime = y.reshape(rows, cols)[:, :k]
        A = Q[:, :k].T @ X_prime
        B = Q[:, k:].T @ X_prime
        U, Λ, Vt = np.linalg.svd(np.linalg.solve(A.T, B.T).T, full_matrices=False)
        return (U @ np.diag(np.arctan(Λ)) @ Vt).ravel()

    @override
    def retraction_taylor(self, x: RealMatrix, p: RealMatrix) -> RealMatrix:
        # R_Q(p) = Q exp(S), where exp(S) = I + S + S²/2 + O(‖p‖³)
        n = x.rows()
        k = self.k
        S: list[list[Real | float]] = [[0.0] * n for _ in range(n)]
        for i in range(n - k):
            for j in range(k):
                S[k + i][j] = p[i * k + j]
                S[j][k + i] = -p[i * k + j]
        S_matrix = RealMatrix(S)
        return x + x @ S_matrix + x @ S_matrix @ S_matrix / 2

    def skew(self, p: NDArray[np.float64], n: int) -> NDArray[np.float64]:
        """Returns S for a step p."""
        k = self.k
        K = p.reshape(n - k, k)
        S = np.zeros((n, n))
        S[k:, :k] = K
        S[:k, k:] = -K.T
        return S


def main() -> None:
    # Sensor readings. The first 16 lie near the subspace spanned by the columns
    # of
    #
    #   [−0.0018   0.2527]
    #   [ 0.6703  −0.2901]
    #   [ 0.7256   0.0715]
    #   [−0.1554  −0.9202]
    #
    # with 0.01 of noise per reading. The last 4 are outliers.
    #
    # Principal component analysis of every reading finds a subspace 17° from
    # the true one, because the outliers pull it toward them. This fit finds one
    # within 0.7°.
    Y = np.array(
        [
            [0.15, 0.49, 0.78, -0.69],
            [0.23, -0.12, 0.25, -0.94],
            [-0.16, -0.19, -0.46, 0.73],
            [-0.24, 0.42, 0.09, 0.81],
            [-0.0, -0.64, -0.67, 0.13],
            [0.22, -0.3, 0.0, -0.75],
            [-0.01, 0.16, 0.19, -0.05],
            [-0.12, 0.14, -0.04, 0.46],
            [-0.14, -0.48, -0.76, 0.72],
            [-0.15, 0.43, 0.22, 0.49],
            [-0.25, 0.12, -0.25, 0.95],
            [-0.17, 0.64, 0.44, 0.53],
            [0.2, -0.55, -0.28, -0.64],
            [0.16, -0.19, 0.05, -0.64],
            [0.14, 0.04, 0.23, -0.49],
            [0.03, -0.57, -0.59, 0.06],
            [-0.7, 0.87, -0.99, 0.51],
            [0.62, -0.73, -0.16, 0.63],
            [-0.97, 0.26, 0.59, 0.03],
            [0.45, -0.55, -0.6, -0.27],
        ]
    )

    problem = Problem()
    Q = problem.manifold_decision_variable(GrassmannManifold(2), 4, 4)

    # Start from principal component analysis. The left singular vectors of Yᵀ
    # are orthogonal and sorted by singular value, so the first two span its
    # subspace.
    Q.set_value(np.linalg.svd(Y.T)[0])

    # The subspace's basis
    X = Q.basis()

    # Cauchy loss of each reading's distance from the subspace, ‖y − XXᵀy‖.
    # Readings much farther than c from the subspace barely affect the cost, so
    # the outliers don't pull the fit toward them.
    c = 0.05
    J = Real(0.0)
    for row in Y:
        y = row.reshape(4, 1)
        r = y - X @ (X.T @ y)
        J += cauchy_loss(r.squared_norm(), c)
    problem.minimize(J)

    if problem.solve(diagnostics=True) != ExitStatus.SUCCESS:
        sys.exit(1)

    print("basis =")
    for b0, b1 in X.value():
        print(f"  {b0:8.4f} {b1:8.4f}")


if __name__ == "__main__":
    main()
