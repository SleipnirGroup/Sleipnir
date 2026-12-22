// Copyright (c) Sleipnir contributors

// Finds the 2D subspace of ℝ⁴ that best fits a set of samples, some of which
// are outliers.
//
// Four sensors measure a system driven by two independent sources, so
// noise-free readings lie in a 2D subspace. The cost depends only on the
// subspace, not on the basis that represents it, so the subspace is a decision
// variable on a user-defined Grassmann manifold that steps only in directions
// that change the subspace.

#include <print>

#include <Eigen/Core>
#include <Eigen/LU>
#include <Eigen/SVD>
#include <sleipnir/autodiff/manifold/manifold.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/slice.hpp>
#include <sleipnir/optimization/estimation/robust_loss.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <unsupported/Eigen/MatrixFunctions>  // IWYU pragma: keep

// The k-dimensional subspaces of ℝⁿ. Variables start at the span of the first k
// standard basis vectors.
//
// A point is an n × n orthogonal matrix Q whose first k columns span the
// subspace. A step p holds the entries of a (n − k) × k matrix K and rotates Q
// by the skew-symmetric matrix
//
//   S = [0  −Kᵀ]
//       [K   0 ]
//
// which mixes the subspace with its complement. Rotations within the subspace
// or within its complement don't change the subspace, so steps omit them.
class GrassmannManifold final : public slp::Manifold<double> {
 public:
  GrassmannManifold(int n, int k)
      : Manifold{Eigen::MatrixXd::Identity(n, n), k * (n - k)}, m_k{k} {}

  DenseMatrix projection(Eigen::Ref<const DenseMatrix> M) const override {
    // The nearest orthogonal matrix to M = UΣVᵀ is UVᵀ
    Eigen::JacobiSVD<Eigen::MatrixXd> svd{
        M, Eigen::ComputeFullU | Eigen::ComputeFullV};
    return svd.matrixU() * svd.matrixV().transpose();
  }

  DenseMatrix retraction(Eigen::Ref<const DenseMatrix> Q, double α,
                         Eigen::Ref<const DenseVector> p) const override {
    // Q exp(αS), which rotates the subspace toward its complement by angles
    // equal to K's singular values
    return Q * (α * skew(p)).exp();
  }

  DenseVector log(Eigen::Ref<const DenseMatrix> Q,
                  Eigen::Ref<const DenseMatrix> Q_prime) const override {
    // Let X and X⊥ be the first k and last n − k columns of Q, and X' be the
    // first k columns of Q' = Q exp(S). With the SVD K = UΣVᵀ, the first k
    // columns of exp(S) give
    //
    //   A = XᵀX' = V cos(Σ)Vᵀ + I − VVᵀ
    //   B = X⊥ᵀX' = U sin(Σ)Vᵀ
    //   BA⁻¹ = U tan(Σ)Vᵀ
    //
    // BA⁻¹ doesn't depend on which basis of the subspace X' is, so its SVD
    // UΛVᵀ gives K = U atan(Λ)Vᵀ.
    auto X_prime = Q_prime.leftCols(m_k);
    Eigen::MatrixXd A = Q.leftCols(m_k).transpose() * X_prime;
    Eigen::MatrixXd B = Q.rightCols(rows() - m_k).transpose() * X_prime;
    Eigen::MatrixXd BA_inv =
        A.transpose().partialPivLu().solve(B.transpose()).transpose();
    Eigen::JacobiSVD<Eigen::MatrixXd> svd{
        BA_inv, Eigen::ComputeThinU | Eigen::ComputeThinV};
    Eigen::MatrixXd K =
        svd.matrixU() *
        svd.singularValues().array().atan().matrix().asDiagonal() *
        svd.matrixV().transpose();
    return K.reshaped();
  }

  slp::RealMatrix<double> retraction_taylor(
      const slp::RealMatrix<double>& Q,
      const slp::RealVector<double>& p) const override {
    // R_Q(p) = Q exp(S), where exp(S) = I + S + S²/2 + O(‖p‖³)
    int n = rows();
    slp::RealMatrix<double> K(n - m_k, m_k);
    for (int j = 0; j < K.cols(); ++j) {
      for (int i = 0; i < K.rows(); ++i) {
        K[i, j] = p[j * K.rows() + i];
      }
    }
    slp::RealMatrix<double> S(n, n);
    S.block(m_k, 0, n - m_k, m_k) = K;
    S.block(0, m_k, m_k, n - m_k) = -K.T();
    return Q + Q * S + Q * S * S / 2.0;
  }

 private:
  int m_k;

  // Returns S for a step p
  Eigen::MatrixXd skew(Eigen::Ref<const DenseVector> p) const {
    int n = rows();
    Eigen::MatrixXd K = p.reshaped(n - m_k, m_k);
    Eigen::MatrixXd S = Eigen::MatrixXd::Zero(n, n);
    S.bottomLeftCorner(n - m_k, m_k) = K;
    S.topRightCorner(m_k, n - m_k) = -K.transpose();
    return S;
  }
};

int main() {
  // Sensor readings. The first 16 lie near the subspace spanned by the columns
  // of
  //
  //   [−0.0018   0.2527]
  //   [ 0.6703  −0.2901]
  //   [ 0.7256   0.0715]
  //   [−0.1554  −0.9202]
  //
  // with 0.01 of noise per reading. The last 4 are outliers.
  //
  // Principal component analysis of every reading finds a subspace 17° from
  // the true one, because the outliers pull it toward them. This fit finds
  // one within 0.7°.
  Eigen::Matrix<double, 20, 4> Y{
      {0.15, 0.49, 0.78, -0.69},   {0.23, -0.12, 0.25, -0.94},
      {-0.16, -0.19, -0.46, 0.73}, {-0.24, 0.42, 0.09, 0.81},
      {-0.0, -0.64, -0.67, 0.13},  {0.22, -0.3, 0.0, -0.75},
      {-0.01, 0.16, 0.19, -0.05},  {-0.12, 0.14, -0.04, 0.46},
      {-0.14, -0.48, -0.76, 0.72}, {-0.15, 0.43, 0.22, 0.49},
      {-0.25, 0.12, -0.25, 0.95},  {-0.17, 0.64, 0.44, 0.53},
      {0.2, -0.55, -0.28, -0.64},  {0.16, -0.19, 0.05, -0.64},
      {0.14, 0.04, 0.23, -0.49},   {0.03, -0.57, -0.59, 0.06},
      {-0.7, 0.87, -0.99, 0.51},   {0.62, -0.73, -0.16, 0.63},
      {-0.97, 0.26, 0.59, 0.03},   {0.45, -0.55, -0.6, -0.27}};

  slp::Problem<double> problem;
  auto Q = problem.manifold_decision_variable(GrassmannManifold{4, 2});

  // Start from principal component analysis. The left singular vectors of Yᵀ
  // are orthogonal and sorted by singular value, so the first two span its
  // subspace.
  Eigen::JacobiSVD<Eigen::MatrixXd> svd{Y.transpose(), Eigen::ComputeFullU};
  Q.set_value(svd.matrixU());

  // The first two columns of Q are the subspace's basis
  auto X = Q.expression()[slp::all, slp::first(2)];

  // Cauchy loss of each reading's distance from the subspace, ‖y − XXᵀy‖.
  // Readings much farther than c from the subspace barely affect the cost, so
  // the outliers don't pull the fit toward them.
  constexpr double c = 0.05;
  slp::Real J = 0.0;
  for (int i = 0; i < Y.rows(); ++i) {
    Eigen::Vector4d y = Y.row(i).transpose();
    auto r = y - X * (X.T() * y);
    J += slp::cauchy_loss(r.squared_norm(), c);
  }
  problem.minimize(J);

  if (problem.solve({.diagnostics = true}) != slp::ExitStatus::SUCCESS) {
    return 1;
  }

  Eigen::MatrixXd basis = Q.value().leftCols(2);
  std::println("basis =");
  for (int i = 0; i < basis.rows(); ++i) {
    std::println("  {:8.4f} {:8.4f}", basis(i, 0), basis(i, 1));
  }
}
