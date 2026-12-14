// Copyright (c) Sleipnir contributors

#include "sleipnir.hpp"

#include <chrono>
#include <cmath>
#include <numbers>
#include <span>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/slice.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "benchmark_util.hpp"
#include "rk4.hpp"

namespace {

/// Returns the time derivative of the cart-pole state.
///
/// @param x The state [x, θ, ẋ, θ̇]ᵀ.
/// @param u The input [f_x].
slp::RealVector<double> cart_pole_dynamics(const slp::RealVector<double>& x,
                                           const slp::RealVector<double>& u) {
  // https://underactuated.mit.edu/acrobot.html#cart_pole
  //
  // θ is CCW+ measured from negative y-axis.
  //
  // q = [x, θ]ᵀ
  // q̇ = [ẋ, θ̇]ᵀ
  // u = f_x
  //
  // M(q)q̈ + C(q, q̇)q̇ = τ_g(q) + Bu
  // M(q)q̈ = τ_g(q) − C(q, q̇)q̇ + Bu
  // q̈ = M⁻¹(q)(τ_g(q) − C(q, q̇)q̇ + Bu)
  //
  //        [ m_c + m_p  m_p l cosθ]
  // M(q) = [m_p l cosθ    m_p l²  ]
  //
  //           [0  −m_p lθ̇ sinθ]
  // C(q, q̇) = [0       0      ]
  //
  //          [     0      ]
  // τ_g(q) = [−m_p gl sinθ]
  //
  //     [1]
  // B = [0]
  constexpr double m_c = 5.0;  // Cart mass (kg)
  constexpr double m_p = 0.5;  // Pole mass (kg)
  constexpr double l = 0.5;    // Pole length (m)
  constexpr double g = 9.806;  // Acceleration due to gravity (m/s²)

  auto q = x[slp::first(2)];
  auto qdot = x[slp::last(2)];
  auto theta = q[1];
  auto thetadot = qdot[1];

  auto c = cos(theta);
  auto s = sin(theta);

  //        [ m_c + m_p  m_p l cosθ]
  // M(q) = [m_p l cosθ    m_p l²  ]
  slp::RealMatrix<double> M{{m_c + m_p, m_p * l * c},
                            {m_p * l * c, m_p * std::pow(l, 2)}};

  //           [0  −m_p lθ̇ sinθ]
  // C(q, q̇) = [0       0      ]
  slp::RealMatrix<double> C{{0, -m_p * l * thetadot * s}, {0, 0}};

  //          [     0      ]
  // τ_g(q) = [-m_p gl sinθ]
  slp::RealVector<double> tau_g{{0}, {-m_p * g * l * s}};

  //     [1]
  // B = [0]
  Eigen::Matrix<double, 2, 1> B{{1}, {0}};

  // q̈ = M⁻¹(q)(τ_g(q) − C(q, q̇)q̇ + Bu)
  slp::RealVector<double> qddot{4};
  qddot[slp::first(2)] = qdot;
  qddot[slp::last(2)] = solve(M, tau_g - C * qdot + B * u);
  return qddot;
}

/// Creates a cart-pole nonlinear optimization problem with Sleipnir.
///
/// @param dt Timestep duration.
/// @param N Number of samples in the problem.
slp::Problem<double> cart_pole_sleipnir(std::chrono::duration<double> dt,
                                        int N) {
  constexpr double u_max = 20.0;  // N
  constexpr double d_max = 2.0;   // m

  constexpr Eigen::Vector4d x_initial{{0.0, 0.0, 0.0, 0.0}};
  constexpr Eigen::Vector4d x_final{{1.0, std::numbers::pi, 0.0, 0.0}};

  slp::Problem<double> problem;

  // x = [q, q̇]ᵀ = [x, θ, ẋ, θ̇]ᵀ
  auto X = problem.real_decision_variable(4, N + 1);

  // Initial guess
  for (int k = 0; k < N + 1; ++k) {
    X[0, k].set_value(
        std::lerp(x_initial(0), x_final(0), static_cast<double>(k) / N));
    X[1, k].set_value(
        std::lerp(x_initial(1), x_final(1), static_cast<double>(k) / N));
  }

  // u = f_x
  auto U = problem.real_decision_variable(1, N);

  // Initial conditions
  problem.subject_to(X.col(0) == x_initial);

  // Final conditions
  problem.subject_to(X.col(N) == x_final);

  // Cart position constraints
  problem.subject_to(slp::bounds(0.0, X.row(0), d_max));

  // Input constraints
  problem.subject_to(slp::bounds(-u_max, U, u_max));

  // Dynamics constraints - RK4 integration
  for (int k = 0; k < N; ++k) {
    problem.subject_to(X.col(k + 1) ==
                       rk4<decltype(cart_pole_dynamics),
                           slp::RealVector<double>, slp::RealVector<double>>(
                           cart_pole_dynamics, X.col(k), U.col(k), dt));
  }

  // Minimize sum squared inputs
  slp::Real J = 0.0;
  for (int k = 0; k < N; ++k) {
    J += U.col(k).T() * U.col(k);
  }
  problem.minimize(J);

  return problem;
}

}  // namespace

void register_sleipnir_benchmarks(std::span<const int> nums_samples,
                                  bool diagnostics) {
  register_optimization_benchmarks(
      "Sleipnir", nums_samples, &cart_pole_sleipnir,
      [=](slp::Problem<double>& problem) {
        return problem.solve({.diagnostics = diagnostics}) ==
               slp::ExitStatus::SUCCESS;
      });
}
