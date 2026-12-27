// Copyright (c) Sleipnir contributors

#pragma once

#include <chrono>
#include <cmath>

#include <Eigen/Core>
#include <Eigen/QR>  // IWYU pragma: keep
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/slice.hpp>

#include "rk4.hpp"

template <typename Scalar>
class CartPoleUtil {
 public:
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
  // τ_g(q) = [-m_p gl sinθ]
  //
  //     [1]
  // B = [0]

  static constexpr Scalar m_c{5};    // Cart mass (kg)
  static constexpr Scalar m_p{0.5};  // Pole mass (kg)
  static constexpr Scalar l{0.5};    // Pole length (m)
  static constexpr Scalar g{9.806};  // Acceleration due to gravity (m/s²)

  static Eigen::Vector4<Scalar> dynamics_scalar(
      const Eigen::Vector4<Scalar>& x, const Eigen::Vector<Scalar, 1>& u) {
    using std::cos;
    using std::pow;
    using std::sin;

    auto q = x.segment(0, 2);
    auto qdot = x.segment(2, 2);
    auto theta = q[1];
    auto thetadot = qdot[1];

    auto c = cos(theta);
    auto s = sin(theta);

    //        [ m_c + m_p  m_p l cosθ]
    // M(q) = [m_p l cosθ    m_p l²  ]
    Eigen::Matrix2<Scalar> M{{m_c + m_p, m_p * l * c},
                             {m_p * l * c, m_p * pow(l, Scalar(2))}};

    //           [0  −m_p lθ̇ sinθ]
    // C(q, q̇) = [0       0      ]
    Eigen::Matrix2<Scalar> C{{Scalar(0), -m_p * l * thetadot * s},
                             {Scalar(0), Scalar(0)}};

    //          [     0      ]
    // τ_g(q) = [-m_p gl sinθ]
    Eigen::Vector2<Scalar> tau_g{{Scalar(0)}, {-m_p * g * l * s}};

    //     [1]
    // B = [0]
    constexpr Eigen::Matrix<Scalar, 2, 1> B{{Scalar(1)}, {Scalar(0)}};

    // q̈ = M⁻¹(q)(τ_g(q) − C(q, q̇)q̇ + Bu)
    Eigen::Vector4<Scalar> qddot;
    qddot.segment(0, 2) = qdot;
    qddot.segment(2, 2) = M.lu().solve(tau_g - C * qdot + B * u);
    return qddot;
  }

  static slp::RealVector<Scalar> dynamics_variable(
      const slp::RealVector<Scalar>& x, const slp::RealVector<Scalar>& u) {
    using std::pow;

    auto q = x[slp::first(2)];
    auto qdot = x[slp::last(2)];
    auto theta = q[1];
    auto thetadot = qdot[1];

    //        [ m_c + m_p  m_p l cosθ]
    // M(q) = [m_p l cosθ    m_p l²  ]
    slp::RealMatrix<Scalar> M{{m_c + m_p, m_p * l * cos(theta)},
                              {m_p * l * cos(theta), m_p * pow(l, Scalar(2))}};

    //           [0  −m_p lθ̇ sinθ]
    // C(q, q̇) = [0       0      ]
    slp::RealMatrix<Scalar> C{{Scalar(0), -m_p * l * thetadot * sin(theta)},
                              {Scalar(0), Scalar(0)}};

    //          [     0      ]
    // τ_g(q) = [-m_p gl sinθ]
    slp::RealVector<Scalar> tau_g{{Scalar(0)}, {-m_p * g * l * sin(theta)}};

    //     [1]
    // B = [0]
    constexpr Eigen::Matrix<Scalar, 2, 1> B{{Scalar(1)}, {Scalar(0)}};

    // q̈ = M⁻¹(q)(τ_g(q) − C(q, q̇)q̇ + Bu)
    slp::RealVector<Scalar> qddot{4};
    qddot[slp::first(2)] = qdot;
    qddot[slp::last(2)] = solve(M, tau_g - C * qdot + B * u);
    return qddot;
  }

  // Integrates the dynamics from x for dt with many small timesteps. The input
  // changes linearly from u_begin to u_end.
  static Eigen::Vector4<Scalar> simulate(
      Eigen::Vector4<Scalar> x, const Eigen::Vector<Scalar, 1>& u_begin,
      const Eigen::Vector<Scalar, 1>& u_end, Scalar dt) {
    constexpr int steps = 100;
    for (int i = 0; i < steps; ++i) {
      const Scalar t = (Scalar(i) + Scalar(0.5)) / Scalar(steps);
      const Eigen::Vector<Scalar, 1> u = u_begin + t * (u_end - u_begin);
      x = rk4(dynamics_scalar, x, u,
              std::chrono::duration<Scalar>{dt / Scalar(steps)});
    }

    return x;
  }
};
