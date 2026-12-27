// Copyright (c) Sleipnir contributors

#pragma once

#include <chrono>
#include <tuple>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/rotation3.hpp>

#include "rk4.hpp"

template <typename Scalar>
class AttitudeUtil {
 public:
  // R = rotation from the body frame to the world frame
  // ω = angular velocity in the body frame
  // τ = torque in the body frame
  //
  // Euler's equation in the body frame, where J is the moment of inertia, is
  //
  // ω̇ = J⁻¹(τ − ω × Jω)

  // Moment of inertia (kg-m²)
  static constexpr Eigen::Matrix3<Scalar> J{{Scalar(1), Scalar(0), Scalar(0)},
                                            {Scalar(0), Scalar(2), Scalar(0)},
                                            {Scalar(0), Scalar(0), Scalar(3)}};
  static constexpr Eigen::Matrix3<Scalar> J_inv{
      {Scalar(1), Scalar(0), Scalar(0)},
      {Scalar(0), Scalar(1) / Scalar(2), Scalar(0)},
      {Scalar(0), Scalar(0), Scalar(1) / Scalar(3)}};

  // Spins mostly around the intermediate axis, which is unstable, so the body
  // tumbles and its rotation axis changes
  static constexpr Eigen::Vector3<Scalar> ω_tumbling{Scalar(0.8), Scalar(4),
                                                     Scalar(0.8)};  // rad/s

  // x = {R, ω}
  using State = std::tuple<slp::Rotation3<Scalar>, slp::RealVector<Scalar>>;

  // ẋ = {ω, ω̇}
  static std::tuple<slp::RealVector<Scalar>, slp::RealVector<Scalar>> dynamics(
      const State& x, const slp::RealVector<Scalar>& τ) {
    const auto& ω = std::get<1>(x);
    return {ω, J_inv * (τ - cross(ω, J * ω))};
  }

  // Integrates the dynamics from x for dt with many small timesteps. It stores
  // the rotation as a quaternion in a plain vector, so it's independent of
  // slp::rk4().
  static State simulate(const State& x, const Eigen::Vector3<Scalar>& τ,
                        Scalar dt) {
    auto [R, ω] = x;

    Eigen::Vector<Scalar, 7> y;
    y << R.value().coeffsScalarFirst(), ω.value();

    constexpr int steps = 100;
    for (int i = 0; i < steps; ++i) {
      y = rk4(dynamics_scalar, y, τ,
              std::chrono::duration<Scalar>{dt / Scalar(steps)});
    }

    return {slp::Rotation3<Scalar>{
                Eigen::Quaternion<Scalar>{y[0], y[1], y[2], y[3]}},
            slp::RealVector<Scalar>{
                Eigen::Vector3<Scalar>{y.template segment<3>(4)}}};
  }

 private:
  // x = [q, ω]ᵀ, where q is the quaternion (w, x, y, z) of R
  static Eigen::Vector<Scalar, 7> dynamics_scalar(
      const Eigen::Vector<Scalar, 7>& x, const Eigen::Vector3<Scalar>& τ) {
    const Eigen::Quaternion<Scalar> q{x[0], x[1], x[2], x[3]};
    const Eigen::Vector3<Scalar> ω = x.template segment<3>(4);

    Eigen::Vector<Scalar, 7> xdot;

    // q̇ = 1/2 q ⊗ (0, ω)
    xdot.template segment<4>(0) =
        Scalar(0.5) *
        (q * Eigen::Quaternion<Scalar>{Scalar(0), ω[0], ω[1], ω[2]})
            .coeffsScalarFirst();

    // ω̇ = J⁻¹(τ − ω × Jω)
    xdot.template segment<3>(4) = J_inv * (τ - ω.cross(J * ω));

    return xdot;
  }
};
