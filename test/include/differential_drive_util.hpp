// Copyright (c) Sleipnir contributors

#pragma once

#include <chrono>
#include <cmath>
#include <tuple>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose2.hpp>
#include <sleipnir/autodiff/slice.hpp>
#include <sleipnir/autodiff/twist2.hpp>

#include "rk4.hpp"

template <typename Scalar>
class DifferentialDriveUtil {
 public:
  // x = [x, y, heading, left velocity, right velocity]ᵀ
  // u = [left voltage, right voltage]ᵀ

  static constexpr Scalar trackwidth{0.699};    // m
  static constexpr Scalar Kv_linear{3.02};      // V/(m/s)
  static constexpr Scalar Ka_linear{0.642};     // V/(m/s²)
  static constexpr Scalar Kv_angular{1.382};    // V/(m/s)
  static constexpr Scalar Ka_angular{0.08495};  // V/(m/s²)

  static constexpr Scalar A1{
      -(Kv_linear / Ka_linear + Kv_angular / Ka_angular) / Scalar(2)};
  static constexpr Scalar A2{
      -(Kv_linear / Ka_linear - Kv_angular / Ka_angular) / Scalar(2)};
  static constexpr Scalar B1 =
      Scalar(0.5) / Ka_linear + Scalar(0.5) / Ka_angular;
  static constexpr Scalar B2 =
      Scalar(0.5) / Ka_linear - Scalar(0.5) / Ka_angular;
  static constexpr Eigen::Matrix2<Scalar> A{{A1, A2}, {A2, A1}};
  static constexpr Eigen::Matrix2<Scalar> B{{B1, B2}, {B2, B1}};

  static Eigen::Vector<Scalar, 5> dynamics_scalar(
      const Eigen::Vector<Scalar, 5>& x, const Eigen::Vector2<Scalar>& u) {
    using std::cos;
    using std::sin;

    Eigen::Vector<Scalar, 5> xdot;

    auto v = (x[3] + x[4]) / Scalar(2);
    xdot(0) = v * cos(x[2]);
    xdot(1) = v * sin(x[2]);
    xdot(2) = (x[4] - x[3]) / trackwidth;
    xdot.segment(3, 2) = A * x.segment(3, 2) + B * u;

    return xdot;
  }

  static slp::RealVector<Scalar> dynamics_variable(
      const slp::RealVector<Scalar>& x, const slp::RealVector<Scalar>& u) {
    slp::RealVector<Scalar> xdot{5};

    auto v = (x[3] + x[4]) / Scalar(2);
    xdot[0] = v * cos(x[2]);
    xdot[1] = v * sin(x[2]);
    xdot[2] = (x[4] - x[3]) / trackwidth;
    xdot[slp::last(2)] = A * x[slp::last(2)] + B * u;

    return xdot;
  }

  // x = {pose, [left velocity, right velocity]ᵀ}
  using State = std::tuple<slp::Pose2<Scalar>, slp::RealVector<Scalar>>;

  // ẋ = {pose velocity, [left acceleration, right acceleration]ᵀ}
  static std::tuple<slp::Twist2<Scalar>, slp::RealVector<Scalar>> dynamics(
      const State& x, const slp::RealVector<Scalar>& u) {
    const auto& velocity = std::get<1>(x);

    // The wheels can't slip sideways, so the velocity in the pose's frame has
    // no y component
    slp::Twist2<Scalar> twist{
        slp::RealVector<Scalar>{{(velocity[0] + velocity[1]) / Scalar(2)},
                                {Scalar(0)}},
        (velocity[1] - velocity[0]) / trackwidth};

    return {twist, A * velocity + B * u};
  }

  // Integrates the dynamics from x for dt with many small timesteps. The input
  // changes linearly from u_begin to u_end. It stores the heading as an angle
  // in a plain vector, so it's independent of slp::rk4().
  static State simulate(const State& x, const Eigen::Vector2<Scalar>& u_begin,
                        const Eigen::Vector2<Scalar>& u_end, Scalar dt) {
    auto [pose, velocity] = x;

    Eigen::Vector<Scalar, 5> y;
    y << pose.translation().value(), pose.rotation().value(), velocity.value();

    constexpr int steps = 100;
    for (int i = 0; i < steps; ++i) {
      const Scalar t = (Scalar(i) + Scalar(0.5)) / Scalar(steps);
      const Eigen::Vector2<Scalar> u = u_begin + t * (u_end - u_begin);
      y = rk4(dynamics_scalar, y, u,
              std::chrono::duration<Scalar>{dt / Scalar(steps)});
    }

    return {slp::Pose2<Scalar>{Eigen::Vector2<Scalar>{y.template segment<2>(0)},
                               y[2]},
            slp::RealVector<Scalar>{
                Eigen::Vector2<Scalar>{y.template segment<2>(3)}}};
  }
};
