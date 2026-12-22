// Copyright (c) Sleipnir contributors

// Determines a robot pose from the corner pixel locations of several AprilTags.
//
// The robot pose is constrained to be on the floor (z = 0).

#include <array>
#include <print>
#include <ranges>
#include <vector>

#include <Eigen/Core>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose2.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

/// Projects a tag corner onto the camera's image.
///
/// @param robot2field The field's pose in the robot frame.
/// @param field2corner The corner in field space.
/// @return The corner's pixel location (u, v).
slp::RealRowVector<double> project(const slp::Pose2<double>& robot2field,
                                   const Eigen::Vector3d& field2corner) {
  // Camera calibration
  constexpr double fx = 600;
  constexpr double fy = 600;
  constexpr double cx = 300;
  constexpr double cy = 150;

  // Robot is ENU, cameras are SDE
  constexpr Eigen::Matrix3d robot2camera{
      {0, 0, 1},
      {-1, 0, 0},
      {0, -1, 0},
  };

  // Corner's coordinates in robot frame. The robot is on the floor, so only the
  // corner's x and y change.
  auto robot2corner_xy = robot2field * field2corner.head<2>();
  slp::RealMatrix<double> robot2corner{
      {robot2corner_xy[0]}, {robot2corner_xy[1]}, {field2corner.z()}};

  // Corner's coordinates in camera frame
  auto camera2corner = robot2camera.transpose() * robot2corner;
  const auto& x = camera2corner[0];
  const auto& y = camera2corner[1];
  const auto& z = camera2corner[2];

  return {{fx * x / z + cx, fy * y / z + cy}};
}

int main() {
  slp::Problem<double> problem;

  // Robot pose. The robot is on the floor, so its pose is 2D.
  auto field2robot = problem.pose2_decision_variable();

  // Corners of each AprilTag in field space. The tags face the robot (−x). Each
  // tag's corners are in the AprilTag library's order: bottom-left,
  // bottom-right, top-right, then top-left in the image.
  const std::vector field2tags{
      std::array{Eigen::Vector3d{2.0, 0.08255, 0.2349},
                 Eigen::Vector3d{2.0, -0.08255, 0.2349},
                 Eigen::Vector3d{2.0, -0.08255, 0.4},
                 Eigen::Vector3d{2.0, 0.08255, 0.4}},
      std::array{Eigen::Vector3d{2.4, 0.58255, 0.31745},
                 Eigen::Vector3d{2.4, 0.41745, 0.31745},
                 Eigen::Vector3d{2.4, 0.41745, 0.48255},
                 Eigen::Vector3d{2.4, 0.58255, 0.48255}},
  };

  // The robot's true pose
  const slp::Pose2 true_field2robot{Eigen::Vector2d{0.0, 0.0}, 0.0};
  const auto true_robot2field = true_field2robot.inverse();

  // Pixel locations the camera sees each tag's corners at from the true pose.
  // Each row is a corner's (u, v).
  std::vector<Eigen::Matrix<double, 4, 2>> tag_observations;
  for (const auto& field2corners : field2tags) {
    auto& observations = tag_observations.emplace_back();
    for (int i = 0; i < 4; ++i) {
      observations.row(i) = project(true_robot2field, field2corners[i]).value();
    }
  }

  // Initial guess at robot pose. We expect the robot to converge to its true
  // pose.
  field2robot.translation().set_value(Eigen::Vector2d{-0.1, 0.0});
  field2robot.rotation().set_value(0.2);

  auto robot2field = field2robot.inverse();

  // Cost
  slp::Real J = 0.0;
  for (const auto& [field2corners, observations] :
       std::views::zip(field2tags, tag_observations)) {
    for (int i = 0; i < 4; ++i) {
      auto expected = project(robot2field, field2corners[i]);

      std::println("Expected (u, v) ({}, {}), saw ({}, {})",
                   expected[0].value(), expected[1].value(), observations(i, 0),
                   observations(i, 1));

      // Cost function is square of reprojection error
      auto error = expected - observations.row(i);
      J += error.squared_norm();
    }
  }

  problem.minimize(J);

  if (problem.solve({.diagnostics = true}) != slp::ExitStatus::SUCCESS) {
    return 1;
  }

  std::println("x = {} m", field2robot.translation()[0].value());
  std::println("y = {} m", field2robot.translation()[1].value());
  std::println("θ = {} rad", field2robot.rotation().value());
}
