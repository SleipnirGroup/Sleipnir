// Copyright (c) Sleipnir contributors

// Determines a robot's 6-DOF pose from the corner pixel locations of several
// AprilTags.
//
// The robot's pose is an SE(3) decision variable, whose rotation the solver
// keeps unit length.
//
// The pixel locations are parameters, so after the solve, covariance() gives
// the pose's uncertainty from the pixel noise.
//
// See robust_multitag for when some detections are wrong.

#include <array>
#include <numbers>
#include <print>
#include <ranges>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/estimation/covariance.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

/// Projects a tag corner onto the camera's image.
///
/// @param camera2field The field's pose in the camera frame.
/// @param field2corner The corner in field space.
/// @return The corner's pixel location (u, v).
slp::RealRowVector<double> project(const slp::Pose3<double>& camera2field,
                                   const Eigen::Vector3d& field2corner) {
  // Camera calibration
  constexpr double fx = 600;
  constexpr double fy = 600;
  constexpr double cx = 300;
  constexpr double cy = 150;

  // Corner's coordinates in camera frame
  auto camera2corner = camera2field * field2corner;
  const auto& x = camera2corner[0];
  const auto& y = camera2corner[1];
  const auto& z = camera2corner[2];

  return {{fx * x / z + cx, fy * y / z + cy}};
}

int main() {
  slp::Problem<double> problem;

  // Robot pose. Its initial guess is the default, the field origin with no
  // rotation.
  auto field2robot = problem.pose3_decision_variable();

  // Robot is ENU, cameras are SDE
  const slp::Pose3 robot2camera{Eigen::Vector3d::Zero(),
                                Eigen::Quaterniond{Eigen::Matrix3d{
                                    {0, 0, 1},
                                    {-1, 0, 0},
                                    {0, -1, 0},
                                }}};

  auto camera2field = (field2robot * robot2camera).inverse();

  // Corners of each AprilTag in field space. The tags face the robot (−x). Each
  // tag's corners are in the AprilTag library's order: bottom-left,
  // bottom-right, top-right, then top-left in the image.
  const std::array field2tags{
      std::array{Eigen::Vector3d{2.0, -0.31745, 0.51745},
                 Eigen::Vector3d{2.0, -0.48255, 0.51745},
                 Eigen::Vector3d{2.0, -0.48255, 0.68255},
                 Eigen::Vector3d{2.0, -0.31745, 0.68255}},
      std::array{Eigen::Vector3d{2.4, 0.58255, 0.91745},
                 Eigen::Vector3d{2.4, 0.41745, 0.91745},
                 Eigen::Vector3d{2.4, 0.41745, 1.08255},
                 Eigen::Vector3d{2.4, 0.58255, 1.08255}},
  };

  // The robot's true pose, with yaw 10°, pitch −5°, and roll 3°
  const Eigen::Quaterniond true_rotation{
      Eigen::AngleAxisd{10.0 * std::numbers::pi / 180.0,
                        Eigen::Vector3d::UnitZ()} *
      Eigen::AngleAxisd{-5.0 * std::numbers::pi / 180.0,
                        Eigen::Vector3d::UnitY()} *
      Eigen::AngleAxisd{3.0 * std::numbers::pi / 180.0,
                        Eigen::Vector3d::UnitX()}};
  const slp::Pose3 true_field2robot{Eigen::Vector3d{0.2, -0.1, 0.5},
                                    true_rotation};
  const auto true_camera2field = (true_field2robot * robot2camera).inverse();

  // Pixel locations the camera sees each tag's corners at from the true pose.
  // Each row is a corner's (u, v).
  std::array tag_observations{problem.real_parameter(4, 2),
                              problem.real_parameter(4, 2)};
  for (auto&& [field2corners, observations] :
       std::views::zip(field2tags, tag_observations)) {
    for (int i = 0; i < 4; ++i) {
      observations.row(i).set_value(
          project(true_camera2field, field2corners[i]).value());
    }
  }

  // Cost
  slp::Real J = 0.0;
  for (const auto& [field2corners, observations] :
       std::views::zip(field2tags, tag_observations)) {
    for (int i = 0; i < 4; ++i) {
      // Cost function is square of reprojection error
      auto error =
          project(camera2field, field2corners[i]) - observations.row(i);
      J += error.squared_norm();
    }
  }

  problem.minimize(J);

  if (problem.solve({.diagnostics = true}) != slp::ExitStatus::SUCCESS) {
    return 1;
  }

  Eigen::Vector3d robot_position = field2robot.translation().value();
  std::println("x = {} m", robot_position.x());
  std::println("y = {} m", robot_position.y());
  std::println("z = {} m", robot_position.z());

  auto q = field2robot.rotation().value();
  std::println("q = ({}, {}, {}, {})", q.w(), q.x(), q.y(), q.z());

  // The pixel noise is independent with a standard deviation of σ pixels, so
  // the observations' covariance is σ²I
  constexpr double σ = 1.0;
  const auto observations =
      slp::block<double>({{tag_observations[0]}, {tag_observations[1]}});
  const Eigen::MatrixXd Σ =
      σ * σ *
      Eigen::MatrixXd::Identity(observations.size(), observations.size());

  // The pose's tangent coordinates are its position in the field frame, then
  // its rotation vector in the robot's frame
  const auto pose_covariance =
      slp::covariance(problem, field2robot, observations, Σ);
  if (!pose_covariance) {
    return 1;
  }

  const Eigen::VectorXd std_dev = pose_covariance->diagonal().cwiseSqrt();
  std::println("position σ = ({}, {}, {}) m", std_dev[0], std_dev[1],
               std_dev[2]);
  std::println("rotation σ = ({}, {}, {}) rad", std_dev[3], std_dev[4],
               std_dev[5]);
}
