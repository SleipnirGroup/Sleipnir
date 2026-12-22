// Copyright (c) Sleipnir contributors

// Determines a robot's 6-DOF pose from the corner pixel locations of several
// AprilTags when one corner was misdetected.
//
// Glare on a tag moved one detected corner 30 px from where it really is. A
// least squares fit of the reprojection error lets that one corner pull the
// whole pose off. A Huber loss grows only linearly for large errors, so the
// misdetected corner's pull on the pose is bounded, but it still biases the
// pose. A Geman–McClure loss levels off for large errors, so a corner far from
// the fit has almost no pull, and the other seven corners determine the pose.
//
// The Geman–McClure loss isn't convex, so a poor initial guess can converge to
// a wrong pose: far from the fit every corner looks like an outlier. The Huber
// loss is convex in the reprojection error, so its fit is solved first and used
// as the initial guess (a two-step version of graduated non-convexity; Yang et
// al., "Graduated Non-Convexity for Robust Spatial Perception", RA-L 2020).

#include <array>
#include <numbers>
#include <print>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/estimation/robust_loss.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

/// A loss function of a corner's squared reprojection error.
enum class Loss {
  /// Least squares.
  LEAST_SQUARES,
  /// Pseudo-Huber loss.
  PSEUDO_HUBER,
  /// Geman–McClure loss.
  GEMAN_MCCLURE
};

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

/// Finds the robot pose that minimizes the sum of a loss function of the
/// corners' squared reprojection errors, starting from the given initial guess.
///
/// @param robot2camera The camera's pose in the robot frame.
/// @param field2tags Each tag's corners in field space.
/// @param tag_observations The pixel locations each tag's corners were seen at.
///     Each row is a corner's (u, v).
/// @param loss The loss function.
/// @param initial_field2robot The initial guess of the robot pose.
/// @return The robot pose.
/// @throws std::runtime_error if the solver failed.
slp::Pose3<double> solve(
    const slp::Pose3<double>& robot2camera,
    const std::vector<std::array<Eigen::Vector3d, 4>>& field2tags,
    const std::vector<Eigen::Matrix<double, 4, 2>>& tag_observations, Loss loss,
    slp::Pose3<double> initial_field2robot) {
  slp::Problem<double> problem;

  // Robot pose
  auto field2robot = problem.pose3_decision_variable();
  field2robot.translation().set_value(
      initial_field2robot.translation().value());
  field2robot.rotation().set_value(initial_field2robot.rotation().value());

  auto camera2field = (field2robot * robot2camera).inverse();

  // The pseudo-Huber loss's scale is at least the detection noise, which is
  // about 1 px for AprilTags
  constexpr double δ = 1.0;

  // The Geman–McClure loss's scale is a few times the detection noise
  constexpr double c = 2.0;

  slp::Real J = 0.0;
  for (const auto& [field2corners, observations] :
       std::views::zip(field2tags, tag_observations)) {
    for (int i = 0; i < 4; ++i) {
      auto error =
          project(camera2field, field2corners[i]) - observations.row(i);
      auto r_sq = error.squared_norm();
      if (loss == Loss::LEAST_SQUARES) {
        J += r_sq;
      } else if (loss == Loss::PSEUDO_HUBER) {
        J += slp::pseudo_huber_loss(r_sq, δ);
      } else {
        J += slp::geman_mcclure_loss(r_sq, c);
      }
    }
  }

  problem.minimize(J);

  if (problem.solve() != slp::ExitStatus::SUCCESS) {
    throw std::runtime_error("Solver failed.");
  }

  return slp::Pose3{field2robot.translation().value(),
                    field2robot.rotation().value()};
}

int main() {
  // Robot is ENU, cameras are SDE
  const slp::Pose3 robot2camera{Eigen::Vector3d::Zero(),
                                Eigen::Quaterniond{Eigen::Matrix3d{
                                    {0, 0, 1},
                                    {-1, 0, 0},
                                    {0, -1, 0},
                                }}};

  // Corners of each AprilTag in field space. The tags face the robot (−x). Each
  // tag's corners are in the AprilTag library's order: bottom-left,
  // bottom-right, top-right, then top-left in the image.
  const std::vector field2tags{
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
  const Eigen::Vector3d true_position{0.2, -0.1, 0.5};
  const Eigen::Quaterniond true_rotation{
      Eigen::AngleAxisd{10.0 * std::numbers::pi / 180.0,
                        Eigen::Vector3d::UnitZ()} *
      Eigen::AngleAxisd{-5.0 * std::numbers::pi / 180.0,
                        Eigen::Vector3d::UnitY()} *
      Eigen::AngleAxisd{3.0 * std::numbers::pi / 180.0,
                        Eigen::Vector3d::UnitX()}};
  const slp::Pose3 true_field2robot{true_position, true_rotation};
  const auto true_camera2field = (true_field2robot * robot2camera).inverse();

  // Pixel locations the camera sees each tag's corners at from the true pose.
  // Each row is a corner's (u, v).
  std::vector<Eigen::Matrix<double, 4, 2>> tag_observations;
  for (const auto& field2corners : field2tags) {
    auto& observations = tag_observations.emplace_back();
    for (int i = 0; i < 4; ++i) {
      observations.row(i) =
          project(true_camera2field, field2corners[i]).value();
    }
  }

  // Glare moves the second tag's top-left corner detection 30 px
  tag_observations[1].row(3) += Eigen::RowVector2d{24.0, 18.0};

  // The least squares and Huber fits start from the field origin with no
  // rotation. The Geman–McClure fit starts from the Huber fit.
  const slp::Pose3 field_origin{Eigen::Vector3d::Zero(),
                                Eigen::Quaterniond::Identity()};
  auto least_squares_field2robot =
      solve(robot2camera, field2tags, tag_observations, Loss::LEAST_SQUARES,
            field_origin);
  auto huber_field2robot = solve(robot2camera, field2tags, tag_observations,
                                 Loss::PSEUDO_HUBER, field_origin);
  auto geman_mcclure_field2robot =
      solve(robot2camera, field2tags, tag_observations, Loss::GEMAN_MCCLURE,
            huber_field2robot);

  for (auto [name, field2robot] :
       {std::pair{"Least squares", least_squares_field2robot},
        std::pair{"Huber", huber_field2robot},
        std::pair{"Geman–McClure", geman_mcclure_field2robot}}) {
    Eigen::Vector3d robot_position = field2robot.translation().value();
    auto q = field2robot.rotation().value();

    double position_error = (robot_position - true_position).norm();
    double rotation_error = q.angularDistance(true_rotation);

    std::println("{}", name);
    std::println("  x = {} m", robot_position.x());
    std::println("  y = {} m", robot_position.y());
    std::println("  z = {} m", robot_position.z());
    std::println("  q = ({}, {}, {}, {})", q.w(), q.x(), q.y(), q.z());
    std::println("  position error = {} cm", 100.0 * position_error);
    std::println("  rotation error = {}°",
                 rotation_error * 180.0 / std::numbers::pi);
  }
}
