// Copyright 2026 AeroStrike
//
// Use of this source code is governed by an MIT-style
// license that can be found in the LICENSE file or at
// https://opensource.org/licenses/MIT.

#pragma once

#include <cstddef>
#include <vector>

namespace aerostrike_pkg
{
struct Vector3
{
  double x{0.0};
  double y{0.0};
  double z{0.0};
};

struct Quaternion
{
  double x{0.0};
  double y{0.0};
  double z{0.0};
  double w{1.0};
};

struct ObservationBuilderConfig
{
  std::size_t ray_count{24};
  double ray_min_range_m{0.2};
  double ray_max_range_m{10.0};
  double goal_distance_normalizer_m{20.0};
  double max_height_m{4.0};
  bool ray_distances_are_normalized{false};
  bool twist_is_body_frame{true};
};

struct ObservationBuilderInput
{
  Vector3 position_w;
  Quaternion orientation_wb;
  Vector3 linear_velocity;
  Vector3 angular_velocity;
  Vector3 goal_w;
  std::vector<float> ray_distances;
  std::vector<float> previous_action{0.0F, 0.0F, 0.0F};
};

Vector3 rotate_world_to_body(const Quaternion & orientation_wb, const Vector3 & vector_w);

std::vector<float> build_policy_observation(
  const ObservationBuilderConfig & config,
  const ObservationBuilderInput & input);

// Cinematic warehouse upgrade (CWU) policy: observation from onboard sensor models.
// Layout: lidar (lidar_count) | depth (depth_width * depth_height) | range (1) | flow vx, vy,
// quality (3) | gyro (3) | gravity direction (3) | vertical velocity (1) | goal direction (3) |
// goal distance (1) | previous action (3).
// Matches AeroStrikeNavigationEnv._get_sensor_observations.
struct SensorObservationConfig
{
  std::size_t lidar_count{48};
  double lidar_max_range_m{12.0};
  std::size_t depth_width{16};
  std::size_t depth_height{12};
  double depth_max_range_m{8.0};
  double range_min_m{0.05};
  double range_max_m{8.0};
  double flow_scale_mps{3.0};
  double goal_distance_normalizer_m{40.0};
};

struct SensorObservationInput
{
  std::vector<float> lidar_m;
  std::vector<float> depth_m;  // z-depth, row-major from the top-left pixel; 0 = no return
  double range_m{0.0};
  Vector3 flow;  // body vx, vy [m/s], quality in z (0 or 1)
  Vector3 gyro;  // body angular velocity [rad/s]
  Vector3 specific_force;  // accelerometer [m/s^2]; at rest about (0, 0, +9.81) in the body frame
  double vertical_velocity_mps{0.0};
  Vector3 position_w;
  Quaternion orientation_wb;
  Vector3 goal_w;
  std::vector<float> previous_action{0.0F, 0.0F, 0.0F};
};

std::size_t sensor_observation_size(const SensorObservationConfig & config);

std::vector<float> build_sensor_observation(
  const SensorObservationConfig & config,
  const SensorObservationInput & input);
}  // namespace aerostrike_pkg
