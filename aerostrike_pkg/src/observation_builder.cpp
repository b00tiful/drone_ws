// Copyright 2026 AeroStrike
//
// Use of this source code is governed by an MIT-style
// license that can be found in the LICENSE file or at
// https://opensource.org/licenses/MIT.

#include "aerostrike_pkg/observation_builder_core.hpp"

#include <chrono>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/range.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>

namespace aerostrike_pkg
{
namespace
{
using geometry_msgs::msg::PointStamped;
using nav_msgs::msg::Odometry;
using sensor_msgs::msg::Image;
using sensor_msgs::msg::Imu;
using sensor_msgs::msg::Range;
using std_msgs::msg::Float32MultiArray;

double declare_double_parameter(
  rclcpp::Node & node, const std::string & name, const double default_value)
{
  node.declare_parameter<double>(name, default_value);
  return node.get_parameter(name).as_double();
}

int declare_int_parameter(rclcpp::Node & node, const std::string & name, const int default_value)
{
  node.declare_parameter<int>(name, default_value);
  return static_cast<int>(node.get_parameter(name).as_int());
}

bool declare_bool_parameter(rclcpp::Node & node, const std::string & name, const bool default_value)
{
  node.declare_parameter<bool>(name, default_value);
  return node.get_parameter(name).as_bool();
}

std::string declare_string_parameter(
  rclcpp::Node & node, const std::string & name, const std::string & default_value)
{
  node.declare_parameter<std::string>(name, default_value);
  return node.get_parameter(name).as_string();
}
}  // namespace

class ObservationBuilder final : public rclcpp::Node
{
public:
  ObservationBuilder()
  : Node("observation_builder")
  {
    const auto odometry_topic =
      declare_string_parameter(*this, "odometry_topic", "/aerostrike/odom");
    const auto ray_distances_topic = declare_string_parameter(
      *this, "ray_distances_topic", "/aerostrike/ray_distances");
    const auto goal_topic = declare_string_parameter(*this, "goal_topic", "/aerostrike/goal");
    const auto previous_action_topic = declare_string_parameter(
      *this, "previous_action_topic", "/aerostrike/policy_action");
    const auto observation_topic = declare_string_parameter(
      *this, "observation_topic", "/aerostrike/policy_observation");
    const double publish_rate_hz = declare_double_parameter(*this, "publish_rate_hz", 50.0);

    config_.ray_count = static_cast<std::size_t>(declare_int_parameter(*this, "ray_count", 24));
    config_.ray_min_range_m = declare_double_parameter(*this, "ray_min_range_m", 0.2);
    config_.ray_max_range_m = declare_double_parameter(*this, "ray_max_range_m", 10.0);
    config_.goal_distance_normalizer_m = declare_double_parameter(
      *this, "goal_distance_normalizer_m", 20.0);
    config_.max_height_m = declare_double_parameter(*this, "max_height_m", 4.0);
    config_.ray_distances_are_normalized = declare_bool_parameter(
      *this, "ray_distances_are_normalized", false);
    config_.twist_is_body_frame = declare_bool_parameter(*this, "twist_is_body_frame", true);

    if (publish_rate_hz <= 0.0) {
      throw std::invalid_argument("publish_rate_hz must be positive");
    }
    observation_mode_ = declare_string_parameter(*this, "observation_mode", "legacy");
    if (observation_mode_ != "legacy" && observation_mode_ != "sensors") {
      throw std::invalid_argument("observation_mode must be 'legacy' or 'sensors'");
    }
    sensor_config_.lidar_count =
      static_cast<std::size_t>(declare_int_parameter(*this, "lidar_count", 48));
    sensor_config_.lidar_max_range_m = declare_double_parameter(*this, "lidar_max_range_m", 12.0);
    sensor_config_.depth_width =
      static_cast<std::size_t>(declare_int_parameter(*this, "depth_width", 16));
    sensor_config_.depth_height =
      static_cast<std::size_t>(declare_int_parameter(*this, "depth_height", 12));
    sensor_config_.depth_max_range_m = declare_double_parameter(*this, "depth_max_range_m", 8.0);
    sensor_config_.range_min_m = declare_double_parameter(*this, "range_min_m", 0.05);
    sensor_config_.range_max_m = declare_double_parameter(*this, "range_max_m", 8.0);
    sensor_config_.flow_scale_mps = declare_double_parameter(*this, "flow_scale_mps", 3.0);
    sensor_config_.goal_distance_normalizer_m = config_.goal_distance_normalizer_m;

    observation_pub_ = create_publisher<Float32MultiArray>(
      observation_topic,
      rclcpp::SensorDataQoS());
    odometry_sub_ = create_subscription<Odometry>(
      odometry_topic,
      rclcpp::SensorDataQoS(),
      [this](const Odometry::SharedPtr msg) {handle_odometry(msg);});
    ray_distances_sub_ = create_subscription<Float32MultiArray>(
      ray_distances_topic,
      rclcpp::SensorDataQoS(),
      [this](const Float32MultiArray::SharedPtr msg) {handle_ray_distances(msg);});
    goal_sub_ = create_subscription<PointStamped>(
      goal_topic,
      rclcpp::QoS(1).reliable().transient_local(),
      [this](const PointStamped::SharedPtr msg) {handle_goal(msg);});
    previous_action_sub_ = create_subscription<Float32MultiArray>(
      previous_action_topic,
      rclcpp::QoS(1).reliable(),
      [this](const Float32MultiArray::SharedPtr msg) {handle_previous_action(msg);});

    if (observation_mode_ == "sensors") {
      create_sensor_subscriptions();
    }

    timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / publish_rate_hz),
      [this]() {publish_observation();});

    RCLCPP_INFO(
      get_logger(),
      "observation_builder ready: %s + %s + %s -> %s[%zu] at %.2f Hz",
      odometry_topic.c_str(),
      ray_distances_topic.c_str(),
      goal_topic.c_str(),
      observation_topic.c_str(),
      expected_observation_size(),
      publish_rate_hz);
  }

private:
  void create_sensor_subscriptions()
  {
    const auto qos = rclcpp::SensorDataQoS();
    lidar_sub_ = create_subscription<Float32MultiArray>(
      declare_string_parameter(*this, "lidar_topic", "/aerostrike/lidar"), qos,
      [this](const Float32MultiArray::SharedPtr msg) {
        if (msg->data.size() == sensor_config_.lidar_count) {
          sensor_input_.lidar_m = msg->data;
          have_lidar_ = true;
        }
      });
    depth_sub_ = create_subscription<Image>(
      declare_string_parameter(*this, "depth_topic", "/aerostrike/depth"), qos,
      [this](const Image::SharedPtr msg) {handle_depth(msg);});
    range_sub_ = create_subscription<Range>(
      declare_string_parameter(*this, "range_topic", "/aerostrike/range_down"), qos,
      [this](const Range::SharedPtr msg) {
        sensor_input_.range_m = msg->range;
        have_range_ = true;
      });
    flow_sub_ = create_subscription<Float32MultiArray>(
      declare_string_parameter(*this, "flow_topic", "/aerostrike/flow"), qos,
      [this](const Float32MultiArray::SharedPtr msg) {
        if (msg->data.size() == 3U) {
          sensor_input_.flow = Vector3{msg->data[0], msg->data[1], msg->data[2]};
          have_flow_ = true;
        }
      });
    imu_sub_ = create_subscription<Imu>(
      declare_string_parameter(*this, "imu_topic", "/aerostrike/imu"), qos,
      [this](const Imu::SharedPtr msg) {
        sensor_input_.gyro =
        Vector3{msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z};
        sensor_input_.specific_force = Vector3{
          msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z};
        have_imu_ = true;
      });
    baro_sub_ = create_subscription<Float32MultiArray>(
      declare_string_parameter(*this, "baro_velocity_topic", "/aerostrike/baro_vz"), qos,
      [this](const Float32MultiArray::SharedPtr msg) {
        if (!msg->data.empty()) {
          sensor_input_.vertical_velocity_mps = msg->data[0];
          have_baro_ = true;
        }
      });
  }

  void handle_depth(const Image::SharedPtr msg)
  {
    const std::size_t count = sensor_config_.depth_width * sensor_config_.depth_height;
    if (msg->encoding != "32FC1" || msg->width != sensor_config_.depth_width ||
      msg->height != sensor_config_.depth_height || msg->data.size() < count * sizeof(float))
    {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Ignoring depth image %ux%u %s; expected %zux%zu 32FC1",
        msg->width, msg->height, msg->encoding.c_str(),
        sensor_config_.depth_width, sensor_config_.depth_height);
      return;
    }
    sensor_input_.depth_m.resize(count);
    for (std::size_t row = 0; row < sensor_config_.depth_height; ++row) {
      const auto * source = msg->data.data() + row * msg->step;
      std::memcpy(
        sensor_input_.depth_m.data() + row * sensor_config_.depth_width, source,
        sensor_config_.depth_width * sizeof(float));
    }
    have_depth_ = true;
  }

  void handle_odometry(const Odometry::SharedPtr msg)
  {
    ObservationBuilderInput next = latest_input_.value_or(ObservationBuilderInput{});
    next.position_w = Vector3{
      msg->pose.pose.position.x,
      msg->pose.pose.position.y,
      msg->pose.pose.position.z,
    };
    next.orientation_wb = Quaternion{
      msg->pose.pose.orientation.x,
      msg->pose.pose.orientation.y,
      msg->pose.pose.orientation.z,
      msg->pose.pose.orientation.w,
    };
    next.linear_velocity = Vector3{
      msg->twist.twist.linear.x,
      msg->twist.twist.linear.y,
      msg->twist.twist.linear.z,
    };
    next.angular_velocity = Vector3{
      msg->twist.twist.angular.x,
      msg->twist.twist.angular.y,
      msg->twist.twist.angular.z,
    };
    latest_input_ = next;
    have_odometry_ = true;
  }

  void handle_ray_distances(const Float32MultiArray::SharedPtr msg)
  {
    if (msg->data.size() != config_.ray_count) {
      RCLCPP_WARN_THROTTLE(
        get_logger(),
        *get_clock(),
        2000,
        "Ignoring ray distance message with %zu values; expected %zu",
        msg->data.size(),
        config_.ray_count);
      return;
    }

    ObservationBuilderInput next = latest_input_.value_or(ObservationBuilderInput{});
    next.ray_distances = msg->data;
    latest_input_ = next;
    have_ray_distances_ = true;
  }

  void handle_goal(const PointStamped::SharedPtr msg)
  {
    ObservationBuilderInput next = latest_input_.value_or(ObservationBuilderInput{});
    next.goal_w = Vector3{msg->point.x, msg->point.y, msg->point.z};
    latest_input_ = next;
    have_goal_ = true;
  }

  void handle_previous_action(const Float32MultiArray::SharedPtr msg)
  {
    if (msg->data.size() != 3U) {
      RCLCPP_WARN_THROTTLE(
        get_logger(),
        *get_clock(),
        2000,
        "Ignoring previous action message with %zu values; expected 3",
        msg->data.size());
      return;
    }

    ObservationBuilderInput next = latest_input_.value_or(ObservationBuilderInput{});
    next.previous_action = msg->data;
    latest_input_ = next;
  }

  void publish_observation()
  {
    if (observation_mode_ == "sensors") {
      publish_sensor_observation();
      return;
    }
    if (!have_odometry_ || !have_ray_distances_ || !have_goal_ || !latest_input_.has_value()) {
      RCLCPP_WARN_THROTTLE(
        get_logger(),
        *get_clock(),
        2000,
        "Waiting for odometry=%s rays=%s goal=%s before publishing policy observations",
        have_odometry_ ? "ready" : "missing",
        have_ray_distances_ ? "ready" : "missing",
        have_goal_ ? "ready" : "missing");
      return;
    }

    try {
      Float32MultiArray msg;
      msg.data = build_policy_observation(config_, latest_input_.value());
      observation_pub_->publish(msg);
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(),
        *get_clock(),
        2000,
        "Failed to build policy observation: %s",
        error.what());
    }
  }

  void publish_sensor_observation()
  {
    const bool ready = have_odometry_ && have_goal_ && have_lidar_ && have_depth_ &&
      have_range_ && have_flow_ && have_imu_ && have_baro_ && latest_input_.has_value();
    if (!ready) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Waiting for sensors: odom=%d goal=%d lidar=%d depth=%d range=%d flow=%d imu=%d baro=%d",
        have_odometry_, have_goal_, have_lidar_, have_depth_, have_range_, have_flow_, have_imu_,
        have_baro_);
      return;
    }
    const ObservationBuilderInput & pose = latest_input_.value();
    sensor_input_.position_w = pose.position_w;
    sensor_input_.orientation_wb = pose.orientation_wb;
    sensor_input_.goal_w = pose.goal_w;
    sensor_input_.previous_action = pose.previous_action;
    try {
      Float32MultiArray msg;
      msg.data = build_sensor_observation(sensor_config_, sensor_input_);
      observation_pub_->publish(msg);
    } catch (const std::exception & error) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000, "Failed to build sensor observation: %s", error.what());
    }
  }

  std::size_t expected_observation_size() const
  {
    if (observation_mode_ == "sensors") {
      return sensor_observation_size(sensor_config_);
    }
    return config_.ray_count + 17U;
  }

  ObservationBuilderConfig config_;
  SensorObservationConfig sensor_config_;
  SensorObservationInput sensor_input_;
  std::string observation_mode_{"legacy"};
  bool have_lidar_{false};
  bool have_depth_{false};
  bool have_range_{false};
  bool have_flow_{false};
  bool have_imu_{false};
  bool have_baro_{false};
  rclcpp::Subscription<Float32MultiArray>::SharedPtr lidar_sub_;
  rclcpp::Subscription<Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<Range>::SharedPtr range_sub_;
  rclcpp::Subscription<Float32MultiArray>::SharedPtr flow_sub_;
  rclcpp::Subscription<Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<Float32MultiArray>::SharedPtr baro_sub_;
  std::optional<ObservationBuilderInput> latest_input_;
  bool have_odometry_{false};
  bool have_ray_distances_{false};
  bool have_goal_{false};

  rclcpp::Publisher<Float32MultiArray>::SharedPtr observation_pub_;
  rclcpp::Subscription<Odometry>::SharedPtr odometry_sub_;
  rclcpp::Subscription<Float32MultiArray>::SharedPtr ray_distances_sub_;
  rclcpp::Subscription<PointStamped>::SharedPtr goal_sub_;
  rclcpp::Subscription<Float32MultiArray>::SharedPtr previous_action_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};
}  // namespace aerostrike_pkg

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<aerostrike_pkg::ObservationBuilder>());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("observation_builder"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
