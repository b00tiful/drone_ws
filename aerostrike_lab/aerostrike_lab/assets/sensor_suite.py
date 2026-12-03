"""AeroStrike Quad-250 onboard sensor suite for the policy (cinematic warehouse upgrade).

Everything the policy sees besides the goal and its previous action comes from models of real
sensors instead of simulator ground truth:

* level lidar (3 rings x 16 azimuths, 360 deg) - geometry in the ``sensor:`` YAML section, cast by
  ``LevelScanRayCaster``; Gaussian range noise and dropouts are added here;
* forward depth camera, ray-cast (no rendering): pinhole pattern, body-fixed, z-depth image;
* downward rangefinder: one body-fixed ray pointing down;
* optical-flow sensor (PMW3901/PX4Flow style): body-frame horizontal velocity, noise growing with
  speed, invalid outside the rangefinder's working band;
* IMU: gyro with bias random walk, accelerometer gravity direction;
* barometric vertical velocity.

Depth camera and rangefinder share one ray caster (both body-fixed); their rays start at their own
mount points, which this module encodes in the pattern's ray starts.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch

from isaaclab.sensors.ray_caster import patterns
from isaaclab.utils import configclass

try:
    import yaml
except ImportError:  # pragma: no cover - Isaac Lab environments include PyYAML.
    yaml = None


@dataclass(frozen=True)
class SensorSuiteSettings:
    """YAML ``sensors:`` section (see ``configs/quad250_cwu.yaml``)."""

    lidar_noise_std_m: float = 0.02
    lidar_dropout_probability: float = 0.01
    depth_offset_m: tuple[float, float, float] = (0.06, 0.0, 0.045)
    depth_pitch_deg: float = 0.0          # positive = camera looks up
    depth_width: int = 16
    depth_height: int = 12
    depth_horizontal_fov_deg: float = 87.0
    depth_min_range_m: float = 0.1
    depth_max_range_m: float = 8.0
    depth_noise_fraction: float = 0.01
    range_offset_m: tuple[float, float, float] = (0.0, 0.0, -0.02)
    range_min_m: float = 0.05
    range_max_m: float = 8.0
    range_noise_std_m: float = 0.01
    flow_base_noise_mps: float = 0.05
    flow_speed_noise_fraction: float = 0.02
    flow_min_height_m: float = 0.08
    flow_max_height_m: float = 6.0
    flow_scale_mps: float = 3.0
    gyro_noise_std_rad_s: float = 0.01
    gyro_bias_initial_std_rad_s: float = 0.01
    gyro_bias_walk_std_rad_s: float = 0.0005
    gravity_noise_std: float = 0.02
    baro_vertical_velocity_noise_mps: float = 0.05

    @property
    def depth_rays(self) -> int:
        return self.depth_width * self.depth_height

    @property
    def observation_size(self) -> int:
        """Size of the sensor part of the observation excluding the lidar."""
        return self.depth_rays + 1 + 3 + 6 + 1


def load_sensor_suite_settings(config_path: Path | str) -> SensorSuiteSettings:
    """Load the ``sensors:`` section; missing keys keep the code defaults."""
    path = Path(config_path)
    if yaml is None or not path.exists():
        return SensorSuiteSettings()
    with path.open("r", encoding="utf-8") as stream:
        data = (yaml.safe_load(stream) or {}).get("sensors", {}) or {}
    defaults = SensorSuiteSettings()
    values: dict[str, Any] = {}
    for name, default in defaults.__dict__.items():
        if name not in data:
            continue
        raw = data[name]
        if isinstance(default, tuple):
            values[name] = tuple(float(v) for v in raw)
        else:
            values[name] = type(default)(raw)
    return replace(defaults, **values)


def depth_range_pattern(cfg: "DepthRangePatternCfg", device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Pinhole depth rays (row-major, top-left first) followed by one straight-down range ray.

    Directions are in the body frame (x forward, y left, z up); ray starts are the mount points.
    """
    half_h = math.radians(cfg.horizontal_fov_deg) / 2.0
    focal = (cfg.width / 2.0) / math.tan(half_h)
    us = (torch.arange(cfg.width, device=device, dtype=torch.float) + 0.5) - cfg.width / 2.0
    vs = (torch.arange(cfg.height, device=device, dtype=torch.float) + 0.5) - cfg.height / 2.0
    v, u = torch.meshgrid(vs, us, indexing="ij")
    directions = torch.stack((torch.full_like(u, focal), -u, -v), dim=-1).reshape(-1, 3)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    pitch = math.radians(cfg.pitch_deg)  # rotate about y; positive pitch_deg tilts the view up
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    x, z = directions[:, 0].clone(), directions[:, 2].clone()
    directions[:, 0] = cos_p * x - sin_p * z
    directions[:, 2] = sin_p * x + cos_p * z
    down = torch.tensor([[0.0, 0.0, -1.0]], device=device)
    starts = torch.cat(
        (
            torch.tensor(cfg.depth_offset, device=device).expand(directions.shape[0], 3),
            torch.tensor([cfg.range_offset], device=device),
        )
    )
    return starts, torch.cat((directions, down))


@configclass
class DepthRangePatternCfg(patterns.PatternBaseCfg):
    """Ray pattern of the body-fixed depth camera plus downward rangefinder."""

    func: Callable = depth_range_pattern
    width: int = 16
    height: int = 12
    horizontal_fov_deg: float = 87.0
    pitch_deg: float = 0.0
    depth_offset: tuple[float, float, float] = (0.06, 0.0, 0.045)
    range_offset: tuple[float, float, float] = (0.0, 0.0, -0.02)


def make_depth_range_pattern_cfg(settings: SensorSuiteSettings) -> DepthRangePatternCfg:
    return DepthRangePatternCfg(
        width=settings.depth_width,
        height=settings.depth_height,
        horizontal_fov_deg=settings.depth_horizontal_fov_deg,
        pitch_deg=settings.depth_pitch_deg,
        depth_offset=settings.depth_offset_m,
        range_offset=settings.range_offset_m,
    )


@dataclass
class SensorNoiseState:
    """Per-env stochastic state (gyro bias) of the sensor models."""

    settings: SensorSuiteSettings
    num_envs: int
    device: str
    gyro_bias: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        self.gyro_bias = torch.zeros(self.num_envs, 3, device=self.device)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.gyro_bias[env_ids] = torch.randn(len(env_ids), 3, device=self.device) * self.settings.gyro_bias_initial_std_rad_s

    def lidar(self, distances_m: torch.Tensor, max_range_m: float) -> torch.Tensor:
        s = self.settings
        noisy = distances_m + torch.randn_like(distances_m) * s.lidar_noise_std_m
        dropout = torch.rand_like(distances_m) < s.lidar_dropout_probability
        return torch.where(dropout, torch.full_like(noisy, max_range_m), noisy).clamp(0.0, max_range_m)

    def depth(self, z_depth_m: torch.Tensor) -> torch.Tensor:
        s = self.settings
        noisy = z_depth_m * (1.0 + torch.randn_like(z_depth_m) * s.depth_noise_fraction)
        return noisy.clamp(0.0, s.depth_max_range_m)

    def rangefinder(self, range_m: torch.Tensor) -> torch.Tensor:
        s = self.settings
        return (range_m + torch.randn_like(range_m) * s.range_noise_std_m).clamp(s.range_min_m, s.range_max_m)

    def optical_flow(self, velocity_b: torch.Tensor, range_m: torch.Tensor) -> torch.Tensor:
        """(vx, vy, quality) in the body frame; zeros with quality 0 outside the working band."""
        s = self.settings
        horizontal = velocity_b[:, :2]
        sigma = s.flow_base_noise_mps + s.flow_speed_noise_fraction * horizontal.norm(dim=1, keepdim=True)
        flow = horizontal + torch.randn_like(horizontal) * sigma
        valid = ((range_m >= s.flow_min_height_m) & (range_m <= s.flow_max_height_m)).float().unsqueeze(-1)
        return torch.cat((flow * valid, valid), dim=1)

    def imu(self, ang_vel_b: torch.Tensor, projected_gravity_b: torch.Tensor) -> torch.Tensor:
        s = self.settings
        self.gyro_bias += torch.randn_like(self.gyro_bias) * s.gyro_bias_walk_std_rad_s
        gyro = ang_vel_b + self.gyro_bias + torch.randn_like(ang_vel_b) * s.gyro_noise_std_rad_s
        gravity = projected_gravity_b + torch.randn_like(projected_gravity_b) * s.gravity_noise_std
        gravity = gravity / gravity.norm(dim=1, keepdim=True).clamp_min(1.0e-6)
        return torch.cat((gyro, gravity), dim=1)

    def vertical_velocity(self, vz_w: torch.Tensor) -> torch.Tensor:
        return vz_w + torch.randn_like(vz_w) * self.settings.baro_vertical_velocity_noise_mps


__all__ = [
    "DepthRangePatternCfg",
    "SensorNoiseState",
    "SensorSuiteSettings",
    "depth_range_pattern",
    "load_sensor_suite_settings",
    "make_depth_range_pattern_cfg",
]
