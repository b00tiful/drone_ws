"""Batched quadrotor flight controller: desired velocity -> per-rotor thrust and body torque.

The RL policy keeps its velocity-command interface ``(vx, vy, vz)``; this module plays the
role of the on-board flight controller that a real drone runs underneath such a command:

1. velocity loop     a_cmd = Kv (v_des - v), clamped to the airframe's acceleration envelope;
2. thrust vector     f_des = m (a_cmd + g z), tilted at most ``max_tilt_deg``;
3. attitude loop     geometric SO(3) controller (Lee, Leok, McClamroch 2010) tracking the
                     thrust direction and a commanded heading;
4. control allocation X-quad mixer from collective thrust and body torques to four rotor
                     thrusts, clipped to the motor's thrust range;
5. motor dynamics    first-order lag on each rotor's thrust;
6. aerodynamics      quadratic body-frame drag.

Everything is pure torch (no Isaac imports) so the controller can be tested offline with
``scripts/check_flight_controller.py``. Quaternions are (w, x, y, z) as in Isaac Lab.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

try:
    import yaml
except ImportError:  # pragma: no cover - Isaac Lab environments ship PyYAML.
    yaml = None


@dataclass(frozen=True)
class FlightControllerSettings:
    """YAML-backed controller and airframe-actuator parameters (``controller`` section)."""

    velocity_gain: tuple[float, float, float] = (2.5, 2.5, 4.0)
    max_horizontal_accel_mps2: float = 6.0
    max_vertical_accel_mps2: float = 4.0
    max_tilt_deg: float = 35.0
    attitude_natural_freq_rad_s: tuple[float, float, float] = (14.0, 14.0, 5.0)
    attitude_damping_ratio: float = 0.9
    max_yaw_error_rad: float = 0.6
    motor_max_thrust_n: float = 6.5
    motor_time_constant_s: float = 0.03
    yaw_moment_coeff_m: float = 0.016
    drag_coeff_body: tuple[float, float, float] = (0.018, 0.018, 0.048)


def _triple(value: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if not isinstance(value, list | tuple) or len(value) != 3:
        return default
    return float(value[0]), float(value[1]), float(value[2])


def load_flight_controller_settings(config_path: Path | str) -> FlightControllerSettings:
    """Load the ``controller`` section of a robot YAML, falling back to code defaults."""
    path = Path(config_path)
    if yaml is None or not path.exists():
        return FlightControllerSettings()
    with path.open("r", encoding="utf-8") as stream:
        data = (yaml.safe_load(stream) or {}).get("controller", {}) or {}
    d = FlightControllerSettings()
    return FlightControllerSettings(
        velocity_gain=_triple(data.get("velocity_gain"), d.velocity_gain),
        max_horizontal_accel_mps2=float(data.get("max_horizontal_accel_mps2", d.max_horizontal_accel_mps2)),
        max_vertical_accel_mps2=float(data.get("max_vertical_accel_mps2", d.max_vertical_accel_mps2)),
        max_tilt_deg=float(data.get("max_tilt_deg", d.max_tilt_deg)),
        attitude_natural_freq_rad_s=_triple(data.get("attitude_natural_freq_rad_s"), d.attitude_natural_freq_rad_s),
        attitude_damping_ratio=float(data.get("attitude_damping_ratio", d.attitude_damping_ratio)),
        max_yaw_error_rad=float(data.get("max_yaw_error_rad", d.max_yaw_error_rad)),
        motor_max_thrust_n=float(data.get("motor_max_thrust_n", d.motor_max_thrust_n)),
        motor_time_constant_s=float(data.get("motor_time_constant_s", d.motor_time_constant_s)),
        yaw_moment_coeff_m=float(data.get("yaw_moment_coeff_m", d.yaw_moment_coeff_m)),
        drag_coeff_body=_triple(data.get("drag_coeff_body"), d.drag_coeff_body),
    )


def quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (N, 3, 3) from (w, x, y, z) quaternions (N, 4)."""
    w, x, y, z = quat.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(quat.shape[:-1] + (3, 3))


def yaw_from_quat(quat: torch.Tensor) -> torch.Tensor:
    """Heading angle (rad) of (w, x, y, z) quaternions."""
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _vee(skew: torch.Tensor) -> torch.Tensor:
    return torch.stack((skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]), dim=-1)


class QuadrotorFlightController:
    """Velocity + geometric attitude controller with mixer, motor lag and drag, batched over envs."""

    def __init__(
        self,
        settings: FlightControllerSettings,
        mass_kg: torch.Tensor,
        inertia_kgm2: torch.Tensor,
        rotor_positions_m: torch.Tensor,
        rotor_spin: torch.Tensor,
        gravity_mps2: float,
        physics_dt_s: float,
    ) -> None:
        """
        Args:
            mass_kg: (N,) total mass.
            inertia_kgm2: (N, 3, 3) body inertia about the CoM.
            rotor_positions_m: (4, 3) rotor hubs in the body frame.
            rotor_spin: (4,) +1 counter-clockwise seen from above, -1 clockwise.
        """
        device = mass_kg.device
        self.settings = settings
        self.mass = mass_kg
        self.inertia = inertia_kgm2
        self.gravity = gravity_mps2
        self.kv = torch.tensor(settings.velocity_gain, device=device)
        omega = torch.tensor(settings.attitude_natural_freq_rad_s, device=device)
        self.k_rot = omega.square()
        self.k_rate = 2.0 * settings.attitude_damping_ratio * omega
        self.tan_max_tilt = math.tan(math.radians(settings.max_tilt_deg))
        self.motor_alpha = 1.0 - math.exp(-physics_dt_s / max(settings.motor_time_constant_s, 1.0e-6))
        self.drag = torch.tensor(settings.drag_coeff_body, device=device)
        # Allocation: [T, tau_x, tau_y, tau_z]^T = A f. Reaction torque of a CCW rotor is clockwise.
        x, y = rotor_positions_m[:, 0], rotor_positions_m[:, 1]
        allocation = torch.stack((torch.ones_like(x), y, -x, -rotor_spin * settings.yaw_moment_coeff_m), dim=0)
        self.allocation = allocation
        self.allocation_inv = torch.linalg.inv(allocation)
        self.rotor_spin = rotor_spin
        self.rotor_thrust = (mass_kg * gravity_mps2 / 4.0).unsqueeze(-1).repeat(1, 4)

    @property
    def hover_thrust_per_rotor(self) -> torch.Tensor:
        return self.mass * self.gravity / 4.0

    def reset(self, env_ids: torch.Tensor | slice) -> None:
        """Start the selected envs from a steady hover (motors already spinning)."""
        self.rotor_thrust[env_ids] = self.hover_thrust_per_rotor[env_ids].unsqueeze(-1)

    def compute(
        self,
        desired_velocity_w: torch.Tensor,
        desired_yaw: torch.Tensor,
        quat_w: torch.Tensor,
        lin_vel_w: torch.Tensor,
        ang_vel_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance one physics step.

        Returns:
            rotor_thrust: (N, 4) thrust along each rotor's +z after motor lag (N).
            body_force_b: (N, 3) aerodynamic drag in the body frame (N).
            body_torque_b: (N, 3) rotor reaction (yaw) torque in the body frame (N m).
        """
        s = self.settings
        rotation = quat_to_matrix(quat_w)

        # 1. Velocity loop (P + drag feed-forward) -> commanded acceleration within the envelope.
        lin_vel_b = (rotation.transpose(1, 2) @ lin_vel_w.unsqueeze(-1)).squeeze(-1)
        drag_force_b = -self.drag * lin_vel_b.abs() * lin_vel_b
        drag_accel_w = (rotation @ drag_force_b.unsqueeze(-1)).squeeze(-1) / self.mass.unsqueeze(-1)
        accel = self.kv * (desired_velocity_w - lin_vel_w) - drag_accel_w
        horizontal = accel[:, :2]
        h_norm = torch.linalg.norm(horizontal, dim=1, keepdim=True).clamp_min(1.0e-6)
        accel = torch.cat(
            (
                horizontal * (s.max_horizontal_accel_mps2 / h_norm).clamp(max=1.0),
                accel[:, 2:3].clamp(-s.max_vertical_accel_mps2, s.max_vertical_accel_mps2),
            ),
            dim=1,
        )

        # 2. Desired thrust vector with a tilt limit.
        force = self.mass.unsqueeze(-1) * (accel + torch.tensor((0.0, 0.0, self.gravity), device=accel.device))
        force_z = force[:, 2:3].clamp_min(0.2 * self.mass.unsqueeze(-1) * self.gravity)
        f_h = force[:, :2]
        f_h_norm = torch.linalg.norm(f_h, dim=1, keepdim=True).clamp_min(1.0e-6)
        f_h = f_h * (self.tan_max_tilt * force_z / f_h_norm).clamp(max=1.0)
        force = torch.cat((f_h, force_z), dim=1)

        b3 = rotation[:, :, 2]
        collective = (force * b3).sum(dim=1).clamp_min(0.0)

        # 3. Geometric attitude control toward the thrust direction and heading.
        b3_d = force / torch.linalg.norm(force, dim=1, keepdim=True)
        b1_c = torch.stack((torch.cos(desired_yaw), torch.sin(desired_yaw), torch.zeros_like(desired_yaw)), dim=1)
        b2_d = torch.linalg.cross(b3_d, b1_c)
        b2_d = b2_d / torch.linalg.norm(b2_d, dim=1, keepdim=True).clamp_min(1.0e-6)
        b1_d = torch.linalg.cross(b2_d, b3_d)
        rotation_d = torch.stack((b1_d, b2_d, b3_d), dim=2)
        error_rot = 0.5 * _vee(rotation_d.transpose(1, 2) @ rotation - rotation.transpose(1, 2) @ rotation_d)
        error_rot = torch.cat(
            (error_rot[:, :2], error_rot[:, 2:3].clamp(-s.max_yaw_error_rad, s.max_yaw_error_rad)), dim=1
        )
        inertia_omega = (self.inertia @ ang_vel_b.unsqueeze(-1)).squeeze(-1)
        angular_accel = -self.k_rot * error_rot - self.k_rate * ang_vel_b
        torque = (self.inertia @ angular_accel.unsqueeze(-1)).squeeze(-1) + torch.linalg.cross(ang_vel_b, inertia_omega)

        # 4. Mixer with motor saturation; 5. first-order motor lag.
        wrench = torch.cat((collective.unsqueeze(-1), torque), dim=1)
        command = (self.allocation_inv @ wrench.unsqueeze(-1)).squeeze(-1).clamp(0.0, s.motor_max_thrust_n)
        self.rotor_thrust += self.motor_alpha * (command - self.rotor_thrust)

        # 6. Aerodynamics: quadratic drag on the body-frame velocity.
        body_force = drag_force_b
        yaw_torque = (self.rotor_thrust * (-self.rotor_spin * s.yaw_moment_coeff_m)).sum(dim=1)
        body_torque = torch.zeros_like(body_force)
        body_torque[:, 2] = yaw_torque
        return self.rotor_thrust, body_force, body_torque


__all__ = [
    "FlightControllerSettings",
    "QuadrotorFlightController",
    "load_flight_controller_settings",
    "quat_to_matrix",
    "yaw_from_quat",
]
