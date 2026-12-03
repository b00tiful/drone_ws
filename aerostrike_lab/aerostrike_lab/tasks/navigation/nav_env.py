"""AeroStrike Isaac Lab DirectRLEnv skeleton for goal-directed quadrotor navigation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCaster, MultiMeshRayCasterCfg
from isaaclab.utils.math import quat_apply_yaw
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, subtract_frame_transforms

from aerostrike_lab.assets.quad250 import load_quad250_settings
from aerostrike_lab.assets.quadrotor import make_lidar_pattern_cfg
from aerostrike_lab.assets.sensor_suite import (
    SensorNoiseState,
    depth_range_pattern,
    load_sensor_suite_settings,
    make_depth_range_pattern_cfg,
)
from aerostrike_lab.control.flight_controller import (
    QuadrotorFlightController,
    load_flight_controller_settings,
    yaw_from_quat,
)
from aerostrike_lab.scenes.racks import load_rack_settings, sample_rack_layout, sample_rack_routes
from aerostrike_lab.scenes.warehouse import (
    load_warehouse_scene_settings,
    sample_routes,
    sample_warehouse_layout,
    spawn_warehouse_scene,
)
from aerostrike_lab.tasks.navigation.nav_env_cfg import AeroStrikeNavigationEnvCfg


class LevelScanRayCaster(MultiMeshRayCaster):
    """Multi-mesh ray caster whose ``"yaw"`` alignment is a level, heading-relative scan.

    Isaac Lab's ``"yaw"`` alignment yaws only the ray *origins* and keeps the ray *directions* in
    the world frame (it is meant for downward height scanners). A horizontal range scanner on a
    tilting drone needs the directions yawed with the heading and roll/pitch removed, which is what
    an IMU-stabilised lidar reports. ``"base"`` and ``"world"`` alignments are unchanged.
    """

    def _update_ray_infos(self, env_ids):
        super()._update_ray_infos(env_ids)
        if self.cfg.ray_alignment == "yaw":
            quat_w = self._data.quat_w[env_ids]
            self._ray_directions_w[env_ids] = quat_apply_yaw(
                quat_w.repeat(1, self.num_rays), self.ray_directions[env_ids]
            )


class AeroStrikeNavigationEnv(DirectRLEnv):
    """Minimal DirectRLEnv lifecycle for AeroStrike navigation."""

    cfg: AeroStrikeNavigationEnvCfg

    def __init__(self, cfg: AeroStrikeNavigationEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        super().__init__(cfg, render_mode, **kwargs)
        if self.cfg.clearance_margin_m <= 0.0:
            raise ValueError("clearance_margin_m must be positive")

        action_dim = gym.spaces.flatdim(self.single_action_space)
        self._actions = torch.zeros(self.num_envs, action_dim, device=self.device)
        self._previous_actions = torch.zeros_like(self._actions)
        self._desired_velocity_b = torch.zeros_like(self._actions)
        self._desired_velocity_w = torch.zeros_like(self._actions)
        self._root_velocity_command_w = torch.zeros(self.num_envs, 6, device=self.device)
        self._desired_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._previous_goal_distance = torch.zeros(self.num_envs, device=self.device)
        self._goal_distance = torch.zeros(self.num_envs, device=self.device)
        self._min_ray_distance_m = torch.full(
            (self.num_envs,),
            self.cfg.ray_sensor_settings.max_range_m,
            dtype=torch.float,
            device=self.device,
        )
        self._reached_goal = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Hover finish: steps spent inside the hold sphere below the hold speed.
        self._hold_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._captured = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._out_of_bounds = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._holding = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._hold_steps_required = max(1, round(self.cfg.hold_time_s / self.step_dt))
        self._sensor_noise: SensorNoiseState | None = None
        if self.cfg.observation_mode == "sensors":
            self._sensor_noise = SensorNoiseState(self._sensor_settings, self.num_envs, self.device)
            # z-depth = range x cos(angle to the optical axis), per depth pixel.
            _, directions = depth_range_pattern(make_depth_range_pattern_cfg(self._sensor_settings), self.device)
            pitch = math.radians(self._sensor_settings.depth_pitch_deg)
            axis = torch.tensor((math.cos(pitch), 0.0, math.sin(pitch)), device=self.device)
            self._depth_axis_cos = (directions[:-1] @ axis).unsqueeze(0)
        self._episode_success_step = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "progress",
                "goal_entry",
                "forward_velocity",
                "overspeed",
                "clearance_margin",
                "proximity",
                "collision",
                "success",
                "instability",
                "action_smoothness",
                "vertical_velocity",
                "alive",
                "hold",
                "approach",
                "altitude",
                "bounds",
                "hover_shaping",
            ]
        }
        self._episode_closest_goal_distance_m = torch.full(
            (self.num_envs,),
            torch.inf,
            dtype=torch.float,
            device=self.device,
        )
        self._episode_speed_at_closest_goal_mps = torch.zeros(
            self.num_envs,
            dtype=torch.float,
            device=self.device,
        )
        self._episode_min_ray_distance_m = torch.full_like(
            self._min_ray_distance_m,
            self.cfg.ray_sensor_settings.max_range_m,
        )
        self._episode_clearance_violation_steps = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )
        self._episode_steps = torch.zeros_like(self._episode_clearance_violation_steps)
        self._episode_speed_at_worst_clearance_mps = torch.zeros(
            self.num_envs,
            dtype=torch.float,
            device=self.device,
        )
        self._episode_goal_distance_at_worst_clearance_m = torch.zeros_like(
            self._episode_speed_at_worst_clearance_mps
        )
        self._episode_saturated_action_components = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )
        self._episode_action_components = torch.zeros_like(self._episode_saturated_action_components)
        self._episode_collision_step = torch.full_like(self._episode_saturated_action_components, -1)
        self._completed_episode_diagnostics = {
            "success": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            "collision": torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            "final_goal_distance_m": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
            "closest_goal_distance_m": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
            "speed_at_closest_goal_mps": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
            "min_ray_distance_m": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
            "clearance_violation_steps": torch.zeros(
                self.num_envs,
                dtype=torch.long,
                device=self.device,
            ),
            "episode_steps": torch.zeros(self.num_envs, dtype=torch.long, device=self.device),
            "worst_clearance_deficit_m": torch.zeros(
                self.num_envs,
                dtype=torch.float,
                device=self.device,
            ),
            "speed_at_worst_clearance_mps": torch.zeros(
                self.num_envs,
                dtype=torch.float,
                device=self.device,
            ),
            "goal_distance_at_worst_clearance_m": torch.zeros(
                self.num_envs,
                dtype=torch.float,
                device=self.device,
            ),
            "saturated_action_components": torch.zeros(
                self.num_envs,
                dtype=torch.long,
                device=self.device,
            ),
            "action_components": torch.zeros(self.num_envs, dtype=torch.long, device=self.device),
            "collision_step": torch.full(
                (self.num_envs,),
                -1,
                dtype=torch.long,
                device=self.device,
            ),
            "success_step": torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device),
            "mean_speed_mps": torch.zeros(self.num_envs, dtype=torch.float, device=self.device),
        }
        self._episode_speed_sum = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self._completed_episode_reward_sums = {
            key: torch.zeros_like(value) for key, value in self._episode_sums.items()
        }
        self._layout_seed_by_env = torch.tensor(
            [self._layout_seed_for_env(env_index) for env_index in range(self.num_envs)],
            dtype=torch.long,
            device=self.device,
        )

        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._route_bank = self._route_bank.to(self.device)
        self._route_count = self._route_count.to(self.device)
        self._desired_yaw = torch.zeros(self.num_envs, device=self.device)
        self._flight_controller: QuadrotorFlightController | None = None
        if self.cfg.control_mode == "physics":
            self._setup_flight_controller()
        else:
            self._prop_body_ids = self._robot.find_bodies("m.*_prop")[0]
            self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum()
            self._hover_force_per_prop = (
                self._robot_mass * self._gravity_magnitude * self.cfg.hover_thrust_scale / len(self._prop_body_ids)
            )

    def _setup_flight_controller(self) -> None:
        """Build the onboard flight controller from the simulated mass/inertia and the CAD rotor layout."""
        robot = load_quad250_settings(self.cfg.robot_config_path)
        body_ids = self._robot.find_bodies(robot.root_link)[0]
        rotor_ids = self._robot.find_bodies(list(robot.rotor_links), preserve_order=True)[0]
        self._wrench_body_ids = body_ids + rotor_ids
        masses = self._robot.root_physx_view.get_masses().to(self.device)
        inertias = self._robot.root_physx_view.get_inertias().to(self.device)
        com = torch.tensor(robot.body_com_m, device=self.device)
        rotor_positions = torch.tensor(robot.rotor_positions_m, device=self.device) - com
        self._flight_controller = QuadrotorFlightController(
            settings=load_flight_controller_settings(self.cfg.robot_config_path),
            mass_kg=masses.sum(dim=1),
            inertia_kgm2=inertias[:, body_ids[0]].reshape(self.num_envs, 3, 3),
            rotor_positions_m=rotor_positions,
            rotor_spin=torch.tensor(robot.rotor_spin, device=self.device),
            gravity_mps2=float(self._gravity_magnitude),
            physics_dt_s=self.physics_dt,
        )
        self._wrench_forces = torch.zeros(self.num_envs, len(self._wrench_body_ids), 3, device=self.device)
        self._wrench_torques = torch.zeros_like(self._wrench_forces)

    def _setup_scene(self) -> None:
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot

        self._ray_caster = LevelScanRayCaster(self._make_raycaster_cfg())
        self.scene.sensors["ray_caster"] = self._ray_caster
        self._body_caster: MultiMeshRayCaster | None = None
        if self.cfg.observation_mode == "sensors":
            self._sensor_settings = load_sensor_suite_settings(self.cfg.robot_config_path)
            self._body_caster = MultiMeshRayCaster(self._make_body_caster_cfg())
            self.scene.sensors["body_caster"] = self._body_caster
        self._contact_sensor: ContactSensor | None = None
        if self.cfg.contact_force_threshold_n > 0.0:
            self._contact_sensor = ContactSensor(
                ContactSensorCfg(prim_path=f"{self.cfg.robot.prim_path.rstrip('/')}/.*", history_length=self.cfg.decimation)
            )
            self.scene.sensors["contact"] = self._contact_sensor

        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        # Warehouses are spawned after cloning and outside /World/envs: clones inherit env_0 and
        # PhysX replicates only env_0's subtree, so per-env layouts under env_i would be mixed with
        # env_0's obstacles and lack their own colliders.
        self._warehouse_layouts = []
        scene_settings = load_warehouse_scene_settings(self.cfg.warehouse_scene_config_path)
        if self.cfg.warehouse_scene_variant == "nvidia":
            self._setup_nvidia_warehouses(scene_settings)
            return
        racks = self.cfg.warehouse_scene_variant == "racks"
        rack_settings = load_rack_settings(self.cfg.warehouse_scene_config_path) if racks else None
        env_origins = self.scene.env_origins.detach().cpu().tolist()
        for env_index in range(self.cfg.scene.num_envs):
            root_prim_path = self._warehouse_root_for_env(env_index)
            origin = tuple(float(v) for v in env_origins[env_index])
            sim_utils.create_prim(root_prim_path.rsplit("/", 1)[0], "Xform", translation=origin)
            sim_utils.create_prim(f"/World/Visuals/env_{env_index}", "Xform", translation=origin)
            if rack_settings is not None:
                layout = sample_rack_layout(
                    scene_settings, rack_settings, seed=self._layout_seed_for_env(env_index), root_prim_path=root_prim_path
                )
            else:
                layout = sample_warehouse_layout(
                    settings=scene_settings,
                    seed=self._layout_seed_for_env(env_index),
                    root_prim_path=root_prim_path,
                    scene_variant=self.cfg.warehouse_scene_variant,
                )
            self._warehouse_layouts.append(spawn_warehouse_scene(layout))
        self._warehouse_layout = self._warehouse_layouts[0]

        # Route bank per env: entry 0 is the layout's own route (used when routes_per_layout == 1).
        if rack_settings is not None:
            # Canonical route first (the layout's own), then a random bank for training.
            banks = []
            for i, layout in enumerate(self._warehouse_layouts):
                own = (tuple(layout.start_position[:2]), tuple(layout.goal_position[:2]))
                train_racks = replace(rack_settings, route_min_distance_m=rack_settings.train_route_min_distance_m)
                extra = [] if self.cfg.routes_per_layout <= 1 else sample_rack_routes(
                    layout, train_racks, self.cfg.routes_per_layout - 1, layout.seed * 7919 + i + 1
                )
                banks.append([own] + extra)
        else:
            banks = [sample_routes(layout, self.cfg.routes_per_layout, layout.seed * 7919 + i)
                     for i, layout in enumerate(self._warehouse_layouts)]
        size = max(len(bank) for bank in banks)
        self._route_bank = torch.tensor(
            [[bank[k % len(bank)] for k in range(size)] for bank in banks], dtype=torch.float
        )  # (num_envs, routes, 2 [start, goal], 2 [x, y]); moved to the device in __init__
        self._route_count = torch.tensor([len(bank) for bank in banks], dtype=torch.long)

        settings = self._warehouse_layout.settings
        light_cfg = sim_utils.DomeLightCfg(
            intensity=settings.light_intensity * settings.ambient_light_intensity_scale,
            color=settings.light_color,
        )
        light_cfg.func("/World/AmbientLight", light_cfg)

    def _setup_nvidia_warehouses(self, scene_settings) -> None:
        """Reference the real NVIDIA warehouse once per env; routes come from the routes YAML."""
        import yaml
        from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

        from aerostrike_lab.scenes.warehouse import WarehouseLayout

        with Path(self.cfg.warehouse_scene_config_path).open("r", encoding="utf-8") as stream:
            nvidia = (yaml.safe_load(stream) or {}).get("nvidia", {})
        usd = str(nvidia["usd"])
        url = usd if "://" in usd or usd.startswith("/") else f"{ISAAC_NUCLEUS_DIR}/Environments/{usd}"
        routes_path = Path(nvidia["routes_config"])
        if not routes_path.is_absolute():
            routes_path = Path(self.cfg.warehouse_scene_config_path).resolve().parents[1] / routes_path
        with routes_path.open("r", encoding="utf-8") as stream:
            routes = [((float(r["start"][0]), float(r["start"][1])), (float(r["goal"][0]), float(r["goal"][1])))
                      for r in yaml.safe_load(stream)["routes"]]
        stage = sim_utils.get_current_stage()
        env_origins = self.scene.env_origins.detach().cpu().tolist()
        self._warehouse_layouts = []
        banks = []
        for env_index in range(self.cfg.scene.num_envs):
            root_prim_path = self._warehouse_root_for_env(env_index)
            origin = tuple(float(v) for v in env_origins[env_index])
            sim_utils.create_prim(root_prim_path.rsplit("/", 1)[0], "Xform", translation=origin)
            stage.DefinePrim(root_prim_path, "Xform").GetReferences().AddReference(url)
            bank = routes[env_index % len(routes):] + routes[: env_index % len(routes)]
            banks.append(bank)
            (sx, sy), (gx, gy) = bank[0]
            self._warehouse_layouts.append(WarehouseLayout(
                root_prim_path=root_prim_path, settings=scene_settings, seed=env_index, obstacles=(),
                start_position=(sx, sy, scene_settings.target_altitude_m),
                goal_position=(gx, gy, scene_settings.target_altitude_m),
            ))
        self._warehouse_layout = self._warehouse_layouts[0]
        self._route_bank = torch.tensor(banks, dtype=torch.float)
        self._route_count = torch.full((self.cfg.scene.num_envs,), len(routes), dtype=torch.long)
        light_cfg = sim_utils.DomeLightCfg(
            intensity=scene_settings.light_intensity * scene_settings.ambient_light_intensity_scale,
            color=scene_settings.light_color,
        )
        light_cfg.func("/World/AmbientLight", light_cfg)

    def _layout_seed_for_env(self, env_index: int) -> int:
        seeds = tuple(self.cfg.warehouse_layout_seeds)
        if len(seeds) == 0:
            return int(self.cfg.warehouse_layout_seed)
        return int(seeds[env_index % len(seeds)])

    def _warehouse_root_for_env(self, env_index: int) -> str:
        root = self.cfg.warehouse_root_prim_path.rstrip("/")
        if "/env_0/" in root:
            return root.replace("/env_0/", f"/env_{env_index}/", 1)
        return f"/World/Warehouses/env_{env_index}/Warehouse"

    def get_completed_episode_diagnostics(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return snapshots captured immediately before the selected environments reset."""
        diagnostics = {
            "layout_seed": self._layout_seed_by_env[env_ids].clone(),
            **{
                key: value[env_ids].clone()
                for key, value in self._completed_episode_diagnostics.items()
            },
        }
        diagnostics.update(
            {
                f"reward/{key}": value[env_ids].clone()
                for key, value in self._completed_episode_reward_sums.items()
            }
        )
        return diagnostics

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._previous_actions = self._actions.clone()
        self._actions = actions.clone().clamp(-1.0, 1.0)
        self._desired_velocity_b = self._actions * self.cfg.action_velocity_limit_mps
        self._desired_velocity_b[:, 2] = (
            self._actions[:, 2] * self.cfg.action_vertical_velocity_limit_mps
        )
        if self._flight_controller is None:
            self._desired_velocity_w = quat_apply(self._robot.data.root_quat_w, self._desired_velocity_b)
            return
        # Physics mode: the command is expressed in the heading frame (yaw only), as a real
        # velocity-mode flight controller interprets body-frame setpoints on a tilted airframe.
        yaw = yaw_from_quat(self._robot.data.root_quat_w)
        cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
        vx, vy = self._desired_velocity_b[:, 0], self._desired_velocity_b[:, 1]
        self._desired_velocity_w = torch.stack(
            (cos_yaw * vx - sin_yaw * vy, sin_yaw * vx + cos_yaw * vy, self._desired_velocity_b[:, 2]), dim=1
        )
        if self.cfg.yaw_mode == "goal":
            goal_delta = self._desired_pos_w[:, :2] - self._robot.data.root_pos_w[:, :2]
            far = torch.linalg.norm(goal_delta, dim=1) > self.cfg.yaw_freeze_radius_m
            goal_yaw = torch.atan2(goal_delta[:, 1], goal_delta[:, 0])
            self._desired_yaw = torch.where(far, goal_yaw, self._desired_yaw)
        if self.cfg.goal_capture_radius_m > 0.0:
            # Optional goal capture (off in training): inside the radius a P position-hold replaces the
            # policy's velocity command, like a waypoint-acceptance + position-hold mode on a real FCU.
            to_goal = self._desired_pos_w - self._robot.data.root_pos_w
            self._captured |= torch.linalg.norm(to_goal, dim=1) <= self.cfg.goal_capture_radius_m
            hold_velocity = to_goal * self.cfg.goal_capture_gain
            speed = torch.linalg.norm(hold_velocity, dim=1, keepdim=True)
            hold_velocity = hold_velocity * (self.cfg.goal_capture_max_speed_mps / speed.clamp_min(1e-6)).clamp(max=1.0)
            self._desired_velocity_w = torch.where(self._captured.unsqueeze(1), hold_velocity, self._desired_velocity_w)

    def _apply_action(self) -> None:
        if self._flight_controller is not None:
            data = self._robot.data
            rotor_thrust, body_force_b, body_torque_b = self._flight_controller.compute(
                self._desired_velocity_w, self._desired_yaw, data.root_quat_w, data.root_lin_vel_w, data.root_ang_vel_b
            )
            self._wrench_forces.zero_()
            self._wrench_torques.zero_()
            self._wrench_forces[:, 0] = body_force_b
            self._wrench_torques[:, 0] = body_torque_b
            self._wrench_forces[:, 1:, 2] = rotor_thrust
            self._robot.permanent_wrench_composer.set_forces_and_torques(
                forces=self._wrench_forces,
                torques=self._wrench_torques,
                body_ids=self._wrench_body_ids,
            )
            return
        self._root_velocity_command_w[:, :3] = self._desired_velocity_w
        self._root_velocity_command_w[:, 3:] = 0.0
        self._robot.write_root_velocity_to_sim(self._root_velocity_command_w)

        forces = torch.zeros(self.num_envs, len(self._prop_body_ids), 3, device=self.device)
        torques = torch.zeros_like(forces)
        forces[..., 2] = self._hover_force_per_prop
        self._robot.permanent_wrench_composer.set_forces_and_torques(
            forces=forces,
            torques=torques,
            body_ids=self._prop_body_ids,
        )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        if self._sensor_noise is not None:
            return {"policy": self._get_sensor_observations()}
        goal_pos_b, _ = subtract_frame_transforms(
            self._robot.data.root_pos_w,
            self._robot.data.root_quat_w,
            self._desired_pos_w,
        )
        goal_distance = torch.linalg.norm(goal_pos_b, dim=1, keepdim=True)
        goal_direction_b = goal_pos_b / goal_distance.clamp_min(1.0e-6)
        normalized_goal_distance = (goal_distance / self.cfg.goal_distance_normalizer_m).clamp(0.0, 1.0)
        ray_distances = self._get_normalized_ray_distances()
        height = self._robot.data.root_pos_w[:, 2:3] / self.cfg.max_height_m

        obs = torch.cat(
            [
                ray_distances,
                self._robot.data.root_lin_vel_b,
                self._robot.data.root_ang_vel_b,
                self._robot.data.projected_gravity_b,
                goal_direction_b,
                normalized_goal_distance,
                self._previous_actions,
                height.clamp(0.0, 1.0),
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _goal_features(self) -> torch.Tensor:
        """Goal direction in the body frame (3) and normalised distance (1); ground-truth pose."""
        goal_pos_b, _ = subtract_frame_transforms(
            self._robot.data.root_pos_w, self._robot.data.root_quat_w, self._desired_pos_w
        )
        goal_distance = torch.linalg.norm(goal_pos_b, dim=1, keepdim=True)
        direction = goal_pos_b / goal_distance.clamp_min(1.0e-6)
        return torch.cat((direction, (goal_distance / self.cfg.goal_distance_normalizer_m).clamp(0.0, 1.0)), dim=1)

    def get_sensor_readings(self) -> dict[str, torch.Tensor]:
        """Noisy sensor readings in physical units (also used by the ROS bridge and the renderer)."""
        assert self._sensor_noise is not None and self._body_caster is not None
        s = self._sensor_settings
        noise = self._sensor_noise
        max_lidar = self.cfg.ray_sensor_settings.max_range_m
        lidar = noise.lidar(self._get_ray_distances_m(), max_lidar)
        ranges = self._body_caster_ranges_m()
        depth = noise.depth(ranges[:, :-1].clamp(max=s.depth_max_range_m) * self._depth_axis_cos)
        depth = torch.where(ranges[:, :-1] < s.depth_min_range_m, torch.zeros_like(depth), depth)
        range_down = noise.rangefinder(ranges[:, -1:])
        data = self._robot.data
        flow = noise.optical_flow(data.root_lin_vel_b, range_down[:, 0])
        imu = noise.imu(data.root_ang_vel_b, data.projected_gravity_b)
        vz = noise.vertical_velocity(data.root_lin_vel_w[:, 2:3])
        return {"lidar": lidar, "depth": depth, "range": range_down, "flow": flow, "imu": imu, "vz": vz}

    def _get_sensor_observations(self) -> torch.Tensor:
        s = self._sensor_settings
        r = self.get_sensor_readings()
        flow = torch.cat((r["flow"][:, :2] / s.flow_scale_mps, r["flow"][:, 2:]), dim=1)
        return torch.cat(
            (
                r["lidar"] / self.cfg.ray_sensor_settings.max_range_m,
                r["depth"] / s.depth_max_range_m,
                r["range"] / s.range_max_m,
                flow,
                r["imu"],
                r["vz"],
                self._goal_features(),
                self._previous_actions,
            ),
            dim=-1,
        )

    def _body_caster_ranges_m(self) -> torch.Tensor:
        """Ranges along the depth-camera and rangefinder rays (last column = rangefinder)."""
        s = self._sensor_settings
        caster = self._body_caster
        far = max(s.depth_max_range_m, s.range_max_m)
        hits = caster.data.ray_hits_w
        if hits is None or caster.data.pos_w is None:
            return torch.full((self.num_envs, s.depth_rays + 1), far, device=self.device)
        starts_w = caster.data.pos_w.unsqueeze(1) + quat_apply(
            caster.data.quat_w.unsqueeze(1).expand(-1, caster.num_rays, -1).reshape(-1, 4),
            caster.ray_starts.reshape(-1, 3),
        ).reshape(self.num_envs, caster.num_rays, 3)
        ranges = torch.linalg.norm(hits - starts_w, dim=-1)
        return torch.nan_to_num(ranges, nan=far, posinf=far, neginf=far).clamp(max=far)

    def _get_rewards(self) -> torch.Tensor:
        goal_delta_w = self._desired_pos_w - self._robot.data.root_pos_w
        goal_distance = torch.linalg.norm(goal_delta_w, dim=1)
        goal_direction_w = goal_delta_w / goal_distance.unsqueeze(-1).clamp_min(1.0e-6)
        progress = self._previous_goal_distance - goal_distance
        goal_entry_width = max(self.cfg.goal_entry_distance_m - self.cfg.goal_radius_m, 0.0)
        if goal_entry_width > 0.0:
            previous_entry_distance = (self._previous_goal_distance - self.cfg.goal_radius_m).clamp(
                0.0,
                goal_entry_width,
            )
            current_entry_distance = (goal_distance - self.cfg.goal_radius_m).clamp(0.0, goal_entry_width)
            goal_entry_progress = previous_entry_distance - current_entry_distance
        else:
            goal_entry_progress = torch.zeros_like(goal_distance)
        goal_entry_weight = self.cfg.goal_entry_progress_weight
        if self.cfg.goal_entry_progress_ramp_steps > 0:
            goal_entry_weight *= min(
                float(self.common_step_counter) / float(self.cfg.goal_entry_progress_ramp_steps),
                1.0,
            )
        forward_velocity = torch.sum(self._robot.data.root_lin_vel_w * goal_direction_w, dim=1).clamp_min(0.0)
        speed_score = (forward_velocity / self.cfg.target_speed_mps).clamp(0.0, 1.5)
        if self.cfg.approach_zone_m > 0.0:
            speed_score = speed_score * (goal_distance / self.cfg.approach_zone_m).clamp(0.0, 1.0)
        overspeed = (forward_velocity - self.cfg.target_speed_mps).clamp_min(0.0)

        ray_distances_m = self._get_ray_distances_m()
        self._min_ray_distance_m = ray_distances_m.min(dim=1).values
        clearance_deficit_m = (self.cfg.clearance_margin_m - self._min_ray_distance_m).clamp_min(0.0)
        proximity_ratio = (
            (self.cfg.proximity_distance_m - self._min_ray_distance_m) / self.cfg.proximity_distance_m
        ).clamp(0.0, 1.0)
        proximity_speed_multiplier = (
            1.0 + self.cfg.proximity_speed_scale * forward_velocity / self.cfg.target_speed_mps
        )
        self._collision = self._detect_collision()
        if self.cfg.success_mode == "reach":
            self._reached_goal = goal_distance <= self.cfg.goal_radius_m

        root_speed = torch.linalg.norm(self._robot.data.root_lin_vel_w, dim=1)
        self._episode_speed_sum += root_speed
        braking_limit = torch.sqrt(2.0 * self.cfg.approach_brake_accel_mps2 * goal_distance)
        approach_excess = (root_speed - braking_limit).clamp_min(0.0)
        closer_to_goal = goal_distance < self._episode_closest_goal_distance_m
        self._episode_closest_goal_distance_m = torch.minimum(
            self._episode_closest_goal_distance_m,
            goal_distance,
        )
        self._episode_speed_at_closest_goal_mps = torch.where(
            closer_to_goal,
            root_speed,
            self._episode_speed_at_closest_goal_mps,
        )
        closer_to_obstacle = torch.logical_or(
            self._episode_steps == 0,
            self._min_ray_distance_m < self._episode_min_ray_distance_m,
        )
        self._episode_speed_at_worst_clearance_mps = torch.where(
            closer_to_obstacle,
            root_speed,
            self._episode_speed_at_worst_clearance_mps,
        )
        self._episode_goal_distance_at_worst_clearance_m = torch.where(
            closer_to_obstacle,
            goal_distance,
            self._episode_goal_distance_at_worst_clearance_m,
        )
        self._episode_min_ray_distance_m = torch.minimum(
            self._episode_min_ray_distance_m,
            self._min_ray_distance_m,
        )
        self._episode_clearance_violation_steps += (
            self._min_ray_distance_m < self.cfg.clearance_margin_m
        ).long()
        self._episode_steps += 1
        self._episode_saturated_action_components += torch.count_nonzero(
            torch.abs(self._actions) >= 1.0,
            dim=1,
        )
        self._episode_action_components += self._actions.shape[1]

        tilt_error = torch.linalg.norm(self._robot.data.projected_gravity_b[:, :2], dim=1)
        angular_speed = torch.linalg.norm(self._robot.data.root_ang_vel_b, dim=1)
        instability = tilt_error + 0.1 * angular_speed
        action_smoothness = torch.linalg.norm(self._actions - self._previous_actions, dim=1)
        vertical_speed = torch.abs(self._robot.data.root_lin_vel_w[:, 2])

        rewards = {
            "progress": self.cfg.progress_weight * progress,
            "goal_entry": goal_entry_weight * goal_entry_progress,
            "forward_velocity": self.cfg.forward_velocity_weight * speed_score * self.step_dt,
            "overspeed": -self.cfg.overspeed_penalty_weight * overspeed.square() * self.step_dt,
            "clearance_margin": -self.cfg.clearance_margin_penalty_weight
            * clearance_deficit_m.square()
            * self.step_dt,
            "proximity": -self.cfg.proximity_penalty_weight
            * proximity_ratio.square()
            * proximity_speed_multiplier
            * self.step_dt,
            "collision": -self.cfg.collision_penalty * self._collision.float(),
            "success": self.cfg.success_bonus * self._reached_goal.float(),
            "instability": -self.cfg.instability_penalty_weight * instability * self.step_dt,
            "action_smoothness": -self.cfg.action_smoothness_penalty_weight * action_smoothness * self.step_dt,
            "vertical_velocity": -self.cfg.vertical_velocity_penalty_weight * vertical_speed * self.step_dt,
            "alive": -torch.full((self.num_envs,), self.cfg.alive_penalty * self.step_dt, device=self.device),
            "hold": self.cfg.hold_bonus_weight * self._holding.float() * self.step_dt,
            "approach": -self.cfg.approach_speed_penalty_weight * approach_excess.square() * self.step_dt,
            # stay in the goal's altitude band (between the rack shelves) except on the way up from the start
            "altitude": -self.cfg.altitude_penalty_weight
            * (torch.abs(goal_delta_w[:, 2]) - self.cfg.altitude_tolerance_m).clamp_min(0.0)
            * (self._episode_steps > 75).float()
            * self.step_dt,
            # leaving the altitude bounds ends the episode like a crash (no free "escape" near the goal)
            "bounds": -self.cfg.out_of_bounds_penalty * (self._out_of_bounds & ~self._collision).float(),
            # dense hover shaping: closer and slower inside the radius earns more
            "hover_shaping": self.cfg.hover_shaping_weight
            * (1.0 - goal_distance / self.cfg.hover_shaping_radius_m).clamp(0.0, 1.0)
            * (1.0 - root_speed / 1.0).clamp(0.0, 1.0)
            * self.step_dt,
        }
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        for key, value in rewards.items():
            self._episode_sums[key] += value
        self._previous_goal_distance[:] = goal_distance.detach()
        self._goal_distance[:] = goal_distance.detach()
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        root_height = self._robot.data.root_pos_w[:, 2]
        out_of_height_bounds = torch.logical_or(root_height < self.cfg.min_height_m, root_height > self.cfg.max_height_m)
        self._out_of_bounds = out_of_height_bounds
        ray_distances_m = self._get_ray_distances_m()
        self._min_ray_distance_m = ray_distances_m.min(dim=1).values
        self._collision = self._detect_collision()
        first_collision = torch.logical_and(self._collision, self._episode_collision_step < 0)
        self._episode_collision_step[first_collision] = self.episode_length_buf[first_collision]
        goal_distance = torch.linalg.norm(self._desired_pos_w - self._robot.data.root_pos_w, dim=1)
        self._goal_distance = goal_distance.detach()
        if self.cfg.success_mode == "hold":
            speed = torch.linalg.norm(self._robot.data.root_lin_vel_w, dim=1)
            self._holding = (goal_distance <= self.cfg.goal_radius_m) & (speed < self.cfg.hold_speed_mps)
            self._hold_steps = torch.where(self._holding, self._hold_steps + 1, torch.zeros_like(self._hold_steps))
            self._reached_goal = self._hold_steps >= self._hold_steps_required
        else:
            self._reached_goal = goal_distance <= self.cfg.goal_radius_m
        first_success = torch.logical_and(self._reached_goal, self._episode_success_step < 0)
        self._episode_success_step[first_success] = self.episode_length_buf[first_success]
        return torch.logical_or(torch.logical_or(out_of_height_bounds, self._collision), self._reached_goal), time_out

    def _detect_collision(self) -> torch.Tensor:
        """Collision = range sensor inside the safety radius, or (if enabled) any physical contact."""
        collision = self._min_ray_distance_m <= self.cfg.collision_distance_m
        if self._contact_sensor is not None:
            forces = self._contact_sensor.data.net_forces_w_history
            contact = torch.linalg.norm(forces, dim=-1).amax(dim=(1, 2)) > self.cfg.contact_force_threshold_n
            collision = torch.logical_or(collision, contact)
        return collision

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        if hasattr(self, "_episode_sums"):
            if hasattr(self, "_completed_episode_diagnostics"):
                completed_values = {
                    "success": self._reached_goal,
                    "collision": self._collision,
                    "final_goal_distance_m": self._goal_distance,
                    "closest_goal_distance_m": self._episode_closest_goal_distance_m,
                    "speed_at_closest_goal_mps": self._episode_speed_at_closest_goal_mps,
                    "min_ray_distance_m": self._episode_min_ray_distance_m,
                    "clearance_violation_steps": self._episode_clearance_violation_steps,
                    "episode_steps": self._episode_steps,
                    "worst_clearance_deficit_m": (
                        self.cfg.clearance_margin_m - self._episode_min_ray_distance_m
                    ).clamp_min(0.0),
                    "speed_at_worst_clearance_mps": self._episode_speed_at_worst_clearance_mps,
                    "goal_distance_at_worst_clearance_m": (
                        self._episode_goal_distance_at_worst_clearance_m
                    ),
                    "saturated_action_components": self._episode_saturated_action_components,
                    "action_components": self._episode_action_components,
                    "collision_step": self._episode_collision_step,
                    "success_step": self._episode_success_step,
                    "mean_speed_mps": self._episode_speed_sum / self._episode_steps.clamp_min(1).float(),
                }
                for key, value in completed_values.items():
                    self._completed_episode_diagnostics[key][env_ids] = value[env_ids]
                for key, value in self._episode_sums.items():
                    self._completed_episode_reward_sums[key][env_ids] = value[env_ids]
            extras = {
                f"Episode_Reward/{key}": torch.mean(value[env_ids]).item()
                for key, value in self._episode_sums.items()
            }
            extras.update(
                {
                    "Episode_Termination/collision": torch.count_nonzero(self._collision[env_ids]).item(),
                    "Episode_Termination/success": torch.count_nonzero(self._reached_goal[env_ids]).item(),
                    "Metrics/final_goal_distance": torch.mean(self._goal_distance[env_ids]).item(),
                    "Metrics/min_ray_distance_m": torch.mean(self._episode_min_ray_distance_m[env_ids]).item(),
                }
            )
            self.extras["log"] = extras
            for value in self._episode_sums.values():
                value[env_ids] = 0.0
        super()._reset_idx(env_ids)

        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._desired_velocity_b[env_ids] = 0.0
        self._desired_velocity_w[env_ids] = 0.0
        self._root_velocity_command_w[env_ids] = 0.0

        root_state = self._robot.data.default_root_state[env_ids].clone()
        root_state[:, 7:] = 0.0

        if isinstance(env_ids, torch.Tensor):
            env_id_list = [int(env_id) for env_id in env_ids.detach().cpu().tolist()]
        else:
            env_id_list = [int(env_id) for env_id in env_ids]
        ids = torch.tensor(env_id_list, device=self.device, dtype=torch.long)
        if self.cfg.routes_per_layout > 1:
            route = (torch.rand(len(env_id_list), device=self.device) * self._route_count[ids]).long()
        else:
            route = torch.zeros(len(env_id_list), device=self.device, dtype=torch.long)
        chosen = self._route_bank[ids, route]  # (n, 2, 2)
        heights = torch.tensor((self.cfg.start_height_m, self.cfg.goal_height_m), device=self.device)
        start_positions = torch.cat((chosen[:, 0], heights[0].expand(len(env_id_list), 1)), dim=1)
        goal_positions = torch.cat((chosen[:, 1], heights[1].expand(len(env_id_list), 1)), dim=1)
        root_state[:, :3] = self.scene.env_origins[env_ids] + start_positions
        self._desired_pos_w[env_ids] = self.scene.env_origins[env_ids] + goal_positions
        if getattr(self, "_flight_controller", None) is not None:
            # Start hovering, nose toward the goal with optional heading noise.
            goal_delta = goal_positions[:, :2] - start_positions[:, :2]
            start_yaw = torch.atan2(goal_delta[:, 1], goal_delta[:, 0])
            if self.cfg.start_yaw_noise_rad > 0.0:
                start_yaw += (torch.rand_like(start_yaw) * 2.0 - 1.0) * self.cfg.start_yaw_noise_rad
            zeros = torch.zeros_like(start_yaw)
            root_state[:, 3:7] = quat_from_euler_xyz(zeros, zeros, start_yaw)
            self._desired_yaw[env_ids] = start_yaw
            self._flight_controller.reset(env_ids)

        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = torch.zeros_like(self._robot.data.default_joint_vel[env_ids])

        self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        self._ray_caster.reset(env_ids)
        self._previous_goal_distance[env_ids] = torch.linalg.norm(
            self._desired_pos_w[env_ids] - root_state[:, :3],
            dim=1,
        )
        self._goal_distance[env_ids] = self._previous_goal_distance[env_ids]
        self._min_ray_distance_m[env_ids] = self.cfg.ray_sensor_settings.max_range_m
        self._reached_goal[env_ids] = False
        self._collision[env_ids] = False
        self._episode_closest_goal_distance_m[env_ids] = self._goal_distance[env_ids]
        self._episode_speed_at_closest_goal_mps[env_ids] = 0.0
        self._episode_min_ray_distance_m[env_ids] = self.cfg.ray_sensor_settings.max_range_m
        self._episode_clearance_violation_steps[env_ids] = 0
        self._episode_steps[env_ids] = 0
        self._episode_speed_at_worst_clearance_mps[env_ids] = 0.0
        self._episode_goal_distance_at_worst_clearance_m[env_ids] = self._goal_distance[env_ids]
        self._episode_saturated_action_components[env_ids] = 0
        self._episode_action_components[env_ids] = 0
        self._episode_collision_step[env_ids] = -1
        self._episode_success_step[env_ids] = -1
        self._episode_speed_sum[env_ids] = 0.0
        self._hold_steps[env_ids] = 0
        self._captured[env_ids] = False
        self._holding[env_ids] = False
        if getattr(self, "_sensor_noise", None) is not None:
            self._sensor_noise.reset(ids)
            self._body_caster.reset(env_ids)

    def _make_raycaster_cfg(self) -> MultiMeshRayCasterCfg:
        sensor_settings = self.cfg.ray_sensor_settings
        robot_body_prim = f"{self.cfg.robot.prim_path.rstrip('/')}/{sensor_settings.prim_suffix.lstrip('/')}"
        return MultiMeshRayCasterCfg(
            prim_path=robot_body_prim,
            offset=MultiMeshRayCasterCfg.OffsetCfg(pos=sensor_settings.offset_m),
            ray_alignment=sensor_settings.alignment,
            pattern_cfg=make_lidar_pattern_cfg(sensor_settings),
            debug_vis=sensor_settings.debug_vis or self.cfg.debug_vis,
            max_distance=sensor_settings.max_range_m,
            mesh_prim_paths=[
                MultiMeshRayCasterCfg.RaycastTargetCfg(
                    prim_expr=self.cfg.warehouse_mesh_prim_expr,
                    is_shared=self.cfg.warehouse_scene_variant == "nvidia",
                    merge_prim_meshes=True,
                    track_mesh_transforms=False,
                )
            ],
        )

    def _make_body_caster_cfg(self) -> MultiMeshRayCasterCfg:
        """Body-fixed depth camera + downward rangefinder (rays start at their mount points)."""
        s = self._sensor_settings
        robot_body_prim = f"{self.cfg.robot.prim_path.rstrip('/')}/{self.cfg.ray_sensor_settings.prim_suffix.lstrip('/')}"
        return MultiMeshRayCasterCfg(
            prim_path=robot_body_prim,
            ray_alignment="base",
            pattern_cfg=make_depth_range_pattern_cfg(s),
            debug_vis=False,
            max_distance=max(s.depth_max_range_m, s.range_max_m),
            mesh_prim_paths=[
                MultiMeshRayCasterCfg.RaycastTargetCfg(
                    prim_expr=self.cfg.warehouse_mesh_prim_expr,
                    is_shared=self.cfg.warehouse_scene_variant == "nvidia",
                    merge_prim_meshes=True,
                    track_mesh_transforms=False,
                )
            ],
        )

    def _get_normalized_ray_distances(self) -> torch.Tensor:
        distances = self._get_ray_distances_m()
        return distances / self.cfg.ray_sensor_settings.max_range_m

    def _get_ray_distances_m(self) -> torch.Tensor:
        sensor_settings = self.cfg.ray_sensor_settings
        ray_hits_w = self._ray_caster.data.ray_hits_w
        if ray_hits_w is None or self._ray_caster.data.pos_w is None:
            return torch.ones(
                self.num_envs,
                sensor_settings.ray_count,
                dtype=torch.float,
                device=self.device,
            ) * sensor_settings.max_range_m
        ray_origins_w = self._ray_caster.data.pos_w
        if any(v != 0.0 for v in sensor_settings.offset_m):
            offset = torch.tensor(sensor_settings.offset_m, device=self.device).expand_as(ray_origins_w)
            ray_origins_w = ray_origins_w + quat_apply(self._ray_caster.data.quat_w, offset)
        ray_origins_w = ray_origins_w.unsqueeze(1)
        distances = torch.linalg.norm(ray_hits_w - ray_origins_w, dim=-1)
        distances = torch.nan_to_num(
            distances,
            nan=sensor_settings.max_range_m,
            posinf=sensor_settings.max_range_m,
            neginf=sensor_settings.max_range_m,
        )
        distances = distances.clamp(
            min=sensor_settings.min_range_m,
            max=sensor_settings.max_range_m,
        )
        return distances


__all__ = ["AeroStrikeNavigationEnv"]
