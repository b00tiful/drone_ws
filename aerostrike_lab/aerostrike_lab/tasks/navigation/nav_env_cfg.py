"""Isaac Lab configuration for the AeroStrike navigation DirectRLEnv."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from aerostrike_lab.assets.quad250 import DEFAULT_QUAD250_CONFIG_PATH, load_quad250_settings, make_quad250_cfg
from aerostrike_lab.assets.quadrotor import (
    RaySensorSettings,
    load_ray_sensor_settings,
    make_quadrotor_cfg,
)

try:
    import yaml
except ImportError:  # pragma: no cover - Isaac Lab environments normally include PyYAML.
    yaml = None


WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG_PATH = WORKSPACE_ROOT / "configs" / "navigation.yaml"
V2_CONFIG_PATH = WORKSPACE_ROOT / "configs" / "navigation_v2.yaml"
V2_SAFE_CAPTURE_CONFIG_PATH = WORKSPACE_ROOT / "configs" / "navigation_v2_safe_capture.yaml"
QUAD250_CONFIG_PATH = WORKSPACE_ROOT / "configs" / "navigation_quad250.yaml"
CWU_CONFIG_PATH = WORKSPACE_ROOT / "configs" / "navigation_cwu.yaml"
DEFAULT_RAY_SENSOR_CONFIG_PATH = WORKSPACE_ROOT / "configs" / "quadrotor.yaml"
DEFAULT_WAREHOUSE_SCENE_CONFIG_PATH = WORKSPACE_ROOT / "configs" / "scene_variants.yaml"

DEFAULT_TASK_ID = "AeroStrike-Navigation-Direct-v0"
DEFAULT_NUM_ENVS = 16
DEFAULT_ENV_SPACING_M = 25.0
DEFAULT_PHYSICS_DT_S = 0.005
DEFAULT_DECIMATION = 4
DEFAULT_EPISODE_LENGTH_S = 10.0
DEFAULT_ACTION_SPACE = 3
DEFAULT_OBSERVATION_SPACE = 41
DEFAULT_STATE_SPACE = 0
DEFAULT_ROBOT_PRIM_PATH = "/World/envs/env_.*/Robot"
DEFAULT_WAREHOUSE_ROOT_PRIM_PATH = "/World/Warehouses/env_0/Warehouse"
DEFAULT_WAREHOUSE_MESH_PRIM_EXPR = "/World/Warehouses/env_.*/Warehouse"
DEFAULT_WAREHOUSE_SCENE_VARIANT = "warehouse"
DEFAULT_LAYOUT_SEED = 7
DEFAULT_LAYOUT_SEEDS = (7, 11, 19, 23)
DEFAULT_ACTION_VELOCITY_LIMIT_MPS = 5.0
DEFAULT_ACTION_VERTICAL_VELOCITY_LIMIT_MPS = 1.0
DEFAULT_START_HEIGHT_M = 0.5
DEFAULT_GOAL_HEIGHT_M = 1.5
DEFAULT_MIN_HEIGHT_M = 0.1
DEFAULT_MAX_HEIGHT_M = 4.0
DEFAULT_GOAL_DISTANCE_NORMALIZER_M = 20.0
DEFAULT_HOVER_THRUST_SCALE = 1.0
DEFAULT_GOAL_RADIUS_M = 0.75
DEFAULT_COLLISION_DISTANCE_M = 0.35
DEFAULT_PROXIMITY_DISTANCE_M = 1.5
DEFAULT_CLEARANCE_MARGIN_M = 1.0
DEFAULT_PROGRESS_WEIGHT = 8.0
DEFAULT_FORWARD_VELOCITY_WEIGHT = 0.5
DEFAULT_PROXIMITY_PENALTY_WEIGHT = 2.0
DEFAULT_PROXIMITY_SPEED_SCALE = 0.0
DEFAULT_CLEARANCE_MARGIN_PENALTY_WEIGHT = 0.0
DEFAULT_COLLISION_PENALTY = 10.0
DEFAULT_SUCCESS_BONUS = 20.0
DEFAULT_GOAL_ENTRY_DISTANCE_M = DEFAULT_GOAL_RADIUS_M
DEFAULT_GOAL_ENTRY_PROGRESS_WEIGHT = 0.0
DEFAULT_GOAL_ENTRY_PROGRESS_RAMP_STEPS = 0
DEFAULT_INSTABILITY_PENALTY_WEIGHT = 0.05
DEFAULT_ACTION_SMOOTHNESS_PENALTY_WEIGHT = 0.02
DEFAULT_VERTICAL_VELOCITY_PENALTY_WEIGHT = 1.0
DEFAULT_ALIVE_PENALTY = 0.01
DEFAULT_TARGET_SPEED_MPS = 3.0
DEFAULT_OVERSPEED_PENALTY_WEIGHT = 0.0
DEFAULT_DEBUG_VIS = False
DEFAULT_ROBOT_NAME = "crazyflie"
DEFAULT_CONTROL_MODE = "kinematic"
DEFAULT_YAW_MODE = "hold"
DEFAULT_CONTACT_FORCE_THRESHOLD_N = 0.0
DEFAULT_START_YAW_NOISE_RAD = 0.0
DEFAULT_ROUTES_PER_LAYOUT = 1
DEFAULT_OBSERVATION_MODE = "legacy"
DEFAULT_SUCCESS_MODE = "reach"
DEFAULT_HOLD_SPEED_MPS = 0.3
DEFAULT_HOLD_TIME_S = 1.0
DEFAULT_HOLD_BONUS_WEIGHT = 0.0
DEFAULT_APPROACH_BRAKE_ACCEL_MPS2 = 1.5
DEFAULT_APPROACH_SPEED_PENALTY_WEIGHT = 0.0
DEFAULT_APPROACH_ZONE_M = 0.0
DEFAULT_ALTITUDE_PENALTY_WEIGHT = 0.0
DEFAULT_ALTITUDE_TOLERANCE_M = 0.3
DEFAULT_OUT_OF_BOUNDS_PENALTY = 0.0
DEFAULT_HOVER_SHAPING_WEIGHT = 0.0
DEFAULT_HOVER_SHAPING_RADIUS_M = 1.5
DEFAULT_YAW_FREEZE_RADIUS_M = 1.0
DEFAULT_GOAL_CAPTURE_RADIUS_M = 0.0  # 0 = off (pure policy)
DEFAULT_GOAL_CAPTURE_GAIN = 1.0
DEFAULT_GOAL_CAPTURE_MAX_SPEED_MPS = 1.0


@dataclass(frozen=True)
class NavigationSettings:
    """YAML-backed navigation environment settings."""

    task_id: str = DEFAULT_TASK_ID
    num_envs: int = DEFAULT_NUM_ENVS
    env_spacing_m: float = DEFAULT_ENV_SPACING_M
    physics_dt_s: float = DEFAULT_PHYSICS_DT_S
    decimation: int = DEFAULT_DECIMATION
    episode_length_s: float = DEFAULT_EPISODE_LENGTH_S
    action_space: int = DEFAULT_ACTION_SPACE
    observation_space: int = DEFAULT_OBSERVATION_SPACE
    state_space: int = DEFAULT_STATE_SPACE
    robot_prim_path: str = DEFAULT_ROBOT_PRIM_PATH
    warehouse_root_prim_path: str = DEFAULT_WAREHOUSE_ROOT_PRIM_PATH
    warehouse_mesh_prim_expr: str = DEFAULT_WAREHOUSE_MESH_PRIM_EXPR
    warehouse_scene_variant: str = DEFAULT_WAREHOUSE_SCENE_VARIANT
    warehouse_scene_config_path: Path = DEFAULT_WAREHOUSE_SCENE_CONFIG_PATH
    layout_seed: int = DEFAULT_LAYOUT_SEED
    layout_seeds: tuple[int, ...] = DEFAULT_LAYOUT_SEEDS
    action_velocity_limit_mps: float = DEFAULT_ACTION_VELOCITY_LIMIT_MPS
    action_vertical_velocity_limit_mps: float = DEFAULT_ACTION_VERTICAL_VELOCITY_LIMIT_MPS
    start_height_m: float = DEFAULT_START_HEIGHT_M
    goal_height_m: float = DEFAULT_GOAL_HEIGHT_M
    min_height_m: float = DEFAULT_MIN_HEIGHT_M
    max_height_m: float = DEFAULT_MAX_HEIGHT_M
    goal_distance_normalizer_m: float = DEFAULT_GOAL_DISTANCE_NORMALIZER_M
    hover_thrust_scale: float = DEFAULT_HOVER_THRUST_SCALE
    goal_radius_m: float = DEFAULT_GOAL_RADIUS_M
    collision_distance_m: float = DEFAULT_COLLISION_DISTANCE_M
    proximity_distance_m: float = DEFAULT_PROXIMITY_DISTANCE_M
    clearance_margin_m: float = DEFAULT_CLEARANCE_MARGIN_M
    progress_weight: float = DEFAULT_PROGRESS_WEIGHT
    forward_velocity_weight: float = DEFAULT_FORWARD_VELOCITY_WEIGHT
    proximity_penalty_weight: float = DEFAULT_PROXIMITY_PENALTY_WEIGHT
    proximity_speed_scale: float = DEFAULT_PROXIMITY_SPEED_SCALE
    clearance_margin_penalty_weight: float = DEFAULT_CLEARANCE_MARGIN_PENALTY_WEIGHT
    collision_penalty: float = DEFAULT_COLLISION_PENALTY
    success_bonus: float = DEFAULT_SUCCESS_BONUS
    goal_entry_distance_m: float = DEFAULT_GOAL_ENTRY_DISTANCE_M
    goal_entry_progress_weight: float = DEFAULT_GOAL_ENTRY_PROGRESS_WEIGHT
    goal_entry_progress_ramp_steps: int = DEFAULT_GOAL_ENTRY_PROGRESS_RAMP_STEPS
    instability_penalty_weight: float = DEFAULT_INSTABILITY_PENALTY_WEIGHT
    action_smoothness_penalty_weight: float = DEFAULT_ACTION_SMOOTHNESS_PENALTY_WEIGHT
    vertical_velocity_penalty_weight: float = DEFAULT_VERTICAL_VELOCITY_PENALTY_WEIGHT
    alive_penalty: float = DEFAULT_ALIVE_PENALTY
    target_speed_mps: float = DEFAULT_TARGET_SPEED_MPS
    overspeed_penalty_weight: float = DEFAULT_OVERSPEED_PENALTY_WEIGHT
    debug_vis: bool = DEFAULT_DEBUG_VIS
    ray_sensor_config_path: Path = DEFAULT_RAY_SENSOR_CONFIG_PATH
    robot_name: str = DEFAULT_ROBOT_NAME
    robot_config_path: Path = DEFAULT_QUAD250_CONFIG_PATH
    control_mode: str = DEFAULT_CONTROL_MODE
    yaw_mode: str = DEFAULT_YAW_MODE
    contact_force_threshold_n: float = DEFAULT_CONTACT_FORCE_THRESHOLD_N
    start_yaw_noise_rad: float = DEFAULT_START_YAW_NOISE_RAD
    routes_per_layout: int = DEFAULT_ROUTES_PER_LAYOUT
    observation_mode: str = DEFAULT_OBSERVATION_MODE
    success_mode: str = DEFAULT_SUCCESS_MODE
    hold_speed_mps: float = DEFAULT_HOLD_SPEED_MPS
    hold_time_s: float = DEFAULT_HOLD_TIME_S
    hold_bonus_weight: float = DEFAULT_HOLD_BONUS_WEIGHT
    approach_brake_accel_mps2: float = DEFAULT_APPROACH_BRAKE_ACCEL_MPS2
    approach_speed_penalty_weight: float = DEFAULT_APPROACH_SPEED_PENALTY_WEIGHT
    approach_zone_m: float = DEFAULT_APPROACH_ZONE_M
    altitude_penalty_weight: float = DEFAULT_ALTITUDE_PENALTY_WEIGHT
    altitude_tolerance_m: float = DEFAULT_ALTITUDE_TOLERANCE_M
    out_of_bounds_penalty: float = DEFAULT_OUT_OF_BOUNDS_PENALTY
    hover_shaping_weight: float = DEFAULT_HOVER_SHAPING_WEIGHT
    hover_shaping_radius_m: float = DEFAULT_HOVER_SHAPING_RADIUS_M
    yaw_freeze_radius_m: float = DEFAULT_YAW_FREEZE_RADIUS_M
    goal_capture_radius_m: float = DEFAULT_GOAL_CAPTURE_RADIUS_M
    goal_capture_gain: float = DEFAULT_GOAL_CAPTURE_GAIN
    goal_capture_max_speed_mps: float = DEFAULT_GOAL_CAPTURE_MAX_SPEED_MPS


def _as_section(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key, {})
    return value if isinstance(value, dict) else {}


def _as_int_tuple(value: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    if not isinstance(value, list | tuple):
        return default
    seeds = tuple(int(item) for item in value)
    return seeds or default


def load_navigation_settings(config_path: Path | str = DEFAULT_CONFIG_PATH) -> NavigationSettings:
    """Load navigation settings from YAML, falling back to safe code defaults."""
    path = Path(config_path)
    if yaml is None or not path.exists():
        return NavigationSettings()

    with path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}

    env = _as_section(data, "env")
    sim = _as_section(data, "sim")
    scene = _as_section(data, "scene")
    robot = _as_section(data, "robot")
    warehouse = _as_section(data, "warehouse")
    action = _as_section(data, "action")
    reset = _as_section(data, "reset")
    observation = _as_section(data, "observation")
    control = _as_section(data, "control")
    termination = _as_section(data, "termination")
    diagnostics = _as_section(data, "diagnostics")
    reward = _as_section(data, "reward")
    sensor = _as_section(data, "sensor")
    ray_sensor_config_path = Path(sensor.get("config_path", DEFAULT_RAY_SENSOR_CONFIG_PATH))
    if not ray_sensor_config_path.is_absolute():
        ray_sensor_config_path = WORKSPACE_ROOT / ray_sensor_config_path
    warehouse_scene_config_path = Path(
        warehouse.get("scene_config_path", DEFAULT_WAREHOUSE_SCENE_CONFIG_PATH)
    )
    if not warehouse_scene_config_path.is_absolute():
        warehouse_scene_config_path = WORKSPACE_ROOT / warehouse_scene_config_path
    robot_config_path = Path(robot.get("config_path", DEFAULT_QUAD250_CONFIG_PATH))
    if not robot_config_path.is_absolute():
        robot_config_path = WORKSPACE_ROOT / robot_config_path
    control_mode = str(control.get("mode", DEFAULT_CONTROL_MODE))
    yaw_mode = str(control.get("yaw_mode", DEFAULT_YAW_MODE))
    if control_mode not in ("kinematic", "physics"):
        raise ValueError(f"control.mode must be 'kinematic' or 'physics', got {control_mode!r}")
    if yaw_mode not in ("hold", "goal"):
        raise ValueError(f"control.yaw_mode must be 'hold' or 'goal', got {yaw_mode!r}")
    observation_mode = str(observation.get("mode", DEFAULT_OBSERVATION_MODE))
    success_mode = str(termination.get("success_mode", DEFAULT_SUCCESS_MODE))
    if observation_mode not in ("legacy", "sensors"):
        raise ValueError(f"observation.mode must be 'legacy' or 'sensors', got {observation_mode!r}")
    if success_mode not in ("reach", "hold"):
        raise ValueError(f"termination.success_mode must be 'reach' or 'hold', got {success_mode!r}")

    return NavigationSettings(
        task_id=str(env.get("task_id", DEFAULT_TASK_ID)),
        num_envs=int(scene.get("num_envs", DEFAULT_NUM_ENVS)),
        env_spacing_m=float(scene.get("env_spacing_m", DEFAULT_ENV_SPACING_M)),
        physics_dt_s=float(sim.get("physics_dt_s", DEFAULT_PHYSICS_DT_S)),
        decimation=int(sim.get("decimation", DEFAULT_DECIMATION)),
        episode_length_s=float(env.get("episode_length_s", DEFAULT_EPISODE_LENGTH_S)),
        action_space=int(env.get("action_space", DEFAULT_ACTION_SPACE)),
        observation_space=int(env.get("observation_space", DEFAULT_OBSERVATION_SPACE)),
        state_space=int(env.get("state_space", DEFAULT_STATE_SPACE)),
        robot_prim_path=str(robot.get("prim_path", DEFAULT_ROBOT_PRIM_PATH)),
        warehouse_root_prim_path=str(warehouse.get("root_prim_path", DEFAULT_WAREHOUSE_ROOT_PRIM_PATH)),
        warehouse_mesh_prim_expr=str(warehouse.get("mesh_prim_expr", DEFAULT_WAREHOUSE_MESH_PRIM_EXPR)),
        warehouse_scene_variant=str(warehouse.get("scene_variant", DEFAULT_WAREHOUSE_SCENE_VARIANT)),
        warehouse_scene_config_path=warehouse_scene_config_path,
        layout_seed=int(warehouse.get("layout_seed", DEFAULT_LAYOUT_SEED)),
        layout_seeds=_as_int_tuple(warehouse.get("layout_seeds"), DEFAULT_LAYOUT_SEEDS),
        action_velocity_limit_mps=float(action.get("velocity_limit_mps", DEFAULT_ACTION_VELOCITY_LIMIT_MPS)),
        action_vertical_velocity_limit_mps=float(
            action.get("vertical_velocity_limit_mps", DEFAULT_ACTION_VERTICAL_VELOCITY_LIMIT_MPS)
        ),
        start_height_m=float(reset.get("start_height_m", DEFAULT_START_HEIGHT_M)),
        goal_height_m=float(reset.get("goal_height_m", DEFAULT_GOAL_HEIGHT_M)),
        min_height_m=float(reset.get("min_height_m", DEFAULT_MIN_HEIGHT_M)),
        max_height_m=float(reset.get("max_height_m", DEFAULT_MAX_HEIGHT_M)),
        goal_distance_normalizer_m=float(
            observation.get("goal_distance_normalizer_m", DEFAULT_GOAL_DISTANCE_NORMALIZER_M)
        ),
        hover_thrust_scale=float(control.get("hover_thrust_scale", DEFAULT_HOVER_THRUST_SCALE)),
        goal_radius_m=float(termination.get("goal_radius_m", DEFAULT_GOAL_RADIUS_M)),
        collision_distance_m=float(termination.get("collision_distance_m", DEFAULT_COLLISION_DISTANCE_M)),
        proximity_distance_m=float(termination.get("proximity_distance_m", DEFAULT_PROXIMITY_DISTANCE_M)),
        clearance_margin_m=float(diagnostics.get("clearance_margin_m", DEFAULT_CLEARANCE_MARGIN_M)),
        progress_weight=float(reward.get("progress_weight", DEFAULT_PROGRESS_WEIGHT)),
        forward_velocity_weight=float(reward.get("forward_velocity_weight", DEFAULT_FORWARD_VELOCITY_WEIGHT)),
        proximity_penalty_weight=float(reward.get("proximity_penalty_weight", DEFAULT_PROXIMITY_PENALTY_WEIGHT)),
        proximity_speed_scale=float(reward.get("proximity_speed_scale", DEFAULT_PROXIMITY_SPEED_SCALE)),
        clearance_margin_penalty_weight=float(
            reward.get("clearance_margin_penalty_weight", DEFAULT_CLEARANCE_MARGIN_PENALTY_WEIGHT)
        ),
        collision_penalty=float(reward.get("collision_penalty", DEFAULT_COLLISION_PENALTY)),
        success_bonus=float(reward.get("success_bonus", DEFAULT_SUCCESS_BONUS)),
        goal_entry_distance_m=float(reward.get("goal_entry_distance_m", DEFAULT_GOAL_ENTRY_DISTANCE_M)),
        goal_entry_progress_weight=float(
            reward.get("goal_entry_progress_weight", DEFAULT_GOAL_ENTRY_PROGRESS_WEIGHT)
        ),
        goal_entry_progress_ramp_steps=max(
            int(reward.get("goal_entry_progress_ramp_steps", DEFAULT_GOAL_ENTRY_PROGRESS_RAMP_STEPS)),
            0,
        ),
        instability_penalty_weight=float(reward.get("instability_penalty_weight", DEFAULT_INSTABILITY_PENALTY_WEIGHT)),
        action_smoothness_penalty_weight=float(
            reward.get("action_smoothness_penalty_weight", DEFAULT_ACTION_SMOOTHNESS_PENALTY_WEIGHT)
        ),
        vertical_velocity_penalty_weight=float(
            reward.get("vertical_velocity_penalty_weight", DEFAULT_VERTICAL_VELOCITY_PENALTY_WEIGHT)
        ),
        alive_penalty=float(reward.get("alive_penalty", DEFAULT_ALIVE_PENALTY)),
        target_speed_mps=float(reward.get("target_speed_mps", DEFAULT_TARGET_SPEED_MPS)),
        overspeed_penalty_weight=float(
            reward.get("overspeed_penalty_weight", DEFAULT_OVERSPEED_PENALTY_WEIGHT)
        ),
        debug_vis=bool(env.get("debug_vis", DEFAULT_DEBUG_VIS)),
        ray_sensor_config_path=ray_sensor_config_path,
        robot_name=str(robot.get("name", DEFAULT_ROBOT_NAME)),
        robot_config_path=robot_config_path,
        control_mode=control_mode,
        yaw_mode=yaw_mode,
        contact_force_threshold_n=float(
            termination.get("contact_force_threshold_n", DEFAULT_CONTACT_FORCE_THRESHOLD_N)
        ),
        start_yaw_noise_rad=float(reset.get("start_yaw_noise_rad", DEFAULT_START_YAW_NOISE_RAD)),
        routes_per_layout=max(1, int(reset.get("routes_per_layout", DEFAULT_ROUTES_PER_LAYOUT))),
        observation_mode=observation_mode,
        success_mode=success_mode,
        hold_speed_mps=float(termination.get("hold_speed_mps", DEFAULT_HOLD_SPEED_MPS)),
        hold_time_s=float(termination.get("hold_time_s", DEFAULT_HOLD_TIME_S)),
        hold_bonus_weight=float(reward.get("hold_bonus_weight", DEFAULT_HOLD_BONUS_WEIGHT)),
        approach_brake_accel_mps2=float(reward.get("approach_brake_accel_mps2", DEFAULT_APPROACH_BRAKE_ACCEL_MPS2)),
        approach_speed_penalty_weight=float(
            reward.get("approach_speed_penalty_weight", DEFAULT_APPROACH_SPEED_PENALTY_WEIGHT)
        ),
        approach_zone_m=float(reward.get("approach_zone_m", DEFAULT_APPROACH_ZONE_M)),
        altitude_penalty_weight=float(reward.get("altitude_penalty_weight", DEFAULT_ALTITUDE_PENALTY_WEIGHT)),
        altitude_tolerance_m=float(reward.get("altitude_tolerance_m", DEFAULT_ALTITUDE_TOLERANCE_M)),
        out_of_bounds_penalty=float(reward.get("out_of_bounds_penalty", DEFAULT_OUT_OF_BOUNDS_PENALTY)),
        hover_shaping_weight=float(reward.get("hover_shaping_weight", DEFAULT_HOVER_SHAPING_WEIGHT)),
        hover_shaping_radius_m=float(reward.get("hover_shaping_radius_m", DEFAULT_HOVER_SHAPING_RADIUS_M)),
        yaw_freeze_radius_m=float(control.get("yaw_freeze_radius_m", DEFAULT_YAW_FREEZE_RADIUS_M)),
        goal_capture_radius_m=float(control.get("goal_capture_radius_m", DEFAULT_GOAL_CAPTURE_RADIUS_M)),
        goal_capture_gain=float(control.get("goal_capture_gain", DEFAULT_GOAL_CAPTURE_GAIN)),
        goal_capture_max_speed_mps=float(control.get("goal_capture_max_speed_mps", DEFAULT_GOAL_CAPTURE_MAX_SPEED_MPS)),
    )


AEROSTRIKE_NAVIGATION_SETTINGS = load_navigation_settings()
AEROSTRIKE_NAVIGATION_V2_SETTINGS = load_navigation_settings(V2_CONFIG_PATH)
AEROSTRIKE_NAVIGATION_V2_SAFE_CAPTURE_SETTINGS = load_navigation_settings(V2_SAFE_CAPTURE_CONFIG_PATH)
_NAV_SETTINGS = AEROSTRIKE_NAVIGATION_SETTINGS
_V2_NAV_SETTINGS = AEROSTRIKE_NAVIGATION_V2_SETTINGS
_V2_SAFE_CAPTURE_NAV_SETTINGS = AEROSTRIKE_NAVIGATION_V2_SAFE_CAPTURE_SETTINGS
_RAY_SENSOR_SETTINGS = load_ray_sensor_settings(_NAV_SETTINGS.ray_sensor_config_path)
_V2_RAY_SENSOR_SETTINGS = load_ray_sensor_settings(_V2_NAV_SETTINGS.ray_sensor_config_path)
_V2_SAFE_CAPTURE_RAY_SENSOR_SETTINGS = load_ray_sensor_settings(
    _V2_SAFE_CAPTURE_NAV_SETTINGS.ray_sensor_config_path
)


@configclass
class AeroStrikeNavigationEnvCfg(DirectRLEnvCfg):
    """Configuration for the AeroStrike DirectRLEnv skeleton."""

    episode_length_s = _NAV_SETTINGS.episode_length_s
    decimation = _NAV_SETTINGS.decimation
    action_space = _NAV_SETTINGS.action_space
    observation_space = _NAV_SETTINGS.observation_space
    state_space = _NAV_SETTINGS.state_space
    debug_vis = _NAV_SETTINGS.debug_vis
    num_rerenders_on_reset = 1

    sim: SimulationCfg = SimulationCfg(
        dt=_NAV_SETTINGS.physics_dt_s,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=_NAV_SETTINGS.num_envs,
        env_spacing=_NAV_SETTINGS.env_spacing_m,
        replicate_physics=True,
        clone_in_fabric=False,
    )

    robot: ArticulationCfg = make_quadrotor_cfg(prim_path=_NAV_SETTINGS.robot_prim_path)
    warehouse_root_prim_path = _NAV_SETTINGS.warehouse_root_prim_path
    warehouse_mesh_prim_expr = _NAV_SETTINGS.warehouse_mesh_prim_expr
    warehouse_scene_variant = _NAV_SETTINGS.warehouse_scene_variant
    warehouse_scene_config_path = _NAV_SETTINGS.warehouse_scene_config_path
    warehouse_layout_seed = _NAV_SETTINGS.layout_seed
    warehouse_layout_seeds = _NAV_SETTINGS.layout_seeds
    action_velocity_limit_mps = _NAV_SETTINGS.action_velocity_limit_mps
    action_vertical_velocity_limit_mps = _NAV_SETTINGS.action_vertical_velocity_limit_mps
    start_height_m = _NAV_SETTINGS.start_height_m
    goal_height_m = _NAV_SETTINGS.goal_height_m
    min_height_m = _NAV_SETTINGS.min_height_m
    max_height_m = _NAV_SETTINGS.max_height_m
    goal_distance_normalizer_m = _NAV_SETTINGS.goal_distance_normalizer_m
    hover_thrust_scale = _NAV_SETTINGS.hover_thrust_scale
    goal_radius_m = _NAV_SETTINGS.goal_radius_m
    collision_distance_m = _NAV_SETTINGS.collision_distance_m
    proximity_distance_m = _NAV_SETTINGS.proximity_distance_m
    clearance_margin_m = _NAV_SETTINGS.clearance_margin_m
    progress_weight = _NAV_SETTINGS.progress_weight
    forward_velocity_weight = _NAV_SETTINGS.forward_velocity_weight
    proximity_penalty_weight = _NAV_SETTINGS.proximity_penalty_weight
    proximity_speed_scale = _NAV_SETTINGS.proximity_speed_scale
    clearance_margin_penalty_weight = _NAV_SETTINGS.clearance_margin_penalty_weight
    collision_penalty = _NAV_SETTINGS.collision_penalty
    success_bonus = _NAV_SETTINGS.success_bonus
    goal_entry_distance_m = _NAV_SETTINGS.goal_entry_distance_m
    goal_entry_progress_weight = _NAV_SETTINGS.goal_entry_progress_weight
    goal_entry_progress_ramp_steps = _NAV_SETTINGS.goal_entry_progress_ramp_steps
    instability_penalty_weight = _NAV_SETTINGS.instability_penalty_weight
    action_smoothness_penalty_weight = _NAV_SETTINGS.action_smoothness_penalty_weight
    vertical_velocity_penalty_weight = _NAV_SETTINGS.vertical_velocity_penalty_weight
    alive_penalty = _NAV_SETTINGS.alive_penalty
    target_speed_mps = _NAV_SETTINGS.target_speed_mps
    overspeed_penalty_weight = _NAV_SETTINGS.overspeed_penalty_weight
    robot_config_path = _NAV_SETTINGS.robot_config_path
    control_mode = _NAV_SETTINGS.control_mode
    yaw_mode = _NAV_SETTINGS.yaw_mode
    contact_force_threshold_n = _NAV_SETTINGS.contact_force_threshold_n
    start_yaw_noise_rad = _NAV_SETTINGS.start_yaw_noise_rad
    routes_per_layout = _NAV_SETTINGS.routes_per_layout
    observation_mode = _NAV_SETTINGS.observation_mode
    success_mode = _NAV_SETTINGS.success_mode
    hold_speed_mps = _NAV_SETTINGS.hold_speed_mps
    hold_time_s = _NAV_SETTINGS.hold_time_s
    hold_bonus_weight = _NAV_SETTINGS.hold_bonus_weight
    approach_brake_accel_mps2 = _NAV_SETTINGS.approach_brake_accel_mps2
    approach_speed_penalty_weight = _NAV_SETTINGS.approach_speed_penalty_weight
    approach_zone_m = _NAV_SETTINGS.approach_zone_m
    altitude_penalty_weight = _NAV_SETTINGS.altitude_penalty_weight
    altitude_tolerance_m = _NAV_SETTINGS.altitude_tolerance_m
    out_of_bounds_penalty = _NAV_SETTINGS.out_of_bounds_penalty
    hover_shaping_weight = _NAV_SETTINGS.hover_shaping_weight
    hover_shaping_radius_m = _NAV_SETTINGS.hover_shaping_radius_m
    yaw_freeze_radius_m = _NAV_SETTINGS.yaw_freeze_radius_m
    goal_capture_radius_m = _NAV_SETTINGS.goal_capture_radius_m
    goal_capture_gain = _NAV_SETTINGS.goal_capture_gain
    goal_capture_max_speed_mps = _NAV_SETTINGS.goal_capture_max_speed_mps
    ray_sensor_settings: RaySensorSettings = _RAY_SENSOR_SETTINGS


@configclass
class AeroStrikeNavigationV2EnvCfg(DirectRLEnvCfg):
    """Configuration for the additive Demo V2 DirectRLEnv track."""

    episode_length_s = _V2_NAV_SETTINGS.episode_length_s
    decimation = _V2_NAV_SETTINGS.decimation
    action_space = _V2_NAV_SETTINGS.action_space
    observation_space = _V2_NAV_SETTINGS.observation_space
    state_space = _V2_NAV_SETTINGS.state_space
    debug_vis = _V2_NAV_SETTINGS.debug_vis
    num_rerenders_on_reset = 1

    sim: SimulationCfg = SimulationCfg(
        dt=_V2_NAV_SETTINGS.physics_dt_s,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=_V2_NAV_SETTINGS.num_envs,
        env_spacing=_V2_NAV_SETTINGS.env_spacing_m,
        replicate_physics=True,
        clone_in_fabric=False,
    )

    robot: ArticulationCfg = make_quadrotor_cfg(prim_path=_V2_NAV_SETTINGS.robot_prim_path)
    warehouse_root_prim_path = _V2_NAV_SETTINGS.warehouse_root_prim_path
    warehouse_mesh_prim_expr = _V2_NAV_SETTINGS.warehouse_mesh_prim_expr
    warehouse_scene_variant = _V2_NAV_SETTINGS.warehouse_scene_variant
    warehouse_scene_config_path = _V2_NAV_SETTINGS.warehouse_scene_config_path
    warehouse_layout_seed = _V2_NAV_SETTINGS.layout_seed
    warehouse_layout_seeds = _V2_NAV_SETTINGS.layout_seeds
    action_velocity_limit_mps = _V2_NAV_SETTINGS.action_velocity_limit_mps
    action_vertical_velocity_limit_mps = _V2_NAV_SETTINGS.action_vertical_velocity_limit_mps
    start_height_m = _V2_NAV_SETTINGS.start_height_m
    goal_height_m = _V2_NAV_SETTINGS.goal_height_m
    min_height_m = _V2_NAV_SETTINGS.min_height_m
    max_height_m = _V2_NAV_SETTINGS.max_height_m
    goal_distance_normalizer_m = _V2_NAV_SETTINGS.goal_distance_normalizer_m
    hover_thrust_scale = _V2_NAV_SETTINGS.hover_thrust_scale
    goal_radius_m = _V2_NAV_SETTINGS.goal_radius_m
    collision_distance_m = _V2_NAV_SETTINGS.collision_distance_m
    proximity_distance_m = _V2_NAV_SETTINGS.proximity_distance_m
    clearance_margin_m = _V2_NAV_SETTINGS.clearance_margin_m
    progress_weight = _V2_NAV_SETTINGS.progress_weight
    forward_velocity_weight = _V2_NAV_SETTINGS.forward_velocity_weight
    proximity_penalty_weight = _V2_NAV_SETTINGS.proximity_penalty_weight
    proximity_speed_scale = _V2_NAV_SETTINGS.proximity_speed_scale
    clearance_margin_penalty_weight = _V2_NAV_SETTINGS.clearance_margin_penalty_weight
    collision_penalty = _V2_NAV_SETTINGS.collision_penalty
    success_bonus = _V2_NAV_SETTINGS.success_bonus
    goal_entry_distance_m = _V2_NAV_SETTINGS.goal_entry_distance_m
    goal_entry_progress_weight = _V2_NAV_SETTINGS.goal_entry_progress_weight
    goal_entry_progress_ramp_steps = _V2_NAV_SETTINGS.goal_entry_progress_ramp_steps
    instability_penalty_weight = _V2_NAV_SETTINGS.instability_penalty_weight
    action_smoothness_penalty_weight = _V2_NAV_SETTINGS.action_smoothness_penalty_weight
    vertical_velocity_penalty_weight = _V2_NAV_SETTINGS.vertical_velocity_penalty_weight
    alive_penalty = _V2_NAV_SETTINGS.alive_penalty
    target_speed_mps = _V2_NAV_SETTINGS.target_speed_mps
    overspeed_penalty_weight = _V2_NAV_SETTINGS.overspeed_penalty_weight
    robot_config_path = _V2_NAV_SETTINGS.robot_config_path
    control_mode = _V2_NAV_SETTINGS.control_mode
    yaw_mode = _V2_NAV_SETTINGS.yaw_mode
    contact_force_threshold_n = _V2_NAV_SETTINGS.contact_force_threshold_n
    start_yaw_noise_rad = _V2_NAV_SETTINGS.start_yaw_noise_rad
    routes_per_layout = _V2_NAV_SETTINGS.routes_per_layout
    ray_sensor_settings: RaySensorSettings = _V2_RAY_SENSOR_SETTINGS


@configclass
class AeroStrikeNavigationV2SafeCaptureEnvCfg(DirectRLEnvCfg):
    """Configuration for the isolated Demo V2 safe-capture curriculum."""

    episode_length_s = _V2_SAFE_CAPTURE_NAV_SETTINGS.episode_length_s
    decimation = _V2_SAFE_CAPTURE_NAV_SETTINGS.decimation
    action_space = _V2_SAFE_CAPTURE_NAV_SETTINGS.action_space
    observation_space = _V2_SAFE_CAPTURE_NAV_SETTINGS.observation_space
    state_space = _V2_SAFE_CAPTURE_NAV_SETTINGS.state_space
    debug_vis = _V2_SAFE_CAPTURE_NAV_SETTINGS.debug_vis
    num_rerenders_on_reset = 1

    sim: SimulationCfg = SimulationCfg(
        dt=_V2_SAFE_CAPTURE_NAV_SETTINGS.physics_dt_s,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=_V2_SAFE_CAPTURE_NAV_SETTINGS.num_envs,
        env_spacing=_V2_SAFE_CAPTURE_NAV_SETTINGS.env_spacing_m,
        replicate_physics=True,
        clone_in_fabric=False,
    )

    robot: ArticulationCfg = make_quadrotor_cfg(prim_path=_V2_SAFE_CAPTURE_NAV_SETTINGS.robot_prim_path)
    warehouse_root_prim_path = _V2_SAFE_CAPTURE_NAV_SETTINGS.warehouse_root_prim_path
    warehouse_mesh_prim_expr = _V2_SAFE_CAPTURE_NAV_SETTINGS.warehouse_mesh_prim_expr
    warehouse_scene_variant = _V2_SAFE_CAPTURE_NAV_SETTINGS.warehouse_scene_variant
    warehouse_scene_config_path = _V2_SAFE_CAPTURE_NAV_SETTINGS.warehouse_scene_config_path
    warehouse_layout_seed = _V2_SAFE_CAPTURE_NAV_SETTINGS.layout_seed
    warehouse_layout_seeds = _V2_SAFE_CAPTURE_NAV_SETTINGS.layout_seeds
    action_velocity_limit_mps = _V2_SAFE_CAPTURE_NAV_SETTINGS.action_velocity_limit_mps
    action_vertical_velocity_limit_mps = _V2_SAFE_CAPTURE_NAV_SETTINGS.action_vertical_velocity_limit_mps
    start_height_m = _V2_SAFE_CAPTURE_NAV_SETTINGS.start_height_m
    goal_height_m = _V2_SAFE_CAPTURE_NAV_SETTINGS.goal_height_m
    min_height_m = _V2_SAFE_CAPTURE_NAV_SETTINGS.min_height_m
    max_height_m = _V2_SAFE_CAPTURE_NAV_SETTINGS.max_height_m
    goal_distance_normalizer_m = _V2_SAFE_CAPTURE_NAV_SETTINGS.goal_distance_normalizer_m
    hover_thrust_scale = _V2_SAFE_CAPTURE_NAV_SETTINGS.hover_thrust_scale
    goal_radius_m = _V2_SAFE_CAPTURE_NAV_SETTINGS.goal_radius_m
    collision_distance_m = _V2_SAFE_CAPTURE_NAV_SETTINGS.collision_distance_m
    proximity_distance_m = _V2_SAFE_CAPTURE_NAV_SETTINGS.proximity_distance_m
    clearance_margin_m = _V2_SAFE_CAPTURE_NAV_SETTINGS.clearance_margin_m
    progress_weight = _V2_SAFE_CAPTURE_NAV_SETTINGS.progress_weight
    forward_velocity_weight = _V2_SAFE_CAPTURE_NAV_SETTINGS.forward_velocity_weight
    proximity_penalty_weight = _V2_SAFE_CAPTURE_NAV_SETTINGS.proximity_penalty_weight
    proximity_speed_scale = _V2_SAFE_CAPTURE_NAV_SETTINGS.proximity_speed_scale
    clearance_margin_penalty_weight = _V2_SAFE_CAPTURE_NAV_SETTINGS.clearance_margin_penalty_weight
    collision_penalty = _V2_SAFE_CAPTURE_NAV_SETTINGS.collision_penalty
    success_bonus = _V2_SAFE_CAPTURE_NAV_SETTINGS.success_bonus
    goal_entry_distance_m = _V2_SAFE_CAPTURE_NAV_SETTINGS.goal_entry_distance_m
    goal_entry_progress_weight = _V2_SAFE_CAPTURE_NAV_SETTINGS.goal_entry_progress_weight
    goal_entry_progress_ramp_steps = _V2_SAFE_CAPTURE_NAV_SETTINGS.goal_entry_progress_ramp_steps
    instability_penalty_weight = _V2_SAFE_CAPTURE_NAV_SETTINGS.instability_penalty_weight
    action_smoothness_penalty_weight = _V2_SAFE_CAPTURE_NAV_SETTINGS.action_smoothness_penalty_weight
    vertical_velocity_penalty_weight = _V2_SAFE_CAPTURE_NAV_SETTINGS.vertical_velocity_penalty_weight
    alive_penalty = _V2_SAFE_CAPTURE_NAV_SETTINGS.alive_penalty
    target_speed_mps = _V2_SAFE_CAPTURE_NAV_SETTINGS.target_speed_mps
    overspeed_penalty_weight = _V2_SAFE_CAPTURE_NAV_SETTINGS.overspeed_penalty_weight
    robot_config_path = _V2_SAFE_CAPTURE_NAV_SETTINGS.robot_config_path
    control_mode = _V2_SAFE_CAPTURE_NAV_SETTINGS.control_mode
    yaw_mode = _V2_SAFE_CAPTURE_NAV_SETTINGS.yaw_mode
    contact_force_threshold_n = _V2_SAFE_CAPTURE_NAV_SETTINGS.contact_force_threshold_n
    start_yaw_noise_rad = _V2_SAFE_CAPTURE_NAV_SETTINGS.start_yaw_noise_rad
    routes_per_layout = _V2_SAFE_CAPTURE_NAV_SETTINGS.routes_per_layout
    ray_sensor_settings: RaySensorSettings = _V2_SAFE_CAPTURE_RAY_SENSOR_SETTINGS


_QUAD250_NAV_SETTINGS = load_navigation_settings(QUAD250_CONFIG_PATH)
_PROFILE_SETTINGS = {"quad250": _QUAD250_NAV_SETTINGS, "cwu": load_navigation_settings(CWU_CONFIG_PATH)}
AEROSTRIKE_NAVIGATION_QUAD250_SETTINGS = _QUAD250_NAV_SETTINGS

# Every scalar setting copied verbatim from NavigationSettings onto the env cfg.
_SCALAR_SETTING_FIELDS = (
    "action_space", "observation_space", "state_space", "debug_vis",
    "warehouse_root_prim_path", "warehouse_mesh_prim_expr", "warehouse_scene_variant",
    "warehouse_scene_config_path", "action_velocity_limit_mps", "action_vertical_velocity_limit_mps",
    "start_height_m", "goal_height_m", "min_height_m", "max_height_m", "goal_distance_normalizer_m",
    "hover_thrust_scale", "goal_radius_m", "collision_distance_m", "proximity_distance_m",
    "clearance_margin_m", "progress_weight", "forward_velocity_weight", "proximity_penalty_weight",
    "proximity_speed_scale", "clearance_margin_penalty_weight", "collision_penalty", "success_bonus",
    "goal_entry_distance_m", "goal_entry_progress_weight", "goal_entry_progress_ramp_steps",
    "instability_penalty_weight", "action_smoothness_penalty_weight", "vertical_velocity_penalty_weight",
    "alive_penalty", "target_speed_mps", "overspeed_penalty_weight", "robot_config_path", "control_mode",
    "yaw_mode", "contact_force_threshold_n", "start_yaw_noise_rad", "routes_per_layout",
    "observation_mode", "success_mode", "hold_speed_mps", "hold_time_s", "hold_bonus_weight",
    "approach_brake_accel_mps2", "approach_speed_penalty_weight", "approach_zone_m",
    "altitude_penalty_weight", "altitude_tolerance_m", "out_of_bounds_penalty", "hover_shaping_weight",
    "hover_shaping_radius_m", "yaw_freeze_radius_m", "goal_capture_radius_m", "goal_capture_gain",
    "goal_capture_max_speed_mps",
)


@configclass
class AeroStrikeQuad250NavigationEnvCfg(AeroStrikeNavigationEnvCfg):
    """Submission task: the Fusion-designed Quad-250 with a physics flight controller.

    Inherits the V1 structure and applies ``configs/navigation_quad250.yaml`` on top, so the
    V1/V2 classes above stay byte-for-byte unchanged in behaviour.
    """

    settings_key: str = "quad250"   # which YAML profile __post_init__ applies (see _PROFILE_SETTINGS)

    def __post_init__(self) -> None:
        settings = _PROFILE_SETTINGS[self.settings_key]
        for field in _SCALAR_SETTING_FIELDS:
            setattr(self, field, getattr(settings, field))
        self.episode_length_s = settings.episode_length_s
        self.decimation = settings.decimation
        self.sim.dt = settings.physics_dt_s
        self.sim.render_interval = settings.decimation
        self.scene.num_envs = settings.num_envs
        self.scene.env_spacing = settings.env_spacing_m
        self.warehouse_layout_seed = settings.layout_seed
        self.warehouse_layout_seeds = settings.layout_seeds
        self.ray_sensor_settings = load_ray_sensor_settings(settings.ray_sensor_config_path)
        self.robot = make_quad250_cfg(
            prim_path=settings.robot_prim_path,
            settings=load_quad250_settings(settings.robot_config_path),
            start_height_m=settings.start_height_m,
        )


AEROSTRIKE_NAVIGATION_CWU_SETTINGS = _PROFILE_SETTINGS["cwu"]


@configclass
class AeroStrikeCwuNavigationEnvCfg(AeroStrikeQuad250NavigationEnvCfg):
    """Cinematic warehouse upgrade task (``configs/navigation_cwu.yaml``): onboard sensor suite,
    rack warehouse, gentler flight and a hover finish. The sensor-suite settings come from the
    robot YAML (``sensors:`` section)."""

    settings_key: str = "cwu"


__all__ = [
    "AEROSTRIKE_NAVIGATION_CWU_SETTINGS",
    "AeroStrikeCwuNavigationEnvCfg",
    "AEROSTRIKE_NAVIGATION_QUAD250_SETTINGS",
    "AeroStrikeQuad250NavigationEnvCfg",
    "AEROSTRIKE_NAVIGATION_SETTINGS",
    "AEROSTRIKE_NAVIGATION_V2_SETTINGS",
    "AEROSTRIKE_NAVIGATION_V2_SAFE_CAPTURE_SETTINGS",
    "AeroStrikeNavigationEnvCfg",
    "AeroStrikeNavigationV2EnvCfg",
    "AeroStrikeNavigationV2SafeCaptureEnvCfg",
    "NavigationSettings",
    "load_navigation_settings",
]
