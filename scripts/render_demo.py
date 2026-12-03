#!/usr/bin/env python3
"""Render submission videos of the trained Quad-250 policy flying the warehouse (offscreen, mp4).

Each episode is filmed as a short sequence: establishing shot of the layout, orbit around the
hovering drone while it spools up, a smoothed chase camera during the autonomous flight, and an
orbit when the goal is reached. The policy is the same deterministic network that is exported
to ONNX for the ROS 2 runtime (``scripts/export_policy.py``), executed in-process.

Looks (``configs/demo_looks.yaml``):
  dark    cinematic: dim warehouse, practical lights, minimal title HUD;
  bright  presentation: evenly lit warehouse, high-visibility overlays (trail, lidar hits, HUD).

    ~/IsaacLab/isaaclab.sh -p scripts/render_demo.py --look bright --layout_seed 201 \
        --output outputs/videos/quad250_bright_201.mp4

One layout per process (Isaac Sim does not reliably host two envs in one app); clips are joined
by ``scripts/make_demo_videos.sh``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT / "aerostrike_lab"))
sys.path.insert(0, str(WORKSPACE_ROOT / "scripts"))

from isaaclab.app import AppLauncher  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=str, default=None, help="skrl .pt (default: latest Quad-250 best).")
    parser.add_argument("--look", choices=("dark", "bright"), default="dark")
    parser.add_argument("--looks_config", type=Path, default=WORKSPACE_ROOT / "configs" / "demo_looks.yaml")
    parser.add_argument("--scene_variant", choices=("warehouse", "hallway"), default="warehouse")
    parser.add_argument("--layout_seed", type=int, default=201)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--max_flight_s", type=float, default=20.0)
    parser.add_argument("--path_tracing", action="store_true", help="Path-traced frames (slow, best quality).")
    parser.add_argument("--subframes", type=int, default=None, help="Render passes per frame (default by mode).")
    parser.add_argument("--still", type=Path, default=None, help="Write the first chase frame as PNG and stop.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    args.headless = True
    return args


args_cli = parse_args()
simulation_app = AppLauncher(args_cli).app

import carb  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # noqa: E402

from aerostrike_lab.control.flight_controller import yaw_from_quat  # noqa: E402
from aerostrike_lab.tasks.navigation.nav_env import AeroStrikeNavigationEnv  # noqa: E402
from aerostrike_lab.tasks.navigation.nav_env_cfg import AeroStrikeQuad250NavigationEnvCfg  # noqa: E402
from export_policy import build_policy_module  # noqa: E402

CAMERA_PRIM = "/OmniverseKit_Persp"
LED_EMISSION = {"led_red": (1.0, 0.05, 0.03), "led_green": (0.05, 1.0, 0.2), "led_white": (1.0, 0.95, 0.85)}


def resolve_checkpoint(text: str | None) -> Path:
    if text:
        path = Path(text)
        return path if path.is_absolute() else WORKSPACE_ROOT / path
    candidates = sorted((WORKSPACE_ROOT / "logs" / "skrl" / "aerostrike_quad250").glob("*/checkpoints/best_agent.pt"))
    if not candidates:
        raise FileNotFoundError("no Quad-250 checkpoint found; pass --checkpoint")
    return candidates[-1]


def load_look(path: Path, look: str) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)["looks"][look]


def apply_render_settings(look: dict, path_tracing: bool) -> None:
    settings = carb.settings.get_settings()
    for key, value in (look.get("rtx") or {}).items():
        settings.set(key, value)
    if path_tracing:
        for key, value in (look.get("path_tracing") or {}).items():
            settings.set(key, value)


def make_emissive_material(stage: Usd.Stage, path: str, color: tuple[float, float, float], intensity: float):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(c * intensity for c in color)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.3)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def light_up_robot(stage: Usd.Stage, robot_root: str, intensity: float) -> int:
    """Bind emissive materials to the navigation LEDs (URDF colours cannot carry emission)."""
    bound = 0
    materials = {key: make_emissive_material(stage, f"/World/Looks/{key}", color, intensity)
                 for key, color in LED_EMISSION.items()}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_root), Usd.TraverseInstanceProxies()):
        name = prim.GetName()
        for key, material in materials.items():
            if key in name and prim.IsA(UsdGeom.Imageable) and not prim.IsInstanceProxy():
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    material, UsdShade.Tokens.strongerThanDescendants
                )
                bound += 1
    return bound


def set_focal_length(stage: Usd.Stage, focal_mm: float) -> None:
    camera = UsdGeom.Camera(stage.GetPrimAtPath(CAMERA_PRIM))
    if camera:
        camera.GetFocalLengthAttr().Set(focal_mm)


class Hud:
    """2-D overlay drawn onto each frame with PIL."""

    def __init__(self, look: dict, width: int, height: int) -> None:
        self.mode = look.get("hud", "minimal")
        self.text = tuple(look.get("hud_text_rgb", (255, 255, 255)))
        self.panel = tuple(look.get("hud_panel_rgba", (0, 0, 0, 120)))
        self.accent = tuple(look.get("hud_accent_rgb", (255, 179, 0)))
        scale = height / 1080.0
        self.font = self._font(int(30 * scale), bold=False)
        self.font_big = self._font(int(46 * scale), bold=True)
        self.font_small = self._font(int(24 * scale), bold=False)
        self.scale = scale

    @staticmethod
    def _font(size: int, bold: bool):
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        for root in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF"):
            path = Path(root) / name
            if path.exists():
                return ImageFont.truetype(str(path), size)
        return ImageFont.load_default()

    def draw(self, frame: np.ndarray, phase: str, telemetry: dict, title: tuple[str, str], alpha: float) -> np.ndarray:
        image = Image.fromarray(frame).convert("RGBA")
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        s = self.scale
        if alpha > 0.0:  # title card (both looks)
            a = int(255 * alpha)
            draw.text((int(70 * s), int(60 * s)), title[0], font=self.font_big, fill=self.text + (a,))
            draw.text((int(72 * s), int(118 * s)), title[1], font=self.font, fill=self.accent + (a,))
        if self.mode == "full":
            lines = [
                ("PHASE", phase),
                ("SPEED", f"{telemetry['speed']:4.1f} m/s"),
                ("TO GOAL", f"{telemetry['goal']:4.1f} m"),
                ("CLEARANCE", f"{telemetry['clearance']:4.2f} m"),
                ("ALTITUDE", f"{telemetry['altitude']:4.2f} m"),
                ("TILT", f"{telemetry['tilt']:4.1f} deg"),
            ]
            x0, y0 = int(60 * s), image.size[1] - int(330 * s)
            draw.rounded_rectangle((x0, y0, x0 + int(420 * s), y0 + int(280 * s)), radius=int(18 * s), fill=self.panel)
            for i, (key, value) in enumerate(lines):
                y = y0 + int(22 * s) + i * int(42 * s)
                draw.text((x0 + int(24 * s), y), key, font=self.font_small, fill=self.accent + (255,))
                draw.text((x0 + int(200 * s), y - int(3 * s)), value, font=self.font, fill=self.text + (255,))
            footer = "AeroStrike Quad-250 (Fusion 360)  |  Isaac Sim 5.1 + Isaac Lab  |  PPO policy, 24-ray range sensor"
            draw.text((int(60 * s), image.size[1] - int(44 * s)), footer, font=self.font_small, fill=self.text + (230,))
        return np.asarray(Image.alpha_composite(image, overlay).convert("RGB"))


class CameraRig:
    """Shot program with critically damped smoothing of eye and target."""

    def __init__(self, env: AeroStrikeNavigationEnv) -> None:
        self.env = env
        self.eye = None
        self.target = None

    def place(self, eye: torch.Tensor, target: torch.Tensor, stiffness: float | None) -> None:
        if self.eye is None or stiffness is None:
            self.eye, self.target = eye.clone(), target.clone()
        else:
            self.eye += (eye - self.eye) * stiffness
            self.target += (target - self.target) * stiffness
        self.env.sim.set_camera_view(eye=self.eye.tolist(), target=self.target.tolist())

    def cut(self) -> None:
        self.eye = None


def main() -> None:
    look = load_look(args_cli.looks_config, args_cli.look)
    checkpoint_path = resolve_checkpoint(args_cli.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    cfg = AeroStrikeQuad250NavigationEnvCfg()
    cfg.scene.num_envs = 1
    cfg.warehouse_scene_variant = args_cli.scene_variant
    cfg.warehouse_scene_config_path = WORKSPACE_ROOT / look["scene_config_path"]
    cfg.warehouse_layout_seeds = (args_cli.layout_seed,)
    cfg.warehouse_layout_seed = args_cli.layout_seed
    cfg.start_yaw_noise_rad = 0.0
    cfg.goal_radius_m = -1.0  # the renderer detects arrival itself so the episode can be filmed past it
    cfg.episode_length_s = 600.0
    cfg.viewer.resolution = (args_cli.width, args_cli.height)
    goal_radius = 0.75

    apply_render_settings(look, args_cli.path_tracing)
    subframes = args_cli.subframes or (look.get("path_tracing_subframes", 16) if args_cli.path_tracing else 2)
    hud = Hud(look, args_cli.width, args_cli.height)
    writer = None
    if args_cli.still is None:
        args_cli.output.parent.mkdir(parents=True, exist_ok=True)
        fps = int(round(1.0 / (cfg.sim.dt * cfg.decimation)))
        writer = imageio.get_writer(args_cli.output, fps=fps, codec="libx264", quality=8, macro_block_size=8)

    seed = args_cli.layout_seed
    env = AeroStrikeNavigationEnv(cfg, render_mode="rgb_array")
    policy = build_policy_module(torch, checkpoint, cfg.observation_space, cfg.action_space).to(env.device)
    stage = env.sim.stage
    leds = light_up_robot(stage, "/World/envs/env_0/Robot", look.get("led_intensity", 40.0))
    print(f"[render] checkpoint {checkpoint_path}  seed {seed}  look {args_cli.look}  LED prims {leds}")
    set_focal_length(stage, look.get("focal_length_mm", 24.0))
    markers = make_markers(look)
    result = film_episode(env, policy, markers, hud, writer, look, seed, goal_radius, subframes)
    print(f"[render] RESULT seed {seed}: {result}")
    if writer is not None:
        writer.close()
        print(f"[render] wrote {args_cli.output}")


def make_markers(look: dict) -> dict:
    goal_color = tuple(look.get("goal_rgb", (0.1, 1.0, 0.45)))
    markers = {
        "goal": VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/AeroStrikeGoal",
            markers={
                "orb": sim_utils.SphereCfg(radius=0.18, visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=goal_color, emissive_color=tuple(c * 6.0 for c in goal_color))),
                "pole": sim_utils.CylinderCfg(radius=0.025, height=1.5, visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=goal_color, emissive_color=tuple(c * 2.0 for c in goal_color))),
            },
        )),
    }
    if look.get("show_trail", False):
        trail_color = tuple(look.get("trail_rgb", (1.0, 0.55, 0.0)))
        markers["trail"] = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/AeroStrikeTrail",
            markers={"dot": sim_utils.SphereCfg(radius=0.035, visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=trail_color, emissive_color=tuple(c * 1.5 for c in trail_color)))},
        ))
    if look.get("show_rays", False):
        ray_color = tuple(look.get("ray_rgb", (0.0, 0.8, 1.0)))
        markers["rays"] = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/AeroStrikeRays",
            markers={"hit": sim_utils.SphereCfg(radius=0.05, visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=ray_color, emissive_color=tuple(c * 3.0 for c in ray_color)))},
        ))
    return markers


def telemetry(env: AeroStrikeNavigationEnv) -> dict:
    data = env._robot.data
    return {
        "speed": float(torch.linalg.norm(data.root_lin_vel_w[0])),
        "goal": float(torch.linalg.norm(env._desired_pos_w[0] - data.root_pos_w[0])),
        "clearance": float(env._get_ray_distances_m()[0].min()),
        "altitude": float(data.root_pos_w[0, 2]),
        "tilt": math.degrees(math.acos(max(-1.0, min(1.0, float(-data.projected_gravity_b[0, 2]))))),
    }


def film_episode(env, policy, markers, hud, writer, look, seed, goal_radius, subframes) -> str:
    rig = CameraRig(env)
    obs, _ = env.reset()
    robot = env._robot
    device = env.device
    rotor_joints = robot.find_joints(".*_joint")[0]
    goal = env._desired_pos_w[0].clone()
    start = robot.data.root_pos_w[0].clone()
    markers["goal"].visualize(
        torch.stack((goal, torch.cat((goal[:2], goal[2:3] * 0.5)))),
        marker_indices=torch.tensor([0, 1], device=device),
    )
    trail: list[torch.Tensor] = []
    title = (look.get("title", "AeroStrike Quad-250"), f"Autonomous warehouse navigation  |  layout {seed}")
    frame_count = 0
    step_dt = env.step_dt

    def spin(on: bool) -> None:
        target = torch.full((1, len(rotor_joints)), look.get("prop_visual_rad_s", 40.0) if on else 0.0, device=device)
        robot.set_joint_velocity_target(target, joint_ids=rotor_joints)

    def capture(phase: str, title_alpha: float) -> None:
        nonlocal frame_count
        for _ in range(subframes):
            env.sim.render()
        frame = env.render(recompute=True)
        if frame is None or frame.size == 0:
            return
        frame = hud.draw(frame[..., :3], phase, telemetry(env), title, title_alpha)
        if args_cli.still is not None:
            Image.fromarray(frame).save(args_cli.still)
            return
        writer.append_data(frame)
        frame_count += 1
        if frame_count % 50 == 0:
            print(f"[render] {frame_count} frames ({phase})", flush=True)

    def update_overlays() -> None:
        if "trail" in markers:
            pos = robot.data.root_pos_w[0].clone()
            if not trail or torch.linalg.norm(pos - trail[-1]) > 0.2:
                trail.append(pos)
            markers["trail"].visualize(torch.stack(trail[-300:]))
        if "rays" in markers:
            hits = env._ray_caster.data.ray_hits_w[0]
            dist = env._get_ray_distances_m()[0]
            visible = hits[dist < env.cfg.ray_sensor_settings.max_range_m * 0.98]
            if visible.numel():
                markers["rays"].visualize(visible)

    hover = torch.zeros(1, 3, device=device)
    # Warm up the renderer (first frames are black while shaders compile and lights converge).
    print("[render] warming up renderer", flush=True)
    for _ in range(look.get("warmup_frames", 60)):
        env.sim.render()
    print("[render] warm-up done", flush=True)

    # Shot 1: establishing view of the layout, high and behind the start.
    to_goal = goal - start
    to_goal[2] = 0.0
    heading = to_goal / torch.linalg.norm(to_goal).clamp_min(1e-6)
    mid = (start + goal) / 2.0
    for k in range(int(2.2 / step_dt)):
        u = k * step_dt / 2.2
        eye = start - heading * (5.5 - 1.5 * u) + torch.tensor([0.0, 0.0, 6.5 - 2.0 * u], device=device)
        rig.place(eye, mid, None)
        env.step(hover)
        spin(False)
        capture("ESTABLISHING", min(1.0, u * 3.0))

    # Shot 2: orbit around the hovering drone while the props spin up.
    rig.cut()
    for k in range(int(2.4 / step_dt)):
        u = k * step_dt / 2.4
        angle = math.atan2(float(heading[1]), float(heading[0])) + math.pi * (0.65 - 0.55 * u)
        pos = robot.data.root_pos_w[0]
        eye = pos + torch.tensor([math.cos(angle) * 0.95, math.sin(angle) * 0.95, 0.22], device=device)
        rig.place(eye, pos + torch.tensor([0.0, 0.0, 0.02], device=device), None)
        spin(True)
        env.step(hover)
        capture("SPOOL-UP / HOVER", max(0.0, 1.0 - u * 1.5))

    # Shot 3: autonomous flight with a chase camera.
    rig.cut()
    outcome = "timeout"
    chase = look.get("chase", {"distance_m": 1.15, "height_m": 0.42, "lead_m": 2.0, "stiffness": 0.18})
    for k in range(int(args_cli.max_flight_s / step_dt)):
        with torch.inference_mode():
            action = policy(obs["policy"])
        obs, _, terminated, truncated, _ = env.step(action)
        spin(True)
        update_overlays()
        pos = robot.data.root_pos_w[0]
        yaw = float(yaw_from_quat(robot.data.root_quat_w)[0])
        fwd = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0], device=device)
        eye = pos - fwd * chase["distance_m"] + torch.tensor([0.0, 0.0, chase["height_m"]], device=device)
        rig.place(eye, pos + fwd * chase["lead_m"], chase["stiffness"] if k > 0 else None)
        capture("AUTONOMOUS FLIGHT", 0.0)
        if args_cli.still is not None:
            return "still written"
        if bool(terminated[0] | truncated[0]):
            outcome = "crash" if bool(env._collision[0]) else "terminated"
            break
        if float(torch.linalg.norm(env._desired_pos_w[0] - pos)) <= goal_radius:
            outcome = "goal reached"
            break

    # Shot 4: orbit at the goal (hover command), or hold on the crash.
    if outcome == "goal reached":
        rig.cut()
        for k in range(int(2.0 / step_dt)):
            u = k * step_dt / 2.0
            env.step(hover)
            spin(True)
            update_overlays()
            pos = robot.data.root_pos_w[0]
            angle = math.atan2(float(heading[1]), float(heading[0])) + math.pi * (1.0 - 0.4 * u)
            eye = pos + torch.tensor([math.cos(angle) * (1.2 + u), math.sin(angle) * (1.2 + u), 0.3 + 0.6 * u], device=device)
            rig.place(eye, pos, None)
            capture("GOAL REACHED", 0.0)
    return f"{outcome} after {frame_count} frames"


if __name__ == "__main__":
    try:
        main()
    finally:
        import os

        os._exit(0)  # SimulationApp.close() can hang after offscreen rendering
