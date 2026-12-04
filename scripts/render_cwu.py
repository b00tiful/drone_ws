#!/usr/bin/env python3
"""Night-warehouse video of the CWU policy flying a route in NVIDIA's full_warehouse (mp4 clip).

One route per process. Shot program per flight: establishing view of the dark hall, orbit while the
props spool up, chase camera during the autonomous flight, a camera waiting beyond the goal as the
drone brakes and holds, then a slow orbit around the hovering drone. Minimal text: an optional title
card at the start only. Overlays without text: FPV inset (camera on the CAD forward-camera mount),
lidar point cloud, goal ring, trajectory trail and a top-down mini-map.

The policy is the deterministic network exported to ONNX for ROS 2 (``scripts/export_policy.py``),
run in-process on the CWU sensor observation.

    ~/IsaacLab/isaaclab.sh -p scripts/render_cwu.py --route real_02 --title \
        --output outputs/videos/clips_night/real_02.mp4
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
    parser.add_argument("--checkpoint", type=str, default=None, help="skrl .pt (default: newest CWU best_agent.pt)")
    parser.add_argument("--route", type=str, default="real_02", help="route name in --routes_config")
    parser.add_argument("--routes_config", type=Path, default=WORKSPACE_ROOT / "configs" / "real_warehouse_routes.yaml")
    parser.add_argument("--scene_config", type=Path, default=WORKSPACE_ROOT / "configs" / "scene_nvidia_warehouse.yaml")
    parser.add_argument("--look", default="night")
    parser.add_argument("--looks_config", type=Path, default=WORKSPACE_ROOT / "configs" / "demo_looks.yaml")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--max_flight_s", type=float, default=35.0)
    parser.add_argument("--goal_capture_m", type=float, default=0.0,
                        help="> 0: P position-hold takes over inside this goal distance (reported in the outcome)")
    parser.add_argument("--title", action="store_true", help="title card in the first seconds (first clip only)")
    parser.add_argument("--path_tracing", action="store_true")
    parser.add_argument("--subframes", type=int, default=None)
    parser.add_argument("--still", type=Path, default=None, help="write one PNG of --still_shot and stop")
    parser.add_argument("--still_shot", choices=("establish", "orbit", "flight", "hover"), default="orbit")
    parser.add_argument("--still_flight_s", type=float, default=6.0, help="flight time of a --still_shot flight")
    parser.add_argument("--no_policy", action="store_true", help="hover only (lighting tests without a checkpoint)")
    parser.add_argument("--scene_variant", choices=("nvidia", "racks"), default="nvidia",
                        help="racks = light procedural layout for pipeline debugging (no night lighting, no mini-map)")
    parser.add_argument("--layout_seed", type=int, default=201, help="racks layout seed")
    parser.add_argument("--debug_lights", action="store_true", help="list every light prim and key render settings")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a carb/RTX setting of the look (repeatable)")
    parser.add_argument("--sweep", default=None, metavar="KEY=V1,V2,...",
                        help="with --still: one PNG per value of a carb setting (look tuning)")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    args.headless = True
    cache = WORKSPACE_ROOT / "outputs" / "ov_texturecache"
    cache.mkdir(parents=True, exist_ok=True)
    args.kit_args = f"{args.kit_args or ''} --/rtx-transient/resourcemanager/localTextureCachePath={cache}".strip()
    if args.output is None and args.still is None:
        parser.error("--output or --still is required")
    return args


args_cli = parse_args()
simulation_app = AppLauncher(args_cli).app

import carb  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaaclab.sensors.ray_caster import MultiMeshRayCaster  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_apply_yaw  # noqa: E402
from isaaclab.utils.warp import raycast_mesh  # noqa: E402

from aerostrike_lab.assets.quad250 import apply_visual_materials  # noqa: E402
from aerostrike_lab.control.flight_controller import yaw_from_quat  # noqa: E402
from aerostrike_lab.tasks.navigation.nav_env import AeroStrikeNavigationEnv  # noqa: E402
from aerostrike_lab.tasks.navigation.nav_env_cfg import AeroStrikeCwuNavigationEnvCfg  # noqa: E402
from export_policy import build_policy_module  # noqa: E402

CAMERA_PRIM = "/OmniverseKit_Persp"
FPV_PRIM = "/World/FPVCamera"
ROBOT_PRIM = "/World/envs/env_0/Robot"


def resolve_checkpoint(text: str | None) -> Path:
    if text:
        path = Path(text)
        return path if path.is_absolute() else WORKSPACE_ROOT / path
    candidates = sorted((WORKSPACE_ROOT / "logs" / "skrl" / "aerostrike_cwu").glob("*/checkpoints/best_agent.pt"))
    if not candidates:
        raise FileNotFoundError("no CWU checkpoint found; pass --checkpoint")
    return candidates[-1]


def font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for root in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF"):
        if (Path(root) / name).exists():
            return ImageFont.truetype(str(Path(root) / name), size)
    return ImageFont.load_default()


# ----------------------------------------------------------------------------------------------
# Lighting


def deinstance_ancestors(stage: Usd.Stage, prims: list[Usd.Prim]) -> None:
    """Make instance proxies editable by turning their instance roots into ordinary prims."""
    roots = set()
    for prim in prims:
        parent = prim
        while parent and parent.IsValid():
            if parent.IsInstance():
                roots.add(parent.GetPath())
            parent = parent.GetParent()
    for path in roots:
        stage.GetPrimAtPath(path).SetInstanceable(False)


def night_lighting(stage: Usd.Stage, look: dict, warehouse_root: str) -> dict:
    """Night look: sun/sky off, ceiling practicals on (some warm, some off), dark dome, accents."""
    root = stage.GetPrimAtPath(warehouse_root)
    lights = [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdLux.LightAPI) or "Light" in p.GetTypeName()]
    deinstance_ancestors(stage, lights)
    lights = [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdLux.LightAPI) or "Light" in p.GetTypeName()]
    cfg = look.get("practicals", {})
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    counts = {"off_sun_dome": 0, "practical_on": 0, "practical_off": 0, "warm": 0}
    for prim in lights:
        light = UsdLux.LightAPI(prim)
        kind = prim.GetTypeName()
        if kind in ("DistantLight", "DomeLight"):
            light.GetIntensityAttr().Set(0.0)
            UsdGeom.Imageable(prim).MakeInvisible()
            counts["off_sun_dome"] += 1
            continue
        intensity_attr = light.GetIntensityAttr()
        base = float(intensity_attr.Get() or 0.0)
        if rng.random() < float(cfg.get("off_fraction", 0.0)):
            intensity_attr.Set(0.0)
            counts["practical_off"] += 1
            continue
        warm = rng.random() < float(cfg.get("warm_fraction", 0.0))
        intensity_attr.Set(base * float(cfg.get("intensity_scale", 1.0)) * float(rng.uniform(0.85, 1.15)))
        light.CreateEnableColorTemperatureAttr().Set(True)
        if cfg.get("cone_angle_deg"):
            shaping = UsdLux.ShapingAPI.Apply(prim)
            shaping.CreateShapingConeAngleAttr().Set(float(cfg["cone_angle_deg"]))
            shaping.CreateShapingConeSoftnessAttr().Set(float(cfg.get("cone_softness", 0.3)))
        temperature = cfg.get("warm_color_temperature_k", 3000.0) if warm else cfg.get("color_temperature_k", 4300.0)
        light.CreateColorTemperatureAttr().Set(float(temperature))
        counts["practical_on"] += 1
        counts["warm"] += int(warm)
    ambient = stage.GetPrimAtPath("/World/AmbientLight")
    if ambient.IsValid():
        UsdLux.LightAPI(ambient).GetIntensityAttr().Set(float(look.get("ambient_intensity", 0.0)))
    for i, accent in enumerate(look.get("accent_lights", []) or []):
        sphere = UsdLux.SphereLight.Define(stage, f"/World/AccentLights/Accent_{i:02d}")
        sphere.CreateRadiusAttr(float(accent.get("radius", 0.3)))
        sphere.CreateIntensityAttr(float(accent.get("intensity", 30000.0)))
        sphere.CreateEnableColorTemperatureAttr(True)
        sphere.CreateColorTemperatureAttr(float(accent.get("color_temperature_k", 2800.0)))
        UsdGeom.Xformable(sphere.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*accent["position"]))
    return counts


def apply_render_settings(look: dict, path_tracing: bool) -> None:
    settings = carb.settings.get_settings()
    for key, value in (look.get("rtx") or {}).items():
        settings.set(key, value)
    if path_tracing:
        for key, value in (look.get("path_tracing") or {}).items():
            settings.set(key, value)
    for item in args_cli.set:
        key, value = item.split("=", 1)
        settings.set(key, yaml.safe_load(value))


def set_camera_optics(stage: Usd.Stage, focal_mm: float, f_stop: float, focus_m: float) -> None:
    camera = UsdGeom.Camera(stage.GetPrimAtPath(CAMERA_PRIM))
    if camera:
        camera.GetFocalLengthAttr().Set(focal_mm)
        camera.GetFStopAttr().Set(f_stop)
        camera.GetFocusDistanceAttr().Set(max(focus_m, 0.3))
    carb.settings.get_settings().set("/rtx/post/dof/subjectDistance", max(focus_m, 0.3))


# ----------------------------------------------------------------------------------------------
# FPV camera (separate render product, pose copied from the body every frame)


class FpvCamera:
    def __init__(self, stage: Usd.Stage, robot_cfg_path: Path, width: int, height: int) -> None:
        with robot_cfg_path.open("r", encoding="utf-8") as stream:
            fpv = (yaml.safe_load(stream) or {}).get("fpv_camera", {})
        self.offset = torch.tensor(fpv.get("offset_m", (0.07, 0.0, 0.02)), dtype=torch.float)
        pitch = math.radians(float(fpv.get("pitch_deg", 12.0)))
        c, s = math.cos(pitch), math.sin(pitch)
        # rows = camera X (right), Y (up), Z (backward) in the body frame (x fwd, y left, z up)
        self.rot_body = np.array([[0.0, -1.0, 0.0], [-s, 0.0, c], [-c, 0.0, -s]])
        camera = UsdGeom.Camera.Define(stage, FPV_PRIM)
        camera.CreateFocalLengthAttr(float(fpv.get("focal_length_mm", 10.0)))
        camera.CreateHorizontalApertureAttr(20.955)
        camera.CreateVerticalApertureAttr(20.955 * height / width)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.03, 200.0))
        self.op = UsdGeom.Xformable(camera.GetPrim()).AddTransformOp()
        self.render_product = rep.create.render_product(FPV_PRIM, (width, height))
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach([self.render_product])

    def update_pose(self, pos_w: torch.Tensor, quat_w: torch.Tensor) -> None:
        offset_w = quat_apply(quat_w.unsqueeze(0).cpu(), self.offset.unsqueeze(0))[0]
        w, x, y, z = (float(v) for v in quat_w.cpu())
        body = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])
        rows_w = self.rot_body @ body.T  # each camera axis expressed in the world frame
        position = (pos_w.cpu() + offset_w).tolist()
        matrix = Gf.Matrix4d(
            rows_w[0, 0], rows_w[0, 1], rows_w[0, 2], 0.0,
            rows_w[1, 0], rows_w[1, 1], rows_w[1, 2], 0.0,
            rows_w[2, 0], rows_w[2, 1], rows_w[2, 2], 0.0,
            position[0], position[1], position[2], 1.0,
        )
        self.op.Set(matrix)

    def image(self) -> np.ndarray | None:
        data = self.annotator.get_data()
        if data is None or not hasattr(data, "shape") or data.size == 0:
            return None
        return np.asarray(data)[..., :3]


# ----------------------------------------------------------------------------------------------
# 3-D overlays


def emissive_sphere(radius: float, rgb: tuple[float, float, float], glow: float) -> sim_utils.SphereCfg:
    return sim_utils.SphereCfg(radius=radius, visual_material=sim_utils.PreviewSurfaceCfg(
        diffuse_color=rgb, emissive_color=tuple(c * glow for c in rgb)))


def make_markers(look: dict) -> dict[str, VisualizationMarkers]:
    goal = tuple(look.get("goal_rgb", (0.25, 1.0, 0.6)))
    trail = tuple(look.get("trail_rgb", (0.25, 0.6, 1.0)))
    lidar = tuple(look.get("lidar_rgb", (0.0, 0.85, 1.0)))
    history = int(look.get("lidar_history", 3))
    return {
        "goal": VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/CwuGoal", markers={
            "ring": emissive_sphere(0.018, goal, float(look.get("goal_glow", 1.5))),
            "centre": emissive_sphere(0.03, goal, float(look.get("goal_glow", 1.5)) * 1.5)})),
        "trail": VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/CwuTrail", markers={
            "dot": emissive_sphere(0.009, trail, float(look.get("trail_glow", 1.5)))})),
        "lidar": VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/CwuLidar", markers={
            f"age{k}": emissive_sphere(float(look.get("lidar_point_radius_m", 0.009)), lidar,
                                       float(look.get("lidar_glow", 2.5)) * (0.45 ** k)) for k in range(history)})),
    }


class LidarCloud:
    """Dense visual-only scan (not the policy's 48 rays) from the lidar puck, level and heading-relative."""

    def __init__(self, env: AeroStrikeNavigationEnv, look: dict) -> None:
        settings = env.cfg.ray_sensor_settings
        channels, azimuths = int(look.get("lidar_channels", 16)), int(look.get("lidar_azimuths", 120))
        v = torch.deg2rad(torch.linspace(-15.0, 15.0, channels, device=env.device))
        h = torch.deg2rad(torch.linspace(-180.0, 180.0, azimuths + 1, device=env.device)[:-1])
        vv, hh = torch.meshgrid(v, h, indexing="ij")
        self.directions = torch.stack((torch.cos(vv) * torch.cos(hh), torch.cos(vv) * torch.sin(hh), torch.sin(vv)), -1).reshape(-1, 3)
        self.offset = torch.tensor(settings.offset_m, device=env.device)
        self.max_range = settings.max_range_m
        self.mesh = MultiMeshRayCaster.meshes[env._warehouse_root_for_env(0)]
        self.history: list[torch.Tensor] = []
        self.size = int(look.get("lidar_history", 3))
        self.env = env

    def scan(self) -> None:
        data = self.env._robot.data
        quat = data.root_quat_w[:1]
        origin = data.root_pos_w[0] + quat_apply(quat, self.offset.unsqueeze(0))[0]
        dirs = quat_apply_yaw(quat.expand(self.directions.shape[0], 4), self.directions)
        starts = origin.unsqueeze(0).expand_as(dirs).contiguous()
        hits, dist, _, _ = raycast_mesh(starts.unsqueeze(0), dirs.unsqueeze(0).contiguous(), self.mesh,
                                        max_dist=self.max_range, return_distance=True)
        hits, dist = hits[0], dist[0]
        keep = torch.isfinite(dist) & (dist < self.max_range) & (dist > 0.3)
        self.history.insert(0, hits[keep])
        self.history = self.history[: self.size]

    def draw(self, marker: VisualizationMarkers) -> None:
        if not self.history:
            return
        points = torch.cat(self.history)
        indices = torch.cat([torch.full((len(h),), k, dtype=torch.long, device=points.device) for k, h in enumerate(self.history)])
        if len(points):
            marker.visualize(translations=points, marker_indices=indices)


def ring_points(centre: torch.Tensor, radius: float, count: int = 40) -> torch.Tensor:
    angles = torch.linspace(0.0, 2.0 * math.pi, count + 1, device=centre.device)[:-1]
    return torch.stack((centre[0] + radius * torch.cos(angles), centre[1] + radius * torch.sin(angles),
                        centre[2].expand(count)), dim=1)


# ----------------------------------------------------------------------------------------------
# 2-D overlays (no text after the title card)


class Overlay:
    def __init__(self, look: dict, width: int, height: int, occupancy_path: Path | None) -> None:
        self.look = look
        self.width, self.height = width, height
        s = height / 1080.0
        self.scale = s
        self.font_title = font(int(54 * s), bold=True)
        self.font_sub = font(int(30 * s))
        mm = look.get("minimap", {})
        fpv = look.get("fpv", {})
        self.fpv_w = int(width * float(fpv.get("width_fraction", 0.25)))
        self.fpv_h = int(self.fpv_w * 9 / 16)
        self.fpv_frame = tuple(fpv.get("frame_rgb", (200, 205, 210)))
        self.map_base = None
        if occupancy_path is None:
            return
        data = np.load(occupancy_path)
        occ = data["occupancy"].astype(bool)
        origin, cell = data["origin"].astype(float), float(data["cell_m"])
        rows = np.nonzero(occ.any(axis=1))[0]
        cols = np.nonzero(occ.any(axis=0))[0]
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        occ = occ[r0:r1, c0:c1]
        self.map_origin = (origin[0] + c0 * cell, origin[1] + r0 * cell)
        self.map_cell = cell
        self.map_shape = occ.shape
        map_h = int(height * float(mm.get("height_fraction", 0.36)))
        map_w = int(map_h * occ.shape[1] / occ.shape[0])
        self.map_size = (map_w, map_h)
        panel = np.zeros((occ.shape[0], occ.shape[1], 4), dtype=np.uint8)
        panel[...] = tuple(mm.get("panel_rgba", (10, 12, 16, 190)))
        panel[occ] = tuple(mm.get("obstacle_rgb", (235, 150, 50))) + (235,)
        image = Image.fromarray(panel[::-1], "RGBA")  # row 0 = smallest y -> bottom of the panel
        self.map_base = image.resize(self.map_size, Image.NEAREST)
        self.map_pos = (width - map_w - int(40 * s), int(40 * s))
        self.path_rgb = tuple(mm.get("path_rgb", (70, 170, 255)))
        self.goal_rgb = tuple(mm.get("goal_rgb", (90, 255, 160)))

    def to_map(self, x: float, y: float) -> tuple[float, float]:
        u = (x - self.map_origin[0]) / self.map_cell / self.map_shape[1] * self.map_size[0]
        v = (1.0 - (y - self.map_origin[1]) / self.map_cell / self.map_shape[0]) * self.map_size[1]
        return self.map_pos[0] + u, self.map_pos[1] + v

    def compose(self, frame: np.ndarray, fpv: np.ndarray | None, path: list[tuple[float, float]],
                drone: tuple[float, float, float], goal: tuple[float, float], title_alpha: float) -> np.ndarray:
        image = Image.fromarray(frame).convert("RGBA")
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        s = self.scale
        # mini-map
        if self.map_base is not None:
            self.draw_map(layer, draw, path, drone, goal)
        self.draw_rest(layer, draw, fpv, title_alpha)
        return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))

    def draw_map(self, layer, draw, path, drone, goal) -> None:
        s = self.scale
        layer.paste(self.map_base, self.map_pos)
        if len(path) > 1:
            draw.line([self.to_map(x, y) for x, y in path], fill=self.path_rgb + (255,), width=max(2, int(3 * s)))
        gx, gy = self.to_map(*goal)
        r = max(4, int(7 * s))
        draw.ellipse((gx - r, gy - r, gx + r, gy + r), outline=self.goal_rgb + (255,), width=max(2, int(2 * s)))
        dx, dy = self.to_map(drone[0], drone[1])
        heading = drone[2]
        tip = (dx + math.cos(heading) * 11 * s, dy - math.sin(heading) * 11 * s)
        left = (dx + math.cos(heading + 2.5) * 7 * s, dy - math.sin(heading + 2.5) * 7 * s)
        right = (dx + math.cos(heading - 2.5) * 7 * s, dy - math.sin(heading - 2.5) * 7 * s)
        draw.polygon([tip, left, right], fill=(255, 255, 255, 255))

    def draw_rest(self, layer, draw, fpv, title_alpha: float) -> None:
        s = self.scale
        # FPV inset, bottom-right, thin frame, no label
        if fpv is not None:
            inset = Image.fromarray(fpv).resize((self.fpv_w, self.fpv_h), Image.BILINEAR).convert("RGBA")
            x0 = self.width - self.fpv_w - int(40 * s)
            y0 = self.height - self.fpv_h - int(40 * s)
            layer.paste(inset, (x0, y0))
            draw.rectangle((x0 - 2, y0 - 2, x0 + self.fpv_w + 1, y0 + self.fpv_h + 1), outline=self.fpv_frame + (220,), width=2)
        # title card (first clip only)
        if title_alpha > 0.0:
            a = int(255 * title_alpha)
            draw.text((int(80 * s), self.height - int(190 * s)), self.look.get("title", ""), font=self.font_title, fill=(245, 245, 240, a))
            draw.text((int(82 * s), self.height - int(120 * s)), self.look.get("subtitle", ""), font=self.font_sub, fill=(200, 205, 210, a))


# ----------------------------------------------------------------------------------------------


def main() -> None:
    with args_cli.looks_config.open("r", encoding="utf-8") as stream:
        look = yaml.safe_load(stream)["looks"][args_cli.look]
    with args_cli.routes_config.open("r", encoding="utf-8") as stream:
        route_list = yaml.safe_load(stream)["routes"]
    names = [r["name"] for r in route_list]
    if args_cli.route not in names:
        raise SystemExit(f"route {args_cli.route} not in {names}")
    route_index = names.index(args_cli.route)

    cfg = AeroStrikeCwuNavigationEnvCfg()
    cfg.scene.num_envs = 1
    racks = args_cli.scene_variant == "racks"
    if racks:
        cfg.warehouse_layout_seed = args_cli.layout_seed
        cfg.warehouse_layout_seeds = (args_cli.layout_seed,)
    else:
        cfg.warehouse_scene_variant = "nvidia"
        cfg.warehouse_scene_config_path = args_cli.scene_config
    cfg.routes_per_layout = 1
    cfg.start_yaw_noise_rad = 0.0
    cfg.hold_time_s = 1.0e6  # the renderer detects the hold itself and keeps filming the hover
    cfg.goal_capture_radius_m = args_cli.goal_capture_m
    cfg.episode_length_s = 900.0
    cfg.viewer.resolution = (args_cli.width, args_cli.height)
    cfg.robot.spawn.make_instanceable = False
    cfg.robot.spawn.usd_dir = str(WORKSPACE_ROOT / "assets" / "robots" / "aerostrike_quad250_render")

    subframes = args_cli.subframes or (int(look.get("path_tracing_subframes", 4)) if args_cli.path_tracing else 2)
    env = AeroStrikeNavigationEnv(cfg, render_mode="rgb_array")
    stage = env.sim.stage
    # film the chosen route: rotate env 0's route bank so it comes first
    if not racks:
        env._route_bank[0] = torch.roll(env._route_bank[0], -route_index, dims=0)
    policy = None
    checkpoint_path = None
    if not args_cli.no_policy:
        checkpoint_path = resolve_checkpoint(args_cli.checkpoint)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        policy = build_policy_module(torch, checkpoint, cfg.observation_space, cfg.action_space).to(env.device)
    bound = apply_visual_materials(stage, ROBOT_PRIM, look.get("led_intensity", 60.0))
    counts = {} if racks else night_lighting(stage, look, env._warehouse_root_for_env(0))
    apply_render_settings(look, args_cli.path_tracing)  # after env creation: Isaac Lab resets RTX settings
    print(f"[render] route {args_cli.route}  checkpoint {checkpoint_path}  robot prims {bound}  lights {counts}", flush=True)
    if args_cli.debug_lights:
        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdLux.LightAPI) or "Light" in prim.GetTypeName():
                attr = prim.GetAttribute("inputs:intensity")
                vis = UsdGeom.Imageable(prim).ComputeVisibility() if prim.IsA(UsdGeom.Imageable) else "-"
                print(f"[lights] {prim.GetPath()} {prim.GetTypeName()} I={attr.Get() if attr else None} vis={vis}", flush=True)
        st = carb.settings.get_settings()
        for key in ("/rtx/sceneDb/ambientLightIntensity", "/rtx/useViewLightingMode", "/rtx/post/tonemap/filmIso",
                    "/rtx/post/histogram/enabled", "/rtx/indirectDiffuse/enabled", "/rtx/rendermode"):
            print(f"[settings] {key} = {st.get(key)}", flush=True)
    fpv = FpvCamera(stage, cfg.robot_config_path, 640, 360)
    markers = make_markers(look)
    cloud = LidarCloud(env, look)
    overlay = Overlay(look, args_cli.width, args_cli.height,
                      None if racks else WORKSPACE_ROOT / "outputs" / "environments" / "full_warehouse_occupancy.npz")
    writer = None
    fps = int(look.get("fps", 30))
    if args_cli.still is None:
        args_cli.output.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(args_cli.output, fps=fps, codec="libx264", quality=9, macro_block_size=8,
                                    ffmpeg_params=["-pix_fmt", "yuv420p"])
    result = film(env, policy, look, markers, cloud, fpv, overlay, writer, subframes, fps)
    print(f"[render] RESULT {args_cli.route}: {result}", flush=True)
    if writer is not None:
        writer.close()
        print(f"[render] wrote {args_cli.output}", flush=True)


def film(env, policy, look, markers, cloud, fpv, overlay, writer, subframes: int, fps: int) -> str:
    device = env.device
    robot = env._robot
    rotor_joints = robot.find_joints(".*_joint")[0]
    obs, _ = env.reset()
    goal = env._desired_pos_w[0].clone()
    start = robot.data.root_pos_w[0].clone()
    heading = goal - start
    heading[2] = 0.0
    heading = heading / torch.linalg.norm(heading).clamp_min(1e-6)
    up = torch.tensor([0.0, 0.0, 1.0], device=device)
    side = torch.linalg.cross(up, heading)
    markers["goal"].visualize(
        translations=torch.cat((ring_points(goal, env.cfg.goal_radius_m), goal.unsqueeze(0))),
        marker_indices=torch.tensor([0] * 40 + [1], device=device),
    )
    rig = {"eye": None, "target": None}
    path: list[tuple[float, float]] = []
    trail: list[torch.Tensor] = []
    state = {"frames": 0, "sim_t": 0.0, "next_frame_t": 0.0, "title_t": 0.0}
    focal = float(look.get("focal_length_mm", 35.0))
    f_stop = float(look.get("f_stop", 2.0))
    title_s = float(look.get("title_seconds", 3.0)) if args_cli.title else 0.0
    hover_cmd = torch.zeros(1, 3, device=device)

    follow = look.get("follow_light")
    follow_op = None
    if follow:
        fill = UsdLux.SphereLight.Define(env.sim.stage, "/World/FollowLight")
        fill.CreateRadiusAttr(float(follow.get("radius", 0.25)))
        fill.CreateIntensityAttr(float(follow.get("intensity", 1500.0)))
        fill.CreateEnableColorTemperatureAttr(True)
        fill.CreateColorTemperatureAttr(float(follow.get("color_temperature_k", 5200.0)))
        follow_op = UsdGeom.Xformable(fill.GetPrim()).AddTranslateOp()

    def spin() -> None:
        target = torch.full((1, len(rotor_joints)), look.get("prop_visual_rad_s", 40.0), device=device)
        robot.set_joint_velocity_target(target, joint_ids=rotor_joints)

    def safe_eye(eye: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Pull the camera in front of any geometry between the target and the desired eye."""
        offset = eye - target
        distance = float(torch.linalg.norm(offset))
        if distance < 1e-3:
            return eye
        direction = (offset / distance).reshape(1, 1, 3).contiguous()
        _, hit, _, _ = raycast_mesh(target.reshape(1, 1, 3).contiguous(), direction, cloud.mesh,
                                    max_dist=distance + 0.4, return_distance=True)
        hit_distance = float(hit[0, 0])
        if math.isfinite(hit_distance) and hit_distance < distance + 0.35:
            return target + offset / distance * max(0.35, hit_distance - 0.35)
        return eye

    def place(eye: torch.Tensor, target: torch.Tensor, stiffness: float | None, check: bool = True) -> None:
        if check:
            eye = safe_eye(eye, target)
        if rig["eye"] is None or stiffness is None:
            rig["eye"], rig["target"] = eye.clone(), target.clone()
        else:
            rig["eye"] += (eye - rig["eye"]) * stiffness
            rig["target"] += (target - rig["target"]) * stiffness
            if check:
                rig["eye"] = safe_eye(rig["eye"], rig["target"])  # the lagging eye can swing into a rack
        env.sim.set_camera_view(eye=rig["eye"].tolist(), target=rig["target"].tolist())

    def overlays() -> None:
        pos = robot.data.root_pos_w[0].clone()
        if not path or math.dist(path[-1], (float(pos[0]), float(pos[1]))) > 0.1:
            path.append((float(pos[0]), float(pos[1])))
        if not trail or torch.linalg.norm(pos - trail[-1]) > 0.04:
            trail.append(pos)
        behind = [p for p in trail[-1500:] if torch.linalg.norm(p - pos) > 0.45]
        if behind:
            markers["trail"].visualize(translations=torch.stack(behind))
        cloud.scan()
        cloud.draw(markers["lidar"])

    def capture(force: bool = False) -> bool:
        """Render and write a frame when the 30 fps clock is due. Returns True if a still was written."""
        if not force and state["sim_t"] + 1e-9 < state["next_frame_t"]:
            return False
        state["next_frame_t"] += 1.0 / fps
        pos = robot.data.root_pos_w[0]
        set_camera_optics(env.sim.stage, focal, f_stop, float(torch.linalg.norm(rig["eye"] - pos)))
        fpv.update_pose(pos, robot.data.root_quat_w[0])
        if follow_op is not None:
            follow_op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2]) + float(follow.get("height_m", 1.3))))
        for _ in range(subframes):
            env.sim.render()
        frame = env.render(recompute=True)
        if frame is None or frame.size == 0:
            return False
        if float(frame[..., :3].mean()) < 0.5 and float(frame[..., :3].max()) < 8:
            # an isolated black frame (camera clipping a prop) repeats the last good frame;
            # a run of them means the renderer failed
            state["black_run"] = state.get("black_run", 0) + 1
            if state["black_run"] > 10 or state.get("last_image") is None:
                raise RuntimeError("rendered frame is black; check the log for RTX errors (GPU memory?)")
            print(f"[render] black frame {state['frames']} replaced by the previous frame", flush=True)
            writer.append_data(state["last_image"])
            state["frames"] += 1
            return False
        state["black_run"] = 0
        yaw = float(yaw_from_quat(robot.data.root_quat_w)[0])
        t = state["frames"] / fps
        alpha = 0.0
        if title_s > 0.0 and t < title_s:
            alpha = min(1.0, t / 0.6, (title_s - t) / 0.8)
        image = overlay.compose(frame[..., :3], fpv.image(), path, (float(pos[0]), float(pos[1]), yaw),
                                (float(goal[0]), float(goal[1])), max(0.0, alpha))
        if args_cli.still is not None:
            Image.fromarray(image).save(args_cli.still)
            if args_cli.sweep:
                key, values = args_cli.sweep.split("=", 1)
                for value in values.split(","):
                    carb.settings.get_settings().set(key, yaml.safe_load(value))
                    for _ in range(subframes + 6):
                        env.sim.render()
                    swept = env.render(recompute=True)
                    out = args_cli.still.with_name(f"{args_cli.still.stem}_{key.split('/')[-1]}_{value}.png")
                    Image.fromarray(overlay.compose(swept[..., :3], fpv.image(), path, (float(pos[0]), float(pos[1]), yaw),
                                                    (float(goal[0]), float(goal[1])), 0.0)).save(out)
                    print(f"[render] sweep still {out}", flush=True)
            return True
        writer.append_data(image)
        state["last_image"] = image
        state["frames"] += 1
        if state["frames"] % 60 == 0:
            print(f"[render] {state['frames']} frames", flush=True)
        return False

    def step(action: torch.Tensor):
        out = env.step(action)
        spin()
        state["sim_t"] += env.step_dt
        return out

    env.render(recompute=True)
    print("[render] warming up renderer", flush=True)
    for _ in range(int(look.get("warmup_frames", 80))):
        env.sim.render()
    print("[render] warm-up done", flush=True)

    # Shot 1: establishing view down the hall toward the racks, slow push-in.
    for k in range(int(3.2 / env.step_dt)):
        u = k * env.step_dt / 3.2
        eye = start - heading * (3.6 - 1.0 * u) + side * 1.1 + up * (1.4 - 0.4 * u)
        place(eye, start + heading * 6.0 + up * 0.7, None)
        obs, *_ = step(hover_cmd)
        overlays()
        if args_cli.still is not None:
            if args_cli.still_shot == "establish" and k == int(2.0 / env.step_dt):
                capture(force=True)
                return "still written"
            continue
        capture()

    # Shot 2: low orbit around the hovering drone.
    rig["eye"] = None
    base_angle = math.atan2(float(heading[1]), float(heading[0]))
    for k in range(int(2.6 / env.step_dt)):
        u = k * env.step_dt / 2.6
        angle = base_angle + math.pi * (0.75 - 0.6 * u)
        pos = robot.data.root_pos_w[0]
        eye = pos + torch.tensor([math.cos(angle) * 1.1, math.sin(angle) * 1.1, 0.25 + 0.1 * u], device=device)
        place(eye, pos, None)
        obs, *_ = step(hover_cmd)
        overlays()
        if args_cli.still is not None:
            if args_cli.still_shot == "orbit" and k == int(1.5 / env.step_dt):
                capture(force=True)
                return "still written"
            continue
        capture()

    # Shot 3: autonomous flight (chase), then a camera waiting beyond the goal.
    rig["eye"] = None
    chase = look.get("chase", {})
    goal_cam = look.get("goal_camera", {})
    outcome = "timeout"
    hold_steps = 0
    need = max(1, round(2.0 / env.step_dt))
    goal_eye = goal + heading * float(goal_cam.get("behind_goal_m", 3.6)) + up * float(goal_cam.get("height_m", 0.35))
    # checked once from the goal (inside the aisle), then fixed: checking it per frame from the drone
    # pulls it onto the rack end while the drone is still outside the aisle
    goal_eye = safe_eye(goal_eye, goal + up * float(goal_cam.get("height_m", 0.35)))
    goal_view = False
    for k in range(int(args_cli.max_flight_s / env.step_dt)):
        if policy is None:
            action = hover_cmd
        else:
            with torch.inference_mode():
                action = policy(obs["policy"])
        obs, _, terminated, truncated, _ = step(action)
        if bool(terminated[0] | truncated[0]):
            diag = env.get_completed_episode_diagnostics(torch.tensor([0], device=device))
            outcome = "crash" if bool(diag["collision"][0]) else "terminated (altitude/time)"
            break
        overlays()
        pos = robot.data.root_pos_w[0]
        distance = float(torch.linalg.norm(goal - pos))
        if distance < float(goal_cam.get("switch_distance_m", 11.0)) and not goal_view:
            goal_view = True
            rig["eye"] = None
        if goal_view:
            place(goal_eye, pos, 0.25 if rig["eye"] is not None else None, check=False)
        else:
            yaw = float(yaw_from_quat(robot.data.root_quat_w)[0])
            fwd = torch.tensor([math.cos(yaw), math.sin(yaw), 0.0], device=device)
            eye = pos - fwd * float(chase.get("distance_m", 2.4)) + up * float(chase.get("height_m", 0.75))
            place(eye, pos + fwd * float(chase.get("lead_m", 3.0)), float(chase.get("stiffness", 0.08)) if k > 0 else None)
        if args_cli.still is not None:
            if args_cli.still_shot == "flight" and k * env.step_dt >= args_cli.still_flight_s:
                capture(force=True)
                return "still written"
        else:
            capture()
        speed = float(torch.linalg.norm(robot.data.root_lin_vel_w[0]))
        hold_steps = hold_steps + 1 if (distance <= env.cfg.goal_radius_m and speed < env.cfg.hold_speed_mps) else 0
        if hold_steps >= need:
            outcome = f"hold reached after {k * env.step_dt:.1f} s"
            if bool(env._captured[0]):
                outcome += f" (goal capture inside {args_cli.goal_capture_m:.1f} m)"
            break

    # Shot 4: slow orbit around the hovering drone (policy keeps holding the goal).
    if outcome.startswith("hold"):
        orbit = look.get("hover_orbit", {})
        seconds = float(orbit.get("seconds", 4.5))
        radius = float(orbit.get("radius_m", 1.7))
        arc = math.radians(float(orbit.get("arc_deg", 140.0)))
        back = math.atan2(-float(heading[1]), -float(heading[0]))  # camera starts in front of the drone
        rig["eye"] = None
        drift = 0.0
        # the hovering drone marks the goal now; in narrow aisles the orbit passes close to the ring
        # and the trail, which would fill the foreground
        markers["goal"].set_visibility(False)
        markers["trail"].set_visibility(False)
        for k in range(int(seconds / env.step_dt)):
            u = k * env.step_dt / seconds
            with torch.inference_mode():
                action = policy(obs["policy"]) if policy is not None else hover_cmd
            obs, _, terminated, truncated, _ = step(action)
            if bool(terminated[0] | truncated[0]):
                outcome += "; terminated during hover"
                break
            overlays()
            pos = robot.data.root_pos_w[0]
            drift = max(drift, float(torch.linalg.norm(goal - pos)))
            angle = back + arc * (u - 0.5)
            eye = pos + torch.tensor([math.cos(angle) * radius, math.sin(angle) * radius, float(orbit.get("height_m", 0.35))], device=device)
            place(eye, pos, None)
            if args_cli.still is not None:
                if args_cli.still_shot == "hover" and u >= 0.4:
                    capture(force=True)
                    return "still written"
                continue
            capture()
        outcome += f"; max distance from goal during {seconds:.1f} s hover {drift:.2f} m"
    elif outcome == "crash":
        for _ in range(int(0.8 / env.step_dt)):
            state["sim_t"] += env.step_dt
            capture()
    return f"{outcome}; {state['frames']} frames"


if __name__ == "__main__":
    import os
    import traceback

    status = 0
    try:
        main()
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
