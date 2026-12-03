"""AeroStrike Quad-250 articulation: the custom drone designed for Fusion 360 (see ``cad/``).

The robot is imported from the URDF written by ``cad/build_robot.py`` through Isaac Lab's URDF
importer (converted once to USD and cached under ``assets/robots/``). Rotor layout and spin
directions are read from ``robot_summary.json`` so the flight controller always matches the CAD.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

try:
    import yaml
except ImportError:  # pragma: no cover - Isaac Lab environments ship PyYAML.
    yaml = None

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_QUAD250_CONFIG_PATH = WORKSPACE_ROOT / "configs" / "quad250.yaml"


@dataclass(frozen=True)
class Quad250Settings:
    """Robot-asset section of ``configs/quad250.yaml`` plus the CAD summary it points to."""

    urdf_path: Path
    usd_dir: Path
    root_link: str
    rotor_links: tuple[str, ...]
    rotor_positions_m: tuple[tuple[float, float, float], ...]
    rotor_spin: tuple[float, ...]
    body_com_m: tuple[float, float, float]
    rotor_joint_regex: str
    rotor_joint_damping: float


def _workspace_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else WORKSPACE_ROOT / path


def load_quad250_settings(config_path: Path | str = DEFAULT_QUAD250_CONFIG_PATH) -> Quad250Settings:
    """Load the Quad-250 asset settings; the CAD summary must exist (run cad/build_robot.py)."""
    if yaml is None:
        raise RuntimeError("PyYAML is required to load the Quad-250 configuration")
    with Path(config_path).open("r", encoding="utf-8") as stream:
        robot = (yaml.safe_load(stream) or {}).get("robot", {})
    summary_path = _workspace_path(robot["summary_path"])
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} not found; run `isaaclab.sh -p cad/build_robot.py` first")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rotors = summary["rotors"]
    return Quad250Settings(
        urdf_path=_workspace_path(robot["urdf_path"]),
        usd_dir=_workspace_path(robot["usd_dir"]),
        root_link=str(robot.get("root_link", "body")),
        rotor_links=tuple(r["link"] for r in rotors),
        rotor_positions_m=tuple(tuple(float(v) for v in r["position_m"]) for r in rotors),
        rotor_spin=tuple(float(r["spin"]) for r in rotors),
        body_com_m=tuple(float(v) for v in summary["body_com_m"]),
        rotor_joint_regex=str(robot.get("rotor_joint_regex", "prop_.*_joint")),
        rotor_joint_damping=float(robot.get("rotor_joint_damping", 0.002)),
    )


def make_quad250_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Robot",
    settings: Quad250Settings | None = None,
    start_height_m: float = 0.5,
) -> ArticulationCfg:
    """Return the Quad-250 articulation config (URDF import, free base, spinning-prop joints)."""
    s = settings or load_quad250_settings()
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(s.urdf_path),
            usd_dir=str(s.usd_dir),
            fix_base=False,
            merge_fixed_joints=True,
            root_link_name=s.root_link,
            make_instanceable=True,
            activate_contact_sensors=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                target_type="velocity",
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=s.rotor_joint_damping),
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, start_height_m), joint_pos={".*": 0.0}),
        actuators={
            "rotors": ImplicitActuatorCfg(
                joint_names_expr=[s.rotor_joint_regex],
                stiffness=0.0,
                damping=s.rotor_joint_damping,
            ),
        },
    )




def apply_visual_materials(stage, robot_prim_path: str, emissive_scale: float = 40.0) -> int:
    """Colour the imported robot from the design's material table (URDF colours are not imported).

    Visual prims are named ``<link>_<material>`` by ``cad/build_robot.py``. The URDF importer
    instances them from a prototype, so their instance roots are de-instanced first (intended for
    single-robot visual runs: renders and the visible ROS demo, not training). Returns the number of
    bound prims.
    """
    import sys

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    design_dir = WORKSPACE_ROOT / "cad" / "fusion" / "AeroStrikeQuad250"
    if str(design_dir) not in sys.path:
        sys.path.insert(0, str(design_dir))
    import quad250_design  # noqa: PLC0415 - pure-Python design module from cad/

    materials = {}
    for key, (rgba, roughness, metallic, emissive) in quad250_design.MATERIALS.items():
        path = f"/World/Looks/AeroStrikeQuad250/{key}"
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        color = Gf.Vec3f(*rgba[:3])
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
        if emissive:
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(color * emissive_scale)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[key] = material

    def material_for(name: str):
        # Longest key first so "lidar_window" wins over a shorter overlapping key.
        for key in sorted(materials, key=len, reverse=True):
            if name.endswith(f"_{key}"):
                return materials[key]
        return None

    root = stage.GetPrimAtPath(robot_prim_path)
    instances = set()
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsInstanceProxy() and material_for(prim.GetName()) is not None:
            ancestor = prim
            while ancestor and not ancestor.IsInstance():
                ancestor = ancestor.GetParent()
            if ancestor:
                instances.add(ancestor.GetPath())
    for path in instances:
        stage.GetPrimAtPath(path).SetInstanceable(False)

    bound = 0
    for prim in Usd.PrimRange(root):
        material = material_for(prim.GetName())
        if material is not None and prim.IsA(UsdGeom.Imageable):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)
            bound += 1
    return bound


__all__ = ["Quad250Settings", "apply_visual_materials", "load_quad250_settings", "make_quad250_cfg"]
