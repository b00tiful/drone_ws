#!/usr/bin/env python3
"""Build the AeroStrike Quad-250 URDF for Isaac Sim from the parametric design.

Two geometry sources share one URDF writer:

* default (stand-in): meshes are generated here from ``quad250_design.build_parts`` with trimesh;
* ``--fusion-export DIR``: per-body STL files exported by the Fusion 360 script
  (``cad/fusion/AeroStrikeQuad250/AeroStrikeQuad250.py``) replace the generated meshes.

Mass and inertia always come from the design's bill of materials (component masses placed
at their CAD poses), so both sources produce the same dynamics.

Run with the Isaac Sim Python (it ships trimesh and numpy):
    ~/IsaacLab/isaaclab.sh -p cad/build_robot.py [--fusion-export cad/fusion_export]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

CAD_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CAD_ROOT / "fusion" / "AeroStrikeQuad250"))

import quad250_design as design  # noqa: E402

ROBOT_NAME = "aerostrike_quad250"
DEFAULT_OUTPUT = CAD_ROOT / ROBOT_NAME


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fusion-export", type=Path, default=None, help="Directory written by the Fusion script.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output directory for urdf/ and meshes/.")
    return parser.parse_args()


def rpy_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw rotation: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def part_transform(part: dict) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rpy_matrix(part["rpy"])
    transform[:3, 3] = part["xyz"]
    return transform


def canonical_mesh(part: dict) -> trimesh.Trimesh:
    """Mesh of a part in its canonical (pre-pose) frame."""
    d = part["dims"]
    shape = part["shape"]
    if shape == "box":
        return trimesh.creation.box(extents=(d["x"], d["y"], d["z"]))
    if shape == "cylinder":
        return trimesh.creation.cylinder(radius=d["r"], height=d["h"], sections=64)
    if shape == "tube":
        return trimesh.creation.annulus(r_min=d["r_in"], r_max=d["r_out"], height=d["h"], sections=96)
    if shape == "blade":
        r0, length, root_w, tip_w, t = d["r0"], d["length"], d["root_w"], d["tip_w"], d["t"]
        points = []
        for x, w in ((r0, root_w), (r0 + length, tip_w)):
            for y in (-w / 2.0, w / 2.0):
                for z in (-t / 2.0, t / 2.0):
                    points.append((x, y, z))
        return trimesh.convex.convex_hull(np.array(points))
    raise ValueError(f"unknown shape {shape!r} in part {part['name']}")


def canonical_inertia(part: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (centre offset, inertia tensor about that centre) in the canonical frame."""
    m = part["mass_kg"]
    d = part["dims"]
    shape = part["shape"]
    if shape == "box" or shape == "blade":
        if shape == "box":
            x, y, z, center = d["x"], d["y"], d["z"], np.zeros(3)
        else:
            x, y, z = d["length"], (d["root_w"] + d["tip_w"]) / 2.0, d["t"]
            center = np.array([d["r0"] + d["length"] / 2.0, 0.0, 0.0])
        inertia = np.diag([y * y + z * z, x * x + z * z, x * x + y * y]) * m / 12.0
        return center, inertia
    if shape == "cylinder":
        r, h = d["r"], d["h"]
        ixx = m * (3.0 * r * r + h * h) / 12.0
        return np.zeros(3), np.diag([ixx, ixx, m * r * r / 2.0])
    if shape == "tube":
        r2 = d["r_out"] ** 2 + d["r_in"] ** 2
        ixx = m * (3.0 * r2 + d["h"] ** 2) / 12.0
        return np.zeros(3), np.diag([ixx, ixx, m * r2 / 2.0])
    raise ValueError(f"unknown shape {shape!r}")


def link_inertial(parts: list[dict], link_origin: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return mass, CoM and inertia about the CoM, all in the link frame."""
    mass = sum(p["mass_kg"] for p in parts)
    centers, tensors = [], []
    for part in parts:
        rotation = rpy_matrix(part["rpy"])
        center_local, inertia_local = canonical_inertia(part)
        centers.append(np.asarray(part["xyz"]) + rotation @ center_local - link_origin)
        tensors.append(rotation @ inertia_local @ rotation.T)
    com = sum(p["mass_kg"] * c for p, c in zip(parts, centers)) / mass
    inertia = np.zeros((3, 3))
    for part, center, tensor in zip(parts, centers, tensors):
        offset = center - com
        inertia += tensor + part["mass_kg"] * (offset @ offset * np.eye(3) - np.outer(offset, offset))
    return mass, com, inertia


def load_fusion_meshes(export_dir: Path, parts: list[dict]) -> dict[str, trimesh.Trimesh]:
    """Load per-body STL files exported by the Fusion script, in body-frame meters."""
    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    meshes = {name: trimesh.load(export_dir / file, force="mesh") for name, file in manifest["bodies"].items()}
    missing = [p["name"] for p in parts if p["name"] not in meshes and p["name"] != "wiring"]
    if missing:
        raise SystemExit(f"Fusion export lacks bodies: {', '.join(missing[:8])}")
    # Fusion's STL unit depends on the document; detect it from the frame span.
    expected = max(abs(p["xyz"][0]) for p in parts if p["name"].startswith("arm_")) * 2.0
    measured = float(np.ptp(np.vstack([meshes[p["name"]].vertices for p in parts if p["name"].startswith("arm_")])[:, 0]))
    scale = min((1.0, 0.01, 0.001), key=lambda s: abs(math.log(measured * s / expected)))
    print(f"[build_robot] Fusion STL span {measured:.4f} -> unit scale {scale}")
    for mesh in meshes.values():
        mesh.apply_scale(scale)
    return meshes


def write_meshes(parts: list[dict], links: dict[str, np.ndarray], fusion: dict | None, mesh_dir: Path) -> dict:
    """Merge parts per (link, material), shift into the link frame, export STL. Returns visuals per link."""
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for stale in mesh_dir.glob("*.stl"):
        stale.unlink()
    groups: dict[tuple[str, str], list[trimesh.Trimesh]] = {}
    for part in parts:
        if part["name"] == "wiring":
            continue  # mass-only part
        if fusion is not None:
            mesh = fusion[part["name"]].copy()
        else:
            mesh = canonical_mesh(part)
            mesh.apply_transform(part_transform(part))
        mesh.apply_translation(-links[part["link"]])
        groups.setdefault((part["link"], part["material"]), []).append(mesh)
    visuals: dict[str, list[tuple[str, str]]] = {}
    for (link, material), meshes in sorted(groups.items()):
        filename = f"{link}_{material}.stl"
        trimesh.util.concatenate(meshes).export(mesh_dir / filename)
        visuals.setdefault(link, []).append((material, f"../meshes/{filename}"))
    return visuals


def fmt(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def inertial_xml(mass: float, com: np.ndarray, inertia: np.ndarray) -> str:
    return (
        "    <inertial>\n"
        f'      <origin xyz="{fmt(com)}" rpy="0 0 0"/>\n'
        f'      <mass value="{mass:.6g}"/>\n'
        f'      <inertia ixx="{inertia[0, 0]:.6e}" ixy="{inertia[0, 1]:.6e}" ixz="{inertia[0, 2]:.6e}" '
        f'iyy="{inertia[1, 1]:.6e}" iyz="{inertia[1, 2]:.6e}" izz="{inertia[2, 2]:.6e}"/>\n'
        "    </inertial>\n"
    )


def visual_xml(link: str, visuals: list[tuple[str, str]]) -> str:
    out = []
    for material, filename in visuals:
        rgba = design.MATERIALS[material][0]
        out.append(
            f'    <visual name="{link}_{material}">\n'
            '      <origin xyz="0 0 0" rpy="0 0 0"/>\n'
            f'      <geometry><mesh filename="{filename}"/></geometry>\n'
            f'      <material name="{material}"><color rgba="{fmt(rgba)}"/></material>\n'
            "    </visual>\n"
        )
    return "".join(out)


def body_collision_xml(parts: list[dict]) -> str:
    """Simple collision proxies: the centre stack as a box and each duct as a cylinder."""
    h = design.heights()
    p = design.PARAMS
    z_min = h["bottom_plate_bottom"] - p["leg_h_m"]
    z_max = h["top_plate_top"] + p["lidar_h_m"]
    bx, by, _ = p["bottom_plate_m"]
    out = [
        "    <collision name=\"stack\">\n"
        f'      <origin xyz="0 0 {(z_min + z_max) / 2.0:.6g}" rpy="0 0 0"/>\n'
        f'      <geometry><box size="{bx:.6g} {by:.6g} {z_max - z_min:.6g}"/></geometry>\n'
        "    </collision>\n"
    ]
    for part in parts:
        if part["name"].startswith("guard_") and part["shape"] == "tube":
            d = part["dims"]
            out.append(
                f'    <collision name="{part["name"]}">\n'
                f'      <origin xyz="{fmt(part["xyz"])}" rpy="0 0 0"/>\n'
                f'      <geometry><cylinder radius="{d["r_out"]:.6g}" length="{d["h"]:.6g}"/></geometry>\n'
                "    </collision>\n"
            )
    return "".join(out)


def main() -> None:
    args = parse_args()
    parts = design.build_parts()
    prop_origins = {f"prop_{c}": np.asarray(o) for c, o in design.prop_joint_origins().items()}
    links = {"body": np.zeros(3), **prop_origins}
    fusion = load_fusion_meshes(args.fusion_export, parts) if args.fusion_export else None

    output = args.output
    visuals = write_meshes(parts, links, fusion, output / "meshes")

    inertials = {}
    for link, origin in links.items():
        inertials[link] = link_inertial([p for p in parts if p["link"] == link], origin)

    spins = {f"prop_{corner}": spin for corner, _, spin in design.CORNERS}
    xml = [f'<?xml version="1.0"?>\n<!-- Generated by cad/build_robot.py from quad250_design.py; '
           f'geometry source: {"Fusion 360 export" if fusion else "parametric stand-in"}. Do not edit. -->\n',
           f'<robot name="{ROBOT_NAME}">\n']
    for link in links:
        xml.append(f'  <link name="{link}">\n')
        xml.append(inertial_xml(*inertials[link]))
        xml.append(visual_xml(link, visuals.get(link, [])))
        if link == "body":
            xml.append(body_collision_xml(parts))
        xml.append("  </link>\n")
    for link, origin in prop_origins.items():
        xml.append(
            f'  <joint name="{link}_joint" type="continuous">\n'
            '    <parent link="body"/>\n'
            f'    <child link="{link}"/>\n'
            f'    <origin xyz="{fmt(origin)}" rpy="0 0 0"/>\n'
            f'    <axis xyz="0 0 {spins[link]}"/>\n'
            '    <dynamics damping="0.0" friction="0.0"/>\n'
            "  </joint>\n"
        )
    xml.append("</robot>\n")
    urdf_dir = output / "urdf"
    urdf_dir.mkdir(parents=True, exist_ok=True)
    urdf_path = urdf_dir / f"{ROBOT_NAME}.urdf"
    urdf_path.write_text("".join(xml), encoding="utf-8")

    body_mass, body_com, body_inertia = inertials["body"]
    total_mass = sum(m for m, _, _ in inertials.values())
    summary = {
        "robot": ROBOT_NAME,
        "geometry_source": "fusion_export" if fusion else "parametric_stand_in",
        "urdf": f"urdf/{urdf_path.name}",
        "total_mass_kg": round(total_mass, 6),
        "body_mass_kg": round(body_mass, 6),
        "body_com_m": [round(float(v), 6) for v in body_com],
        "body_inertia_kgm2": [[round(float(v), 9) for v in row] for row in body_inertia],
        "wheelbase_m": design.PARAMS["wheelbase_m"],
        "prop_diameter_m": design.PARAMS["prop_diameter_m"],
        "rotors": [
            {"link": link, "position_m": [round(float(v), 6) for v in origin], "spin": spins[link]}
            for link, origin in prop_origins.items()
        ],
        "lidar_origin_m": [round(v, 6) for v in design.lidar_origin()],
        "bounding_box_m": None,
    }
    body_bounds = trimesh.util.concatenate(
        [trimesh.load(output / "meshes" / Path(f).name, force="mesh") for _, f in visuals["body"]]
    ).bounds
    summary["bounding_box_m"] = [[round(float(v), 4) for v in row] for row in body_bounds]
    (output / "robot_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"[build_robot] wrote {urdf_path} ({sum(len(v) for v in visuals.values())} meshes, {summary['geometry_source']})")
    print(f"[build_robot] take-off mass {total_mass * 1000:.1f} g, body CoM {fmt(body_com)} m")
    print(f"[build_robot] body inertia diag {fmt(np.diag(body_inertia))} kg m^2")
    print(f"[build_robot] body bounds {summary['bounding_box_m']}")


if __name__ == "__main__":
    main()
