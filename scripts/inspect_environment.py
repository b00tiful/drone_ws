#!/usr/bin/env python3
"""Load an Isaac Sim environment USD and report what a drone navigation task needs to know.

Writes a JSON summary (bounds, floor/ceiling, lights, colliders, mesh statistics, top-level
groups), the merged world-space triangle mesh as ``.npz`` (vertices, faces) for offline route
planning and ray checks, and a top-down occupancy map (mesh slices between two heights).

Run: ``~/IsaacLab/isaaclab.sh -p scripts/inspect_environment.py --environment full_warehouse``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = {
    "full_warehouse": "Simple_Warehouse/full_warehouse.usd",
    "warehouse_with_forklifts": "Simple_Warehouse/warehouse_with_forklifts.usd",
    "warehouse_multiple_shelves": "Simple_Warehouse/warehouse_multiple_shelves.usd",
    "hospital": "Hospital/hospital.usd",
}

from isaaclab.app import AppLauncher  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", default="warehouse_with_forklifts",
                        help=f"one of {', '.join(ENVIRONMENTS)} or a USD path/URL")
    parser.add_argument("--output_dir", default=str(WORKSPACE_ROOT / "outputs" / "environments"))
    parser.add_argument("--figure", default=None, help="top-down PNG (default: <output_dir>/<name>_topdown.png)")
    parser.add_argument("--slice_heights", type=float, nargs="+", default=[0.3, 0.8, 1.5, 2.2, 3.0])
    parser.add_argument("--cell_m", type=float, default=0.1)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True)
    return parser.parse_args()


args_cli = parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics  # noqa: E402


def environment_url(name: str) -> str:
    if name.endswith((".usd", ".usda", ".usdc")):
        return name
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

    return f"{ISAAC_NUCLEUS_DIR}/Environments/{ENVIRONMENTS[name]}"


def load(url: str, prim_path: str = "/World/Environment") -> Usd.Prim:
    stage = omni.usd.get_context().get_stage()
    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetReferences().AddReference(url)
    for _ in range(3000):
        simulation_app.update()
        if omni.usd.get_context().get_stage_loading_status()[2] == 0:
            break
    if not any(True for _ in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())):
        raise RuntimeError(f"environment {url} did not load")
    return prim


def triangles(mesh: UsdGeom.Mesh, xform: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    points = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if not points or not counts or not indices:
        return None
    pts = np.asarray(points, dtype=np.float64)
    pts = pts @ xform[:3, :3] + xform[3, :3]  # USD matrices are row-vector convention
    counts_np = np.asarray(counts)
    idx = np.asarray(indices)
    faces = []
    start = 0
    for count in counts_np:
        for k in range(1, count - 1):
            faces.append((idx[start], idx[start + k], idx[start + k + 1]))
        start += count
    return pts, np.asarray(faces, dtype=np.int64)


def main() -> None:
    url = environment_url(args_cli.environment)
    name = Path(url).stem
    out_dir = Path(args_cli.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[inspect] loading {url}", flush=True)
    root = load(url)
    stage = omni.usd.get_context().get_stage()
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    up_axis = UsdGeom.GetStageUpAxis(stage)

    cache = UsdGeom.XformCache()
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    verts_all, faces_all, offset = [], [], 0
    lights, groups = [], {}
    mesh_count = collider_count = instanced = 0
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsInstance():
            instanced += 1
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collider_count += 1
        if prim.HasAPI(UsdLux.LightAPI) or prim.IsA(UsdLux.BoundableLightBase) or prim.IsA(UsdLux.NonboundableLightBase):
            attr = prim.GetAttribute("inputs:intensity")
            exposure = prim.GetAttribute("inputs:exposure")
            color_temp = prim.GetAttribute("inputs:colorTemperature")
            lights.append({
                "path": str(prim.GetPath()),
                "type": prim.GetTypeName(),
                "intensity": float(attr.Get()) if attr and attr.Get() is not None else None,
                "exposure": float(exposure.Get()) if exposure and exposure.Get() is not None else None,
                "color_temperature": float(color_temp.Get()) if color_temp and color_temp.Get() is not None else None,
                "position": [float(v) for v in cache.GetLocalToWorldTransform(prim).ExtractTranslation()],
            })
        if not prim.IsA(UsdGeom.Mesh):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        mesh_count += 1
        tri = triangles(UsdGeom.Mesh(prim), np.asarray(cache.GetLocalToWorldTransform(prim)))
        if tri is None:
            continue
        pts, faces = tri
        verts_all.append(pts)
        faces_all.append(faces + offset)
        offset += len(pts)
        rel = str(prim.GetPath())[len(str(root.GetPath())) + 1:].split("/")
        key = "/".join(rel[:2]) if len(rel) > 1 else rel[0]
        group = groups.setdefault(key, {"meshes": 0, "triangles": 0, "min": [np.inf] * 3, "max": [-np.inf] * 3})
        group["meshes"] += 1
        group["triangles"] += len(faces)
        group["min"] = np.minimum(group["min"], pts.min(axis=0)).tolist()
        group["max"] = np.maximum(group["max"], pts.max(axis=0)).tolist()

    vertices = np.concatenate(verts_all) * meters_per_unit
    faces = np.concatenate(faces_all)
    bbox = bbox_cache.ComputeWorldBound(root).ComputeAlignedRange()
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    np.savez_compressed(out_dir / f"{name}_mesh.npz", vertices=vertices.astype(np.float32), faces=faces.astype(np.int32))

    floor_z = float(round(lo[2], 2))  # NVIDIA environments put the floor at the lowest geometry

    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    cell = args_cli.cell_m
    nx = int(np.ceil((hi[0] - lo[0]) / cell)) + 1
    ny = int(np.ceil((hi[1] - lo[1]) / cell)) + 1
    occupancy = np.zeros((ny, nx), dtype=np.uint8)
    for z in args_cli.slice_heights:
        lines = trimesh.intersections.mesh_plane(mesh, plane_normal=[0, 0, 1], plane_origin=[0, 0, floor_z + z])
        for (x0, y0, _), (x1, y1, _) in lines:
            steps = max(2, int(np.hypot(x1 - x0, y1 - y0) / (cell * 0.5)) + 1)
            xs = np.linspace(x0, x1, steps)
            ys = np.linspace(y0, y1, steps)
            ix = np.clip(((xs - lo[0]) / cell).astype(int), 0, nx - 1)
            iy = np.clip(((ys - lo[1]) / cell).astype(int), 0, ny - 1)
            occupancy[iy, ix] = 1
    np.savez_compressed(out_dir / f"{name}_occupancy.npz", occupancy=occupancy, origin=lo[:2], cell_m=cell,
                        slice_heights=np.asarray(args_cli.slice_heights), floor_z=floor_z)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = Path(args_cli.figure) if args_cli.figure else out_dir / f"{name}_topdown.png"
    fig, ax = plt.subplots(figsize=(10, 10 * ny / max(nx, 1) + 0.5))
    ax.imshow(occupancy, origin="lower", cmap="Greys", extent=(lo[0], lo[0] + nx * cell, lo[1], lo[1] + ny * cell))
    for light in (item for item in lights if item["type"] != "DistantLight"):
        ax.plot(light["position"][0] * meters_per_unit, light["position"][1] * meters_per_unit, "o", ms=3, color="#f47230")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{name}: obstacle outlines at {floor_z:.2f} + {args_cli.slice_heights} m; lights in orange")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure, dpi=150)

    summary = {
        "url": url,
        "meters_per_unit": meters_per_unit,
        "up_axis": str(up_axis),
        "usd_bbox_min": list(bbox.GetMin()),
        "usd_bbox_max": list(bbox.GetMax()),
        "mesh_bounds_min_m": lo.tolist(),
        "mesh_bounds_max_m": hi.tolist(),
        "floor_z_m": floor_z,
        "meshes": mesh_count,
        "triangles": int(len(faces)),
        "instanced_prims": instanced,
        "colliders": collider_count,
        "lights": lights,
        "groups": {k: v for k, v in sorted(groups.items(), key=lambda kv: -kv[1]["triangles"])},
        "occupancy_cells": [int(ny), int(nx)],
        "figure": str(figure),
    }
    with (out_dir / f"{name}_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=1, default=float)
    print(f"[inspect] bounds {lo.round(2).tolist()} .. {hi.round(2).tolist()} m, floor {floor_z:.2f} m", flush=True)
    print(f"[inspect] meshes {mesh_count}, triangles {len(faces)}, colliders {collider_count}, lights {len(lights)}", flush=True)
    print(f"[inspect] groups {len(groups)}; wrote {out_dir}/{name}_summary.json and {figure}", flush=True)


if __name__ == "__main__":
    status = 0
    try:
        main()
    except Exception:  # noqa: BLE001 - report and hard-exit; SimulationApp.close() hangs
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    os._exit(status)
