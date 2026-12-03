"""Autodesk Fusion 360 script: model the AeroStrike Quad-250 and export it for Isaac Sim.

How to run (Fusion 360, Windows or macOS):
  1. Utilities > Add-Ins > Scripts and Add-Ins (Shift+S) > "+" next to My Scripts,
     choose this folder (AeroStrikeQuad250). It must contain quad250_design.py.
  2. Select AeroStrikeQuad250 and press Run. A new design is created.
  3. Pick an export folder when asked (e.g. drone_ws/cad/fusion_export). The script writes
     AeroStrikeQuad250.f3d, AeroStrikeQuad250.step, one STL per body and manifest.json.
  4. On the Isaac workstation:  ~/IsaacLab/isaaclab.sh -p cad/build_robot.py --fusion-export <folder>

Geometry comes from quad250_design.py, the same file the workstation uses, so the Fusion model,
the URDF and the simulated robot cannot drift apart. Each link is its own Fusion component
(body + four propellers); all occurrences stay at the identity transform so every exported body
is expressed in the body frame. Fusion works in centimetres internally; the design module uses
metres.
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback

import adsk.core
import adsk.fusion

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import quad250_design as design  # noqa: E402

CM_PER_M = 100.0
APPEARANCE_CANDIDATES = {
    # material key -> Fusion appearance library names to try (first hit wins), then tinted.
    "carbon": ("Carbon Fiber - Twill", "Carbon Fiber", "Plastic - Glossy (Black)"),
    "aluminium": ("Aluminum - Satin", "Aluminum - Brushed"),
    "motor_bell": ("Aluminum - Anodized Glossy (Orange)", "Aluminum - Anodized Rough (Red)"),
    "motor_base": ("Steel - Satin", "Plastic - Matte (Black)"),
    "prop": ("Plastic - Glossy (Black)", "Plastic - Matte (Black)"),
    "guard": ("Plastic - Glossy (Yellow)", "Plastic - Matte (Yellow)"),
    "battery": ("Plastic - Glossy (Blue)", "Plastic - Matte (Blue)"),
    "strap": ("Plastic - Matte (Red)", "Fabric (Red)"),
    "pcb": ("Plastic - Matte (Green)", "Plastic - Glossy (Green)"),
    "lidar_body": ("Plastic - Matte (Black)",),
    "lidar_window": ("Glass - Smoked", "Glass (Smoked)", "Glass"),
    "rubber": ("Rubber - Black", "Plastic - Matte (Black)"),
    "led_red": ("Plastic - Translucent Glossy (Red)", "Plastic - Glossy (Red)"),
    "led_green": ("Plastic - Translucent Glossy (Green)", "Plastic - Glossy (Green)"),
    "led_white": ("Plastic - Translucent Glossy (White)", "Plastic - Glossy (White)"),
}


def run(context: str) -> None:
    app = adsk.core.Application.get()
    ui = app.userInterface
    try:
        app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
        design_obj = adsk.fusion.Design.cast(app.activeProduct)
        design_obj.designType = adsk.fusion.DesignTypes.ParametricDesignType
        design_obj.fusionUnitsManager.distanceDisplayUnits = adsk.fusion.DistanceUnits.MillimeterDistanceUnits
        root = design_obj.rootComponent
        root.name = "AeroStrikeQuad250"

        parts = design.build_parts()
        components = {}
        for link in sorted({part["link"] for part in parts}, key=lambda name: (name != "body", name)):
            occurrence = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
            occurrence.component.name = link
            components[link] = occurrence.component

        appearances = {}
        bodies = {}
        for part in parts:
            body = make_part(components[part["link"]], part)
            body.name = part["name"]
            appearance = appearances.get(part["material"])
            if appearance is None:
                appearance = find_appearance(app, design_obj, part["material"])
                appearances[part["material"]] = appearance
            if appearance is not None:
                body.appearance = appearance
            bodies[part["name"]] = body

        summary = design.mass_summary(parts)
        export_dir = ask_export_folder(ui)
        if export_dir:
            export_all(design_obj, root, bodies, export_dir, summary)
            ui.messageBox(
                f"AeroStrike Quad-250 built: {len(parts)} bodies, take-off mass "
                f"{summary['total'] * 1000:.0f} g (bill of materials).\nExported to:\n{export_dir}"
            )
        else:
            ui.messageBox(f"AeroStrike Quad-250 built: {len(parts)} bodies. Export skipped.")
    except Exception:  # noqa: BLE001 - Fusion scripts must report every failure in a dialog
        ui.messageBox("AeroStrike Quad-250 script failed:\n" + traceback.format_exc())


def make_part(component: adsk.fusion.Component, part: dict) -> adsk.fusion.BRepBody:
    """Create the canonical primitive on the XY plane, then move it to its body-frame pose."""
    sketch = component.sketches.add(component.xYConstructionPlane)
    curves = sketch.sketchCurves
    d = part["dims"]
    shape = part["shape"]
    point = adsk.core.Point3D.create
    if shape == "box":
        hx, hy = d["x"] * CM_PER_M / 2.0, d["y"] * CM_PER_M / 2.0
        curves.sketchLines.addTwoPointRectangle(point(-hx, -hy, 0), point(hx, hy, 0))
        thickness = d["z"]
    elif shape == "cylinder":
        curves.sketchCircles.addByCenterRadius(point(0, 0, 0), d["r"] * CM_PER_M)
        thickness = d["h"]
    elif shape == "tube":
        curves.sketchCircles.addByCenterRadius(point(0, 0, 0), d["r_out"] * CM_PER_M)
        curves.sketchCircles.addByCenterRadius(point(0, 0, 0), d["r_in"] * CM_PER_M)
        thickness = d["h"]
    elif shape == "blade":
        x0, x1 = d["r0"] * CM_PER_M, (d["r0"] + d["length"]) * CM_PER_M
        w0, w1 = d["root_w"] * CM_PER_M / 2.0, d["tip_w"] * CM_PER_M / 2.0
        corners = [point(x0, -w0, 0), point(x1, -w1, 0), point(x1, w1, 0), point(x0, w0, 0)]
        for i in range(4):
            curves.sketchLines.addByTwoPoints(corners[i], corners[(i + 1) % 4])
        thickness = d["t"]
    else:
        raise ValueError(f"unknown shape {shape}")

    profile = pick_profile(sketch, shape)
    extrudes = component.features.extrudeFeatures
    extrude_input = extrudes.createInput(profile, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    extrude_input.setSymmetricExtent(adsk.core.ValueInput.createByReal(thickness * CM_PER_M), True)
    body = extrudes.add(extrude_input).bodies.item(0)

    collection = adsk.core.ObjectCollection.create()
    collection.add(body)
    moves = component.features.moveFeatures
    move_input = moves.createInput2(collection) if hasattr(moves, "createInput2") else moves.createInput(
        collection, adsk.core.Matrix3D.create()
    )
    move_input.defineAsFreeMove(pose_matrix(part["xyz"], part["rpy"]))
    moves.add(move_input)
    sketch.isVisible = False
    return body


def pick_profile(sketch: adsk.fusion.Sketch, shape: str) -> adsk.fusion.Profile:
    """Return the single profile to extrude; for a tube pick the ring (two loops)."""
    if shape == "tube":
        for i in range(sketch.profiles.count):
            if sketch.profiles.item(i).profileLoops.count == 2:
                return sketch.profiles.item(i)
    return sketch.profiles.item(0)


def pose_matrix(xyz, rpy) -> adsk.core.Matrix3D:
    """URDF pose (metres, R = Rz Ry Rx) as a Fusion Matrix3D in centimetres."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rot = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    matrix = adsk.core.Matrix3D.create()
    matrix.setWithArray([
        rot[0][0], rot[0][1], rot[0][2], xyz[0] * CM_PER_M,
        rot[1][0], rot[1][1], rot[1][2], xyz[1] * CM_PER_M,
        rot[2][0], rot[2][1], rot[2][2], xyz[2] * CM_PER_M,
        0.0, 0.0, 0.0, 1.0,
    ])
    return matrix


def find_appearance(app, design_obj, material: str):
    """Copy a library appearance into the design and tint it to the design colour (best effort)."""
    rgba = design.MATERIALS[material][0]
    library = None
    for name in ("Fusion Appearance Library", "Fusion 360 Appearance Library"):
        library = app.materialLibraries.itemByName(name)
        if library:
            break
    if not library:
        return None
    source = None
    for candidate in APPEARANCE_CANDIDATES.get(material, ()):
        source = library.appearances.itemByName(candidate)
        if source:
            break
    if source is None:
        source = library.appearances.itemByName("Plastic - Matte (White)")
    if source is None:
        return None
    try:
        appearance = design_obj.appearances.addByCopy(source, f"AeroStrike {material}")
        for i in range(appearance.appearanceProperties.count):
            prop = appearance.appearanceProperties.item(i)
            if isinstance(prop, adsk.core.ColorProperty) and prop.name in ("Color", "Diffuse color", "Tint"):
                prop.value = adsk.core.Color.create(
                    int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255), int(rgba[3] * 255)
                )
                break
        return appearance
    except Exception:  # noqa: BLE001 - appearance tinting is cosmetic
        return source


def ask_export_folder(ui) -> str | None:
    dialog = ui.createFolderDialog()
    dialog.title = "AeroStrike Quad-250: choose the export folder (cancel to skip export)"
    if dialog.showDialog() != adsk.core.DialogResults.DialogOK:
        return None
    return dialog.folder


def export_all(design_obj, root, bodies: dict, export_dir: str, summary: dict) -> None:
    """Write the native archive, STEP, per-body STL (body frame) and a manifest."""
    manager = design_obj.exportManager
    manager.execute(manager.createFusionArchiveExportOptions(os.path.join(export_dir, "AeroStrikeQuad250.f3d"), root))
    manager.execute(manager.createSTEPExportOptions(os.path.join(export_dir, "AeroStrikeQuad250.step"), root))
    stl_dir = os.path.join(export_dir, "stl")
    os.makedirs(stl_dir, exist_ok=True)
    files = {}
    for name, body in bodies.items():
        filename = os.path.join("stl", f"{name}.stl")
        options = manager.createSTLExportOptions(body, os.path.join(export_dir, filename))
        options.isBinaryFormat = True
        options.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
        manager.execute(options)
        files[name] = filename

    physical = {}
    try:
        props = root.getPhysicalProperties(adsk.fusion.CalculationAccuracy.HighCalculationAccuracy)
        physical = {"cad_mass_kg_from_fusion_materials": float(props.mass), "cad_area_cm2": float(props.area)}
    except Exception:  # noqa: BLE001 - informational only
        pass
    manifest = {
        "robot": "aerostrike_quad250",
        "frame": "body frame (x forward, y left, z up); occurrences at identity",
        "stl_units": "document units (auto-detected by cad/build_robot.py)",
        "bom_mass_kg": summary,
        "fusion_physical_properties": physical,
        "bodies": files,
    }
    with open(os.path.join(export_dir, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
