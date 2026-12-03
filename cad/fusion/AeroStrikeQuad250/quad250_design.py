"""AeroStrike Quad-250 parametric design: the single source of truth for the robot geometry.

Pure Python (standard library only) so the same file runs inside Autodesk Fusion 360's
embedded interpreter (``AeroStrikeQuad250.py``) and in the workstation tool
``cad/build_robot.py`` that writes the URDF for Isaac Sim.

Frame convention (ROS REP-103 / URDF): x forward, y left, z up, meters, kilograms.
The body-link origin sits at the frame centre on the arm mid-plane.

Every part is a dict:
    name      unique part name (becomes the Fusion body name)
    link      "body" or "prop_<corner>"
    shape     "box" | "cylinder" | "tube" | "blade"
    dims      shape parameters (see ``canonical`` notes below)
    xyz, rpy  pose of the part in the *body* frame (URDF rpy: R = Rz(yaw) Ry(pitch) Rx(roll))
    material  key into MATERIALS
    mass_kg   bill-of-materials mass assigned to this part (0 for purely cosmetic parts)

Canonical shapes are centred on the origin before the pose is applied:
    box      dims x, y, z                       axis-aligned cuboid
    cylinder dims r, h                          axis along z
    tube     dims r_out, r_in, h                hollow cylinder along z
    blade    dims r0, length, root_w, tip_w, t  tapered plate from x=r0 to x=r0+length,
                                                width along y, thickness t along z
"""

from __future__ import annotations

import math

PARAMS: dict[str, float] = {
    # Layout
    "wheelbase_m": 0.250,          # diagonal motor-to-motor distance (5-inch class)
    "arm_width_m": 0.016,
    "arm_thickness_m": 0.005,
    "arm_overhang_m": 0.025,       # arm length past the motor centre
    # Centre stack
    "bottom_plate_m": (0.130, 0.070, 0.003),
    "top_plate_m": (0.085, 0.050, 0.002),
    "stack_height_m": 0.025,       # bottom-plate top to top-plate bottom
    "fc_stack_m": (0.036, 0.036, 0.014),
    "battery_m": (0.075, 0.036, 0.034),
    # Propulsion
    "motor_base_r_m": 0.014,
    "motor_base_h_m": 0.006,
    "motor_bell_r_m": 0.0145,
    "motor_bell_h_m": 0.012,
    "prop_diameter_m": 0.127,      # 5 inch
    "prop_blades": 3,
    "prop_pitch_deg": 14.0,
    "guard_clearance_m": 0.0085,   # radial gap between blade tip and guard ring
    "guard_wall_m": 0.003,
    "guard_height_m": 0.030,      # ducted guard (cinewhoop style), mounted on the arms
    # Sensors
    "lidar_r_m": 0.032,
    "lidar_h_m": 0.042,
    "camera_tilt_deg": 20.0,
    # Landing gear
    "leg_r_m": 0.004,
    "leg_h_m": 0.045,
}

# Bill of materials (kg). Sum = take-off mass; see ``mass_summary``.
BOM_KG: dict[str, float] = {
    "arm": 0.012,             # per arm, 5 mm carbon
    "bottom_plate": 0.022,
    "top_plate": 0.014,
    "standoff": 0.001,        # per standoff
    "fc_esc_stack": 0.035,    # flight controller + 4-in-1 ESC
    "battery": 0.185,         # 4S 1500 mAh LiPo
    "battery_strap": 0.003,
    "leg": 0.003,             # per leg
    "lidar": 0.110,           # 360-degree scanning range sensor
    "camera": 0.010,
    "motor_base": 0.012,      # per motor (stator side)
    "motor_bell": 0.020,      # per motor (rotor bell)
    "guard_ring": 0.010,      # per guard
    "guard_strut": 0.0013,    # per strut, 3 per guard
    "led": 0.001,             # per navigation light
    "wiring": 0.030,          # cables, screws, receiver, antenna
    "prop": 0.0045,           # per propeller
}

# name: (rgba, roughness, metallic, emissive)
MATERIALS: dict[str, tuple[tuple[float, float, float, float], float, float, bool]] = {
    "carbon": ((0.035, 0.037, 0.042, 1.0), 0.35, 0.10, False),
    "aluminium": ((0.62, 0.64, 0.66, 1.0), 0.30, 0.90, False),
    "motor_bell": ((0.95, 0.36, 0.04, 1.0), 0.28, 0.75, False),
    "motor_base": ((0.10, 0.10, 0.11, 1.0), 0.40, 0.60, False),
    "prop": ((0.12, 0.13, 0.14, 1.0), 0.45, 0.00, False),
    "guard": ((0.98, 0.70, 0.05, 1.0), 0.50, 0.00, False),
    "battery": ((0.06, 0.20, 0.55, 1.0), 0.55, 0.00, False),
    "strap": ((0.80, 0.08, 0.08, 1.0), 0.70, 0.00, False),
    "pcb": ((0.03, 0.30, 0.12, 1.0), 0.50, 0.10, False),
    "lidar_body": ((0.05, 0.05, 0.06, 1.0), 0.35, 0.20, False),
    "lidar_window": ((0.02, 0.10, 0.14, 1.0), 0.05, 0.00, False),
    "rubber": ((0.02, 0.02, 0.02, 1.0), 0.90, 0.00, False),
    "led_red": ((1.00, 0.05, 0.03, 1.0), 0.30, 0.00, True),
    "led_green": ((0.05, 1.00, 0.20, 1.0), 0.30, 0.00, True),
    "led_white": ((1.00, 0.97, 0.90, 1.0), 0.30, 0.00, True),
}

# Corner order matches a standard X quad: front-left, front-right, rear-right, rear-left.
# spin: +1 counter-clockwise seen from above (reaction torque on the body is clockwise).
CORNERS: tuple[tuple[str, float, int], ...] = (
    ("fl", 45.0, -1),
    ("fr", -45.0, +1),
    ("rr", -135.0, -1),
    ("rl", 135.0, +1),
)


def _part(
    name: str,
    link: str,
    shape: str,
    dims: dict[str, float],
    xyz: tuple[float, float, float],
    material: str,
    mass_kg: float,
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict:
    return {
        "name": name,
        "link": link,
        "shape": shape,
        "dims": dims,
        "xyz": tuple(float(v) for v in xyz),
        "rpy": tuple(float(v) for v in rpy),
        "material": material,
        "mass_kg": float(mass_kg),
    }


def motor_positions(params: dict = PARAMS) -> dict[str, tuple[float, float]]:
    """Return motor-axis xy positions keyed by corner name."""
    r = params["wheelbase_m"] / 2.0
    return {
        corner: (r * math.cos(math.radians(angle)), r * math.sin(math.radians(angle)))
        for corner, angle, _ in CORNERS
    }


def heights(params: dict = PARAMS) -> dict[str, float]:
    """Return the key z levels of the stack in the body frame."""
    arm_top = params["arm_thickness_m"] / 2.0
    bottom_plate_bottom = -arm_top - params["bottom_plate_m"][2]
    top_plate_bottom = arm_top + params["stack_height_m"]
    top_plate_top = top_plate_bottom + params["top_plate_m"][2]
    motor_top = arm_top + params["motor_base_h_m"] + params["motor_bell_h_m"]
    prop_z = motor_top + 0.0065
    return {
        "arm_top": arm_top,
        "bottom_plate_bottom": bottom_plate_bottom,
        "top_plate_bottom": top_plate_bottom,
        "top_plate_top": top_plate_top,
        "motor_top": motor_top,
        "prop_z": prop_z,
        "lidar_center": top_plate_top + params["lidar_h_m"] * 0.62,
    }


def prop_joint_origins(params: dict = PARAMS) -> dict[str, tuple[float, float, float]]:
    """Return the prop joint origin (prop hub centre) in the body frame, keyed by corner."""
    z = heights(params)["prop_z"]
    return {corner: (x, y, z) for corner, (x, y) in motor_positions(params).items()}


def lidar_origin(params: dict = PARAMS) -> tuple[float, float, float]:
    """Return the optical centre of the range sensor in the body frame."""
    return (0.0, 0.0, heights(params)["lidar_center"])


def build_parts(params: dict = PARAMS) -> list[dict]:
    """Return every part of the Quad-250 with its pose in the body frame."""
    p = params
    h = heights(p)
    parts: list[dict] = []
    motors = motor_positions(p)
    spins = {corner: spin for corner, _, spin in CORNERS}
    angles = {corner: angle for corner, angle, _ in CORNERS}

    # Arms: from the centre out past the motor along each diagonal.
    arm_len = p["wheelbase_m"] / 2.0 + p["arm_overhang_m"]
    for corner, (mx, my) in motors.items():
        yaw = math.radians(angles[corner])
        cx, cy = math.cos(yaw) * arm_len / 2.0, math.sin(yaw) * arm_len / 2.0
        parts.append(_part(
            f"arm_{corner}", "body", "box",
            {"x": arm_len, "y": p["arm_width_m"], "z": p["arm_thickness_m"]},
            (cx, cy, 0.0), "carbon", BOM_KG["arm"], rpy=(0.0, 0.0, yaw),
        ))

    bx, by, bz = p["bottom_plate_m"]
    parts.append(_part("bottom_plate", "body", "box", {"x": bx, "y": by, "z": bz},
                       (0.0, 0.0, -h["arm_top"] - bz / 2.0), "carbon", BOM_KG["bottom_plate"]))
    tx, ty, tz = p["top_plate_m"]
    parts.append(_part("top_plate", "body", "box", {"x": tx, "y": ty, "z": tz},
                       (0.0, 0.0, h["top_plate_bottom"] + tz / 2.0), "carbon", BOM_KG["top_plate"]))
    for i, (sx, sy) in enumerate(((0.036, 0.020), (0.036, -0.020), (-0.036, -0.020), (-0.036, 0.020))):
        parts.append(_part(f"standoff_{i}", "body", "cylinder", {"r": 0.0025, "h": p["stack_height_m"]},
                           (sx, sy, h["arm_top"] + p["stack_height_m"] / 2.0), "aluminium", BOM_KG["standoff"]))
    fx, fy, fz = p["fc_stack_m"]
    parts.append(_part("fc_esc_stack", "body", "box", {"x": fx, "y": fy, "z": fz},
                       (0.0, 0.0, h["arm_top"] + 0.002 + fz / 2.0), "pcb", BOM_KG["fc_esc_stack"]))

    # Battery hangs under the bottom plate to keep the centre of mass low.
    lx, ly, lz = p["battery_m"]
    battery_z = h["bottom_plate_bottom"] - lz / 2.0
    parts.append(_part("battery", "body", "box", {"x": lx, "y": ly, "z": lz},
                       (-0.004, 0.0, battery_z), "battery", BOM_KG["battery"]))
    parts.append(_part("battery_strap", "body", "box", {"x": 0.012, "y": ly + 0.004, "z": lz + 0.004},
                       (-0.004, 0.0, battery_z), "strap", BOM_KG["battery_strap"]))

    leg_z = h["bottom_plate_bottom"] - p["leg_h_m"] / 2.0
    for i, (sx, sy) in enumerate(((0.052, 0.030), (0.052, -0.030), (-0.052, -0.030), (-0.052, 0.030))):
        parts.append(_part(f"leg_{i}", "body", "cylinder", {"r": p["leg_r_m"], "h": p["leg_h_m"]},
                           (sx, sy, leg_z), "rubber", BOM_KG["leg"]))

    # 360-degree range sensor on top: base, scanning window, cap.
    base_h = p["lidar_h_m"] * 0.45
    window_h = p["lidar_h_m"] * 0.33
    cap_h = p["lidar_h_m"] - base_h - window_h
    z0 = h["top_plate_top"]
    parts.append(_part("lidar_base", "body", "cylinder", {"r": p["lidar_r_m"], "h": base_h},
                       (0.0, 0.0, z0 + base_h / 2.0), "lidar_body", BOM_KG["lidar"] * 0.6))
    parts.append(_part("lidar_window", "body", "cylinder", {"r": p["lidar_r_m"] * 0.93, "h": window_h},
                       (0.0, 0.0, z0 + base_h + window_h / 2.0), "lidar_window", BOM_KG["lidar"] * 0.2))
    parts.append(_part("lidar_cap", "body", "cylinder", {"r": p["lidar_r_m"], "h": cap_h},
                       (0.0, 0.0, z0 + base_h + window_h + cap_h / 2.0), "lidar_body", BOM_KG["lidar"] * 0.2))

    # Forward camera, tilted up like an FPV/inspection camera.
    tilt = -math.radians(p["camera_tilt_deg"])
    cam_x, cam_z = bx / 2.0 - 0.004, h["arm_top"] + 0.013
    parts.append(_part("camera", "body", "box", {"x": 0.020, "y": 0.020, "z": 0.020},
                       (cam_x, 0.0, cam_z), "lidar_body", BOM_KG["camera"] * 0.8, rpy=(0.0, tilt, 0.0)))
    lens_offset = 0.012
    parts.append(_part("camera_lens", "body", "cylinder", {"r": 0.007, "h": 0.006},
                       (cam_x + lens_offset * math.cos(tilt), 0.0, cam_z - lens_offset * math.sin(tilt)),
                       "lidar_window", BOM_KG["camera"] * 0.2, rpy=(0.0, math.pi / 2.0 + tilt, 0.0)))

    # Motors, guards and lights at each corner.
    guard_r_in = p["prop_diameter_m"] / 2.0 + p["guard_clearance_m"]
    guard_r_out = guard_r_in + p["guard_wall_m"]
    for corner, (mx, my) in motors.items():
        base_z = h["arm_top"] + p["motor_base_h_m"] / 2.0
        bell_z = h["arm_top"] + p["motor_base_h_m"] + p["motor_bell_h_m"] / 2.0
        parts.append(_part(f"motor_base_{corner}", "body", "cylinder",
                           {"r": p["motor_base_r_m"], "h": p["motor_base_h_m"]},
                           (mx, my, base_z), "motor_base", BOM_KG["motor_base"]))
        parts.append(_part(f"motor_bell_{corner}", "body", "cylinder",
                           {"r": p["motor_bell_r_m"], "h": p["motor_bell_h_m"]},
                           (mx, my, bell_z), "motor_bell", BOM_KG["motor_bell"]))
        parts.append(_part(f"guard_{corner}", "body", "tube",
                           {"r_out": guard_r_out, "r_in": guard_r_in, "h": p["guard_height_m"]},
                           (mx, my, h["arm_top"] + 0.0015 + p["guard_height_m"] / 2.0), "guard", BOM_KG["guard_ring"]))
        arm_yaw = math.radians(angles[corner])
        strut_len = guard_r_in - p["motor_base_r_m"] + 0.002
        strut_mid = p["motor_base_r_m"] + strut_len / 2.0 - 0.001
        for k, offset_deg in enumerate((0.0, 120.0, -120.0)):
            yaw = arm_yaw + math.radians(offset_deg)
            parts.append(_part(
                f"guard_strut_{corner}_{k}", "body", "box",
                {"x": strut_len, "y": 0.005, "z": 0.003},
                (mx + strut_mid * math.cos(yaw), my + strut_mid * math.sin(yaw), h["arm_top"] + 0.0015),
                "guard", BOM_KG["guard_strut"], rpy=(0.0, 0.0, yaw),
            ))
        led_material = {"fl": "led_red", "fr": "led_green"}.get(corner, "led_white")
        parts.append(_part(f"led_{corner}", "body", "box", {"x": 0.008, "y": 0.005, "z": 0.003},
                           (mx * 0.80, my * 0.80, -h["arm_top"] - 0.0015), led_material, BOM_KG["led"],
                           rpy=(0.0, 0.0, arm_yaw)))

    # Wiring and fasteners: mass only, carried at the stack centre (cosmetically hidden).
    parts.append(_part("wiring", "body", "box", {"x": 0.030, "y": 0.030, "z": 0.006},
                       (0.0, 0.0, h["arm_top"] + 0.003), "pcb", BOM_KG["wiring"]))

    # Propellers: own links so they can spin on a continuous joint. Poses are in the body frame.
    origins = prop_joint_origins(p)
    blade_len = p["prop_diameter_m"] / 2.0 - 0.007
    for corner, (ox, oy, oz) in origins.items():
        link = f"prop_{corner}"
        parts.append(_part(f"prop_hub_{corner}", link, "cylinder", {"r": 0.0065, "h": 0.007},
                           (ox, oy, oz), "aluminium", BOM_KG["prop"] * 0.25))
        pitch = math.radians(p["prop_pitch_deg"]) * spins[corner]
        for b in range(int(p["prop_blades"])):
            yaw = 2.0 * math.pi * b / p["prop_blades"]
            parts.append(_part(
                f"prop_blade_{corner}_{b}", link, "blade",
                {"r0": 0.005, "length": blade_len, "root_w": 0.016, "tip_w": 0.009, "t": 0.0015},
                (ox, oy, oz), "prop", BOM_KG["prop"] * 0.75 / p["prop_blades"], rpy=(pitch, 0.0, yaw),
            ))
    return parts


def mass_summary(parts: list[dict]) -> dict[str, float]:
    """Return mass per link and the total take-off mass."""
    totals: dict[str, float] = {}
    for part in parts:
        totals[part["link"]] = totals.get(part["link"], 0.0) + part["mass_kg"]
    totals["total"] = sum(v for k, v in totals.items() if k != "total")
    return totals


if __name__ == "__main__":
    parts = build_parts()
    for key, value in mass_summary(parts).items():
        print(f"{key:>8s}: {value * 1000.0:7.1f} g")
    print(f"parts: {len(parts)}  lidar origin: {lidar_origin()}  props: {prop_joint_origins()}")
