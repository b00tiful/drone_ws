"""Procedural rack warehouse: a training look-alike of NVIDIA's ``full_warehouse.usd``.

The real hall (measured with ``scripts/inspect_environment.py``) is a closed 32 x 54 x 9.3 m box
with seven parallel pallet-rack rows (1.2 m deep, ~16 m long, shelf beams at about 1.0 / 2.5 /
3.9 / 5.4 m, cargo on the shelves) separated by ~3.8 m aisles, and an open loading area with
pallets and box stacks. This generator samples hall size, row count, depth, aisle width, row
length, bay gaps, shelf cargo and floor clutter around those values, as static cuboids that the
existing ``spawn_warehouse_scene`` turns into collidable prims.

Layout frame: x across the rows, y along them; the rack zone sits at the +y end of the hall.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - Isaac Lab environments include PyYAML.
    yaml = None

from aerostrike_lab.scenes.warehouse import (
    WarehouseLayout,
    WarehousePrimitive,
    WarehouseSceneSettings,
)


@dataclass(frozen=True)
class RackSettings:
    """YAML ``racks:`` section of ``configs/scene_variants_racks.yaml``."""

    hall_width_range_m: tuple[float, float] = (26.0, 34.0)
    hall_length_range_m: tuple[float, float] = (40.0, 56.0)
    row_count_range: tuple[int, int] = (4, 7)
    row_depth_range_m: tuple[float, float] = (1.0, 1.3)
    aisle_width_range_m: tuple[float, float] = (3.0, 4.5)
    row_length_range_m: tuple[float, float] = (12.0, 20.0)
    bay_length_range_m: tuple[float, float] = (2.8, 4.0)
    bay_gap_probability: float = 0.12
    rack_height_range_m: tuple[float, float] = (4.5, 6.5)
    shelf_levels_m: tuple[float, ...] = (1.0, 2.5, 3.9, 5.4)
    shelf_thickness_m: float = 0.12
    upright_width_m: float = 0.1
    cargo_probability: float = 0.75
    cargo_height_range_m: tuple[float, float] = (0.45, 1.1)
    floor_cargo_probability: float = 0.6
    north_gap_range_m: tuple[float, float] = (3.0, 7.0)
    west_gap_range_m: tuple[float, float] = (0.3, 3.0)
    pallet_count_range: tuple[int, int] = (6, 14)
    pallet_size_m: tuple[float, float] = (1.2, 0.8)
    pallet_height_range_m: tuple[float, float] = (0.15, 1.5)
    stack_count_range: tuple[int, int] = (3, 8)
    stack_size_range_m: tuple[float, float] = (0.9, 1.8)
    stack_height_range_m: tuple[float, float] = (1.0, 2.6)
    forklift_count_range: tuple[int, int] = (1, 3)
    forklift_size_m: tuple[float, float, float] = (1.2, 2.5, 2.2)
    aisle_clutter_probability: float = 0.3
    clutter_spacing_m: float = 2.2
    route_min_distance_m: float = 25.0
    train_route_min_distance_m: float = 25.0  # extra (training) routes may be shorter: earlier success signal
    route_max_distance_m: float = 40.0
    route_line_clearance_m: float = 0.7
    route_detour_probability: float = 0.3
    route_detour_max_footprint_m: float = 2.7
    route_goal_in_rack_zone_probability: float = 0.5


def _pair(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        return default
    return float(value[0]), float(value[1])


def load_rack_settings(config_path: Path | str) -> RackSettings:
    """Load the ``racks:`` section; missing keys keep the code defaults."""
    path = Path(config_path)
    if yaml is None or not path.exists():
        return RackSettings()
    with path.open("r", encoding="utf-8") as stream:
        data = (yaml.safe_load(stream) or {}).get("racks", {}) or {}
    defaults = RackSettings()
    values: dict[str, Any] = {}
    for field, default in defaults.__dict__.items():
        if field not in data:
            continue
        raw = data[field]
        if isinstance(default, tuple) and len(default) == 2 and isinstance(default[0], int):
            values[field] = (int(raw[0]), int(raw[1]))
        elif isinstance(default, tuple) and field == "shelf_levels_m":
            values[field] = tuple(float(v) for v in raw)
        elif isinstance(default, tuple) and len(default) == 3:
            values[field] = (float(raw[0]), float(raw[1]), float(raw[2]))
        elif isinstance(default, tuple):
            values[field] = _pair(raw, default)
        else:
            values[field] = type(default)(raw)
    return replace(defaults, **values)


def _box(name: str, size: tuple[float, float, float], center: tuple[float, float, float], yaw: float = 0.0) -> WarehousePrimitive:
    return WarehousePrimitive(name=name, kind="box", size=size, translation=center, yaw_degrees=yaw)


def _footprint_free(candidate: tuple[float, float, float, float], placed: list[tuple[float, float, float, float]], spacing: float) -> bool:
    """Axis-aligned footprints (cx, cy, half_x, half_y) separated by at least ``spacing``."""
    cx, cy, hx, hy = candidate
    for ox, oy, ohx, ohy in placed:
        if abs(cx - ox) < hx + ohx + spacing and abs(cy - oy) < hy + ohy + spacing:
            return False
    return True


def sample_rack_layout(
    settings: WarehouseSceneSettings,
    racks: RackSettings,
    *,
    seed: int,
    root_prim_path: str,
) -> WarehouseLayout:
    """Sample one rack warehouse; the hall size is written into the returned layout's settings."""
    rng = Random(seed)
    width = rng.uniform(*racks.hall_width_range_m)
    length = rng.uniform(*racks.hall_length_range_m)
    scene = replace(settings, arena_size_m=(width, length), scene_variant="racks")
    half_w, half_l = width / 2.0, length / 2.0
    obstacles: list[WarehousePrimitive] = []
    footprints: list[tuple[float, float, float, float]] = []  # rack rows + clutter, for spacing

    # Rack rows across x, packed from the west wall; drop rows that do not fit.
    depth = rng.uniform(*racks.row_depth_range_m)
    aisle = rng.uniform(*racks.aisle_width_range_m)
    rows = rng.randint(*racks.row_count_range)
    west_gap = rng.uniform(*racks.west_gap_range_m)
    max_rows = int((width - west_gap - 1.0 + aisle) // (depth + aisle))
    rows = max(1, min(rows, max_rows))
    row_length = rng.uniform(*racks.row_length_range_m)
    north_gap = rng.uniform(*racks.north_gap_range_m)
    y_hi = half_l - north_gap
    y_lo = max(y_hi - row_length, -half_l + 6.0)
    height = rng.uniform(*racks.rack_height_range_m)
    levels = [z for z in racks.shelf_levels_m if z + racks.shelf_thickness_m < height]
    row_xs = [-half_w + west_gap + depth / 2.0 + i * (depth + aisle) for i in range(rows)]
    rack_zone = (row_xs[0] - depth / 2.0, row_xs[-1] + depth / 2.0, y_lo, y_hi)

    for row, x in enumerate(row_xs):
        y = y_lo
        bay = 0
        while y < y_hi - 1.0:
            bay_len = min(rng.uniform(*racks.bay_length_range_m), y_hi - y)
            cy = y + bay_len / 2.0
            name = f"Rack_{row:02d}_{bay:02d}"
            if rng.random() < racks.bay_gap_probability and 0 < bay and y + bay_len < y_hi - 2.0:
                y += bay_len  # open bay = cross-aisle gap
                bay += 1
                continue
            for side, sign in (("A", -1.0), ("B", 1.0)):
                post_y = cy + sign * (bay_len / 2.0 - racks.upright_width_m / 2.0)
                obstacles.append(_box(f"{name}_Post{side}", (depth, racks.upright_width_m, height), (x, post_y, height / 2.0)))
            for level, z in enumerate(levels):
                obstacles.append(_box(f"{name}_Shelf{level}", (depth, bay_len, racks.shelf_thickness_m), (x, cy, z + racks.shelf_thickness_m / 2.0)))
                if rng.random() < racks.cargo_probability:
                    top = levels[level + 1] if level + 1 < len(levels) else height
                    cargo_h = min(rng.uniform(*racks.cargo_height_range_m), top - z - racks.shelf_thickness_m - 0.1)
                    if cargo_h > 0.2:
                        cargo_len = bay_len * rng.uniform(0.55, 0.95) - 2.0 * racks.upright_width_m
                        cargo_y = cy + rng.uniform(-1.0, 1.0) * (bay_len - cargo_len) / 2.0 * 0.8
                        base = z + racks.shelf_thickness_m
                        obstacles.append(_box(f"{name}_Cargo{level}", (depth * rng.uniform(0.8, 1.0), cargo_len, cargo_h), (x, cargo_y, base + cargo_h / 2.0)))
            if rng.random() < racks.floor_cargo_probability:
                floor_h = min(rng.uniform(0.6, 0.95), levels[0] - 0.05) if levels else 0.9
                obstacles.append(_box(f"{name}_CargoFloor", (depth * 0.95, bay_len * rng.uniform(0.5, 0.9), floor_h), (x, cy, floor_h / 2.0)))
            y += bay_len
            bay += 1
        footprints.append((x, (y_lo + y_hi) / 2.0, depth / 2.0, (y_hi - y_lo) / 2.0))

    def place(name: str, size: tuple[float, float, float], region: tuple[float, float, float, float], spacing: float) -> bool:
        x_min, x_max, ry_min, ry_max = region
        yaw = rng.choice((0.0, 90.0)) + rng.uniform(-8.0, 8.0)
        hx, hy = (size[0] / 2.0, size[1] / 2.0) if abs(yaw) < 45.0 else (size[1] / 2.0, size[0] / 2.0)
        for _ in range(60):
            cx, cy = rng.uniform(x_min + hx, x_max - hx), rng.uniform(ry_min + hy, ry_max - hy)
            candidate = (cx, cy, hx + 0.1, hy + 0.1)
            if _footprint_free(candidate, footprints, spacing):
                footprints.append(candidate)
                obstacles.append(_box(name, size, (cx, cy, size[2] / 2.0), yaw))
                return True
        return False

    open_area = (-half_w + 0.8, half_w - 0.8, -half_l + 0.8, y_lo - 1.5)
    clutter_spacing = racks.clutter_spacing_m
    for i in range(rng.randint(*racks.pallet_count_range)):
        place(f"Pallet_{i:02d}", (*racks.pallet_size_m, rng.uniform(*racks.pallet_height_range_m)), open_area, clutter_spacing)
    for i in range(rng.randint(*racks.stack_count_range)):
        side = rng.uniform(*racks.stack_size_range_m)
        place(f"Stack_{i:02d}", (side, side * rng.uniform(0.7, 1.3), rng.uniform(*racks.stack_height_range_m)), open_area, clutter_spacing)
    for i in range(rng.randint(*racks.forklift_count_range)):
        place(f"Forklift_{i:02d}", racks.forklift_size_m, open_area, clutter_spacing)

    # Occasional pallet against a rack face inside an aisle (keeps >= aisle - 0.9 m passable).
    for row, x in enumerate(row_xs[:-1]):
        if rng.random() < racks.aisle_clutter_probability:
            face = x + depth / 2.0 + 0.45 if rng.random() < 0.5 else row_xs[row + 1] - depth / 2.0 - 0.45
            cy = rng.uniform(y_lo + 1.5, y_hi - 1.5)
            size = (0.8, 1.2, rng.uniform(0.3, 1.4))
            footprints.append((face, cy, 0.4, 0.6))
            obstacles.append(_box(f"AisleClutter_{row:02d}", size, (face, cy, size[2] / 2.0)))

    layout = WarehouseLayout(
        root_prim_path=root_prim_path.rstrip("/"),
        settings=scene,
        seed=seed,
        obstacles=tuple(obstacles),
        start_position=(0.0, 0.0, scene.target_altitude_m),
        goal_position=(0.0, 0.0, scene.target_altitude_m),
    )
    routes = sample_rack_routes(layout, racks, 1, seed * 7919, rack_zone=rack_zone)
    (sx, sy), (gx, gy) = routes[0]
    return replace(
        layout,
        start_position=(sx, sy, scene.target_altitude_m),
        goal_position=(gx, gy, scene.target_altitude_m),
    )


def rack_zone_of(layout: WarehouseLayout) -> tuple[float, float, float, float] | None:
    """Bounding box (x_min, x_max, y_min, y_max) of the rack rows, or None without racks."""
    posts = [o for o in layout.obstacles if o.name.startswith("Rack_") and o.size is not None]
    if not posts:
        return None
    xs = [o.translation[0] for o in posts]
    ys = [o.translation[1] for o in posts]
    return min(xs) - 0.7, max(xs) + 0.7, min(ys) - 2.0, max(ys) + 2.0


def _is_small(obstacle: WarehousePrimitive, max_footprint_m: float) -> bool:
    return (
        not obstacle.name.startswith("Rack_")
        and obstacle.size is not None
        and max(obstacle.size[0], obstacle.size[1]) <= max_footprint_m
    )


def clearance_grids(layout: WarehouseLayout, small_footprint_m: float, cell_m: float = 0.1) -> tuple[Any, Any, tuple[float, float], float]:
    """Distance (m) from every grid cell to the nearest wall/obstacle, and to the nearest wall or
    obstacle that is *not* small floor clutter. Returns (all, large, origin_xy, cell)."""
    import numpy as np

    half_w, half_l = layout.settings.arena_size_m[0] / 2.0, layout.settings.arena_size_m[1] / 2.0
    xs = np.arange(-half_w, half_w + cell_m, cell_m)
    ys = np.arange(-half_l, half_l + cell_m, cell_m)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    walls = np.minimum(half_w - np.abs(gx), half_l - np.abs(gy))
    every, large = walls.copy(), walls.copy()
    for obstacle in layout.obstacles:
        dx, dy = gx - obstacle.translation[0], gy - obstacle.translation[1]
        if obstacle.kind == "box" and obstacle.size is not None:
            yaw = math.radians(obstacle.yaw_degrees)
            lx = np.cos(yaw) * dx + np.sin(yaw) * dy
            ly = -np.sin(yaw) * dx + np.cos(yaw) * dy
            dist = np.hypot(np.maximum(np.abs(lx) - obstacle.size[0] / 2.0, 0.0), np.maximum(np.abs(ly) - obstacle.size[1] / 2.0, 0.0))
        else:
            dist = np.hypot(dx, dy) - (obstacle.radius or 0.0)
        np.minimum(every, dist, out=every)
        if not _is_small(obstacle, small_footprint_m):
            np.minimum(large, dist, out=large)
    return every, large, (float(xs[0]), float(ys[0])), cell_m


def sample_rack_routes(
    layout: WarehouseLayout,
    racks: RackSettings,
    count: int,
    seed: int,
    *,
    rack_zone: tuple[float, float, float, float] | None = None,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Start/goal pairs 25-40 m apart that a reactive policy can fly.

    The straight segment keeps ``route_line_clearance_m`` from racks and walls; a share of routes
    (``route_detour_probability``) may be blocked by small floor clutter, which the policy has to
    fly around. Half of the goals lie inside the rack zone (in an aisle), as in the real hall.
    """
    import numpy as np

    settings = layout.settings
    rng = Random(seed)
    half_w = settings.arena_size_m[0] / 2.0 - settings.boundary_margin_m
    half_l = settings.arena_size_m[1] / 2.0 - settings.boundary_margin_m
    zone = rack_zone or rack_zone_of(layout)
    every, large, (ox, oy), cell = clearance_grids(layout, racks.route_detour_max_footprint_m)
    rows, cols = every.shape

    def lookup(grid: Any, x: Any, y: Any) -> Any:
        ix = np.clip(np.round((np.asarray(x) - ox) / cell).astype(int), 0, cols - 1)
        iy = np.clip(np.round((np.asarray(y) - oy) / cell).astype(int), 0, rows - 1)
        return grid[iy, ix]

    def free_point(in_zone: bool) -> tuple[float, float] | None:
        for _ in range(settings.sampling_attempts):
            if in_zone and zone is not None:
                x, y = rng.uniform(zone[0], zone[1]), rng.uniform(zone[2] + 2.0, zone[3] - 2.0)
            else:
                x, y = rng.uniform(-half_w, half_w), rng.uniform(-half_l, half_l)
            if abs(x) <= half_w and abs(y) <= half_l and float(lookup(every, x, y)) >= settings.start_goal_clearance_m:
                return x, y
        return None

    def route_ok(start: tuple[float, float], goal: tuple[float, float], allow_detour: bool) -> bool:
        steps = max(2, int(math.dist(start, goal) / 0.2))
        t = np.linspace(0.0, 1.0, steps + 1)[1:-1]
        x = start[0] + t * (goal[0] - start[0])
        y = start[1] + t * (goal[1] - start[1])
        grid = large if allow_detour else every
        return bool(np.all(lookup(grid, x, y) >= racks.route_line_clearance_m))

    routes: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for _ in range(count * 400):
        if len(routes) >= count:
            break
        goal = free_point(rng.random() < racks.route_goal_in_rack_zone_probability)
        start = free_point(False)
        if start is None or goal is None:
            continue
        if not racks.route_min_distance_m <= math.dist(start, goal) <= racks.route_max_distance_m:
            continue
        if route_ok(start, goal, rng.random() < racks.route_detour_probability):
            routes.append((start, goal))
    if not routes:
        raise ValueError(f"no feasible rack route for layout seed {layout.seed}")
    return routes


__all__ = ["RackSettings", "clearance_grids", "load_rack_settings", "rack_zone_of", "sample_rack_layout", "sample_rack_routes"]
