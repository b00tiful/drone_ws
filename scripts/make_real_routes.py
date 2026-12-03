#!/usr/bin/env python3
"""Pick evaluation/filming routes in the real NVIDIA warehouse from its occupancy map.

Input: ``outputs/environments/<name>_occupancy.npz`` from ``scripts/inspect_environment.py``
(obstacle outlines sliced at several heights). Free space = cells reachable from an open seed
point; clearance = Euclidean distance to the nearest outline. Routes are 25-40 m long and their
straight segment keeps ``--line_clearance`` from every obstacle; the goal is preferably deep in
a rack aisle (the filmed "fly into the aisle and hover" shot). Writes
``configs/real_warehouse_routes.yaml`` and a top-down figure with the routes.

    ~/IsaacLab/_isaac_sim/python.sh scripts/make_real_routes.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", default="full_warehouse")
    parser.add_argument("--occupancy", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=WORKSPACE_ROOT / "configs" / "real_warehouse_routes.yaml")
    parser.add_argument("--figure", type=Path, default=WORKSPACE_ROOT / "docs" / "figures" / "warehouse_topdown.png")
    parser.add_argument("--seed_xy", type=float, nargs=2, default=(-10.0, -10.0), help="a surely free point")
    parser.add_argument("--end_clearance", type=float, default=1.2)
    parser.add_argument("--line_clearance", type=float, default=0.8)
    parser.add_argument("--min_length", type=float, default=25.0)
    parser.add_argument("--max_length", type=float, default=40.0)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--rng_seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    occ_path = args.occupancy or WORKSPACE_ROOT / "outputs" / "environments" / f"{args.environment}_occupancy.npz"
    data = np.load(occ_path)
    occupancy = data["occupancy"].astype(bool)
    origin = data["origin"].astype(float)
    cell = float(data["cell_m"])
    # close 1-cell gaps in the outlines so the flood fill cannot leak into rack interiors
    walls = ndimage.binary_dilation(occupancy, iterations=1)
    clearance = ndimage.distance_transform_edt(~walls) * cell
    seed = (int((args.seed_xy[1] - origin[1]) / cell), int((args.seed_xy[0] - origin[0]) / cell))
    labels, _ = ndimage.label(clearance > 0.35)
    reachable = labels == labels[seed]
    if not reachable[seed]:
        raise SystemExit(f"seed {args.seed_xy} is not free")

    def to_cell(x: float, y: float) -> tuple[int, int]:
        return int(round((y - origin[1]) / cell)), int(round((x - origin[0]) / cell))

    def clear_at(x: float, y: float) -> float:
        r, c = to_cell(x, y)
        if not (0 <= r < clearance.shape[0] and 0 <= c < clearance.shape[1]) or not reachable[r, c]:
            return 0.0
        return float(clearance[r, c])

    def line_ok(a: tuple[float, float], b: tuple[float, float]) -> bool:
        steps = max(2, int(math.dist(a, b) / 0.1))
        return all(clear_at(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])) >= args.line_clearance
                   for t in np.linspace(0.0, 1.0, steps))

    free = np.argwhere(reachable & (clearance >= args.end_clearance))
    # Aisle cells: free cells with obstacles within 2.5 m on both sides in x (between rack rows).
    rng = np.random.default_rng(args.rng_seed)
    def xy(rc: np.ndarray) -> tuple[float, float]:
        return float(origin[0] + rc[1] * cell), float(origin[1] + rc[0] * cell)

    def in_aisle(p: tuple[float, float]) -> bool:
        left = any(clear_at(p[0] - d, p[1]) == 0.0 or clear_at(p[0] - d, p[1]) < 0.15 for d in np.arange(0.5, 2.6, 0.1))
        right = any(clear_at(p[0] + d, p[1]) == 0.0 or clear_at(p[0] + d, p[1]) < 0.15 for d in np.arange(0.5, 2.6, 0.1))
        return left and right

    candidates: list[tuple[float, tuple[float, float], tuple[float, float], bool]] = []
    for _ in range(40000):
        a = xy(free[rng.integers(len(free))])
        b = xy(free[rng.integers(len(free))])
        length = math.dist(a, b)
        if not args.min_length <= length <= args.max_length or not line_ok(a, b):
            continue
        aisle_goal = in_aisle(b)
        candidates.append((length, a, b, aisle_goal))
    # prefer aisle goals, then diversity: greedy pick far from already chosen routes
    candidates.sort(key=lambda c: (not c[3], -c[0]))
    chosen: list[tuple[float, tuple[float, float], tuple[float, float], bool]] = []
    for cand in candidates:
        if all(math.dist(cand[2], c[2]) > 4.0 and math.dist(cand[1], c[1]) > 3.0 for c in chosen):
            chosen.append(cand)
        if len(chosen) >= args.count:
            break

    routes = [
        {"name": f"real_{i:02d}", "start": [round(a[0], 2), round(a[1], 2)], "goal": [round(b[0], 2), round(b[1], 2)],
         "length_m": round(length, 1), "goal_in_aisle": bool(aisle)}
        for i, (length, a, b, aisle) in enumerate(chosen)
    ]
    header = (
        "# Evaluation and filming routes in NVIDIA full_warehouse.usd (world frame, metres), picked by\n"
        "# scripts/make_real_routes.py from the occupancy map of scripts/inspect_environment.py: 25-40 m,\n"
        f"# straight segment >= {args.line_clearance} m from obstacles, ends >= {args.end_clearance} m clear.\n"
    )
    args.output.write_text(header + yaml.safe_dump({"environment": args.environment, "routes": routes}, sort_keys=False))
    print(f"[routes] {len(candidates)} feasible candidates, {sum(c[3] for c in candidates)} with aisle goals; wrote {len(routes)} to {args.output}")
    for r in routes:
        print(f"  {r['name']}: {r['start']} -> {r['goal']}  {r['length_m']} m  aisle={r['goal_in_aisle']}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = occupancy.shape
    extent = (origin[0], origin[0] + w * cell, origin[1], origin[1] + h * cell)
    fig, ax = plt.subplots(figsize=(7.5, 10.5))
    shade = np.where(reachable, 1.0, 0.82)
    shade[walls] = 0.15
    ax.imshow(shade, origin="lower", cmap="gray", vmin=0.0, vmax=1.0, extent=extent)
    for r in routes:
        (sx, sy), (gx, gy) = r["start"], r["goal"]
        ax.annotate("", xy=(gx, gy), xytext=(sx, sy), arrowprops={"arrowstyle": "-|>", "color": "#257de0", "lw": 1.4})
        ax.plot(sx, sy, "o", color="#257de0", ms=4)
        ax.text(gx + 0.4, gy + 0.4, r["name"].split("_")[1], fontsize=8, color="#f47230")
    ys = np.nonzero(reachable.any(axis=1))[0]
    xs = np.nonzero(reachable.any(axis=0))[0]
    ax.set_xlim(origin[0] + xs.min() * cell - 1.5, origin[0] + xs.max() * cell + 1.5)
    ax.set_ylim(origin[1] + ys.min() * cell - 1.5, origin[1] + ys.max() * cell + 1.5)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("NVIDIA full_warehouse: obstacles (dark), free space (white), evaluation routes (blue)")
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=150)
    print(f"[routes] figure {args.figure}")


if __name__ == "__main__":
    main()
