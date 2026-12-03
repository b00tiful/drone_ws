#!/usr/bin/env python3
"""Offline check of the Quad-250 flight controller on a rigid-body model (no Isaac Sim needed).

Integrates 6-DOF rigid-body dynamics at the training physics rate with the mass, inertia and
rotor layout from ``cad/aerostrike_quad250/robot_summary.json`` and the gains in
``configs/quad250.yaml``. Prints step-response metrics, fails (exit 1) if any acceptance
criterion is violated, and optionally writes a figure for the report.

    ~/IsaacLab/isaaclab.sh -p scripts/check_flight_controller.py --plot docs/figures/controller_step_response.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT / "aerostrike_lab"))

from aerostrike_lab.control.flight_controller import (  # noqa: E402
    QuadrotorFlightController,
    load_flight_controller_settings,
    quat_to_matrix,
    yaw_from_quat,
)

DT = 0.005
GRAVITY = 9.81


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot_config", type=Path, default=WORKSPACE_ROOT / "configs" / "quad250.yaml")
    parser.add_argument(
        "--summary", type=Path, default=WORKSPACE_ROOT / "cad" / "aerostrike_quad250" / "robot_summary.json"
    )
    parser.add_argument("--plot", type=Path, default=None, help="Write a step-response figure here.")
    parser.add_argument("--step_mps", type=float, default=5.0,
                        help="Forward/brake step size (Quad-250: 5 m/s action limit, CWU: 3 m/s).")
    return parser.parse_args()


def quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def simulate(controller: QuadrotorFlightController, summary: dict, scenario: dict, seconds: float) -> dict:
    """Run one scenario for a single vehicle and return time series."""
    mass = controller.mass
    inertia = controller.inertia
    com = torch.tensor(summary["body_com_m"], dtype=torch.float)
    rotors = torch.tensor([r["position_m"] for r in summary["rotors"]], dtype=torch.float) - com
    pos = torch.zeros(1, 3)
    vel = torch.zeros(1, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    omega = torch.zeros(1, 3)
    controller.reset(slice(None))
    log = {"t": [], "vel": [], "tilt_deg": [], "yaw_deg": [], "z": [], "thrust": []}
    for step in range(int(seconds / DT)):
        t = step * DT
        v_des = torch.tensor([scenario["velocity"](t)], dtype=torch.float)
        yaw_des = torch.tensor([scenario["yaw"](t)], dtype=torch.float)
        rotor_thrust, body_force_b, body_torque_b = controller.compute(v_des, yaw_des, quat, vel, omega)
        rotation = quat_to_matrix(quat)
        thrust_b = torch.zeros(1, 4, 3)
        thrust_b[..., 2] = rotor_thrust
        force_b = thrust_b.sum(dim=1) + body_force_b
        torque_b = torch.linalg.cross(rotors.unsqueeze(0), thrust_b).sum(dim=1) + body_torque_b
        accel = (rotation @ force_b.unsqueeze(-1)).squeeze(-1) / mass.unsqueeze(-1)
        accel[:, 2] -= GRAVITY
        jw = (inertia @ omega.unsqueeze(-1)).squeeze(-1)
        omega_dot = torch.linalg.solve(inertia, (torque_b - torch.linalg.cross(omega, jw)).unsqueeze(-1)).squeeze(-1)
        vel = vel + accel * DT
        pos = pos + vel * DT
        omega = omega + omega_dot * DT
        dq = torch.cat((torch.ones(1, 1), 0.5 * omega * DT), dim=1)
        quat = quat_multiply(quat, dq)
        quat = quat / torch.linalg.norm(quat, dim=1, keepdim=True)
        rotation = quat_to_matrix(quat)
        log["t"].append(t)
        log["vel"].append(vel[0].tolist())
        log["tilt_deg"].append(math.degrees(math.acos(max(-1.0, min(1.0, float(rotation[0, 2, 2]))))))
        log["yaw_deg"].append(math.degrees(float(yaw_from_quat(quat)[0])))
        log["z"].append(float(pos[0, 2]))
        log["thrust"].append(rotor_thrust[0].tolist())
    return log


def first_time(log: dict, predicate) -> float:
    for t, sample in zip(log["t"], zip(log["vel"], log["yaw_deg"])):
        if predicate(*sample):
            return t
    return math.inf


def main() -> int:
    args = parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    settings = load_flight_controller_settings(args.robot_config)
    rotors = torch.tensor([r["position_m"] for r in summary["rotors"]], dtype=torch.float)
    spin = torch.tensor([float(r["spin"]) for r in summary["rotors"]])
    mass = torch.tensor([summary["total_mass_kg"]])
    inertia = torch.tensor([summary["body_inertia_kgm2"]], dtype=torch.float)
    controller = QuadrotorFlightController(settings, mass, inertia, rotors, spin, GRAVITY, DT)

    step = args.step_mps
    scenarios = {
        "hover": ({"velocity": lambda t: (0.0, 0.0, 0.0), "yaw": lambda t: 0.0}, 3.0),
        "forward_5mps": ({"velocity": lambda t: (step if t > 0.5 else 0.0, 0.0, 0.0), "yaw": lambda t: 0.0}, 4.0),
        "climb_1mps": ({"velocity": lambda t: (0.0, 0.0, 1.0 if t > 0.5 else 0.0), "yaw": lambda t: 0.0}, 3.0),
        "yaw_90deg": ({"velocity": lambda t: (0.0, 0.0, 0.0), "yaw": lambda t: math.pi / 2 if t > 0.5 else 0.0}, 4.0),
        "brake_from_5mps": (
            {"velocity": lambda t: (step if t < 2.0 else 0.0, 0.0, 0.0), "yaw": lambda t: 0.0}, 5.0
        ),
    }
    logs = {name: simulate(controller, summary, sc, secs) for name, (sc, secs) in scenarios.items()}

    hover = logs["hover"]
    fwd = logs["forward_5mps"]
    climb = logs["climb_1mps"]
    yaw = logs["yaw_90deg"]
    brake = logs["brake_from_5mps"]
    fwd_vx = [v[0] for v in fwd["vel"]]
    metrics = {
        "hover_altitude_drift_m": abs(hover["z"][-1]),
        "hover_hover_thrust_pct": 100.0 * hover["thrust"][-1][0] / settings.motor_max_thrust_n,
        "forward_rise_time_90pct_s": first_time(fwd, lambda v, y: v[0] >= 0.9 * step) - 0.5,
        "forward_overshoot_pct": max(0.0, 100.0 * (max(fwd_vx) - step) / step),
        "forward_final_error_mps": abs(fwd_vx[-1] - step),
        "forward_mean_accel_10_90_mps2": 0.8 * step / max(
            first_time(fwd, lambda v, y: v[0] >= 0.9 * step) - first_time(fwd, lambda v, y: v[0] >= 0.1 * step), 1e-3),
        "forward_max_tilt_deg": max(fwd["tilt_deg"]),
        "forward_altitude_loss_m": max(0.0, -min(fwd["z"])),
        "climb_rise_time_90pct_s": first_time(climb, lambda v, y: v[2] >= 0.9) - 0.5,
        "yaw_rise_time_90pct_s": first_time(yaw, lambda v, y: y >= 81.0) - 0.5,
        "yaw_overshoot_deg": max(0.0, max(yaw["yaw_deg"]) - 90.0),
        "brake_stop_time_s": first_time(
            {"t": brake["t"], "vel": brake["vel"], "yaw_deg": brake["yaw_deg"]},
            lambda v, y: False,
        ),
        "brake_final_speed_mps": abs(brake["vel"][-1][0]),
    }
    stop = [t for t, v in zip(brake["t"], brake["vel"]) if t > 2.0 and abs(v[0]) < 0.25]
    metrics["brake_stop_time_s"] = (stop[0] - 2.0) if stop else math.inf

    criteria = {
        "hover_altitude_drift_m": 0.05,
        "forward_rise_time_90pct_s": 0.9 * step / settings.max_horizontal_accel_mps2 + 0.75,
        "forward_mean_accel_10_90_mps2": settings.max_horizontal_accel_mps2 * 1.05,
        "forward_overshoot_pct": 10.0,
        "forward_final_error_mps": 0.15,
        "forward_max_tilt_deg": settings.max_tilt_deg + 3.0,
        "forward_altitude_loss_m": 0.15,
        "climb_rise_time_90pct_s": 1.0,
        "yaw_rise_time_90pct_s": 2.0,
        "yaw_overshoot_deg": 8.0,
        "brake_stop_time_s": step / settings.max_horizontal_accel_mps2 + 1.0,
        "brake_final_speed_mps": 0.1,
    }
    failed = False
    for key, value in metrics.items():
        limit = criteria.get(key)
        status = "" if limit is None else ("ok" if value <= limit else "FAIL")
        failed |= status == "FAIL"
        print(f"{key:30s} {value:9.3f} {'' if limit is None else f'(<= {limit})':>12s} {status}")

    if args.plot is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        axes[0].plot(fwd["t"], fwd_vx, color="#1f6feb", label="v_x")
        axes[0].plot(fwd["t"], [step if t > 0.5 else 0.0 for t in fwd["t"]], "--", color="#888", label="command")
        axes[0].set_title(f"Forward velocity step ({step:g} m/s)")
        axes[0].set_xlabel("time [s]")
        axes[0].set_ylabel("m/s")
        axes[0].legend(frameon=False)
        axes[1].plot(fwd["t"], fwd["tilt_deg"], color="#d97706")
        axes[1].axhline(settings.max_tilt_deg, ls=":", color="#888")
        axes[1].set_title("Tilt during the step")
        axes[1].set_xlabel("time [s]")
        axes[1].set_ylabel("deg")
        axes[2].plot(yaw["t"], yaw["yaw_deg"], color="#16a34a")
        axes[2].plot(yaw["t"], [90.0 if t > 0.5 else 0.0 for t in yaw["t"]], "--", color="#888")
        axes[2].set_title("Heading step (90 deg)")
        axes[2].set_xlabel("time [s]")
        axes[2].set_ylabel("deg")
        for ax in axes:
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=160)
        print(f"wrote {args.plot}")

    print("flight controller check", "FAILED" if failed else "passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
