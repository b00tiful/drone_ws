#!/usr/bin/env python3
"""Isaac Sim smoke test for the Quad-250 navigation task (URDF import + physics flight controller).

Checks, on a few envs with fixed actions:
  * the imported articulation has the CAD mass and the expected links;
  * zero command holds hover (altitude drift, no crash/contact);
  * a forward command reaches the commanded speed in the heading frame;
  * observation shape and ray count match the V1 contract.
Exit status 1 on any failed check.

    ~/IsaacLab/isaaclab.sh -p scripts/check_quad250_env.py --headless
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT / "aerostrike_lab"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

from aerostrike_lab.control.flight_controller import yaw_from_quat  # noqa: E402
from aerostrike_lab.tasks.navigation.nav_env import AeroStrikeNavigationEnv  # noqa: E402
from aerostrike_lab.tasks.navigation.nav_env_cfg import AeroStrikeQuad250NavigationEnvCfg  # noqa: E402


def main() -> int:
    cfg = AeroStrikeQuad250NavigationEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.start_yaw_noise_rad = 0.0
    cfg.episode_length_s = 30.0
    env = AeroStrikeNavigationEnv(cfg)
    summary = json.loads((WORKSPACE_ROOT / "cad/aerostrike_quad250/robot_summary.json").read_text())
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"[check] {'ok  ' if ok else 'FAIL'} {name}: {detail}")
        if not ok:
            failures.append(name)

    obs, _ = env.reset()
    robot = env._robot
    mass = float(robot.root_physx_view.get_masses()[0].sum())
    check("mass", abs(mass - summary["total_mass_kg"]) < 0.01, f"{mass:.4f} kg vs CAD {summary['total_mass_kg']:.4f}")
    check("bodies", set(robot.body_names) >= {"body", "prop_fl", "prop_fr", "prop_rr", "prop_rl"}, str(robot.body_names))
    obs_dim, rays = cfg.observation_space, cfg.ray_sensor_settings.ray_count
    check("observation", tuple(obs["policy"].shape) == (args_cli.num_envs, obs_dim), str(tuple(obs["policy"].shape)))
    check("rays", env._ray_caster.num_rays == rays, f"{env._ray_caster.num_rays} (expected {rays})")

    start_z = robot.data.root_pos_w[:, 2].clone()
    zero = torch.zeros(args_cli.num_envs, 3, device=env.device)
    done_any = torch.zeros(args_cli.num_envs, dtype=torch.bool, device=env.device)
    for step in range(100):  # 2 s hover
        contact = None
        if env._contact_sensor is not None:
            contact = torch.linalg.norm(env._contact_sensor.data.net_forces_w_history, dim=-1).amax(dim=1)
        _, _, terminated, truncated, _ = env.step(zero)
        done = terminated | truncated
        if done.any():
            ids = done.nonzero().flatten()
            diag = env.get_completed_episode_diagnostics(ids)
            print(f"[check] step {step} terminated envs {ids.tolist()} layout {diag['layout_seed'].tolist()} "
                  f"min_ray {diag['min_ray_distance_m'].tolist()} collision {diag['collision'].tolist()} "
                  f"contact_before {None if contact is None else contact[ids].tolist()}")
        done_any |= done
    drift = (robot.data.root_pos_w[:, 2] - start_z).abs().max().item()
    speed = torch.linalg.norm(robot.data.root_lin_vel_w, dim=1).max().item()
    check("hover_drift", drift < 0.05 and speed < 0.1, f"max |dz| {drift:.3f} m, max speed {speed:.3f} m/s")
    check("hover_no_termination", not bool(done_any.any()), f"terminated envs {int(done_any.sum())}")

    forward = torch.zeros(args_cli.num_envs, 3, device=env.device)
    forward[:, 0] = 0.6  # 3 m/s at the 5 m/s action limit
    flying = torch.ones(args_cli.num_envs, dtype=torch.bool, device=env.device)
    for step in range(60):  # 1.2 s: long enough to settle
        _, _, terminated, truncated, _ = env.step(forward)
        flying &= ~(terminated | truncated)  # an env that hits an obstacle on its route resets
    yaw = yaw_from_quat(robot.data.root_quat_w)
    heading = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=1)
    forward_speed = (robot.data.root_lin_vel_w[:, :2] * heading).sum(dim=1)
    tilt = torch.rad2deg(torch.acos(-robot.data.projected_gravity_b[:, 2].clamp(-1, 1)))
    print(f"[check] forward speed per env {forward_speed.tolist()}  tilt {tilt.tolist()}")
    ok = bool(flying.any()) and bool((forward_speed[flying] - 3.0).abs().max() < 0.4)
    check("forward_speed", ok, f"{forward_speed[flying].mean().item():.2f} m/s over {int(flying.sum())} envs still flying")

    env.close()
    print("quad250 env check", "FAILED: " + ", ".join(failures) if failures else "passed")
    return 1 if failures else 0


if __name__ == "__main__":
    status = 1
    try:
        status = main()
    finally:
        simulation_app.close()
    sys.exit(status)
