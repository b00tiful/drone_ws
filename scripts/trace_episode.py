#!/usr/bin/env python3
"""Trace one deterministic CWU episode: position, speed, heading and the closest lidar ray per step.

Debug tool for crash analysis (physics only, no rendering).

    ~/IsaacLab/isaaclab.sh -p scripts/trace_episode.py --checkpoint <pt> --layout_seed 204 --every 10
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import traceback
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT / "aerostrike_lab"))
sys.path.insert(0, str(WORKSPACE_ROOT / "scripts"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--layout_seed", type=int, default=204)
parser.add_argument("--scene_variant", default="racks", choices=("racks", "nvidia"))
parser.add_argument("--route_index", type=int, default=0, help="nvidia: route index")
parser.add_argument("--every", type=int, default=10)
parser.add_argument("--max_steps", type=int, default=1500)
parser.add_argument("--yaw_noise", type=float, default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
simulation_app = AppLauncher(args).app

import torch  # noqa: E402

from aerostrike_lab.control.flight_controller import yaw_from_quat  # noqa: E402
from aerostrike_lab.tasks.navigation.nav_env import AeroStrikeNavigationEnv  # noqa: E402
from aerostrike_lab.tasks.navigation.nav_env_cfg import AeroStrikeCwuNavigationEnvCfg  # noqa: E402
from export_policy import build_policy_module  # noqa: E402


def main() -> None:
    cfg = AeroStrikeCwuNavigationEnvCfg()
    cfg.scene.num_envs = 1
    cfg.routes_per_layout = 1
    if args.yaw_noise is not None:
        cfg.start_yaw_noise_rad = args.yaw_noise
    if args.scene_variant == "nvidia":
        cfg.warehouse_scene_variant = "nvidia"
        cfg.warehouse_scene_config_path = WORKSPACE_ROOT / "configs" / "scene_nvidia_warehouse.yaml"
    else:
        cfg.warehouse_layout_seeds = (args.layout_seed,)
    env = AeroStrikeNavigationEnv(cfg)
    if args.scene_variant == "nvidia":
        env._route_bank[0] = torch.roll(env._route_bank[0], -args.route_index, dims=0)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    policy = build_policy_module(torch, checkpoint, cfg.observation_space, cfg.action_space).to(env.device)
    obs, _ = env.reset()
    goal = env._desired_pos_w[0]
    origin = env.scene.env_origins[0]
    print(f"[trace] start {(env._robot.data.root_pos_w[0] - origin).tolist()} goal {(goal - origin).tolist()}")
    for k in range(args.max_steps):
        with torch.inference_mode():
            action = policy(obs["policy"])
        data = env._robot.data
        pos = data.root_pos_w[0] - origin
        rays = env._get_ray_distances_m()[0]
        idx = int(rays.argmin())
        ring, az = idx // 16, (idx % 16) * 22.5 - 180.0
        line = (f"[trace] t={k * env.step_dt:5.2f} pos=({pos[0]:6.2f},{pos[1]:6.2f},{pos[2]:4.2f}) "
                f"v={float(data.root_lin_vel_w[0].norm()):4.2f} yaw={math.degrees(float(yaw_from_quat(data.root_quat_w)[0])):6.1f} "
                f"goal_d={float((goal - data.root_pos_w[0]).norm()):5.2f} min_ray={float(rays.min()):4.2f}@ring{ring},az{az:+.1f} "
                f"act={[round(v, 2) for v in action[0].tolist()]}")
        obs, _, terminated, truncated, _ = env.step(action)
        if k % args.every == 0:
            print(line)
        if bool(terminated[0] | truncated[0]):
            diag = env.get_completed_episode_diagnostics(torch.tensor([0], device=env.device))
            print(line)
            print(f"[trace] END step {k} success={bool(diag['success'][0])} collision={bool(diag['collision'][0])}")
            break


if __name__ == "__main__":
    status = 0
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    os._exit(status)
