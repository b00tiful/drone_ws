#!/usr/bin/env python3
"""Isaac Sim smoke test for the CWU task (sensor suite, rack warehouse, hover finish).

Checks on a few envs:
  * observation size 258 and sensor groups in physical units;
  * downward rangefinder ~ body height while hovering over the floor;
  * forward depth pixels ~ forward lidar ray (same obstacle ahead, within noise and geometry);
  * optical flow is valid at hover height and near zero at rest;
  * hover finish: with the goal placed at the hovering drone and zero command, success fires after
    hold_time_s (not before);
  * policy-step wall time at the requested env count.
Exit status 1 on any failed check.

    ~/IsaacLab/isaaclab.sh -p scripts/check_cwu_env.py --headless --num_envs 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT / "aerostrike_lab"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--timing_steps", type=int, default=100)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

from aerostrike_lab.tasks.navigation.nav_env import AeroStrikeNavigationEnv  # noqa: E402
from aerostrike_lab.tasks.navigation.nav_env_cfg import AeroStrikeCwuNavigationEnvCfg  # noqa: E402


def main() -> int:
    cfg = AeroStrikeCwuNavigationEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    cfg.warehouse_layout_seeds = tuple(range(1, args_cli.num_envs + 1))
    cfg.start_yaw_noise_rad = 0.0
    t0 = time.time()
    env = AeroStrikeNavigationEnv(cfg)
    print(f"[check] env built in {time.time() - t0:.1f} s")
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"[check] {'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)
        if not ok:
            failures.append(name)

    obs, _ = env.reset()
    n = args_cli.num_envs
    check("observation", tuple(obs["policy"].shape) == (n, cfg.observation_space), str(tuple(obs["policy"].shape)))
    check("finite", bool(torch.isfinite(obs["policy"]).all()), "all observation values finite")
    zero = torch.zeros(n, 3, device=env.device)
    # climb to ~1.5 m, then hover
    climb = zero.clone()
    climb[:, 2] = 1.0
    for _ in range(50):
        env.step(climb)
    for _ in range(100):
        env.step(zero)
    r = env.get_sensor_readings()
    height = env._robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    rng = r["range"][:, 0]
    check("rangefinder", bool((rng - height).abs().max() < 0.12), f"range {rng.tolist()} vs height {height.tolist()}")
    lidar = r["lidar"]
    level = lidar[:, 16:32]
    check("lidar groups", lidar.shape[1] == 48, f"shape {tuple(lidar.shape)}; level ring min {level.min(1).values.tolist()}")
    s = env._sensor_settings
    depth = r["depth"].reshape(n, s.depth_height, s.depth_width)
    center = depth[:, s.depth_height // 2 - 1 : s.depth_height // 2 + 1, s.depth_width // 2 - 1 : s.depth_width // 2 + 1].mean(dim=(1, 2))
    ahead = level[:, 8]  # azimuth 0 deg
    close = (ahead < s.depth_max_range_m - 0.5)
    err = torch.where(close, (center - ahead).abs(), torch.zeros_like(ahead))
    check("depth vs lidar", bool(err.max() < 0.6), f"depth centre {center.tolist()} vs lidar ahead {ahead.tolist()}")
    check("depth image", bool((r["depth"] > 0).float().mean() > 0.3), f"valid pixels {float((r['depth'] > 0).float().mean()):.2f}")
    flow = r["flow"]
    check("flow", bool((flow[:, 2] == 1.0).all() and flow[:, :2].abs().max() < 0.4), f"flow {flow.tolist()}")
    imu = r["imu"]
    check("imu gravity", bool((imu[:, 5] < -0.95).all()), f"gravity z {imu[:, 5].tolist()}")
    print(f"[check] crashed so far: collision={env._collision.tolist()}")

    # Hover finish: goal at the drone; success must fire after hold_time_s, not before.
    env._desired_pos_w[:] = env._robot.data.root_pos_w
    env._hold_steps[:] = 0
    need = env._hold_steps_required
    fired_at = torch.full((n,), -1, dtype=torch.long, device=env.device)
    for k in range(need + 20):
        env._desired_pos_w[:] = torch.where(fired_at.unsqueeze(1) < 0, env._desired_pos_w, env._desired_pos_w)
        _, _, terminated, _, extras = env.step(zero)
        newly = terminated & (fired_at < 0)
        fired_at[newly] = k + 1
        if bool((fired_at >= 0).all()):
            break
    check("hold success", bool(((fired_at >= need) & (fired_at <= need + 2)).all()), f"fired at steps {fired_at.tolist()} (need {need})")

    # Timing
    actions = torch.zeros(n, 3, device=env.device)
    actions[:, 0] = 0.5
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(args_cli.timing_steps):
        env.step(actions)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / args_cli.timing_steps
    print(f"[check] policy step {dt * 1000:.1f} ms at {n} envs ({n / dt:.0f} env-steps/s)")
    print(f"[check] {'PASS' if not failures else 'FAIL ' + ', '.join(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    status = 1
    try:
        status = main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    sys.stdout.flush()
    os._exit(status)
