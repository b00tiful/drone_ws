# AeroStrike — RL drone navigation in Isaac Sim

AeroStrike is an autonomous indoor drone: a quadrotor **designed parametrically for Fusion 360**,
**imported into Isaac Sim 5.1** through URDF, and flown through a procedurally generated
industrial warehouse by a **reinforcement-learning policy (PPO, Isaac Lab)** that maps a 27-ray
range scan, its own velocity and the goal direction to velocity commands. Underneath the policy,
a physics flight controller turns those commands into four rotor thrusts. The trained policy is
exported to ONNX and also runs as a ROS 2 (C++) node graph against the simulator.

Submission report: [`docs/REPORT.md`](docs/REPORT.md).

| Assignment step | Where |
|---|---|
| 1. Design a robot in Fusion 360 | [`cad/`](cad/README.md): Fusion API script + shared parametric design → F3D/STEP/STL |
| 2. Import into Isaac Sim and simulate | `cad/build_robot.py` → URDF → Isaac URDF importer (`aerostrike_lab/assets/quad250.py`); physics flight controller (`aerostrike_lab/control/`) |
| 3. RL task, trained model simulated in Isaac Sim | `AeroStrike-Quad250-Navigation-Direct-v0` (`aerostrike_lab/tasks/navigation/`), `scripts/train.py`, `scripts/benchmark_quad250.sh`, `scripts/render_demo.py`, ROS 2 runtime |

**Result:** on 16 held-out warehouse layouts never seen in training the policy reaches the goal in
71 % of flights (24 % collisions) at 2.7 m/s; through the C++ ROS 2 node graph it reached the goal
on 3 of 4 held-out layouts. Videos: `outputs/videos/aerostrike_quad250_{dark,bright}.mp4`
(rendered by `scripts/make_demo_videos.sh`; `outputs/` is git-ignored). Details in the report.

**Upgrade (CWU):** a second policy observes only modelled sensors (3 × 16 lidar, 16 × 12 ray-cast
depth, rangefinder, optical flow, IMU), flies 25–40 m routes at 2.3 m/s with tilt ≤ 20° and must
stop and hold the goal point. In NVIDIA's `full_warehouse` hall, never seen in training, it
completes 16 of 20 flights (80 %); on held-out procedural rack layouts 98 %. The final hold uses a
2 m goal-capture position hold on top of the policy; the policy alone reaches the goal area but
completes the 2 s hold in only 21 % of held-out flights (report §5). Task `AeroStrike-Quad250-CWU-Navigation-Direct-v0`, policy
`checkpoints/aerostrike_cwu_policy.onnx`, night video `outputs/videos/aerostrike_quad250_night.mp4`
(`scripts/make_cwu_video.sh`).

## Stack

Isaac Sim 5.1 · Isaac Lab 2.3 (DirectRLEnv) · skrl 2.0 PPO · ROS 2 Humble (C++ nodes, ONNX Runtime) ·
Python 3.11 · RTX 5060 Laptop GPU.

## Layout

```text
drone_ws/
├── cad/                 # robot design: Fusion 360 script, parametric design, URDF builder, generated URDF
├── aerostrike_lab/      # Isaac Lab extension: robot assets, flight controller, warehouse scene, RL task
├── aerostrike_pkg/      # ROS 2 C++ package: observation_builder, policy_node, command_adapter, goal_publisher, metrics_logger
├── configs/             # all tunables (task, robot/controller, PPO, scenes, render looks)
├── scripts/             # train / benchmark / export / render / demo / checks
├── docs/                # submission report and figures
├── checkpoints/         # exported ONNX policies (git-ignored)
└── akasha/              # project knowledge base (Obsidian-compatible, git-ignored)
```

## Quick start

```bash
source setup_env.sh
ISAACLAB=~/IsaacLab/isaaclab.sh

# 1. Robot: build the URDF (from the parametric design or a Fusion export) and check it in Isaac Sim
$ISAACLAB -p cad/build_robot.py                       # [--fusion-export <folder written by Fusion>]
$ISAACLAB -p scripts/check_flight_controller.py      # offline controller step-response gates
$ISAACLAB -p scripts/check_quad250_env.py --headless # import, mass, hover, forward flight

# 2. Train and evaluate (training layouts 1-64 with random routes, held-out layouts 201-216)
$ISAACLAB -p scripts/train.py --task AeroStrike-Quad250-Navigation-Direct-v0 --headless
scripts/benchmark_quad250.sh logs/skrl/aerostrike_quad250/<run>/checkpoints/best_agent.pt

# 3. Export for ROS 2 and fly the full ROS loop (viewport, dark or bright look)
$ISAACLAB -p scripts/export_policy.py --checkpoint <best_agent.pt> \
    --output checkpoints/aerostrike_quad250_policy.onnx \
    --navigation-config configs/navigation_quad250.yaml --quadrotor-config configs/quad250.yaml
./scripts/run_demo.sh --build --profile quad250 --layout-seed 201 --look bright

# 4. Render the submission videos (offscreen, mp4)
scripts/make_demo_videos.sh                           # outputs/videos/aerostrike_quad250_{dark,bright}.mp4

# 5. Upgrade (CWU): sensors, rack warehouses, hover finish, real NVIDIA hall, night video
$ISAACLAB -p scripts/train.py --task AeroStrike-Quad250-CWU-Navigation-Direct-v0 --headless
scripts/benchmark_cwu.sh <checkpoint.pt> heldout real -- env.goal_capture_radius_m=2.0
scripts/make_cwu_video.sh --checkpoint <checkpoint.pt> --goal-capture 2.0 --routes "real_05 real_04 real_06"
./scripts/run_demo.sh --profile cwu --headless --stop-on-termination
```

The earlier Crazyflie demos (`--profile v1`, `--profile v2`) remain available for comparison.
