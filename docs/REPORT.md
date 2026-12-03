# AeroStrike: a Fusion 360 drone that learns to fly through a warehouse in Isaac Sim

Course assignment:
1. design a simple robot in Fusion 360;
2. import it into Isaac Sim and simulate it;
3. design an RL task (path planning or control) and simulate it in Isaac Sim with a trained RL model.

AeroStrike answers all three with one robot: the **AeroStrike Quad-250**, a 250 mm indoor
inspection quadrotor designed parametrically for Fusion 360, imported into Isaac Sim 5.1 through
URDF and flown by a physics flight controller. A **PPO policy** trained in Isaac Lab plans its
path through procedurally generated warehouses from a 27-ray range scan, and the same network
runs as a ROS 2 node graph against the simulator.

**Result.** On 16 warehouse layouts never seen in training, the trained policy reaches the goal
in **71 % of episodes (24 % collisions, 0 % timeouts) at 2.7 m/s**, with the robot flown
by rotor forces, not teleported; on training layouts it scores 60 %. The same network, exported
to ONNX and run by the C++ ROS 2 node graph, reached the goal on 3 of 4 held-out layouts.

---

## 1. Robot design (Fusion 360)

![Quad-250](figures/robot_hero.png)

| Item | Value |
|---|---|
| Configuration | X-quad, 250 mm motor-to-motor wheelbase (5-inch class) |
| Propulsion | 4 × 2306-size motors, 5-inch tri-blade props in 30 mm ducted guards, max 6.5 N per rotor |
| Mass | 678.6 g take-off (bill of materials, 67 parts) — thrust-to-weight ≈ 3.9 |
| Inertia (body, about CoM) | Ixx 2.27e-3, Iyy 2.43e-3, Izz 3.85e-3 kg·m² |
| Sensors | 360° scanning range sensor on top (policy input), forward camera |
| Extras | Battery slung under the frame (low CoM), landing legs, red/green/white navigation lights |

**Design method.** The geometry lives in one pure-Python module,
`cad/fusion/AeroStrikeQuad250/quad250_design.py`: high-level parameters (wheelbase, prop
diameter, duct clearance, stack height …) generate 67 parts, each with a pose, a material and a
bill-of-materials mass. The Fusion 360 API script `AeroStrikeQuad250.py` (in the same folder)
reads that module, creates one Fusion component per link (`body`, `prop_fl`, `prop_fr`,
`prop_rr`, `prop_rl`), builds every part with sketches + extrudes + move features, assigns
appearances and exports the native `.f3d`, a `.step` assembly and one STL per body. Changing a
parameter and re-running the script regenerates the whole drone; the clearances (prop tip to
duct 8.5 mm, duct to top plate 3 mm, duct to duct 27 mm) were checked against the parameters.

**Honest note on tooling.** The development machine runs Linux, where Fusion 360 is not
available. The script was therefore validated against a mocked Fusion API (all 67 bodies
created and exported, rotation convention identical to URDF), and the workstation path builds
the *same* geometry from the same module as a stand-in. A simulated Fusion export (per-body STL
in millimetres) rebuilt into a byte-identical URDF, so swapping in the real Fusion export is a
one-command change: `isaaclab.sh -p cad/build_robot.py --fusion-export <folder>`.

## 2. Import into Isaac Sim and simulation

```
quad250_design.py ──► Fusion 360 script ──► F3D / STEP / per-body STL
        │                                            │
        └──────────► cad/build_robot.py ◄────────────┘   (stand-in or --fusion-export)
                          │  URDF: 5 links, 4 continuous prop joints,
                          │  visual meshes per material, collision primitives,
                          │  mass/CoM/inertia from the bill of materials
                          ▼
           Isaac Lab UrdfFileCfg (URDF importer → cached USD) → Articulation
```

- `cad/build_robot.py` merges parts per (link, material) into STL meshes, computes each link's
  mass, centre of mass and inertia tensor by the parallel-axis theorem, adds collision proxies
  (centre-stack box + four duct cylinders) and writes `robot_summary.json` (rotor layout, spin
  directions, sensor origin) for the controller.
- `aerostrike_lab/assets/quad250.py` spawns it with Isaac Lab's URDF importer (free base,
  velocity-driven prop joints for visual spin, contact reporting enabled).
- `scripts/check_quad250_env.py` verifies in Isaac Sim that the simulated mass equals the CAD
  mass (0.6786 kg), all links exist, the 27-ray sensor and 44-value observation match the
  contract, hover holds altitude to < 1 mm and a 3 m/s command is reached (2.96 m/s).

### Flight controller (physics, not teleport)

Earlier versions of this project wrote the commanded velocity directly into the simulator. For
the submission the drone is flown physically: the policy still outputs a body velocity command
`(vx, vy, vz)`, and an onboard controller running at the 200 Hz physics rate turns it into four
rotor thrusts, exactly like a PX4/Betaflight velocity mode underneath a planner:

1. velocity P-loop with drag feed-forward, limited to 6 m/s² horizontal / 4 m/s² vertical;
2. tilt-limited (35°) thrust vector → geometric SO(3) attitude controller (Lee et al., 2010)
   with the heading toward the goal;
3. X-quad mixer → per-rotor thrust clipped to 0–6.5 N → first-order motor lag (30 ms);
4. forces applied at each prop link, rotor yaw-reaction torque and quadratic drag on the body.

![Controller step response](figures/controller_step_response.png)

Offline rigid-body check (`scripts/check_flight_controller.py`): 5 m/s step rise time 1.04 s
with no overshoot, 31.6° peak tilt, 14 mm altitude loss; 90° heading step in 1.05 s; stop from
5 m/s in 1.1 s.

## 3. Reinforcement-learning task

**Task.** Fly from a start point to a goal 10–23 m away inside a 20 × 20 m warehouse with 10–18
procedurally placed boxes and pillars (1–4 m tall), without touching anything.
Isaac Lab DirectRLEnv `AeroStrike-Quad250-Navigation-Direct-v0`, 15 s episodes, 50 Hz policy.

| | |
|---|---|
| Observation (44) | 27 range readings (3 channels × 9 directions incl. straight ahead, ±150° azimuth, ±15° elevation, 10 m, attitude-compensated), body linear and angular velocity, gravity direction in the body frame, goal direction and distance, previous action, altitude |
| Action (3) | desired body velocity: ±5 m/s horizontal, ±1 m/s vertical → flight controller |
| Success | within 0.75 m of the goal |
| Crash | any range reading < 0.35 m **or** physical contact > 1 N (contact sensor) |

| Reward term | Weight | Meaning |
|---|---|---|
| progress | +8.0 | per-step reduction of the distance to the goal |
| forward velocity | +0.5 /s | speed toward the goal (target 3 m/s) |
| success | +20 | goal reached |
| collision | −40 | crash |
| proximity | −4.0 /s | squared closeness inside 1.5 m of an obstacle |
| instability, smoothness, vertical speed, time | −0.05, −0.02, −1.0, −0.01 /s | tilt/rotation, action jerk, climbing, idling |

**Generalisation protocol.** Training uses 64 parallel drones, each in its own layout (seeds
1–64), and every episode draws a new collision-free start/goal pair inside that layout (32 routes
per layout, ≥ 1.5 m from every obstacle surface). Evaluation flies each layout's fixed canonical
route with the deterministic policy, on training layouts 1–16 and on **16 held-out layouts
201–216 never seen in training**.

**Training.** skrl PPO, shared-trunk MLP [256, 128, 64] ELU, 32-step rollouts, 5 epochs × 8
minibatches, KL-adaptive learning rate (3e-4), entropy 0.005, running observation normalisation.

### Results

Deterministic policy, each layout's canonical route, 96 episodes per set (`scripts/benchmark_quad250.sh`):

| Run | What changed | Train 1–16 success | Held-out 201–216 success | Held-out collisions | Speed |
|---|---|---|---|---|---|
| 1 | V1 reward, body-fixed scan, fixed routes | 0.45 | 0.29 | 0.71 | — |
| 6 | 64 layouts × random routes, scan directions world-fixed (bug) | 0.09 | 0.00 | 0.49 | 0.65 m/s |
| **8a** | **corrected level scan** (`LevelScanRayCaster`) | **0.60** | **0.71** | **0.24** | **2.7 m/s** |
| 8b | 8a + success bonus 60, overspeed penalty | 0.58 | 0.45 | 0.54 | 3.1 m/s |
| 9 | 8a continued to 14.7M transitions | 0.66 | 0.60 | 0.40 | 2.7 m/s |
| legacy | original Crazyflie policy (kinematic), its own 4 layouts | 1.00 | 0.06 | 0.94 | 6.0 m/s |

![Training curves](figures/training_curves.png)

Run 8a (7.4M transitions, about 2 hours on an RTX 5060 Laptop GPU) is the submitted policy.
Held-out success is at least as high as training-layout success, so the policy reads the scan
rather than memorising routes; the legacy policy shows what memorisation looks like (1.00 vs
0.06). Per held-out layout, 9 of 16 are flown without a single failure; the failures cluster on
4 dense layouts (203, 210, 211, 214), mostly side-swipes of box corners at 2–3 m/s. The
stretch target (≥ 90 % held-out) is not reached.

## 4. Simulation with the trained model

- **Videos** (`scripts/render_demo.py`, `scripts/make_demo_videos.sh`): offscreen RTX renders of
  held-out layouts. Each clip: establishing shot of the layout → orbit around the hovering
  drone while the props spin up → chase camera during autonomous flight → orbit at the goal.
  - *Dark / cinematic*: dim warehouse with practical lights, glowing navigation LEDs and goal
    beacon, motion blur.
  - *Bright / presentation*: evenly lit warehouse, orange flight trail, blue markers on every
    lidar hit, telemetry panel (speed, distance to goal, clearance, altitude, tilt).
- **ROS 2 runtime** (`./scripts/run_demo.sh --profile quad250 --look bright`): the exported ONNX
  policy runs in the C++ `policy_node`; `observation_builder` assembles the 44 values from
  `/aerostrike/odom`, `/aerostrike/ray_distances` and `/aerostrike/goal`; `command_adapter`
  publishes `/aerostrike/body_velocity_cmd`; the Isaac bridge applies it through the same flight
  controller and `metrics_logger` records success, speed and clearance.

### ROS 2 runtime check

`./scripts/run_demo.sh --profile quad250 --layout-seed <seed> --headless --stop-on-termination`
(ONNX Runtime in the C++ `policy_node`, observations assembled by `observation_builder`, commands
applied by the Isaac bridge through the flight controller):

| Held-out layout | Outcome | Time | Mean speed | Min clearance |
|---|---|---|---|---|
| 205 | goal reached | 6.4 s | 3.5 m/s | 1.02 m |
| 215 | goal reached | 6.8 s | 3.3 m/s | 1.01 m |
| 209 | goal reached | 10.7 s | 2.8 m/s | 0.51 m |
| 202 | left the altitude bounds 2 m before the goal | 9.6 s | 3.1 m/s | 0.54 m |

Layout 202 succeeds 10/10 inside Isaac Lab; the asynchronous ROS loop (topic latency, separate
publish rates) costs some robustness that a latency-randomised training run would recover.

The videos film held-out layouts 205, 202 and 215, chosen because the policy flies them cleanly;
the table above is the honest overall rate.

## 5. Problems found and fixed while preparing the submission

| Problem | Effect | Fix |
|---|---|---|
| Per-env warehouses were spawned under `/World/envs/env_i` before cloning; clones inherit env_0 | Every env contained its own layout **plus env_0's extra obstacles**, and PhysX built colliders only for env_0 | Spawn warehouses after cloning under `/World/Warehouses/env_i` at each env origin |
| Range scan rigidly attached to the airframe | With real attitude dynamics a 30° pitch aims the horizontal rays at the floor: phantom obstacles while accelerating | Attitude-compensated (level) scan, as real drones de-rotate lidar with the IMU |
| Isaac Lab's `ray_alignment="yaw"` used for that level scan | It yaws only the ray origins; the directions stay fixed to the world (it is meant for height scanners), so the "front" ray pointed along world +x whatever the heading | `LevelScanRayCaster` also yaws the directions; checked against an analytic ray march (median error 0.025 m) |
| No ray straight ahead (8 azimuths from −150° to +150°) | A 37.5° blind wedge in the flight direction | 9 azimuths including 0° (27 rays) |
| One fixed route per training layout | The policy can memorise lines; the legacy policy scored 100 % on its training layouts and 6 % on held-out ones | Random start/goal per episode, 64 layouts |
| Kinematic "teleport" control | Robot mass/inertia irrelevant; unrealistic motion | Physics flight controller (above) |
| No held-out evaluation | Earlier results only on training layouts | Train/held-out split, `benchmark.py --layout_seeds` |
| Ray distances measured from the body origin | 5.5 cm bias for a top-mounted sensor | Distances from the sensor origin |

## 6. Limitations and next steps

- The Fusion 360 script still has to be run once inside Fusion (unavailable on this Linux host);
  the URDF it produces is identical by construction.
- Ground-truth pose; no sensor noise or wind. Domain randomisation (mass ±10 %, motor lag, ray
  noise, gusts) is the next step before any hardware transfer.
- 27 rays are sparse (37.5° azimuth spacing); thin pillars can fall between rays at long range.
- 71 % held-out success is a working policy, not a safe one: one flight in four still ends in a
  collision on dense layouts. Longer training did not help (run 9); the next levers are a denser
  scan, a stopping-distance-aware proximity penalty and curriculum on layout density.
- The ROS loop is asynchronous while training is lock-step; training with randomised
  observation latency should close the gap seen on layout 202.

## 7. Reproduce

See the [README](../README.md) quick start. Key files: `cad/`, `aerostrike_lab/aerostrike_lab/`
(`assets/quad250.py`, `control/flight_controller.py`, `tasks/navigation/`), `configs/`,
`scripts/`.
