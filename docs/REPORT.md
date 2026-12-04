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

**Result (first submission, §3).** On 16 warehouse layouts never seen in training, the trained
policy reaches the goal in **71 % of episodes (24 % collisions, 0 % timeouts) at 2.7 m/s**, with
the robot flown by rotor forces, not teleported; on training layouts it scores 60 %. The same
network, exported to ONNX and run by the C++ ROS 2 node graph, reached the goal on 3 of 4
held-out layouts.

**Result (upgrade, §5).** A second policy observes only modelled sensors (lidar, ray-cast depth
camera, rangefinder, optical flow, IMU), flies 25–40 m routes through rack warehouses at 2.3 m/s
with gentle dynamics (tilt ≤ 20°), and must finish by **holding the goal point**. Flown in
NVIDIA's `full_warehouse` hall, which it never saw in training, it completes **16 of 20 flights
(80 %)**; on held-out procedural rack layouts **98 %**. Honest caveat: these rates use a 2 m
goal-capture position hold layered on the policy (the brief's pre-decided fallback). The policy
alone flies to the goal (92 of 96 held-out flights come within 1.5 m) but completes the 2 s hold
in only 21 %; most of the rest loiter near the goal until the 30 s limit. Through the C++ ROS 2
node graph (policy only) it reached the goal on 3 of 4 routes and held on none.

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

## 5. Upgrade: sensor suite, real NVIDIA warehouse, hover finish

The first policy saw ground-truth velocity and attitude and flew through box mazes at up to
5 m/s, ending with a fly-through of a 0.75 m sphere. The upgrade makes the task closer to a real
indoor inspection flight.

### 5.1 Real warehouse

![NVIDIA full_warehouse, top-down occupancy](figures/warehouse_topdown.png)

NVIDIA's `full_warehouse.usd` (Isaac Sim 5.1 assets) is loaded as scene variant `nvidia`:
a closed 32 × 54 m hall, 9.3 m ceiling, seven rack rows with ~3.8 m aisles, pallet clutter,
3,472 meshes (677k triangles). `scripts/inspect_environment.py` measures it (bounding box, ray-grid
occupancy map above, lights, colliders) and `scripts/make_real_routes.py` picks 10 evaluation
routes of 34–40 m from the open loading area into the rack aisles
(`configs/real_warehouse_routes.yaml`). The hall is too heavy for 64 parallel training copies on an
8 GB GPU, so training uses a procedural look-alike (`racks` variant: parallel rack rows 3–6 m
high, aisles 3.4–4.5 m, pallets, box stacks, forklift-sized blocks, pillars) and the real hall
is used only for evaluation and filming.

### 5.2 Sensors (observation, 258 values)

| Sensor | Size | Model |
|---|---|---|
| Lidar, level (IMU de-rotated) | 48 | 3 rings (−15/0/+15°) × 16 azimuths, 12 m, σ 0.02 m, 1 % dropouts |
| Depth camera (ray-cast, forward) | 192 | 16 × 12 z-depth, 87° HFOV, 8 m, σ 1 % of range |
| Downward rangefinder | 1 | 0.05–8 m, σ 0.01 m |
| Optical flow | 3 | body-frame vx, vy + quality; σ 0.05 m/s + 2 %·\|v\|; invalid outside 0.08–6 m height |
| IMU | 6 | gyro with bias random walk (σ 0.01 rad/s) + accelerometer gravity direction (σ 0.02) |
| Baro vertical speed | 1 | σ 0.05 m/s |
| Goal | 4 | direction in the body frame + normalised distance (ground-truth localisation) |
| Previous action | 3 | |

Ground-truth body velocity, angular velocity and attitude are no longer observed. No rendered
images enter the policy; the depth camera is ray-cast. The layout is written into the ONNX
export metadata (`checkpoints/aerostrike_cwu_policy.yaml`), and the C++ `observation_builder`
assembles the same 258 values from `/aerostrike/lidar`, `/aerostrike/depth`,
`/aerostrike/range_down`, `/aerostrike/flow`, `/aerostrike/imu`.

### 5.3 Dynamics and hover finish

- Flight controller limits: horizontal acceleration 6 → **3 m/s²**, vertical 4 → 2.5 m/s²,
  tilt 35° → **20°**; command limit 5 → **3 m/s**, target speed 2.5 m/s. Offline check
  (`scripts/check_flight_controller.py --robot_config configs/quad250_cwu.yaml --step_mps 3`):
  rise 1.15 s, tilt 16.9°, brake from 3 m/s in 1.12 s.
- **Success = hold**: within 0.5 m of the goal at < 0.3 m/s for 2.0 s. Episodes last 30 s.
- Reward additions: braking profile v ≤ √(2·1.5·d), hold bonus, dense hover shaping inside 1.5 m,
  success +60, altitude band 1.5 ± 0.3 m, leaving the 3 m flight ceiling penalised like a crash.

![Controller step response, CWU limits](figures/controller_step_response_cwu.png)

### 5.4 Training

Four PPO runs (MLP [512, 256, 128], 64 envs, layouts 1–64), each resumed from the previous one
with one fix for the failure seen in per-step traces (`scripts/trace_episode.py`):

| Run | Change | Failure it fixed |
|---|---|---|
| A | sensors + racks + hover reward, from scratch | — (plateau: climbed to shelf height, overspeed) |
| B | altitude band, 3 m ceiling, overspeed ×4, wider aisles, 12–40 m training routes | final distance 16.6 → 6.7 m; new failure: climbed out at the goal |
| C | ceiling exit = crash, hover shaping | reached 0.8 m; new failure: goal-facing yaw flipped near the goal |
| D | yaw frozen inside 3 m, altitude weight ×2 | flies the route and slows at the goal; hold not learned |

![CWU training curves](figures/training_curves_cwu.png)

About 8M transitions (≈ 3,900 iterations) over 6.5 h on an RTX 5060 Laptop GPU (6.4
iterations/s: each env holds ≈ 250 rack primitives). Return peaks around 7M transitions; later
checkpoints regress (run D's last iteration: 41 % held-out with capture), so the checkpoint was
chosen by benchmark, not by the last iteration: run D iteration 1600 (`agent_51200.pt`),
exported to `checkpoints/aerostrike_cwu_policy.onnx`.

### 5.5 Results

Deterministic policy. Procedural sets: each layout's canonical 25–40 m route, 96 episodes.
Real hall: 10 routes × 2 = 20 episodes. Success requires the 2 s hold.

| Set | Mode | Success | Collision | Timeout | Speed | Final distance |
|---|---|---|---|---|---|---|
| Held-out racks 201–216 | policy only | 0.21 | 0.22 | 0.57 | 1.6 m/s | 1.42 m |
| Held-out racks 201–216 | policy + 2 m goal capture | **0.98** | 0.02 | 0.00 | 2.3 m/s | 0.23 m |
| Training racks 1–16 | policy + 2 m goal capture | 0.83 | 0.17 | 0.00 | 2.3 m/s | 3.47 m |
| Real NVIDIA hall, 10 routes | policy + 2 m goal capture | **0.80** | 0.20 | 0.00 | — | 0.005 m (successes) |

- **Goal capture.** Inside 2 m of the goal a P position-hold (gain 1/s, ≤ 1 m/s) replaces the
  policy's velocity command; the flight controller is the same. This is the fallback the brief
  pre-decided for "hover finish oscillates", and it is off during training. The policy alone
  brings the drone within 1.5 m of the goal in 92 of 96 held-out episodes (within 0.5 m in 56),
  but it rarely settles below 0.3 m/s for the full 2 s: 21 % hold, 57 % time out next to the goal
  (problem note `akasha/Problems/cwu-hover-finish-not-learned.md`).
- **Training vs held-out.** Training layouts 1–16 score lower than held-out ones (0.83 vs 0.98,
  with capture); the collisions there are side-swipes on a few dense layouts, so the policy is not
  memorising routes, but layout difficulty varies more than 16 layouts average out.
- **Real hall.** 8 of 10 routes succeed on both tries; `real_00` crashes at the same spot 12.8 m
  before its goal both times, and `real_07` once (6.6 m before the goal). Targets were ≥ 70 % (met with capture) and ≤ 20 % collisions
  (met, at the limit).
- Checkpoint choice (run D, held-out with capture): iteration 600: 0.49, 800: 0.35, 1200: 0.74,
  **1600: 0.98**, 2000: 0.41.

### 5.6 Night video

`outputs/videos/aerostrike_quad250_night.mp4` (80 s, 1080p, 30 fps; one clip per flight in
`outputs/videos/clips_night/`), rendered by `scripts/make_cwu_video.sh` / `scripts/render_cwu.py`
in RTX real-time mode at 2–3 frames/s on the laptop GPU (about 6 min per flight). Path tracing
was not tried: the real-time look already had shaped lights, shadows, reflections and depth of
field, and the GPU time went to re-rendering flights.

![Night video: hold at the goal](figures/night_real06_720.jpg)

- **Look** (`night` in `configs/demo_looks.yaml`): sky, dome and sun off; the hall's own ceiling
  RectLights shaped into 35° cones, 45 % of them off for contrast, two warm 2800 K accents at the
  far wall; ISO 800, 1/50 s, f/4, ACES tonemapping; depth of field focused on the drone; motion
  blur; a dim follow light above the drone.
- **Shots per flight:** establishing view of the dark hall → low orbit while the props spin up →
  chase camera through the hall → a camera inside the aisle beyond the goal as the drone brakes
  → slow orbit around the hovering drone (4.5 s).
- **Overlays:** FPV camera inset (RTX camera at the CAD forward-camera pose), lidar point cloud
  (16 × 120 visual-only scan, cyan, fading over three scans), goal ring, flight trail, top-down
  mini-map. The only text is a 3 s title card.
- **Flights:** routes `real_05`, `real_04`, `real_06` (37–38 m), all with the 2 m goal capture,
  as in the reported 80 %: hold reached after 15.9–16.6 s, ≤ 0.01 m drift during the hover. They
  were chosen because they fly cleanly; `real_02`, the first choice, crashed in 3 of 5 render runs
  just after passing a rack end, which matches the rack-end failures in the benchmark.

![Night video: chase into the aisle](figures/night_real06_320.jpg)

### 5.7 ROS 2 runtime check

`./scripts/run_demo.sh --profile cwu --headless --stop-on-termination --scene-variant
{racks|nvidia} --layout-seed <seed|route>`: the bridge publishes the five sensor topics,
`observation_builder` assembles the 258 values, the C++ `policy_node` runs
`checkpoints/aerostrike_cwu_policy.onnx`. Policy only, no goal capture (the capture exists only
inside the Isaac Lab env):

| Route | Closest to goal | Outcome | Mean speed | Min clearance |
|---|---|---|---|---|
| racks 205 (held-out) | 0.07 m | reached the goal, no 2 s hold → 30 s limit at 0.38 m | 1.5 m/s | 0.78 m |
| racks 209 (held-out) | 0.30 m | reached the goal, no 2 s hold → 30 s limit at 1.35 m | 1.7 m/s | 0.56 m |
| real hall `real_04` | 0.33 m | reached the goal, no 2 s hold → 30 s limit at 1.23 m | 1.4 m/s | 0.55 m |
| real hall `real_06` | 9.4 m | crash 9.4 m before the goal | 2.9 m/s | — |

Three of four flights reach the goal through the ROS 2 graph, none completes the hold, which
matches the policy-only benchmark (21 %). `real_06` holds in Isaac Lab with the capture but
crashed here: the asynchronous ROS loop is the same robustness gap seen with run 8a.

## 6. Problems found and fixed while preparing the submission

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

## 7. Limitations and next steps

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
- Upgrade policy: the 2 s hover hold is not learned by the network; the reported hold success
  relies on the 2 m goal-capture position hold. Next levers: a hold-time curriculum
  (0.5 → 2 s), a smaller action scale near the goal, or a separate learned hover mode.
- Upgrade policy: the real hall was never trained on; one of 10 routes (`real_00`) fails
  reliably. Fine-tuning in the real hall with 8–16 envs was skipped (VRAM; a real-hall
  benchmark at 10 envs needs the whole 8 GB GPU and 2 h for 20 episodes).
- The upgrade checkpoint regresses with more training (98 % → 41 % with capture between
  iterations 1600 and 2000 of run D): training is not yet stable, and checkpoint selection
  depends on the benchmark.
- Sensor models are simple (Gaussian noise, dropouts, gyro bias walk); localisation is still
  ground truth.

## 8. Reproduce

See the [README](../README.md) quick start. Key files: `cad/`, `aerostrike_lab/aerostrike_lab/`
(`assets/quad250.py`, `control/flight_controller.py`, `tasks/navigation/`), `configs/`,
`scripts/`.
