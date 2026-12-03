# AeroStrike Quad-250 — robot design (Fusion 360 → URDF → Isaac Sim)

```text
cad/
├── fusion/AeroStrikeQuad250/        # Fusion 360 script folder (add it under Scripts and Add-Ins)
│   ├── AeroStrikeQuad250.py         #   builds the design, exports F3D + STEP + per-body STL
│   ├── AeroStrikeQuad250.manifest
│   └── quad250_design.py            #   single source of truth: parameters, parts, bill of materials
├── build_robot.py                   # URDF + meshes + robot_summary.json for Isaac Sim
└── aerostrike_quad250/              # generated (committed so the sim runs without Fusion)
    ├── urdf/aerostrike_quad250.urdf
    ├── meshes/*.stl                 #   one mesh per (link, material)
    └── robot_summary.json           #   mass, CoM, inertia, rotor layout, sensor origin
```

## The robot

A 250 mm (5-inch class) indoor inspection quadrotor: carbon X-frame, four 2306-size motors with
5-inch tri-blade propellers inside 30 mm ducted guards, a 4S 1500 mAh battery slung under the
frame, a 360° range sensor on top (the RL policy's 24-ray input) and a forward camera.
Take-off mass 678.6 g from a component bill of materials; thrust-to-weight ≈ 3.9 (6.5 N per rotor).
Navigation LEDs: red front-left, green front-right, white rear.

## Workflow

1. **Design in Fusion 360.** Utilities → Scripts and Add-Ins → `+` → select
   `cad/fusion/AeroStrikeQuad250` → Run. The script creates one component per link
   (`body`, `prop_fl`, `prop_fr`, `prop_rr`, `prop_rl`), 67 named bodies with appearances, and
   asks for an export folder. It writes `AeroStrikeQuad250.f3d` (native design), `.step`,
   `stl/<body>.stl` and `manifest.json`. Change a parameter in `quad250_design.py` (e.g.
   `wheelbase_m`, `prop_diameter_m`) and rerun to get a new design.
2. **Build the URDF** on the Isaac workstation from the Fusion export:
   `~/IsaacLab/isaaclab.sh -p cad/build_robot.py --fusion-export <export folder>`.
   Without `--fusion-export` the same geometry is generated directly from `quad250_design.py`
   (stand-in used until the Fusion export is available; both paths give an identical URDF).
3. **Import into Isaac Sim.** `aerostrike_lab/assets/quad250.py` spawns the URDF through Isaac
   Lab's URDF importer (`UrdfFileCfg`, cached USD in `assets/robots/`). Check it with
   `~/IsaacLab/isaaclab.sh -p scripts/check_quad250_env.py --headless`.

Mass and inertia come from the bill of materials placed at the CAD poses (parallel-axis sum),
not from Fusion's material densities, so a frame printed in a different material or a different
battery only needs a `BOM_KG` change.
