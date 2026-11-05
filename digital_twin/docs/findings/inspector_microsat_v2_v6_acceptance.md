# Inspector Microsat V2 V6 Acceptance

This is our G1-08 acceptance record for the published inspector: VERITAS H design revision v6 as amended in place to candidate 10 (D-apmc5-288), the bytes at `/data/shared/assets/digital_twin/inspector_microsat/versions/v2`. It judges each acceptance item of the card against a sealed run of record. Every number below is read from the file named beside it.

## Contents

- [1. Answer](#1-answer)
- [2. Package Judged](#2-package-judged)
- [3. Acceptance Items](#3-acceptance-items)
- [4. What The Record Does Not Claim](#4-what-the-record-does-not-claim)
- [5. Evidence](#5-evidence)

## 1. Answer

- **G1-08 is accepted on all five items.** Group 3's receiving load in the Isaac Sim 6.1 container composes the stage with no errors. No sensor mount is enclosed by the vehicle, and no boresight or field-of-view ray of any mount hits it. All 28 thrusters push against their exhaust, with torque taken about the centre of mass. The inertia is symmetric, positive definite and satisfies the triangle inequality. The zero-gravity, constant-force and constant-torque fixtures match their analytic answers within the 1 percent bar and converge as the step halves.
- **The mount item is new evidence.** The candidate 10 acceptance notebook lists the camera mounts in its frame graph but does not test their clearance. We measured it on the published stage in its own run (section 3.2).

## 2. Package Judged

- **Published version:** `inspector_microsat/versions/v2`, 667 files, `PUBLICATION_MANIFEST.csv` sha256 `c1af4d069c0c2d4b`, amended 2026-10-02 by D-apmc5-288.
- **Stage:** `inspector_microsat_v2.usd`, sha256 `2f63bb69e9151cd5`, the same digest the receiving load and the mount check opened.
- **Sheet:** `inspector_spec.yaml`, sha256 `efebf5ab09cc0862`; frame graph `frame_graph.json`, byte-identical to the sealed frame graph of the run of record.
- **Run of record:** attempt `inspector_microsat_v2__20261002T143020Z__apmc5__9c496b`, observatory session job 9385. Its executed notebook (run `20261002T144949Z_inspector_microsat_v2_full`) is green 17 of 17 and is collected as `docs/notebooks/inspector_microsat_v2_full_9c496b_c10`. The same session started three earlier full runs that stopped before writing a report, plus run `20261002T144845Z`, also green 17 of 17; the collected run is the one the package ships.
- **Fixtures:** the published `physics/fixtures.json` differs from the sealed `validation/inspector_physics_c10/result.json` only in the `engineering` path, which the seal rewrote from the session cache to the record; all 275 values agree.

## 3. Acceptance Items

### 3.1 Standalone Load

- **Result:** pass. Group 3's receiving load (`consumer_group: autonomous`) opened the stage in the Isaac Sim 6.1 container and mounted it at `/World/envs/env_0/Inspector`: 633 prims, 387 meshes, 23 materials, 4 lights, 2 hinges, 11 semantic classes, 35 frame-graph nodes, 112 resolved dependencies, 0 composition errors and 0 unresolved textures.
- **Source:** `outputs/validation/group3_receiving_load_c10.json` and `logs/group3_receiving_load_c10.log` of the sealed attempt; notebook criterion IN-01 confirms the five supplied inputs hash as retained.

### 3.2 No Sensor Mount Inside Geometry

- **Result:** pass (MC-01 to MC-03). We cast rays from each mount over the full published stage: 310,356 triangles in one NVIDIA Warp BVH on the admin RTX PRO 6000 (job 12539, 0.63 s, 712 MiB).
- **Enclosure:** from PortNavigation, StarboardNavigation and the UpperMultispectral thermal mount, 0.4795, 0.4635 and 0.4551 of 16,384 sphere directions escape the vehicle, so none is enclosed. The nearest surface to each mount is its own lens, 0.0165 m behind the mount, as the mount rule places it.
- **Boresight and field of view:** no boresight hits the vehicle, and 0 of the 4,225 rays spanning each mount's published field of view hit it.
- **Why rays and not a winding number:** the exterior meshes are open shells, because the lens apertures cut through the bus. The generalized winding number therefore reads every mount as inside, while every field-of-view ray escapes. We keep the winding number in the output as a diagnostic and judge on rays.
- **Source:** `outputs/mount_clearance.json` of the sealed attempt `inspector_mount_clearance_v1__20261009T002509Z__apmc5__f0ce81`, protocol `research/studies/inspector_physics/protocols/inspector_mount_clearance_v1.md`.

### 3.3 Forces And Torques In The Correct Frame And Sign

- **Result:** pass (FX-02). All 28 thrusters in the body frame give unit thrust opposite their exhaust direction. Each torque is taken about the centre of mass, the wrench matrix has rank 6, and every one of the twelve signed force and torque directions has nonnegative authority.
- **Source:** `thrusters` block of `outputs/validation/inspector_physics_c10/result.json`.

### 3.4 Inertia Physically Admissible

- **Result:** pass (FX-02). The inertia about the centre of mass is symmetric (residual 0.0) and positive definite, with principal moments of 28.389, 47.777 and 70.695 kg m2 that satisfy the triangle inequality, at a wet mass of 162.10 kg.
- **Source:** `inertia` and `mass_kg` of the same result file.

### 3.5 Zero-Gravity, Constant-Force And Constant-Torque Fixtures

- **Result:** pass (FX-01), each run over 60 s at dt 0.05 s and again at 0.025 s.
- **Zero input:** position, velocity and angular-rate drift are all exactly 0.
- **Constant force (1 N):** velocity error 6.7e-15. Position error is 8.33e-04 at dt 0.05 s and 4.17e-04 at dt 0.025 s, halving with the step as the integrator's first-order position term predicts.
- **Constant torque (0.05 N m about each principal axis):** angular-rate error at most 4.18e-14, with off-axis rate at most 1.39e-17 rad/s.
- **Bar:** the tolerance is 0.01; the analytic answers are v = F t / m, x = F t^2 / 2m and omega = tau t / I.
- **Source:** `zero_input`, `constant_force` and `constant_torque` of the same result file. These are fixtures of the sheet's rigid-body model. The PhysX step ladder in `research/studies/inspector_physics/findings/force_attitude_dynamics_v1.md` checks the same physics on the simulator.

## 4. What The Record Does Not Claim

- **No hardware heritage:** geometry is image-derived, mass is hollow-shell envelopes plus lumped budgets, and optics are surrogates, as the package's `qualification` block states.
- **Plume exclusions:** the 30 degree plume exclusion cone is a design assumption with no CFD or contamination validation. The field-of-view rays here test vehicle geometry only, not plumes.
- **Transfer propulsion:** transfer propulsion and propellant stay out of scope (D-apmc5-029).

## 5. Evidence

- **Run of record:** `/data/groups/digital_twin/records/runs/reuse_reproduction/inspector_microsat_v2__20261002T143020Z__apmc5__9c496b/` (seal manifest `f64a371ac4b6b5fb`, 1,622 files).
- **Mount clearance:** `/data/groups/digital_twin/records/runs/inspector_physics/inspector_mount_clearance_v1__20261009T002509Z__apmc5__f0ce81/` (seal manifest `140e22df867aabcb`), program `tools/inspector_mount_clearance.py`, batch path `sbatch/run_inspector_mount_clearance.sbatch`.
- **Proof set:** `docs/notebooks/inspector_microsat_v2_full_9c496b_c10/manifest.json`.
- **Package contract:** `interface/v2/inspector_microsat_v2.json`.
