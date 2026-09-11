# JWST Autonomous Inspection

This directory contains Group 3's autonomous inspection runtime. It uses our
simple USD scene or Group 1's scene through one Isaac/PhysX execution path.

The local [English dashboard](interface_web/README.md) now connects V5 controls,
six live charts, continuous inspection, incremental recording, rolling image
archives and separate Simple/Group 1 jobs to this runtime. Start with
the three-line PowerShell workflow in the dashboard README after the new
`sbatch/run_dashboard.sh` is synchronized to a personal checkout.
On 2026-09-10 the personal `interface` branch passed the managed CPU API/SSH
workflow, real Group 1 WebRTC display and ten paired RT/PT captures at 1920x1080.
All ten capture freeze checks passed; the first ten physical states and actions
matched the no-capture run exactly. Workstation regression passed 148 tests.
See the dashboard README for evidence, cleanup and remaining test scope.

Later that day, a longer user run exposed a fixed sensor camera and overview
switching during capture. Local repairs now explicitly follow the true PhysX
pose, use an independent sensor viewport, exclude flight guides from RT/PT,
and gate WebRTC on rendered-frame readiness. These changes have local CPU/USD
and browser-logic checks; they have **not** yet been deployed or GPU-validated.
See [repair evidence and scope](../outputs/dashboard_camera_fix_2026-09-10/RESULTS.md).

The later local angular-control update keeps a fixed 5–20°/s slider independent
of thrust, adds braking distance/angle help in Section 03, and makes Scripted
limit target turn rate and slow before the target attitude while retaining all
four gains. New dashboard defaults are 0.8 m/s and 10°/s, with 0.6/0.5/0.8 m/s
Approach/Inspection/Abort commands. Local verification: 178 passed, 4 environment skips, analytic CPU
turn/tracking tests and real browser checks. This control update has not yet been
deployed or flown in Isaac/PhysX. See [scope and evidence](../outputs/dashboard_angular_control_2026-09-10/RESULTS.md).

The September 5 guide explains the nine core runtime files by folder,
computation flow and inter-module calls: [Chinese](CODE_GUIDE.md) or
[English](CODE_GUIDE_v2.md). The runtime now has 25 modules: run controls live in
`autonomous/run_control.py`, and shared render guards/waits live in
`autonomous/simulator/render_session.py`. See the [relocation and validation](../outputs/runtime_module_split_2026-09-10/RESULTS.md).
The earlier [file inventory](../outputs/python_structure_review_2026-09-10/FILES.md)
and [structure review](../outputs/python_structure_review_2026-09-10/RESULTS.md)
describe the 22-module tree before this split.

## Directory map

```text
jwst_code/
|-- autonomous/
|   |-- run_autonomous.py
|   |-- run_control.py
|   |-- mission/
|   |   |-- definitions.py
|   |   `-- rules.py
|   |-- simulator/
|   |   |-- isaac_scene_loader.py
|   |   |-- isaac_environment.py
|   |   |-- isaac_visualization.py
|   |   `-- render_session.py
|   |-- controllers/
|   |   |-- scripted_controller.py
|   |   `-- ppo_controller.py
|   `-- evaluation/
|       |-- recorder.py
|       `-- metrics.py
|-- interface_group1/
|   `-- group1_adapter.py
|-- interface_group2/
|   |-- group2_reader.py
|   |-- group2_adapter.py
|   |-- group2_capture.py
|   |-- group2_camera.py
|   |-- group2_storage.py
|   |-- group2_export_dataset.py
|   `-- group2_state.py
|-- interface_web/        # API, job manager, validated configuration, static UI
|-- scenes/
|   `-- simple_scene.usd
|-- HOW_TO_USE.md
|-- tests/
|-- notebooks/
|-- report/
|   |-- build_report_09_03.py
|   |-- report_09_03.pdf
|   `-- report_09_03_v2.pdf
|-- sbatch/
|   |-- run_dashboard.sh
|   |-- run_batch.sbatch
|   `-- run_webrtc.sh
`-- out/
```

## What each part does

| Location | Responsibility |
| --- | --- |
| `autonomous/run_autonomous.py` | Main command: assemble scene, simulator, controller, and evaluation |
| `autonomous/run_control.py` | Read pause/resume/stop requests and process signals; coordinate control-step boundaries with recorder flushes |
| `autonomous/mission/` | Define the 18-value observation, 6-value action, 256-patch coverage, NBV goals, phases, safety, reward, and termination |
| `autonomous/simulator/isaac_scene_loader.py` | Mount the simple or Group 1 USD into Isaac Lab's existing environment root and return one common scene contract |
| `autonomous/simulator/isaac_environment.py` | Read rigid-body state, advance mission state, apply force/torque through PhysX, and produce telemetry |
| `autonomous/simulator/isaac_visualization.py` | Draw the runtime Inspector trail and camera ray without changing physics, policy, or mission state |
| `autonomous/simulator/render_session.py` | Shared frame readiness, physical-state checks, timeline pause and display restoration for overview warm-up and Group 2 capture |
| `autonomous/controllers/` | Scripted flight/pointing control or deterministic PPO checkpoint inference; PPO consumes the 18-D state and outputs all six force/torque actions |
| `autonomous/evaluation/` | Record telemetry and calculate episode metrics and the final gate |
| `interface_group1/group1_adapter.py` | Mount Group 1's complete scene and read its authored safety-zone contract |
| `interface_group2/group2_reader.py` | Read and validate current Group 2 Factory files |
| `interface_group2/group2_adapter.py` | Convert future Pmodel state estimates to RT/PT/GT policy actions |
| `interface_group2/group2_capture.py` | Call the external Factory for live RGB pairs, freeze/check PhysX, restore the viewport, and record frame/transition IDs |
| `interface_group2/group2_camera.py` | Compose the sensor camera from the true Inspector pose and fixed mount; hide flight guides during image capture |
| `interface_group2/group2_storage.py` | Bounded latest RT/PT cache; legacy modes 0/1/2/3 plus dashboard cadences 1/10/50/100 steps; independent 1–5 episode archives and complete-pair reading |
| `interface_web/` | Validated configuration, single/dual scene Slurm jobs, HTTP status/data/images/downloads, and English V5 interface |
| `interface_group2/group2_state.py` | Separate decision phase, proxy coverage, NBV and pointing from physical truth; accept complete truth or estimated kinematics |
| `scenes/` | One editable local USD scene with the simple target and inspector |
| `HOW_TO_USE.md` | Workstation launcher commands, variables, examples, and outputs |
| `tests/` | Fast local checks of contracts and non-Isaac logic |
| `notebooks/` | Optional presentation and analysis; never authoritative runtime logic |
| `report/` | Dated, human-readable architecture and progress reports plus their reproducible builder |
| `sbatch/` | Workstation batch and interactive WebRTC launchers |
| `out/` | Generated telemetry CSV, episode CSV, gate JSON, plots, and logs |

## Primary runtime flow

```text
simple scene or Group 1 published scene
          |
          v
isaac_scene_loader.py returns one common scene contract
          |
          v
isaac_environment.py reads PhysX state and resolves scene target centres
          |
          v
mission/ builds the shared 18-value observation and locked 3D NBV goal;
the environment supplies camera-pointing and authoritative inspection guidance
          |
          v
scripted_controller.py returns normalized force_xyz + torque_xyz
          |
          v
isaac_environment.py applies the real wrench; PhysX advances the body
          |
          v
isaac_visualization.py updates display-only USD curves
          |
          v
evaluation/ writes telemetry, episode metrics, and gate status
```

The USD is not a prerecorded animation. It stores the target, inspector,
camera, lights, collision shapes, mass, and rigid-body metadata. Python owns
the live control loop. The simple USD's red keep-out and green standoff guides
are 3D wireframe spheres; the runtime adds a bounded blue trajectory trail and
an orange camera boresight ray that turns green inside the pointing tolerance.
For WebRTC, the separate `OverviewCamera` is placed on a distant diagonal at
five times the scene's outer range so the target, Inspector, safety guides, and
flight path fit in one view. The body-mounted `InspectionCamera` is unchanged.

Coverage and navigation currently use one 256-patch Fibonacci-sphere proxy.
The planner scores 256 candidate viewpoints by new coverage and angular travel,
then locks one target until it is reached or no longer offers new coverage.
The controller follows the shortest tangent direction on the standoff sphere,
so inspection motion is three-dimensional rather than restricted to the XY
plane. The NBV goal stays separate from the shared 18-value policy observation;
the Group 2 adapter therefore does not need an artificial 21-value interface.
Camera pointing follows the same boundary: the environment derives a direction
to the selected scene's visual target centre, while the controller transports
the previous camera-up vector to minimize roll and commands all three PhysX
torque axes. The camera remains rigidly attached to the Inspector; it is not
teleported or rotated independently of the body.

## Running on the workstation

For workstation commands, launcher variables, examples, and output locations,
see [`HOW_TO_USE.md`](HOW_TO_USE.md).

The launch configuration has independent choices:

| Question | Variable | Current values |
| --- | --- | --- |
| Which scene? | `SCENE_SOURCE` | `simple` or `group1` |
| Where does policy state come from? | `OBSERVATION_SOURCE` | `truth`, with `group2_rt` and `group2_pt` reserved |
| Which policy produces actions? | `CONTROLLER` | `scripted` or `ppo` with `PPO_CHECKPOINT` |
| How does it run? | launcher | Background batch or interactive WebRTC |

Group 1 is a scene choice. Group 2 is not another scene: its future RT/PT
perception output will be an observation choice. The launchers reserve
`group2_rt` and `group2_pt`, but reject them clearly today
because Group 2 has not published a compatible target-relative state model or
checkpoint. This prevents a run from being labelled image-in-the-loop while it
is actually using ground-truth PhysX state.

`CONTROLLER=ppo PPO_CHECKPOINT=/absolute/path/to/model_18.pt` selects the local
PPO inference adapter, adapted from Christian's `ccoffrant/ppo-recovery`
commit `216961fc60b1`. Keep the matching `params/agent.yaml` beside the checkpoint.
The actor and its normalization load through the installed RSL-RL runner.
This state policy ignores explicit NBV, pointing and inspection hints; it
predicts all six actions, including attitude control. The environment,
Group 2 capture/storage and metrics are reused. See
[PPO checkpoint playback](HOW_TO_USE.md#ppo-checkpoint-playback).

An optional **live capture + truth placeholder** path now exists. Set
`GROUP2_FACTORY_ROOT=/data/groups/benchmark/synthetic_data_factory` with the
WebRTC launcher to use it; omit that variable to retain the default path.
It does not run the segmentation UNet or a navigation perception model.
See [the bounded capture trial and output contract](HOW_TO_USE.md#optional-group-2-live-capture).
`GROUP2_SAVE_MODE=0` is the default: RGB is temporary. Modes 1/2/3 archive
every 1/10/100 control steps and each retain their own last 3 episodes
(`GROUP2_KEEP_EPISODES=3`, configurable from 1 to 5), including the active episode.
New runs put images in `<run-id>/group2_capture/episode_*/`, including each
episode's `flight_data.csv`. `GROUP2_RETENTION_ROOT` groups the run directories
for cross-run retention. Dashboard, manual batch and manual WebRTC defaults use
separate personal scratch roots: `jwst_dashboard`, `jwst_batch`, `jwst_webrtc`.
Numerical results stay in the run's `simple/` or `group1/` directory. Old shared
image roots remain readable and are not migrated or evicted by the new layout.
The latest-pair reader and dashboard HTTP image service display complete pairs.
The 2026-09-10 GPU smoke verified ten pairs and browser display; test photos
were deleted afterward. Storage frequency does not change control-step timing,
but rendering adds wall time. See HOW_TO_USE for the viewport sharing limitation.

From the directory represented by this `jwst_code/` tree:

```bash
sbatch sbatch/run_batch.sbatch
```

```bash
bash sbatch/run_webrtc.sh
```

Both launchers execute:

```text
python -m autonomous.run_autonomous
```

The batch launcher submits an unattended Slurm job. The interactive WebRTC
launcher requests an allocation and adds both `--livestream 2` and `--viz kit`.
The first option opens the WebRTC service; the second selects the Isaac Lab Kit
visualizer so `DirectRLEnv.step()` continues advancing the viewport render
loop. It deliberately does not add `--enable_cameras`: this project streams a
USD viewport camera, whereas that flag selects the minimal offscreen
sensor-camera experience. Both launchers use the same configuration inputs,
PhysX environment, controller, recorder, and metrics. Each gate JSON records
the selected scene, observation source, and controller.

Both launchers write telemetry CSV, episode metrics CSV, and gate JSON. A
WebRTC run does not need a second batch run merely to calculate metrics. Use
the batch launcher for unattended multi-seed benchmark runs; use interactive
WebRTC when a person needs to watch the same controlled flight. The WebRTC
launcher requests two GPU slices for the simple scene and four for the larger
Group 1 scene; the latter is an elastic burst and can wait for free capacity.
It also defaults to `DISPLAY_SPEED=4`, which renders once every four control
steps. This accelerates the interactive view without changing the physics time
step, controller update interval, force/torque commands, or recorded telemetry.
Set `DISPLAY_SPEED=1` for every-step rendering.

The telemetry CSV is the full per-step flight record. The shorter episode CSV
keeps one row per flight with 25 outcome, coverage, standoff, camera, motion,
control-effort, abort, and safety metrics. Both use one standard CSV header and
place related columns next to one another; the exact groups are listed in
`HOW_TO_USE.md`.

The current fully supported default is:

```bash
SCENE_SOURCE=simple \
OBSERVATION_SOURCE=truth \
CONTROLLER=scripted \
  sbatch sbatch/run_batch.sbatch
```

To run the published Group 1 scene and reuse its materials, lighting,
semantics, collision meshes, and safety zones:

```bash
SCENE_SOURCE=group1 \
OBSERVATION_SOURCE=truth \
CONTROLLER=scripted \
  sbatch sbatch/run_batch.sbatch
```

For an interactive demonstration:

```bash
SCENE_SOURCE=group1 bash sbatch/run_webrtc.sh
```

The same selection is available as `--scene-source group1`. The adapter reads
Group 1's authored keep-out, standoff, survey, and outer-range spheres from the
composed stage. Their current 19.690 m keep-out, 27.395 m standoff, and
41.093 m outer range feed the existing observation, policy, mission rules, and
evaluation. Group 3 still owns the directional corridor, speed limit, abort
logic, inspector dynamics, and controller gains. The adapter does not add
duplicate Group 3 safety rings on top of Group 1's authored zone geometry.

`--target-usd` remains available for a true target-only replacement when
`--scene-source simple` is selected; it is not the correct way to load Group
1's complete `/World` scene.

## Tests

Run locally from this directory:

```powershell
python -m pip install -r requirements-dev.txt
python -B -m pytest -q -p no:cacheprovider
```

These tests validate mission/controller/evaluation logic, both group
interfaces, and the static USD/Isaac source contract. Torch controller tests
run where PyTorch is installed, including the Isaac Lab workstation runtime;
they skip in a lightweight local environment without Torch. Complete
USD/PhysX behavior still requires a workstation Slurm smoke run.

## Current limits

- Scripted remains the default. PPO checkpoint inference is implemented locally;
  training/recovery scripts and BC are not part of this runtime patch. A compatible,
  readable checkpoint and agent configuration are required. Christian's short
  smoke checkpoint failed its mission gate, and this patch does not claim PPO
  policy quality or a new Isaac/WebRTC validation.
- Coverage and NBV are a 256-point Fibonacci-sphere proxy, not camera/mesh
  visibility or renderer-in-the-loop coverage.
- The Group 1 full-scene adapter has passed short workstation PhysX and WebRTC
  smoke tests; these do not establish full mission quality. The asset's
  geometric centre differs from its safety-zone origin;
  current safety and proxy coverage use the authored zone origin, while camera
  pointing uses Group 1's documented visual centre. Future mesh visibility and
  renderer-in-the-loop coverage must use that visual centre as well.
- The optional Group 2 runtime path captures RGB at the current Inspector state
  and supplies a truth placeholder to separate decision tracking. The existing
  dataset reader and prediction contract remain unchanged. A compatible
  perception/filter provider is still required before images determine actions.
  Do not call the legacy three-branch NumPy action helper directly with the
  stateful Torch controller, or apply three counterfactual actions sequentially
  to one physical world.
- The new scene/runner has local static and unit-test validation only; it is
  not yet a new Isaac/Slurm gate result.
