# JWST Autonomous Inspection

This directory contains Group 3's autonomous inspection runtime. It uses our
simple USD scene or Group 1's scene through one Isaac/PhysX execution path.

## Directory map

```text
jwst_code/
|-- autonomous/
|   |-- run_autonomous.py
|   |-- mission/
|   |   |-- definitions.py
|   |   `-- rules.py
|   |-- simulator/
|   |   |-- isaac_scene_loader.py
|   |   |-- isaac_environment.py
|   |   `-- isaac_visualization.py
|   |-- controllers/
|   |   `-- scripted_controller.py
|   `-- evaluation/
|       |-- recorder.py
|       `-- metrics.py
|-- interface_group1/
|   `-- group1_adapter.py
|-- interface_group2/
|   |-- group2_reader.py
|   `-- group2_adapter.py
|-- scenes/
|   `-- simple_scene.usd
|-- HOW_TO_USE.md
|-- tests/
|-- notebooks/
|-- report/
|   `-- report_09_03.pdf
|-- sbatch/
|   |-- run_batch.sbatch
|   `-- run_webrtc.sh
`-- out/
```

## What each part does

| Location | Responsibility |
| --- | --- |
| `autonomous/run_autonomous.py` | Main command: assemble scene, simulator, controller, and evaluation |
| `autonomous/mission/` | Define the 18-value observation, 6-value action, 256-patch coverage, NBV goals, phases, safety, reward, and termination |
| `autonomous/simulator/isaac_scene_loader.py` | Mount the simple or Group 1 USD into Isaac Lab's existing environment root and return one common scene contract |
| `autonomous/simulator/isaac_environment.py` | Read rigid-body state, advance mission state, apply force/torque through PhysX, and produce telemetry |
| `autonomous/simulator/isaac_visualization.py` | Draw the runtime Inspector trail and camera ray without changing physics, policy, or mission state |
| `autonomous/controllers/` | Convert Torch policy state plus flight/pointing guidance into force and torque; currently the scripted baseline |
| `autonomous/evaluation/` | Record telemetry and calculate episode metrics and the final gate |
| `interface_group1/group1_adapter.py` | Mount Group 1's complete scene and read its authored safety-zone contract |
| `interface_group2/group2_reader.py` | Read and validate current Group 2 Factory files |
| `interface_group2/group2_adapter.py` | Convert future Pmodel state estimates to RT/PT/GT policy actions |
| `scenes/` | One editable local USD scene with the simple target and inspector |
| `HOW_TO_USE.md` | Workstation launcher commands, variables, examples, and outputs |
| `tests/` | Fast local checks of contracts and non-Isaac logic |
| `notebooks/` | Optional presentation and analysis; never authoritative runtime logic |
| `report/` | Dated, human-readable architecture and progress reports |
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
| Which policy produces actions? | `CONTROLLER` | `scripted` only |
| How does it run? | launcher | Background batch or interactive WebRTC |

Group 1 is a scene choice. Group 2 is not another scene: its future RT/PT
perception output will be an observation choice. The launchers reserve
`group2_rt` and `group2_pt`, but reject them clearly today
because Group 2 has not published a compatible target-relative state model or
checkpoint. This prevents a run from being labelled image-in-the-loop while it
is actually using ground-truth PhysX state.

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

Use `bash sbatch/run_webrtc.sh` for remote WebRTC instead of invoking the Python module directly. The launcher supplies the workstation IP and ports, creates a writable per-user Kit cache, and prints the only safe connection point.

Do not click Connect until the terminal prints `VIEWPORT READY`. Connecting during first-run shader compilation can exhaust the client's retries and leave a blank window; disconnect and reconnect after the ready line if that occurs.

Both launchers write telemetry CSV, episode metrics CSV, and gate JSON. A
WebRTC run does not need a second batch run merely to calculate metrics. Use
the batch launcher for unattended multi-seed benchmark runs; use interactive
WebRTC when a person needs to watch the same controlled flight. The WebRTC
launcher requests two GPU slices for the simple scene and eight for the larger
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

- The only implemented controller is scripted; PPO and BC are future files in
  `autonomous/controllers/`.
- Coverage and NBV are a 256-point Fibonacci-sphere proxy, not camera/mesh
  visibility or renderer-in-the-loop coverage.
- The Group 1 full-scene adapter is implemented and locally contract-tested,
  but its new composition and PhysX motion still require a workstation Slurm
  smoke. The asset's geometric centre differs from its safety-zone origin;
  current safety and proxy coverage use the authored zone origin, while camera
  pointing uses Group 1's documented visual centre. Future mesh visibility and
  renderer-in-the-loop coverage must use that visual centre as well.
- The Group 2 file/prediction adapter is implemented, but it is not connected
  to the runtime: the current release has independent random views, no
  compatible state model/checkpoint, and cross-group RGB permission blockers.
  Its three-branch helper already maps the real paired RT/PT file layout through
  one future perception model and the same policy alongside a true-state branch;
  matched PhysX environments remain responsible for the three next states.
- The new scene/runner has local static and unit-test validation only; it is
  not yet a new Isaac/Slurm gate result.
