# JWST Autonomous Inspection

Group 3's autonomous spacecraft inspection package. It brings together the inspection environment,
flight policies, Isaac simulation, other teams' assets and a Dashboard for running and observing flights.

Ordinary flight scoring starts on the first Inspection step. Initial Approach/Hold steps score zero unless
a safety rule is broken; coverage, effort, images and telemetry are still recorded. Scoring stays enabled
after inspection starts, including later drift, and resets for each new episode.

Maneuver scoring is shared by Dashboard Live and headless runs. Hover, Hover → Inspection, Abort and
Abort → Inspection each have an independent failure amount (-50 to 0) and success amount (0 to 50),
defaulting to -10 / +10. The core settles each accepted request once; ordinary maneuver steps score only
safety violations while retaining coverage and effort measurements. See the
[execution guide](code_explain/EXECUTION_FLOW_AI_read_V2.md#27-one-time-maneuver-outcomes-and-scoring) for completion rules.

Dashboard score plots use a fixed -20 to +20 Detail range, plus Full range and step-value readouts. Display scaling does not change
rewards, CSV values or cumulative scores; the shared chart renderer lives in `dashboard_static/charts.js`.

## 1. What the package currently does

| Area       | Current capability                                                                                                                      |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Inspection | Approach, standoff inspection, next-best-view (NBV) planning, 6-Dof, attitude control, safety checks and abort handling.                |
| Policies   | Scripted control and inference with a compatible trained PPO checkpoint and its agent configuration.                                    |
| Scenes     | Group 3's Simple test scene or Group 1's published scene, using the same inspection environment.                                        |
| Dashboard  | Configure a flight, view telemetry and WebRTC, use Hover / Continue and Abort / Return, pause/resume, stop and review saved runs.       |
| Imaging    | Capture paired real-time (RT) and path-traced (PT) images through Group 2's Factory integration; save images and state/camera metadata. |
| Evaluation | Record step telemetry, episode metrics, coverage cycles, safety events and configured benchmark checks.                                 |

**Current boundaries:** policy observations come from physical ground truth. Capturing images does not yet
make flight decisions image-driven. Coverage and NBV use sampled directions around the target, not measured
mesh visibility. PPO training and BC are not implemented in this package; checkpoint playback alone does
not establish policy performance.

## 2. Code structure and responsibilities

`autonomous/` owns Group 3's task and policy logic. `interface/` connects that logic to the simulator,
other teams' data, the Dashboard and workstation services.

```text
jwst_code/
├─ autonomous/                              # Group 3 inspection core
│  ├─ environment/
│  │  ├─ definitions.py                     # State, parameters, units, 18-D observations and 6-D actions
│  │  ├─ flight_math.py                     # Vectors, quaternions, camera transforms and actuator formulas
│  │  ├─ task_rules.py                      # Phases, coverage, safety, rewards and termination rules
│  │  ├─ nbv_planner.py                     # Score, select and retain the next inspection direction
│  │  └─ inspection_environment.py          # Task state, reset/step, action delay and shared episode loop
│  ├─ controllers/
│  │  ├─ scripted_controller.py             # Compute translation and attitude actions from rules/gains
│  │  └─ ppo_controller.py                  # Load a trained PPO actor and infer actions
│  ├─ evaluation/
│  │  ├─ metrics.py                         # Compute episode statistics and benchmark checks
│  │  └─ recorder.py                        # Save step telemetry, episode summaries and run metadata
│  └─ scenes/
│     └─ simple_scene.usd                   # Group 3's basic test scene
│
├─ interface/                               # Engine, data, UI and workstation connections
│  ├─ policy_registry.py                    # Register policy names and their integration modules
│  ├─ isaac/
│  │  ├─ isaac_scene_loader.py              # Assemble the selected scene, Inspector and camera paths
│  │  ├─ isaac_physx_bridge.py              # Read rigid-body state, apply actions and advance PhysX
│  │  ├─ isaac_camera_display.py            # Manage cameras, guides, display restoration and physics guards
│  │  ├─ isaac_simulation_adapter.py        # Assemble environment, policy, recording and capture callbacks
│  │  └─ isaac_policy/
│  │     ├─ isaac_scripted.py               # Construct the core Scripted controller
│  │     └─ isaac_ppo.py                    # Connect the Isaac environment to core PPO inference
│  ├─ group1/
│  │  └─ group1_adapter.py                  # Load Group 1's published world and read its scene/zone contract
│  ├─ group2/
│  │  ├─ group2_reader.py                   # Read Factory datasets and validate paired frame metadata
│  │  ├─ group2_adapter.py                  # Convert supplied predictions/snapshots to the shared state contract
│  │  ├─ group2_capture.py                  # Capture RT/PT pairs at the Inspector's physical pose
│  │  └─ group2_storage.py                  # Store/retain paired images and export flight_data.csv
│  ├─ dashboard/
│  │  ├─ dashboard_web.py                   # Serve the page, HTTP controls, telemetry, images and downloads
│  │  ├─ dashboard_config.py                # Define/validate UI settings and convert them to launch arguments
│  │  ├─ dashboard_flights.py               # Manage flight records, results and pause/resume/stop requests
│  │  ├─ dashboard_workstation.py           # Manage API sessions and dispatch headless or WebRTC Slurm flights
│  │  ├─ dashboard_policy/
│  │  │  ├─ dashboard_scripted.py           # Describe Scripted controls and their parameter ranges
│  │  │  └─ dashboard_ppo.py                # Describe PPO checkpoint input and available controls
│  │  └─ dashboard_static/                  # Shared HTML/CSS/JS, charts, branding and WebRTC client
│
├─ launchers/
│  ├─ run_autonomous.py                     # Start Isaac and launch the selected inspection policy
│  └─ run_dashboard.py                      # Start the Dashboard HTTP API
├─ sbatch/
│  ├─ run_dashboard.sh                      # Start/reuse/stop the workstation CPU API job
│  ├─ run_webrtc.sh                         # Launch a standalone streamed flight in a Slurm allocation
│  └─ run_batch.sbatch                      # Launch a headless Slurm flight
├─ output/                                  # Default local results; workstation launchers select other roots
├─ tests/                                   # Tests organized by source folder/module, plus integration checks
├─ code_explain/                            # Detailed team reference notes
├─ HOW_TO_USE.md                            # Start, stop, options and saved-result locations
└─ README.md                                # Package overview and development map
```

Package marker files and supporting documentation are omitted from this tree.

The core keeps one set of task rules and task state. Group 1 supplies the scene; Group 2 supplies imaging
and data interfaces. Neither group interface implements a second flight policy, coverage history or NBV planner.

For RT/PT capture, Group 2 selects the two capture renderers; Isaac's `PausedRenderState` owns saved display
restoration. Normal frame refresh and error cleanup use the same restore method, which writes only changed
settings. Physics remains paused through the overview wait and state checks. This does not guarantee flicker-free video.

## 3. How the Dashboard starts and runs a flight

### Start the Dashboard API

| Entry | What happens |
| --- | --- |
| `sbatch/run_dashboard.sh` | Starts or reuses your workstation CPU API job and returns its port for the SSH tunnel. Use `--stop` to close that API. |
| `launchers/run_dashboard.py` | Starts the HTTP API directly with the selected Python environment; useful for an administrator running on the workstation. |

Starting the API opens access to the page and saved results. A flight starts only after **Start run**.
The API and flight have separate lifecycles: stop the active flight with **Stop & keep results** before closing the API.
Complete start/stop commands are in HOW_TO_USE.md.

### Start a flight from the Dashboard

| Dashboard setting | Execution path |
| --- | --- |
| **Live WebRTC enabled** | Submit an interactive Slurm job → `stream_worker()` → `run_webrtc.sh` → `run_autonomous.py` → shared simulation adapter. |
| **Live WebRTC disabled** | Submit a headless Slurm job → run `launchers/run_autonomous.py` → run the shared simulation adapter. |

**User and resource ownership:** Each member starts the API under their own workstation account.
Each flight owns one GPU Slurm job. Live workers reserve their stream ports and publish connection metadata;
the page connects after overview frames are ready. Stop saves results and lets Isaac exit, releasing the allocation.
Both modes save under `/data/scratch/<user>/jwst_dashboard/<run-id>/`, with `metrics/` and optional
`group2_capture/` side by side. Historical results remain readable at their original locations.

Both routes enter `isaac_simulation_adapter.py`, then the shared `run_inspection()` loop in
`inspection_environment.py`. Execution is synchronous: capture finishes before the action, and its
transition metadata is recorded after physics advances. Direct API launch keeps the same Slurm flight backends.
Standalone `launchers/run_autonomous.py`, WebRTC and batch entry points also use this shared simulation flow.
The launcher prepares configuration once and records the actual Sim/Lab versions from the selected Python.
`ISAACLAB_ROOT` selects the installation used by the scripts; its current workstation default contains
Sim **6.0.1.0** and Lab **6.1.11**. A separately installed container does not change that environment.
There is no Sim 6.1-only gate or automatic runtime switch. A different environment still needs native validation.
Kit caches are personal and separate from flight output:
`~/.cache/jwst_inspect/isaac-sim-<installed-version>/<scene>/` by default.
`KIT_PORTABLE_ROOT` overrides the cache base; the launcher appends the version and scene exactly once for all modes.

### The shared control loop

1. **Reset:** initialize the physical scene state, task history, policy and recorder for the episode.
2. **Prepare the next step:** honor pause/stop, consume an eligible flight maneuver once, service capture callbacks and obtain policy inputs.
3. **Choose an action:** the selected controller returns six normalized force/torque commands.
4. **Execute:** the core applies action limits and delay; the Isaac bridge applies forces/torques and advances PhysX.
5. **Evaluate:** the core updates phases and coverage, settles pending maneuver outcomes, calculates rewards and checks cumulative safety/success.
6. **Record and continue:** link any captured image to the action/result, append telemetry and update the episode summary before the next step.

The core assembles each complete telemetry snapshot in one place before clearing one-step events or starting a new
coverage cycle. UI availability and execution checks read the same maneuver rules. Episode success uses cumulative
history; current-cycle coverage alone does not define success or end the flight.

Manual maneuvers follow **Inspect → retreat outward → fixed outer circle → return inward → Inspect**.
Abort is accepted while inspecting or hovering; Return is accepted after retreat completes. The circle uses the
mission center and a fixed plane chosen from the arrival direction and previous tangential motion, with a
deterministic fallback. Return starts from the current position. NBV resumes during inspection; it does
not choose outer-orbit targets. A single episode can repeat this sequence without clearing its history.

**Inspect → Hover → Continue inspection** is a separate repeatable maneuver. The core saves the physical
position when the command is accepted at a control boundary. Scripted brakes and returns to that fixed point
while tracking JWST; it does not hold the eventual braking endpoint. Time, safety checks, coverage and capture
continue. The NBV goal stays locked, and coverage-cycle rollover waits for inspection to resume. Pause remains
the separate simulation pause. The Dashboard exposes two phase-dependent buttons: Abort / Return and
Hover / Continue inspection. The standalone command interface uses the same core rules.

The roles are distinct: **NBV chooses a viewing direction; Scripted chooses how to move and turn toward it;
the environment maintains the task and evaluates the outcome.** The current PPO actor consumes the shared
18-D observation and does not consume Scripted's optional NBV/pointing hints.

Explicit user maneuvers during PPO playback use the common Scripted hover/retreat/orbit/return controller;
normal inspection continues with the loaded PPO actor. This is manual control, not a claim that the PPO
model has learned these maneuvers. Dashboard and standalone terminal commands enter the same core path.

The core's `step(state)` evaluates the task after physics. The Isaac environment's `step(action)` advances
physics and calls that task evaluation. Camera/file operations are supplied as callbacks to the shared loop.
Capture does not replace policy observations or overwrite the physical state. A manual stop saves partial results.

## 4. Where to make future changes

| Change                                                 | Main location                                                                 | Check alongside it                                                                     |
| ------------------------------------------------------ | ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| Scripted behavior, PPO inference or a future BC policy | `autonomous/controllers/`                                                   | Observation/action compatibility and controller tests.                                 |
| State, observations or action definitions              | `autonomous/environment/definitions.py`                                     | Environment, controllers, physics bridge and Group 2 state conversion.                 |
| Flight/camera mathematics                              | `autonomous/environment/flight_math.py`                                     | Environment, Scripted control and camera adaptation.                                   |
| Rewards, safety, coverage or episode behavior          | `autonomous/environment/task_rules.py` and `inspection_environment.py`    | Evaluation metrics, tests and any exposed Dashboard settings.                          |
| NBV candidate scoring or goal selection                | `autonomous/environment/nbv_planner.py`                                     | Environment task state and Scripted inputs.                                            |
| Metrics or recorded numerical results                  | `autonomous/evaluation/`                                                    | Output consumers and export tests.                                                     |
| New policy selection and integration                   | `interface/policy_registry.py`, `isaac_policy/` and `dashboard_policy/` | Add only policy-specific construction/form details; reuse the common runtime and page. |
| Group 1 assets or Group 2 data/capture                 | Corresponding`interface/group1/` or `interface/group2/`                   | Asset paths, coordinates, image metadata and shared contracts.                         |

Group 3 members can focus primarily on `autonomous/` for algorithms, environments and future learning work.
New training workflows still need implementation. Changes to model inputs, actions or engine requirements
also need matching interface checks; adding a policy should not require copying the Dashboard or Isaac runtime.

Tests follow the source structure under `tests/autonomous/`, `tests/interface/`, `tests/launchers/` and
`tests/sbatch/`, with cross-module checks in `tests/integration/`.

## 5. Start and use the package

See **[HOW_TO_USE.md](HOW_TO_USE.md)** for personal/shared workstation startup, shutdown, direct API launch,
standalone WebRTC, batch options and output locations. Run commands and path examples are maintained there.

Simulation requires a compatible Isaac Sim / Isaac Lab environment, Torch and the required scene assets.
The Dashboard's HTTP service and native simulation have different runtime requirements; starting the page
alone does not verify GPU access, rendering or a policy checkpoint.

New runs use `metrics/telemetry.csv` for complete step records and `metrics/episodes.csv` for one live-updated
summary per episode. The offline reader and live recorder share the same metric accumulator; every summary
can be reconstructed from the step CSV. Operational JSON/JSONL and quantile storage remain separate from
those numerical exports. `group2_capture/` holds images and camera/state metadata for all flight phases;
Dashboard capture defaults to every 100 steps. A Dashboard Slurm diagnostic log, when present, is
`worker.log` at the run root. The actual run root depends on the launcher and execution backend.

Episode summaries include `hover_count`, `hover_steps`, `abort_count` and `abort_steps`. Each contiguous
`hover` segment counts once; step totals count recorded `hover` or `abort` rows. Outer orbit and return are
excluded from `abort_steps`. These totals are not repeated as columns in `telemetry.csv`.

CSV columns are grouped entirely by purpose, including coverage cycles, effort, maneuver history and episode
status. `recorder.py` defines each complete header once; there is no separate trailing-field list. New files use
telemetry schema `jwst-telemetry-v6` (72 columns) and episode schema `jwst-episode-metrics-v7` (45 columns).
Telemetry includes the Hover position error, one-step success/failure events for all four maneuvers, and the
signed `maneuver_reward`. Episode summaries contain the corresponding outcome counts and total maneuver score.
That score is already included in `reward` / `episode_return`; do not add it again. Read columns by name;
existing result files retain their original schemas. See the
[output reference](code_explain/EXECUTION_FLOW_AI_read_V2.md#4-output-locations-and-csv-reference) for each field and unit.

Episode success requires **cumulative unique direction coverage >95%**, no keep-out, corridor, linear-speed,
angular-speed or maximum-range violation anywhere in the episode, and successful completion of every
accepted retreat. Success and termination are separate: the flight continues to its step limit, manual stop
or safety termination. A later violation or new unfinished retreat can change the current success result.

For module responsibilities and function entries, see the [function guide](code_explain/FUNCTION_GUIDE_AI_read_V2.md).
For execution order and recording contracts, see the [execution guide](code_explain/EXECUTION_FLOW_AI_read_V2.md).
The [Dashboard guide](code_explain/DASHBOARD_INTRO_V2.md) covers startup, controls and saved results.
