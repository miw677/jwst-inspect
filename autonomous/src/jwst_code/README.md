# JWST Autonomous Inspection

Group 3's autonomous spacecraft inspection package. It brings together the inspection environment,
flight policies, Isaac simulation, other teams' assets and a Dashboard for running and observing flights.

Dashboard, standalone headless and WebRTC share Scripted defaults: JWST / Group 1, 8,000 control steps,
one episode and the same flight/scoring parameters. `run_autonomous.py` exposes all editable flight controls
and validates them through `dashboard_config.apply_to_args()` before Isaac starts. Both shell wrappers
forward terminal options; GPU resources are selected at the Slurm allocation boundary. Headless forces
display off and preserves numerical output. Shared `gpu/` management prepares measured plans
automatically for new workstation batch jobs; scheduler refusals retain their reason. See
[terminal arguments](HOW_TO_USE.md#41-terminal-parameter-options) for PowerShell examples and units.

JWST has a static inspection lighting preset in `interface/group1/group1_scene/jwst_scene.usda`:
six soft fill directions at intensity 5000, the existing Sun at 66050 and the star dome at 2000.
The stars are visible but contribute no diffuse/specular illumination; the original Inspector lamps are retained.
These are renderer settings for visual inspection, not a calibrated space-lighting model. They apply only to
JWST, with shared flight physics and camera geometry unchanged. Native RT/PT and WebRTC checks are recorded in
`outputs/jwst_lighting_2026-10-01/RESULTS.md` at the workspace root.

CLI capture retention uses the selected task's parent directory (for example `cli/webrtc/scripted`),
so nested CLI output paths and flat Dashboard output paths both satisfy the image storage contract.

GPU resource samples use an explicit run ID so the native launcher's output and the completion check
both use the sample's `metrics/status.json`. Sample recordings stay separate from production results.

Scripted and BC share the browser request helper. An explicit token-denial response refreshes the token
and retries the request once; network failures and other errors are not automatically resubmitted.

BC dependencies are checked before resource measurements and again at the standalone workflow entry.
Optuna 4.5.0 uses compatible dependencies from the shared environment or optional personal scratch,
loaded after the existing Isaac packages. Dashboard and CLI record actual runtime versions. GPU
measurements track execution sources and current-stage settings, independently of page text/styles
and unrelated-stage settings. Only effective account limits, not the shared policy revision, affect reuse;
fresh matching evidence still passes the live plan checker before submission. See
[one-time learning dependency setup](HOW_TO_USE.md#learning-dependencies).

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

BC collection balances clean and recovery demonstrations within each scenario family (rounded across families
for small episode counts). Recovery flights use seeded 20-step force bursts during stable Inspection only:
5% of the available thrust norm, at most 5% of inspection steps, at least 100 clean steps between bursts.
The teacher action remains the supervised label; causal history records the actual command sent to the actuator.
Episode metadata records actual bursts, including zero-burst cases. Flight admission rules are unchanged.
This is perturbed teacher collection; no DAgger rollout/retraining loop is implemented.

Each BC result panel has its own persistent history selector. The workstation API reads the account's
Dashboard and CLI default roots, marks their source, and preserves task/teacher/dataset/model provenance.
Viewing results or logs starts no flight. Failed development comparisons remain readable and are labelled
separately from final assessments. Additional roots can be registered through `JWST_LEARNING_HISTORY_ROOTS`
(OS path separator); only account-owned managed records are read. Original outputs stay in place.

## 1. What the package currently does

| Area       | Current capability                                                                                                                      |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Inspection | Approach, standoff inspection, next-best-view (NBV) planning, 6-Dof, attitude control, safety checks and abort handling.                |
| Policies   | Scripted control, compatible saved PPO inference, and BC inference with a checkpoint trained by this package. |
| Learning   | Optuna TPE teacher search, safe varied demonstrations, BC AutoML and separate final flight tests. |
| Scenes     | Simple, JWST (original scene) or Solar (JWST plus solar system), using the same inspection environment.                                        |
| Dashboard  | Shared flight controls/telemetry/WebRTC, plus a four-stage BC workbench with independent jobs, artifact reuse, visible progress and cancellation. |
| Imaging    | Capture paired real-time (RT) and path-traced (PT) images through Group 2's Factory integration; save images and state/camera metadata. |
| Evaluation | Record step telemetry, episode metrics, coverage cycles, safety events and configured benchmark checks.                                 |

**Current boundaries:** policy observations come from physical ground truth. Capturing images does not yet
make flight decisions image-driven. Coverage and NBV use sampled directions around the target, not measured
mesh visibility. PPO training is not implemented here. BC training and playback are implemented, but
action-prediction accuracy alone does not establish closed-loop flight performance. The new learning
workflow has local CPU validation; a qualified native teacher and a flight-validated BC checkpoint still
need to be produced. See [parameter optimization and BC usage](HOW_TO_USE.md#parameter-optimization-and-bc).

## 2. Code structure and responsibilities

`autonomous/` owns Group 3's task and policy logic. `interface/` connects that logic to the simulator,
other teams' data, the Dashboard and workstation services.

```text
jwst_code/
├─ autonomous/                              # Group 3 task, policy and learning core
│  ├─ environment/
│  │  ├─ parameter_settings.py             # Shared flight controls, ranges, units and application
│  │  ├─ definitions.py                    # State/configuration and observation/action contracts
│  │  ├─ flight_math.py                    # Geometry, camera transforms and braking calculations
│  │  ├─ thruster_actuation.py             # Optional published-valve allocation and fuel accounting
│  │  ├─ task_rules.py                     # Flight phases, safety, coverage, rewards and termination
│  │  ├─ nbv_planner.py                    # Inspection goal scoring, retention and reselection
│  │  └─ inspection_environment.py         # Task state, physical steps and the shared inspection loop
│  ├─ controllers/
│  │  ├─ scripted_controller.py
│  │  ├─ bc_controller.py                 # Online BC inference and episode-local history
│  │  └─ ppo_controller.py
│  ├─ behavior_cloning/
│  │  ├─ runtime_dependencies.py           # Personal search add-ons and worker dependency preflight
│  │  ├─ automl_settings.py                # BC training choices and TPE sampling helpers
│  │  ├─ workflow.py                      # Stage dispatch, artifact identity and native execution services
│  │  ├─ p1_automl_search.py               # Teacher TPE search, baseline comparison and qualification
│  │  ├─ p2_collect_demonstrations.py      # Case plans, actual maneuver budgets, safe collection and replacement
│  │  ├─ p2_dataset.py                    # Paired pre-action samples and verified episode shards
│  │  ├─ p3_automl_search.py               # Stage 3 dispatch, TPE search, pruning and candidate shortlist
│  │  ├─ p3_train.py                      # One-model training, prepared data and held-out action test
│  │  ├─ p4_validate_flight.py             # Candidate flight selection and final paired assessment
│  │  ├─ bc_model.py                      # Shared input history, MLP and checkpoint loading
│  │  ├─ flight_cases.py                  # Shared experiment validation and maneuver scheduling
│  │  └─ flight_evaluation.py             # Shared flight metrics and fixed acceptance conditions
│  ├─ evaluation/
│  │  ├─ metrics.py                       # All-policy episode statistics and gate checks
│  │  └─ recorder.py                      # All-policy CSV/manifest recording and shared JSON IO
│  └─ scenes/
│     └─ simple_scene.usd
│
├─ interface/                               # Engine, data, UI and workstation connections
│  ├─ policy_registry.py                    # Register policy names and their integration modules
│  ├─ task_storage.py                       # Minute task IDs, CLI folders and safe legacy result lookup
│  ├─ isaac/
│  │  ├─ isaac_scene_loader.py              # Assemble the selected scene, Inspector and camera paths
│  │  ├─ isaac_physx_bridge.py              # Read rigid-body state, apply actions and advance PhysX
│  │  ├─ isaac_camera_display.py            # Manage cameras, guides, display restoration and physics guards
│  │  ├─ isaac_solar_overview.py            # Near/solar views, bottom-right controls, native fill and labels
│  │  ├─ isaac_simulation_adapter.py        # Assemble environment, policy, recording and capture callbacks
│  │  └─ isaac_policy/
│  │     ├─ isaac_scripted.py               # Construct the core Scripted controller
│  │     ├─ isaac_ppo.py                    # Connect the Isaac environment to core PPO inference
│  │     └─ isaac_bc.py                     # Restore checkpoint actuator scaling and attach core BC
│  ├─ group1/
│  │  ├─ group1_adapter.py                  # Load the Group 1 composition and read its scene/zone contract
│  │  ├─ group1_inspector.py                # Pinned mass, inertia, COM, optics and scaled wrench adaptation
│  │  ├─ group1_solar_system.py             # Sample orbital data around fixed local JWST axes
│  │  └─ group1_scene/
│  │     ├─ jwst_scene.usda                 # Published JWST plus published Inspector and the original overview camera
│  │     ├─ inspector.usda                  # Published visual reference; runtime authors physics and optics
│  │     ├─ group1_scene.usda               # Compose published JWST, our satellite, cameras and background
│  │     ├─ inspector_profile.json          # Reviewed published specification values and source hash
│  │     ├─ solar_system.usda               # Background bodies and lighting
│  │     └─ solar_system_data.usdc          # Group 1 orbital positions, paths, grid and marker data
│  ├─ group2/
│  │  ├─ group2_reader.py                   # Read Factory datasets and validate paired frame metadata
│  │  ├─ group2_adapter.py                  # Convert supplied predictions/snapshots to the shared state contract
│  │  ├─ group2_capture.py                  # Capture RT/PT pairs at the Inspector's physical pose
│  │  └─ group2_storage.py                  # Store/retain paired images and export flight_data.csv
│  ├─ cli_runtime.py                       # Map terminal options to shared flight/learning task managers
│  ├─ dashboard/
│  │  ├─ dashboard_web.py                   # Serve the page, HTTP controls, telemetry, images and downloads
│  │  ├─ dashboard_config.py                # Define/validate UI settings and convert them to launch arguments
│  │  ├─ dashboard_flights.py               # Manage flight records, results and pause/resume/stop requests
│  │  ├─ dashboard_learning.py              # Validate learning requests, pin inputs, submit jobs and expose results
│  │  ├─ dashboard_workstation.py           # Manage API sessions and dispatch headless or WebRTC Slurm flights
│  │  ├─ dashboard_policy/
│  │  │  ├─ dashboard_scripted.py           # Describe Scripted controls and their parameter ranges
│  │  │  ├─ dashboard_ppo.py                # Describe PPO checkpoint input and available controls
│  │  │  └─ dashboard_bc.py                 # Register the BC policy; the workbench owns its workflow controls
│  │  └─ dashboard_static/                  # Shared HTML/CSS/JS, charts, branding and WebRTC client
│
├─ gpu/                                    # Shared resource preparation and scheduler lifecycle
│  ├─ gpu_limits.py                       # Effective account policy and slices/time validation
│  ├─ gpu_plan.py                         # Real bounded measurements, evidence reuse and checked plans
│  └─ slurm_jobs.py                       # Submit/query/cancel jobs and verify allocation reuse
│
├─ launchers/
│  ├─ run_autonomous.py                     # Start Isaac and launch the selected inspection policy
│  ├─ run_bc_workflow.py                    # Run selected learning stages inside one GPU Slurm allocation
│  ├─ run_gpu_task.py                      # Internal coordinator, resource samples and allocated workers
│  ├─ run_cli.py                            # Unified SSH/local CLI using shared configuration and Slurm
│  └─ run_dashboard.py                      # Start the Dashboard HTTP API
├─ sbatch/
│  ├─ run_gpu.sh                            # Internal CPU/GPU resource worker environment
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

The resource modules own account limits, measurement evidence and Slurm lifecycle. BC still owns its
stage order, independent flight cases and candidate training. Isaac still owns physics/rendering and
CUDA remains in the model/training code. Parallel workers keep isolated outputs; shared recorders merge
CSV/episode data and BC shard manifests without changing their columns or action/state contracts.
Native GPU measurements and generated-plan acceptance require workstation validation after deployment.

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
| **Live WebRTC disabled** | Prepare/reuse measured resources, then submit a headless Slurm job → run `launchers/run_autonomous.py` → run the shared simulation adapter. |

**User and resource ownership:** Each member starts the API under their own workstation account.
New batch tasks use a CPU coordinator, bounded GPU preparation and recorded production jobs.
Live workers reserve their stream ports and publish connection metadata;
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
| Scripted, PPO or BC inference | `autonomous/controllers/` | Observation/action compatibility, history reset and controller tests. |
| Parameter optimization / BC training | `autonomous/environment/parameter_settings.py`, `autonomous/behavior_cloning/` | Fixed experiment identity, causal pairs, split isolation and native closed-loop validation. |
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

## Published Inspector and Factory integration (local, 2026-09-23)

The published Inspector integration pins deliverable **v2 / engineering v6**, with **144.127184 kg
initial wet mass**, its matching COM/full inertia tensor and the unchanged PortNavigation camera.
Source +Y maps to Group 3 body -X; camera up maps to body +Z. The asset and specification use the
immutable `/data/shared/assets/digital_twin/inspector_microsat/versions/v2/` directory.

The default uses **ideal independent world-axis force/torque limits**. Force scales from 0.5 N at
12 kg to **6.005299 N**; torque scales from 0.05 N m at 0.8 kg m2 to **2.978508 N m**, using the
largest principal inertia. These are experimental control limits, not published nozzle capabilities.
X/Y/Z have equal command authority and attitude remains camera-facing. Full-tensor attitude dynamics
are retained, so equal torque limits do not imply identical angular acceleration about every body axis.

Dashboard speed limit is **0.8 m/s** and angular limit **10 deg/s**. Original Scripted approach,
inspection and Abort requests are **0.6 / 0.5 / 0.8 m/s**; these are requests, not guaranteed actual
speeds. The four gain starting values remain **0.35 / 0.8 / 0.8 / 1.2**. Braking uses
`m*v^2/(2*F) + v*delay + 0.1`, with **0.2 s** planning delay and **7.94 m** at Dashboard defaults.
Changing searched force recalculates braking. Hover/arrival speed tolerance remains **0.1 m/s**.

The published 28-valve model remains an explicit programmatic reference via
`inspector_mission(base, use_published_thrusters=True)`. Only that mode uses 0.025 N valve ratings,
bounded allocation, valve delays, minimum pulses and finite nitrogen. Default flights do not activate
those constraints. Metadata, study identity and BC physics contracts distinguish the two modes.
Simple retains its original ideal model. Native flight qualification is still required.

Group 2 capture loads the reviewed `replicator.py` and `class_labels.py` from
`/data/groups/benchmark/source/src/generation`, with both hashes checked before execution. Its private
dependency is isolated from other installed `factory` packages. Default saved images are **2464 x 2056**;
the WebRTC overview remains 1920 x 1080. The reviewed Factory hash is `e5826747...`; schema v2 and
class-label bytes are unchanged. The live adapter explicitly selects viewport capture and retains its
own physics freeze, actual-camera validation and isolated sensor product. Upstream offline annotator
orchestration is not used to advance a live flight. No trained perception model is included.

`group2_capture/episode_*/flight_data.csv` preserves its original **19 columns** in order and appends
**26 fields**. The additions include schema reference/hash and scope, frame ID/seed/dt, truth/frame/unit
markers, `cameras`, `resolution`, `realtime`, `pathtraced`, `controls`, pixel intrinsics, Inspector/Factory
provenance, and body/camera transforms. Structured cells contain JSON. Image paths are relative to the
episode folder. Camera positions are in world metres; old x/y/z remain target-relative body-origin truth.
USD matrices use row vectors, translation in row 3, camera -Z forward and +Y up. `look_at` is a point on
the actual optical axis at target-centre range, not an estimated target pose. Offline CSV rebuild uses
the same serializer; historical records leave unavailable added fields empty.

The supported schema-v2 portions are **camera metadata and CounterfactualPair**. Randomized materials,
semantic labels, dataset-contract hashes and learned pose estimates are not fabricated, so this is
explicitly a continuous-flight RGB subset. Our **telemetry.csv (72 columns)** and **episodes.csv
(45 columns)** retain their current layouts and calculations. Perception PRs are not runtime dependencies for ground-truth BC.

## AutoML workbench

The BC Dashboard retains four independent stages and a sequential pipeline. Teacher search exposes
all 14 control/planning/actuator parameters as bounded searches. Mass/inertia, baseline safety ceilings, qualification coverage geometry
and reward coefficients are fixed. Inspector BC thrust/torque searches use 3-12 N and 1.5-6 N m,
both in 0.05 increments. Initial exploration is derived from the total budget. Collection fills safe demonstration quotas
by the teacher's validated scenario types with adaptive budgets.

BC AutoML searches six training choices with Optuna TPE, fixed seed splits and epoch pruning.
Learning rate searches **0.0001-0.001** in **0.0001** increments, starting at **0.0003**. It reserves
the action test split, then exports a candidate shortlist. The six training choices are automatic;
the page shows a read-only configuration/result table and keeps early stopping at 15 epochs. Validation selects among qualified candidates
on paired development flights before evaluating the winner on separate final scenarios. Saved reports
and checkpoints keep the shared 18-D state, 6-D action and existing flight/capture CSV interfaces.

The worker needs `requirements-learning.txt` in its approved environment. The CPU API imports neither
Torch nor Optuna. Teacher trials remain sequential; their independent cases can use measured concurrency.
BC candidates can train concurrently in isolated processes, with one search dispatcher. Each stage has
its own measured resource plan. This does not learn an online mission-to-parameter selector. Local Windows preview
does not submit GPU jobs. Usage and result files: [HOW_TO_USE.md](HOW_TO_USE.md#bc-dashboard-workbench).

### Shared Scripted and BC controls (2026-09-30)

GPU resources appear at the top of Scripted and BC with the same layout. **Requested GPU slices**
uses the account/partition maximum, default 4. **GPU time limit** is optional: unchecked uses measured
automatic batch estimates or Live WebRTC's 60-minute default; checked uses the entered minutes.
The initial BC `request.json/time_budget` is preliminary; each stage's submitted slices, workers and
minutes are recorded under `gpu/`. Resource measurements and the official checker precede gated batch
submissions. Actual workstation timing and scheduler acceptance still require native validation.

Scripted and the BC teacher search use `autonomous/environment/parameter_settings.py` for the same 14
control names, units, permitted bounds and command grids. Scripted selects a value; BC automatically
searches its registered default intervals. The four primary Inspector controls now agree:

| Parameter | Permitted range | Increment | Default |
| --- | --- | --- | --- |
| Available thrust | 3.00-12.00 N | 0.05 N | 6.00 N |
| Available torque | 1.50-6.00 N m | 0.05 N m | 3.00 N m |
| Speed limit | 0.40-0.80 m/s | 0.01 m/s | 0.80 m/s |
| Angular speed limit | 5.00-10.00 deg/s | 0.01 deg/s | 10.00 deg/s |

Thrust and torque are independent inputs. Braking distance uses the selected force and linear limit;
braking angle uses selected torque and angular limit, with the existing mass/inertia and delay formulas.
All four fields show two decimals. Scripted sliders and AutoML proposals obey the same grids; angular
flight configuration stays in rad/s. The Simple scene retains its own 0.50-1.00 N / 0.05-0.10 N m scale.

Gain bounds are 0.10-0.70, 0.30-1.50, 0.30-1.50 and 0.60-2.40, using 0.01 / 0.05 / 0.05 / 0.05
increments respectively. The three speed requests use 0.05-0.80 m/s in 0.01 increments, further limited
by the selected total speed cap. Travel penalty uses 0-0.10 in 0.005 increments; Waypoint tolerance uses
2-8 degrees in 0.5 increments. Their effects on planning remain active.

Speed request margin is absent from the search: current configurations fix `safety_speed_fraction=1`.
Coverage angle is searched in BC (default 40 degrees), using 20-60 degrees in 1-degree increments.
Mass/inertia, reward weights and acceptance thresholds remain fixed. Teacher cruise context uses the
same full speed fraction as its controller, including reduced speed limits. BC playback retains its
teacher cruise context. Search cannot relax the frozen study safety ceilings.

All four workbench stages show their settings directly. There is no Advanced settings section and the
training search editor stays expanded; controller search settings are automatic. Run scene defaults to **JWST · Group 1**. The single
**Parameter sets to test** control spans **1-500**, default **1**. One set measures starting values and
independently validates them; it cannot establish an improvement over other combinations. Larger
budgets compare additional proposals. Initial exploration is derived within the total budget by
`min(total, max(2, min(16, ceil(total / 3))))`; there is no manual exploration editor.

Every set flies each selected scenario as a separate episode; four selected scenarios and 500 sets
therefore mean 2,000 search episodes, with additional qualification flights. Inspection has no scheduled
maneuver; Hover and Abort trigger at 0.5N, while Combined triggers Hover at 0.3N and Abort at 0.7N.
Continue/Return wait for completion and phase eligibility; every trial reuses the same frozen cases.

BC optimization defaults to 12,000 steps (20 simulation minutes), with 6,000-24,000 slider bounds in
1,000-step increments. New runs use `jwst-run-config-v7`; authored teacher studies use
`jwst-scripted-tuning-v7` and all 14 bounds. Prior linked configurations migrate to bounded, snapped,
independent command values when loaded; saved files are not rewritten. Qualified historical summaries
remain readable, including explicit older speed fractions in experiment receipts. Changed studies need
a fresh output directory. Browser settings use `jwst-bc-workbench-v10` rather than obsolete search ranges.
The shared 18-D observation, 6-D action, flight/capture CSV, GPU scheduling and native runtime remain.

### Teacher evaluation and fixed optimization cases (2026-09-30)

Step 1 searches all 14 registered controls automatically. The controller search editor has been removed;
the read-only result table retains initial values, frozen bounds and the selected measured parameter set.
Coverage angle uses automatic 1-degree search without a manual BC editor.
Training search controls in Step 3 remain available. The circled **?** beside Search performance explains
qualification, ratios and a worked example. The main Step 1 curve shows best qualified evaluation,
where lower is better; Policy reward remains auxiliary. Historical reward receipts are labelled explicitly.

For base step budget N, each parameter set flies one episode per selected family:

| Family | Planned commands | Timing metric |
| --- | --- | --- |
| Inspection | No inserted maneuver | First time unique coverage exceeds 95% |
| Hover / Continue | Hover at 0.5N; Continue after completion and sustained stable hold | Hover start to confirmed stable hold |
| Abort / Return | Abort at 0.5N; Return after completed retreat | Abort start to completed Return |
| Combined | Hover at 0.3N, then Continue; Abort at 0.7N, then Return | Mean of the three matched metric ratios |

Stages 1, 2 and 4 share one actual-maneuver budget rule in `ScenarioScheduler`. N covers Approach and
ordinary inspection. The base clock pauses from an accepted Hover or Abort until its full Continue/Return
cycle resumes INSPECT. Every physical step in that cycle is added to the total, including braking and
recovery. With N = 6,000 and a 2,000-step Abort/Return, the episode runs 8,000 actual steps.

Trigger fractions use the base clock, so an earlier maneuver cannot consume the later inspection interval.
Commands still wait for legal phases and prior completion. Receipts retain planned base steps, actual
trigger steps, base steps used and credited maneuver steps. Hover retains its physical tolerances and
continuous 5 s hold; Abort/Return retain physical completion conditions. Whole-cycle timeouts and a total
cap of min(3*N, 864,000) prevent indefinite extensions. Unfinished budgets or maneuvers fail qualification.

First qualify safety, distance/pointing accuracy, coverage and all requested maneuvers in every case.
Coverage below target indicates an incomplete task within the budget and is shown separately from quality.
The first parameter set freezes the measured baseline. Missing or unqualified baseline timings stop the
study without exporting a teacher; increasing the budget alone does not waive safety or accuracy requirements.

For each identical scenario name/seed, ratio = candidate completion time / baseline completion time.
Repeated cases are averaged within their family. Each selected family has equal weight:

`evaluation = 0.5 * worst family ratio + 0.5 * mean family ratio` (lower is better).

Example for three selected families: A ratios 0.80 / 1.40 / 0.70 give 1.183; B ratios
0.90 / 1.10 / 0.90 give 1.033. If both qualify, B wins because its weakest family regresses less.
Values rounded to 0.001 tie by tracking/pointing error, then normalized force/torque effort.
Extra safe steps after first completion do not change the recorded completion times. The selected teacher
and initial baseline are tested on matching new seeds; only a qualified winner can be used by Step 2.

New authored teacher studies use `jwst-scripted-tuning-v7` and require a fresh output directory.
Browser settings use `jwst-bc-workbench-v10`, discarding hidden obsolete controller-range overrides.
The shared flight dynamics, reward calculation, CSV schemas, 18-D/6-D layout, BC network and training
search are unchanged. Step 4's existing BC candidate selection remains separate from Step 1 teacher scoring.

### Coverage angle search and gain units (2026-09-30)

Coverage angle (`coverage_half_angle_deg`) is now the 14th teacher search parameter. Scripted and BC
use 20-60 degrees, default 40, in 1-degree increments. BC has no manual Coverage angle editor;
AutoML searches its default range like the other controls. The removed Controller search space
editor stays removed. The selected angle appears in the parameter table and the Step 2 teacher
summary. Previously saved manual BC angle overrides are discarded; other workflow choices survive.
A one-set budget measures the default starting values.

The circled ? beside Mission scenarios explains the four independent episode types. Inspection has
no inserted maneuver; Hover / Continue and Abort / Return each trigger once at 0.5N. Combined uses
Hover at 0.3N and Abort at 0.7N after inspection has resumed, where N is the base budget, excluding inserted maneuver cycles.
At N = 10,000 these are 5,000 / 3,000 / 7,000. Continue requires a continuous stable hold (default 5 s);
Return follows completed retreat. Requests wait for legal phases and required prior completion.
All parameter sets reuse the same cases; selecting all four means four flights per set.

The angle describes the spherical coverage/NBV planning half-angle, not the optical camera field of view.
AutoML changes planning coverage, while qualification uses the study's frozen reference half-angle
(`coverage_reference_half_angle_deg`, normally 40). FlightAssessment reuses the core sphere sampling and
visibility formula on actual target-relative positions and eligible phases. Its fixed-angle >95%
coverage requirement and first completion time prevent a larger searched angle from simply inflating
the score. Raw telemetry, Policy reward and flight CSV coverage remain the core's original measurements.
Assessment JSON separately records `qualification_coverage`; optimization/final comparison matrices
show this value. Historical assessments without a reference angle retain their previous semantics.

The selected angle is stored with existing planning metadata in demonstrations and checkpoints;
BC playback restores it and rejects a conflicting experiment override. The BC architecture, feature
layout and physics contract are unchanged; historical checkpoints remain readable.

Scripted gain labels now use **s⁻¹** for Distance recovery, Speed response and Turn braking, and
**s⁻²** for Camera alignment. These are equivalent to 1/s and 1/s²; values and equations are unchanged.
The same units appear in BC results. New teacher settings use tuning-v7 and browser storage v10.


## Adaptive demonstration collection - 2026-09-30

Step 2 exposes Teacher source and one collection setting: **Demonstration episodes**, 4-100 in
increments of four (default 40). It inherits the selected teacher's actual parameters and baseline
step budget N. Only families present in both that teacher's search and held-out validation are used.
All four validated families receive equal quotas: 40 requested demonstrations means 10 per family.

| Collection family | Seeded episode plan |
| --- | --- |
| Inspection | No inserted maneuvers; retain the baseline N steps. |
| Hover / Continue | Random 1-3 complete Hover -> stable hold -> Continue cycles. |
| Abort / Return | Random 1-2 complete Abort -> retreat completion -> Return cycles. |
| Combined | Random 1-2 of each cycle type, with shuffled cycle order. |

Saved seeds choose the cycle counts, order and spaced trigger positions within the base budget.
Starts wait for INSPECT and the previous full-cycle completion. Continue requires the existing
positional/speed conditions and continuous stable hold (default five seconds); Return waits for retreat
completion. The shared environment still owns physical transitions.

The collection uses **N + actual steps spent in complete maneuver cycles**, using the same scheduler
as stages 1 and 4. No historical duration estimate, extra calibration flight, reserve multiplier or
1,000-step rounding is needed. For N = 12,000 and a 2,000-step Abort/Return, the actual length is 14,000.
Cases share one base-budget batch and may produce different shard lengths. All planned cycles and the
base budget must finish. Cycle timeouts or the total cap min(3*N, 864,000) reject the attempt instead of
silently accepting fewer cycles. Hover cycles are bounded by twice the settle limit plus hold time;
Abort/Return cycles by twice the Abort limit.

**Demonstration admission is separate from full task qualification.** Low coverage alone is retained,
including safe Inspection flights. Safety violations, distance/pointing failures, unstable Hover,
failed/incomplete cycles or base budgets, excessive Abort response time and interrupted runs are excluded.
Ordinary braking or low speed alone is not a rejection. The original coverage/flight assessment is
saved alongside this admission decision; Stage 1/4 still require their fixed coverage threshold.
More time helps preserve inspection opportunities but does not guarantee high coverage or BC success.

Only missing family quotas are retried, for at most three rounds internally. Earlier excluded shards
and reasons remain saved. Native/recording/hash/shape failures stop the job rather than triggering
random replacement flights. Collection records four causal frames internally; Step 3 can still search
history lengths by rebuilding windows. Old manual collection-round/history preferences are ignored.
The page shows saved counts, family quotas, current episode/phase, base steps, actual maneuver steps and exclusions.

New manifests use **jwst-bc-demonstrations-v2**, `admission_policy: safe_demonstrations`, separate strict
`assessment.feasible` and `assessment.demonstration`, per-episode plans/budgets and rejection reasons.
Historical v1 datasets remain readable. Physics/action contracts omit episode duration, so unequal
shard lengths are compatible. Pre-action recording, seed-separated splits, phase-balanced training,
MLP architecture, shared 18-D state/6-D action, CSV schemas and camera/runtime lifecycle remain intact.

Step 4 now shows seven primary flight metrics, paired Hover/Continue and Abort/Return outcomes,
collapsed maneuver timing and dynamic per-policy scenario allocation. Recorded resultant impulse
is separate from historical per-axis effort; CSV, reward and controller rules are unchanged.

## BC stage source layout - 2026-09-30

BC stage implementations now reside in `autonomous/behavior_cloning/`, with p1/p2/p3/p4 prefixes.
`workflow.py` dispatches stages and supplies native/reference services. `run_cli.py` is the unified
public command entry; `run_bc_workflow.py` remains its allocated stage worker. Teacher ranking
belongs to p1, demonstration admission to p2, and model comparison/selection to p4. Shared cases,
metric calculations and the feature/model contract have one owner each. `environment/parameter_settings.py` owns shared Scripted/BC flight-control rules.
`behavior_cloning/automl_settings.py` owns BC training choices and TPE helpers.
`environment/thruster_actuation.py` remains the independent optional valve-physics module.

Output layouts are unchanged: learning/<task-id>/{optimize,collect,train,validate}, collection NPZs,
policy.pt checkpoints and per-flight metrics CSVs. Independent stages keep their existing result references.
This source reorganization does not change environment dynamics, scoring, data schemas, dashboard controls
or the Slurm/GPU route. Source fingerprints naturally change; resumed in-progress studies still require
their frozen source identity, while completed compatible datasets/checkpoints remain readable.

## BC Dashboard presentation - 2026-09-30

The four stage cards omit their former AutoML/PhysX/CUDA badges. Optimize shows a short maximum-step
description and automatically updated 50% / 30% / 70% trigger steps. Collect demonstrations shows a
dynamic scenario/episode table from the selected teacher's tested and validated families, balanced in
the same order as collection. Without a teacher, the four-family table is explicitly a preview.
Its circled help lists no Inspection maneuvers, 1-3 Hover cycles, 1-2 Abort/Return cycles and 1-2 of each
for Combined. Validate's circled help explains paired candidate batches and the separate final test.
Training's early-stop/resume paragraphs and Validate's long inline explanations are removed.

These are presentation changes. The API adds `collection_families` to its summary from frozen teacher
metadata; no flight, collection, scoring, training, recording or output-path rules change. Scripted gain
units remain s^-1 / s^-2, as confirmed against the existing controller equations.

## Unified command entry

[run_cli.py](launchers/run_cli.py) forwards Windows arguments over SSH or dispatches locally on Linux.
[cli_runtime.py](interface/cli_runtime.py) resolves saved/explicit settings and calls the same configuration,
learning and Slurm managers as Dashboard. There is no separate CLI flight loop or BC implementation.
CLI results default to `/data/scratch/<user>/cli/<headless|webrtc>/<policy>/<task-id>/`; BC learning uses
`headless/bc/`. Dashboard keeps its existing `jwst_dashboard` root. `interface/task_storage.py` owns
both layouts and generates `YYYYMMDD_HHMM_policy_operation_NNNN` IDs in America/New_York time,
with collision retries and safe legacy lookup. Slurm IDs, old result directories and artifact paths stay intact.
`--output` / `JWST_CLI_ROOT` override the CLI root; responses print the absolute task `directory`.
See [PowerShell and workstation commands](HOW_TO_USE.md#0-unified-powershell--workstation-cli).
Fresh continuous inspection is enabled; old explicit choices and teacher/model lineage remain visible.
`--dry-run` is read-only. Native GPU execution still requires deployment, valid inputs and scheduler approval.

### BC execution and selection consistency (2026-09-30)

- Shared flight ranges and parameter application live in `autonomous/environment/parameter_settings.py`;
  training choices and TPE helpers live in `autonomous/behavior_cloning/automl_settings.py`.
  `thruster_actuation.py` remains separate: it implements optional valve allocation/actuation physics.
- Collection retains variable episode lengths. Assessment uses the teacher's study budget for both policies,
  records the original model budget in `comparison.json`, and still rejects scene/physics/planning mismatches.
- Stage 1 and stage 4 share `compare_flight_times()` and `candidate_rank()` in `flight_evaluation.py`.
  Fixed safety/quality/maneuver gates come first; ranking uses equal weights for worst-family and mean-family
  matched time ratios. Lower error/effort break near ties. Policy reward remains display-only for new selection;
  historical reward receipts remain readable and are labelled separately. Final test seeds remain untouched until selection.
- BC worker setup reads one checkpoint payload on CPU, restores mission limits, then creates one network on
  the execution device. The temporary payload is released after controller construction; contract checks remain strict.
- One AutoML job loads/checks demonstration shards and fixes seed-disjoint splits once. It keeps immutable
  current frames and lazily caches only the current history length. Each candidate has fresh weights, optimizer,
  normalization and sampling seed. Complete resume skips data preparation when no candidate needs training.
- CLI flags, output folders, raw CSV schemas and native Slurm/PhysX execution routes are unchanged.
  Source fingerprints change after this refactor; in-progress studies keep their existing identity guard.

Native BC flight startup is bounded separately from its simulation budget: no status receipt within 180 seconds
fails the batch and retains all outputs. The launcher writes a Python traceback every 60 seconds during Isaac
initialization; this diagnostic stops once initialization returns. Normal flight time still uses the job budget.

Resource samples retain normal early safety terminations as measured execution, without accepting the policy.
They scale from actual saved control steps and repeat short episodes through the measurement window.
Missing, stopped, partial or zero-row samples remain errors; the flight qualification gates are unchanged.
