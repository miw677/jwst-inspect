# JWST Code Structure and Function Guide

## Test artifact paths

`interface/test_output.py` owns `TestOutput.named` (read-only unique path selection) and `prepare`
(directory creation; fresh invocations refuse collisions). It does not change normal `TaskStorage` paths.
`tests/conftest.py` configures default pytest XML/log/cache/temp locations and writes the final exit status.
Explicit pytest paths stay authoritative. `launchers/run_test.py:main` wraps an ad-hoc command with isolated
output/temp environment, console logging and an exit-status receipt. `Qualifier` uses the same layout;
its Slurm tests join the session using standard pytest flags. `qualify/report.py:publish` accepts new and
old layouts while preserving flat team publication. Gates, recipes, histories and flight schemas are unchanged.


## Configuration parity correction — 2026-10-15

`isaac_simulation_adapter.run_interactive_session` clears the previous regional-history override before
applying a new Start draft. `cli_runtime.flight_config` passes explicit scene overrides separately to
`run_config.apply_to_args`: migrate the saved configuration first, apply scene/default and explicit
overrides, then user `--set` edits and final compatibility checks. Saved explicit physics is not reset.
Roman remains original Total NBV with its own labels; a regional BC flight (any saved model, JWST/Solar) flies
the checked 95 % target and never a timed close-up (`flight_control.require_bc_flight_settings`).

## Group 2 option delivery update — 2026-10-15

New managed captures use the shared `capture.option=optionA|optionB|both` selector, exposed as
`--group2-option A|B|both` in CLI and Image delivery in Dashboard/Isaac. The default is A. Automatic and
manual captures create only selected option roots through `task_storage.group2_run_paths`; enabled U2
belongs only to optionA. `Group2Capture` renders once; both shares capture IDs and source-flight/session
identity. A writes `frames.csv` plus camera `labels.csv`; B writes `pairs.csv` plus GT for JWST/Solar.
`Group2Storage` and `ManualCaptureStorage` own publication and retention; managed manual folders use
`step_<step>_<capture-id>/`. `capture_delivery` owns compact tables and calibrated camera-pose/motion labels;
`delivery_export.export_delivery` owns portable A/B exports and answer-free test inputs, and
`component_gt.export_factory` preserves the B entry point. Older paths and wide `flight_data.csv`
descriptions below apply to legacy archives, not new option roots. Full-step telemetry and flight gates
are unchanged. See [the current output contract](../interface/group2/README.md).

**Source coverage:** Per-module references below cover the shared runtime and subsequent BC additions; line pointers follow current local source.

This guide maps the current Python source to its responsibilities and entry points. Each file's responsibility appears beside it on one line in the tree. Section 2 explains the Group 3 core and the supporting folders; Section 3 provides the detailed reading flows and function tables.

[1. Folder and file structure](#structure) · [2. Folder responsibilities and Group 3 focus](#group3-focus) · [3. Per-module reading flow and function reference](#function-reference)

<a id="structure"></a>

## 1. Folder and file structure

The tree lists authored source, supporting documentation, scripts and resources. Package markers, tests, reference-guide documents, caches and generated run contents are omitted. `output/` is the local result area; workstation launchers can select a different result root.

```text
jwst_code/
├─ autonomous/                              # Group 3 task, policy and learning core
│  ├─ environment/
│  │  ├─ flight_loop.py                    # Shared episode execution and control-step command boundary
│  │  ├─ parameter_settings.py             # Shared flight controls, ranges, units and application
│  │  ├─ definitions.py                    # State/configuration and observation/action contracts
│  │  ├─ flight_math.py                    # Geometry, camera transforms and braking calculations
│  │  ├─ orbital_dynamics.py               # Target-relative gravity and Solar force/torque math
│  │  ├─ thruster_actuation.py             # Optional published-valve allocation and fuel accounting
│  │  ├─ task_rules.py                     # Flight phases, safety, coverage, rewards and termination
│  │  ├─ nbv_planner.py                    # Inspection goal scoring, retention and reselection
│  │  ├─ surface_survey.py                 # Regional visibility, coverage and safe-shell goals
│  │  ├─ surface_visibility_gpu.py         # Shared float64 GPU occlusion backend for BC batches
│  │  ├─ viewpoint_goals.py                # Batched exported viewpoint goals: guidance, arrival, dwell and timeout
│  │  └─ inspection_environment.py         # Authoritative task state, physical-step evaluation and reset
│  ├─ controllers/
│  │  ├─ scripted_controller.py
│  │  ├─ guided_scripted_controller.py     # Learning teacher: Scripted plus per-row viewpoint guidance inputs
│  │  ├─ manual_controller.py              # Temporary physical control, braking and attitude hold
│  │  ├─ bc_controller.py                 # Stateless BC inference for every mission phase
│  │  └─ ppo_controller.py
│  ├─ ppo/
│  │  ├─ training_config.py               # Validated training recipe and dependency metadata
│  │  └─ recovery.py                      # Owned-process interruption and checkpoint recovery evidence
│  ├─ behavior_cloning/
│  │  ├─ runtime_dependencies.py           # Personal search add-ons and worker dependency preflight
│  │  ├─ automl_settings.py                # BC training choices and TPE sampling helpers
│  │  ├─ workflow.py                      # Stage dispatch and verified artifact identity; injected flight runner
│  │  ├─ workflow_checkpoint.py           # CPU-only plans, case/stage commits and single-writer ownership
│  │  ├─ training_checkpoint.py           # Atomic epoch generations, optimizer and RNG recovery
│  │  ├─ training_data.py                 # GPU-resident rows or bounded pinned transfer buffers
│  │  ├─ batch_hooks.py                   # Batched policy inputs, labels and recovery perturbations
│  │  ├─ batch_flight.py                  # Shared tensor flight execution and bounded recording
│  │  ├─ p1_automl_search.py               # Teacher TPE search, baseline comparison and qualification
│  │  ├─ p2_collect_demonstrations.py      # Case plans, actual maneuver budgets, safe collection and replacement
│  │  ├─ p2_dataset.py                    # Stored policy inputs with clean labels in verified episode shards
│  │  ├─ p3_automl_search.py               # Stage 3 dispatch, TPE search, pruning and candidate shortlist
│  │  ├─ p3_train.py                      # One-model training, relabelled copies, feedback probes and held-out action test
│  │  ├─ feedback_probes.py               # Feedback-sensitivity probes against the memoryless teacher (publication gate)
│  │  ├─ expert_relabel.py                # Perturb stored inputs off the teacher's trajectory; memoryless teacher labels
│  │  ├─ p4_dagger.py                     # Optional BC rollout, teacher labels and aggregate retraining
│  │  ├─ p5_validate_flight.py             # Candidate selection, final paired assessment and capability status
│  │  ├─ p5_region_checks.py               # Post-publication component launch and command-flow checks
│  │  ├─ bc_model.py                      # Input contract, derived feature frame, two-head MLP and checkpoint loading
│  │  ├─ flight_cases.py                  # Shared experiment validation and maneuver scheduling
│  │  └─ flight_evaluation.py             # Shared flight metrics and fixed acceptance conditions
│  ├─ evaluation/
│  │  ├─ artifact_io.py                   # Atomic result JSON and explicit non-finite value handling
│  │  ├─ coverage_validation.py           # Independent CPU geometry/trajectory checks and artifacts
│  │  ├─ metrics.py                       # All-policy episode statistics and gate checks
│  │  └─ recorder.py                      # All-policy CSV/manifest recording and one shared run gate
│  └─ scenes/
│     └─ simple_scene.usd
│
├─ interface/                               # Engine, data, UI and workstation connections
│  ├─ flight_tasks.py                     # Shared flight submission, controls and saved results
│  ├─ learning_tasks.py                   # Learning jobs, ownership checks and registered history
│  ├─ learning_results.py                 # Shared saved-result readers for CLI and Dashboard
│  ├─ workstation_backend.py              # GPU worker dispatch and stream-port ownership
│  ├─ run_config.py                         # Shared run defaults, validation and launcher conversion
│  ├─ flight_control.py                    # Shared durable commands and expiring manual input
│  ├─ flight_session.py                    # Durable Start/Close protocol and independent flight records
│  ├─ learning_requests.py                  # Shared BC settings, input selection and time budgets
│  ├─ policy_registry.py                    # Register policy names and their integration modules
│  ├─ task_storage.py                       # Minute task IDs, CLI folders and safe legacy result lookup
│  ├─ runtime_assets.py                     # Resolve and verify pinned cross-team runtime copies
│  ├─ runtime_assets.json                   # Complete deployment inventory; original BC baseline stays separate
│  ├─ published_assets.json                 # Pins of published versions a wrapper reads in place (jwst_eval)
│  ├─ isaac/
│  │  ├─ isaac_scene_loader.py              # Assemble the selected scene, Inspector and camera paths
│  │  ├─ isaac_physx_bridge.py              # Shared native environment config, rigid-body state and PhysX steps
│  │  ├─ isaac_contact_monitor.py           # Session-only native contact evidence; unknown when unavailable
│  │  ├─ isaac_camera_display.py            # Manage cameras, guides, display restoration and physics guards
│  │  ├─ isaac_flight_controls.py           # Native Flight controls panel and input callbacks
│  │  ├─ isaac_lighting.py                  # Session-only Inspector lamp and scene-fill brightness
│  │  ├─ isaac_solar_overview.py            # Near/solar views, bottom-right controls, native fill and labels
│  │  ├─ native_flight_runner.py          # Owned BC case execution, durable receipts and bounded cleanup
│  │  ├─ region_flow_driver.py            # Deliver a region check flow's commands inside one native flight
│  │  ├─ isaac_bc_cases.py                # Complete-case snapshots from the original native episode lifecycle
│  │  ├─ bc_search_runner.py              # GPU batch launch, case merge and real resource samples
│  │  ├─ isaac_bc_search.py               # Shared native scene assembly for BC GPU batches
│  │  ├─ isaac_learning.py                # BC/DAgger sample and assessment callbacks
│  │  ├─ isaac_ppo_training.py            # Native PPO training environment and runner adaptation
│  │  ├─ isaac_simulation_adapter.py        # Shared flight assembly, callbacks and reusable native sessions
│  │  ├─ runtime_bootstrap.py               # Shared Isaac versions/cache setup without early Torch or Kit imports
│  │  └─ isaac_policy/
│  │     ├─ isaac_scripted.py               # Construct the core Scripted controller
│  │     ├─ isaac_ppo.py                    # Connect the Isaac environment to core PPO inference
│  │     └─ isaac_bc.py                     # Restore checkpoint actuator scaling and attach core BC
│  ├─ group1/
│  │  ├─ group1_adapter.py                  # Load the Group 1 composition and read its scene/zone contract
│  │  ├─ asset_baseline.py                  # Verify frozen hashes and resolve in-memory USD references
│  │  ├─ asset_lock.json                    # Original vehicle/content identity for BC compatibility
│  │  ├─ group1_inspector.py                # Pinned mass, inertia, COM, optics and owned wrench and lighting adaptation
│  │  ├─ group1_survey.py                   # Semantic mesh remapping and optical calibration
│  │  ├─ group1_solar_system.py             # Validated Solar v3 reference paths and background
│  │  ├─ group1_solar_dynamics.py           # Read published Solar inputs and sample forces in the relative frame
│  │  ├─ viewpoint_table.py                 # Build, read and verify a scene's exported viewpoint table
│  │  ├─ scene_composition.py               # Compose one scene mode in memory (pxr only) and compare two modes
│  │  ├─ viewpoint_table_jwst.json          # Generated JWST viewpoint table (301 witness views)
│  │  ├─ viewpoint_table_jwst_eval.json     # Generated JWST evaluation table (the JWST table_sha256, v3 pins)
│  │  └─ group1_scene/
│  │     ├─ jwst_scene.usda                 # Published JWST plus published Inspector and the original overview camera
│  │     ├─ jwst_eval_scene.usda            # Published JWST v3 read in place under Group 1's evaluation lighting
│  │     ├─ roman_scene.usda                # Independent Roman v3 target composition
│  │     ├─ inspector.usda                  # Published visual reference; runtime authors physics and optics
│  │     ├─ solar_scene.usda               # Compose published JWST, our satellite, cameras and background
│  │     ├─ inspector_profile.json          # Reviewed published specification values and source hash
│  │     └─ solar_system.usda               # Background bodies and lighting
│  ├─ group2/
│  │  ├─ group2_reader.py                   # Read Factory datasets and validate paired frame metadata
│  │  ├─ group2_adapter.py                  # Convert supplied predictions/snapshots to the shared state contract
│  │  ├─ group2_capture.py                  # Capture RT/PT pairs at the Inspector's physical pose
│  │  ├─ render_profiles.py                 # Path-traced wait and render profiles (legacy, production_v1) of the capture
│  │  ├─ manual_capture.py                 # Permanent manual photos and image-linked flight CSV
│  │  ├─ group2_storage.py                  # Store/retain paired images and export flight_data.csv
│  │  ├─ u2_recording.py                    # Passive real-flight packages and copies of original numerical records
│  │  ├─ u2_native_validation.py            # Validate actual-flight packages and causal observation windows
│  │  ├─ u2_validation.py                   # Shared contracts and native/parallel/synthetic validation dispatch
│  │  └─ u2_handoff.py                      # Explicit offline fixture generator; no native flight control
│  ├─ cli_runtime.py                       # Map terminal options to shared flight/learning task managers
│  ├─ dashboard/
│  │  ├─ dashboard_web.py                   # Serve the page, HTTP controls, telemetry, images and downloads
│  │  ├─ dashboard_workstation.py           # CPU API session startup, ownership, reuse and shutdown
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
│  ├─ run_ppo_training.py                 # Managed PPO training, continuation and recovery-test CLI
│  ├─ run_bc_workflow.py                    # Run selected learning stages inside one GPU Slurm allocation
│  ├─ run_gpu_task.py                      # Internal coordinator, resource samples and allocated workers
│  ├─ run_cli.py                            # Unified SSH/local CLI using shared configuration and Slurm
│  └─ run_dashboard.py                      # Start the Dashboard HTTP API
├─ sbatch/
│  ├─ run_gpu.sh                            # Internal CPU/GPU resource worker environment
│  ├─ run_dashboard.sh                      # Start/reuse/stop the workstation CPU API job
│  ├─ run_webrtc.sh                         # Launch a standalone streamed flight in a Slurm allocation
│  ├─ eintr_shim.c                          # Preloaded into the stream worker: restart epoll waits the GPU share governor interrupts
│  └─ run_batch.sbatch                      # Launch a headless Slurm flight
├─ output/                                  # Default local results; workstation launchers select other roots
├─ tests/                                   # Tests organized by source folder/module, plus integration checks
├─ code_explain/                            # Detailed team reference notes
├─ HOW_TO_USE.md                            # Start, stop, options and saved-result locations
└─ README.md                                # Package overview and development map
```

The tree includes the authored runtime modules. Full function details follow in Section 3.

<a id="group3-focus"></a>

## 2. Folder responsibilities and Group 3 focus

### 2.1. autonomous/ — Group 3's task, policy and evaluation core

**Start with `autonomous/environment/` to understand or change the inspection task.** It defines what the spacecraft observes, the task rules, navigation goals, maneuver history and how a flight progresses. Develop the policy itself in `controllers/`, and change numerical evaluation or recording in `evaluation/`. These are the main working areas for Group 3; routine algorithm work does not require understanding the Dashboard internals.

```text
autonomous/
├─ environment/   # State, mathematics, task rules, NBV, maneuvers and the episode loop
├─ controllers/   # Policy implementations that produce force/torque actions
├─ evaluation/    # Metrics calculation and numerical recording
└─ scenes/        # Group 3's Simple scene for development
```

**How the core files divide the work**

| File | What it owns | How it works with the other files |
| --- | --- | --- |
| [environment/definitions.py](#definitions) | State and configuration dataclasses, units, the 18-D observation, 6-D action and telemetry fields. | Gives the environment, controllers and recorder the same data contract. Defines and packages values; it does not choose a flight action. |
| [environment/flight_math.py](#flight-math) | Vector/quaternion operations, camera transforms, motion geometry, braking formulas and applied-action effort. | Supplies reusable calculations to the environment and controllers. It keeps no phase, coverage or episode history. |
| [environment/task_rules.py](#task-rules) | Coverage, safety, reward, success, termination, phase-progress rules and allowed user maneuvers. | Evaluates the state supplied by the environment and returns results. The environment retains the history; the controller does not repeat these rules. |
| [environment/nbv_planner.py](#nbv-planner) | Candidate scoring, a locked next-view direction and goal reselection. | Reads the environment's coverage and selects where to inspect next. It returns a goal, not thrust or torque. |
| [environment/inspection_environment.py](#inspection-environment) | Reset, task history, delayed actions, step evaluation, Hover/Abort/Return state, coverage cycles and telemetry. | Coordinates definitions, mathematics, rules and NBV. It prepares controller inputs and a single telemetry snapshot; the injected engine adapter advances real physics. |
| [environment/flight_loop.py](../autonomous/environment/flight_loop.py) | Shared episode execution and the control-step command boundary. | Calls the environment, selected controller and recorder in one order; engine/camera work arrives through callbacks. |
| [controllers/scripted_controller.py](#scripted-controller) | Scripted translation and attitude control for inspection and manual maneuvers. | Turns the observation and environment guidance into six normalized force/torque commands. It computes how to fly toward a goal, without maintaining another coverage or task history. |
| [controllers/ppo_controller.py](#ppo-controller) | Compatible saved PPO model loading and action inference. | Uses the same observation/action contract. Explicit Hover/Abort/Return maneuvers reuse Scripted control; normal inspection uses the PPO actor. Training is separate in `autonomous/ppo` and `interface/isaac/isaac_ppo_training.py`; BC has its own core controller. |
| [evaluation/metrics.py](#metrics) | Cumulative episode measurements and success summaries. | Consumes step telemetry through one accumulator used both online and for CSV recomputation. It calculates results; it does not write the run's output files. |
| [evaluation/recorder.py](#recorder) | Step/episode CSV writing, live telemetry, status and provenance. | Receives actual step records, delegates numerical summaries to metrics.py and saves them. It does not implement a second set of metric formulas. |

`scenes/simple_scene.usd` supplies the basic development scene. The same task and policy code can run against Group 1's published scene through the scene adapter.

**How one control step connects these files**

1. The common loop in `environment/flight_loop.py` honors control requests and obtains the current observation and guidance. Task data follows the contract in `definitions.py`.
2. The selected controller computes the six action values. Scripted uses navigation/pointing guidance and flight math; PPO normally uses its loaded actor. A planner goal and a controller action are different outputs.
3. The environment applies action limits and delay. The Isaac adapter applies the resulting force/torque, advances physics and supplies the new real state.
4. The environment uses flight math and task rules to evaluate the new state, update maneuver/coverage history and update eligible NBV goals. It then builds the step's telemetry snapshot once.
5. The recorder saves that real step and feeds the metrics accumulator. `telemetry.csv` keeps the flight history; `episodes.csv` keeps one cumulative summary per episode. The loop continues to the requested end even when task success becomes true.

For further policy development, first use or extend the environment's existing state and observation contract, then implement the model/control behavior in `controllers/`. Changing a policy does not require copying the environment, metrics or interface runtime. A new policy still needs a small registry/form/construction connection; a changed observation, action or model-file contract needs matching adapter updates.

`environment/parameter_settings.py` owns shared flight parameters;
`behavior_cloning/automl_settings.py` owns BC training choices and TPE sampling. `behavior_cloning/` owns the five numbered stages,
feature encoding, shared cases/evaluation and workflow services. CLI modules handle arguments and allocation
checks; they contain no stage algorithm. All flight execution still converges on
the existing shared loop; see Section 5 of the execution guide and the commands in HOW_TO_USE.md.

### 2.2. Other folders — engine, team data, interface and launch support

These folders connect the autonomous core to external systems. They handle access, presentation and execution rather than owning a second set of Group 3 flight rules.

| Folder | Responsibility |
| --- | --- |
| `interface/isaac/` | Connect the core to Isaac Lab/PhysX: load scenes, read real body state, apply forces/torques, display cameras and execute the shared flow. Only `isaac_policy/` contains policy-specific construction adapters. |
| `interface/group1/` | Load Group 1's published world/assets and validate zone geometry, then pass those scene values to core rules. Shared across policies. |
| `interface/group2/` | Read external datasets/predictions, capture paired RT/PT images, retain archives and export image-associated records. Shared across policies; it owns no flight policy or NBV history. |
| `interface/dashboard/` | Provide one page/API, settings validation, controls and flight/job management. Only `dashboard_policy/` describes policy-specific controls; the rest is common. |
| `gpu/` | Shared account limits, bounded measured profiles, checked plans and Slurm job lifecycle. |
| `launchers/` | Start the common simulation or Dashboard API from Python; pass the selected policy to its registered adapter. |
| `sbatch/` | Start/reuse/stop the CPU API or launch a Slurm WebRTC/headless flight. These scripts handle workstation execution, not flight decisions. |
| `output/` | Store generated run results when the local output root is used. Workstation launchers may select a writable personal scratch location instead. |

Routine changes to task rules or policy algorithms do not require rewriting these services. If the core's data contract or native-engine requirements change, adjust the affected adapter. See `HOW_TO_USE.md` for startup commands.

<a id="function-reference"></a>

## 3. Per-module reading flow and function reference

Functions follow their definition order in each source file. Qualified names retain their class or enclosing function, and `@get` / `@set` distinguish property accessors. Line numbers refer to this snapshot; use the function name after later edits. Private helpers, constructors, nested functions and protocol methods are included; dataclass-generated methods are not counted as handwritten definitions.

**Reading order** describes how the file is organized. **Functional flow** describes its actual responsibilities and lifecycle, including callbacks, branches and cleanup; it is not an instruction to execute every function in table order. Each source link opens the implementation for complete signatures, defaults and types.

<a id="definitions"></a>

### 3.1. `autonomous/environment/definitions.py`

**Source:** [autonomous/environment/definitions.py](../autonomous/environment/definitions.py) · 679 lines · 17 functions

**Responsibility:** Shared data contracts and configuration for the Group 3 task core.

**Policy use:** `Shared`.

**Reading order:** Observation/action constants and enums → configuration dataclasses → state/result dataclasses → array helpers → observation and telemetry builders.

**Classes / data structures:** `MissionPhase`, `Maneuver`, `TerminationCode`, `RewardWeights`, `FreeFlyerConfig`, `ScriptedControllerConfig`, `TargetRelativeState`, `MissionProgress`, `MissionEvaluation`.

**Functional flow**

1. Dataclass construction invokes `FreeFlyerConfig.__post_init__()` to reject invalid parameters. The orbit-radius and angular-braking properties calculate derived values when read.
2. `TargetRelativeState.to_policy_observation()` broadcasts scalar mission signals, then delegates to `build_observation()` and its array helpers. Position, orientation and velocity remain one shared contract for every policy.
3. `build_telemetry()` packages values already calculated by the environment; it does not evaluate the task again. Dataclasses such as `MissionProgress` and `MissionEvaluation` carry results even though their generated constructors are not listed below.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `RewardWeights.__post_init__` | Method | 157 | Keep signed maneuver settings valid for both direct Python use and Dashboard runs. |
| `FreeFlyerConfig.__post_init__` | Method | 286 | Check configuration constraints before the task uses these values. |
| `FreeFlyerConfig.validate_close_up_radius` | Method | 412 | Require an explicit close-up radius strictly between keep-out + tolerance and standoff - tolerance. |
| `FreeFlyerConfig.close_up_target_radius_m` | Method | 427 | Close-up radius in metres; the default sits midway between the keep-out shell and the standoff. |
| `FreeFlyerConfig.abort_orbit_radius_m` | Method | 432 | Place the holding circle beyond clearance with room remaining inside the outer safety boundary. |
| `FreeFlyerConfig.angular_braking_angle_rad` | Method | 438 | Conservative scalar stop angle plus two degrees and configured physical-actuator delay. |
| `FreeFlyerConfig.braking_reserve` | Method | 451 | Retain 20 percent braking headroom for pulsing/control tracking on physical valves. |
| `FreeFlyerConfig.settled_speed_tolerance_mps` | Method | 456 | Require near-zero motion relative to the physical vehicle's smaller speed envelope. |
| `FreeFlyerConfig.braking_delay_s` | Method | 461 | Inspector planning includes transport/control delay, plus valve delay when valves are selected. |
| `ScriptedControllerConfig.__post_init__` | Method | 506 | Check the propellant-saving settings; the remaining fields are checked by the run configuration. |
| `TargetRelativeState.to_policy_observation` | Method | 537 | Build (N, 18) observations, broadcasting scalar coverage/abort inputs. |
| `as_float_array` | Function | 582 | Convert numeric or boolean arrays to floats using their existing backend. |
| `_concatenate` | Function | 588 | Join observation components using their existing array backend. |
| `_as_column` | Function | 598 | Turn one (N,) signal into an (N, 1) observation column. |
| `_broadcast_signal` | Function | 604 | Expand one scalar mission signal to the kinematic batch size. |
| `build_observation` | Function | 618 | Assemble (N, 18) policy observations in the OBS_* field order. |
| `build_telemetry` | Function | 667 | Pack required telemetry fields and the observation version for recording. |
<a id="flight-math"></a>

### 3.2. `autonomous/environment/flight_math.py`

**Source:** [autonomous/environment/flight_math.py](../autonomous/environment/flight_math.py) · 351 lines · 16 functions

**Responsibility:** Provide shared vector, quaternion, camera, circle-following, braking and applied-action effort calculations without retaining task history.

**Policy use:** `Shared`.

**Reading order:** Array helpers → fixed-circle geometry → rotations/directions → sphere/cone sampling → camera transforms/pointing → braking and action effort.

**Functional flow**

1. Functions are called independently as needed. `compute_camera_pointing()` reuses quaternion rotation; `compute_torque_and_braking()` reuses the angular stopping formula. There is no whole-module simulation loop.
2. `orbit_plane_normal()` constructs a fixed plane from the arrival direction and prior tangent velocity; `circular_orbit_velocity()` follows that plane. The environment stores the plane and chooses the phase; the controller converts desired velocity to actions.
3. Camera matrices here use column vectors; the Isaac camera adapter handles USD's matrix convention. Effort integrates absolute applied force and torque over time, in N·s and N·m·s; these quantities are not fuel or energy estimates.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `array_norm` | Function | 22 | Reduce one axis to its Euclidean norm using NumPy or Torch. |
| `array_sum` | Function | 34 | Sum and remove one axis of a NumPy array or Torch tensor. |
| `array_where` | Function | 41 | Select values elementwise with NumPy/Torch broadcasting. |
| `orbit_plane_normal` | Function | 57 | Build a fixed circle-plane normal from Torch (N, 3) arrival positions and prior tangent velocities. |
| `circular_orbit_velocity` | Function | 75 | Return Torch (N, 3) circle-following velocity with radial and fixed-plane position correction. |
| `rotate_vectors_xyzw` | Function | 94 | Rotate body-frame vectors into world axes using unit XYZW quaternions. |
| `rotation_matrix_to_quaternion_xyzw` | Function | 113 | Convert Torch body-to-world rotation matrices (N, 3, 3) to unit XYZW (N, 4). |
| `direction_to_target` | Function | 170 | Return the unit direction from Inspector position to the visual target. |
| `relative_motion_geometry` | Function | 182 | Compute distance and motion relative to the task origin (Torch). |
| `fibonacci_sphere` | Function | 208 | Return count approximately uniform unit directions on a sphere. |
| `sample_directions_in_cone` | Function | 226 | Sample unit directions uniformly in solid angle inside a cone (Torch). |
| `camera_world_transform` | Function | 259 | Compose camera-to-body and body-to-world transforms with NumPy. |
| `compute_camera_pointing` | Function | 283 | Compute actual camera direction, pointing error and alignment (Torch). |
| `angular_braking_angle` | Function | 307 | Return ideal full-torque stopping angle plus a fixed allowance, in radians. |
| `compute_torque_and_braking` | Function | 316 | Derive linked actuator torque and braking regions from scalar parameters. |
| `applied_action_effort` | Function | 340 | Integrate absolute applied force/torque over one control step (Torch). |

<a id="task-rules"></a>

### 3.3. `autonomous/environment/task_rules.py`

**Source:** [autonomous/environment/task_rules.py](../autonomous/environment/task_rules.py) · 308 lines · 13 functions

**Responsibility:** Shared task rules for the Group 3 environment and all of its policies.

**Policy use:** `Shared`.

**Reading order:** Maneuver contracts → array helpers → scene-radius configuration → coverage and command/success rules → progress → safety and orbit completion → cycle completion → termination codes → one-time and total reward.

**Functional flow**

1. `update_mission_progress()` calculates phase and directional coverage results. The environment separately calls `evaluate_safety_and_outcome()`, then uses the reward, termination and cycle helpers; they are not one automatically chained function.
2. `FLIGHT_COMMAND_PHASES` supplies the same eligibility rules to controls and execution. `episode_success()` requires cumulative unique coverage above the configured threshold (95% by default), no episode-wide safety violations and completion of every accepted abort. Success is independent of ending the episode, except under the optional `stop_on_coverage_target`, where the environment ends the flight on its first qualified success row.
3. Coverage is a sampled-direction proxy, not measured image visibility or mesh occlusion. Scene loading remains in Group 1; this module only receives zone radii. A completed coverage cycle resets cycle history later in the environment, not inside these rules.
4. `orbit_cruise_complete()` supplies the shared arrival-and-motion test for Abort and both inspection resumes. The environment owns one-time settlement; `compute_maneuver_reward()` maps its events to signed scores, and `compute_reward()` combines those scores with the appropriate flight and safety terms.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_copy_array` | Function | 42 | Copy a NumPy array or Torch tensor before changing its entries. |
| `_constant_bool_mask` | Function | 47 | Return all-true or all-false values with the reference boolean array's shape. |
| `derive_config_from_scene_zones` | Function | 59 | Derive a new task configuration from supplied scene radii in metres. |
| `visible_patch_mask` | Function | 90 | Return a boolean (V, P) mask for V views and P proxy surface directions. |
| `allowed_flight_commands` | Function | 113 | Expose legal user maneuvers; the environment rechecks these rules at the execution boundary. |
| `episode_success` | Function | 121 | Evaluate cumulative success for scalars or arrays, independently of episode termination; `stop_on_coverage_target` ends a flight on it in the environment. |
| `update_mission_progress` | Function | 126 | Calculate this step's phase, abort, hold counter and coverage results. |
| `evaluate_safety_and_outcome` | Function | 184 | Return per-environment safety flags, success flags and termination state. |
| `orbit_cruise_complete` | Function | 221 | Confirm radius, settled radial motion and actual cruising for all three orbit-entry requests. |
| `cycle_completion_mask` | Function | 235 | Return (N,) flags for a completed continuous-inspection coverage cycle. |
| `compute_termination_codes` | Function | 249 | Return (N,) numeric termination codes with the step counter's backend/type. Never `MISSION_SUCCESS`: the environment writes that code itself under `stop_on_coverage_target`. |
| `compute_maneuver_reward` | Function | 267 | Sum signed one-time outcomes from (N, 4) event arrays; the environment prevents repeated settlement. |
| `compute_reward` | Function | 276 | Return the shared per-step score for any controller. |

<a id="nbv-planner"></a>

### 3.4. `autonomous/environment/nbv_planner.py`

**Source:** [autonomous/environment/nbv_planner.py](../autonomous/environment/nbv_planner.py) · 232 lines · 9 functions

**Responsibility:** NBV candidate scoring, goal locking and reselection for the inspection task.

**Policy use:** `Shared`.

**Reading order:** Array helpers → candidate scoring/selection → planner initialization/reset → goal locking → per-step goal update.

**Classes / data structures:** `NBVPlanner`.

**Functional flow**

1. `NBVPlanner.__init__()` creates fixed candidate directions using `fibonacci_sphere()`. `select_and_lock_goal()` calls `select_next_view()`, which scores new proxy coverage against angular travel and stores the selected direction.
2. `update_locked_goal()` reselects only eligible INSPECT environments whose goal has been reached or exhausted. Initial states and new coverage cycles explicitly request a goal through the environment. Rows passed as `exclude` (those flying an exported viewpoint goal) keep their goal and patrol map.
3. The planner reads the environment's coverage history and reuses `visible_patch_mask()`. After a completed noncontinuous survey, a private revisit map supplies fresh navigation gains while official coverage stays full. Only INSPECT advances this map; `reset()` clears the selected episodes' history.
4. It returns navigation directions; it does not calculate thrust, torque or camera attitude, and does not change measured coverage or mission-cycle counts.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_clip` | Function | 26 | Limit values using their existing NumPy or Torch backend. |
| `_arccos` | Function | 33 | Return angles in radians using the input's array backend. |
| `_any` | Function | 42 | Reduce a boolean array along one axis. |
| `_argmax` | Function | 49 | Return the first maximum's index along one axis. |
| `select_next_view` | Function | 59 | Choose one deterministic next-best-view direction per environment. |
| `NBVPlanner.__init__` | Method | 129 | Create fixed candidates and empty goals on the requested device. |
| `NBVPlanner.reset` | Method | 148 | Clear selected episodes' navigation history; the environment then assigns initial goals. |
| `NBVPlanner.select_and_lock_goal` | Method | 156 | Select and store goals for the specified environments. |
| `NBVPlanner.update_locked_goal` | Method | 184 | Check existing goals and reselect only where INSPECT requires it. |

<a id="inspection-environment"></a>

### 3.5. `autonomous/environment/inspection_environment.py`

**Source:** [autonomous/environment/inspection_environment.py](../autonomous/environment/inspection_environment.py) · 1702 lines · 63 functions

**Responsibility:** Group 3 inspection state, close-up maneuvers, actuator processing and reset/step evaluation.

**Policy use:** `Shared`.

**Reading order:** Initialize/reset → observation and controller inputs → manual commands/phase snapshot → delayed actions → step evaluation and maneuvers → coverage cycles → recording access. The caller drives these methods from `autonomous/environment/flight_loop.py`.

**Classes / data structures:** `InspectionEnvironment`.

**Functional flow**

1. `request_flight_command()` checks the current phase at a real control boundary. Hover saves that position as a fixed target; Abort preserves the prior tangent direction. Invalid or stale commands are rejected instead of waiting for a later phase.
2. `step()` first checks its step cache, then advances task state. It enables ordinary scoring on the first INSPECT step; this per-environment flag stays on until reset, while safety penalties always apply. `_calculate_step_metrics()` measures effort/pointing, settles pending maneuver outcomes and computes reward. The environment then updates cumulative coverage and safety/success and builds telemetry. `_build_step_telemetry()` is the single complete snapshot builder; events and cycle coverage are recorded before their per-step clearing or rollover.
3. Arrival first fixes the outer-circle plane or resumes inspection control. `_settle_maneuver()` then confirms real cruise motion, or the fixed Hover point and speed, before emitting a one-time outcome. Safety is checked before success. Hover, outer orbit and return keep the episode clock and history; success does not stop the flight unless `stop_on_coverage_target` is on: then `_coverage_target_stop()` ends it as `mission_success` on the first row where `episode_success()` holds on station (INSPECT or HOLD) under automatic control, with no request, active component task, scheduled abort or close-up outstanding and no other ending on that step. The code is written before the snapshot is built and `terminated` is raised only after the survey, viewpoint goals and cycles have seen the row running, so that row equals the unstopped flight's apart from its code.
4. `autonomous.environment.flight_loop.run_inspection()` resets the episode, honors pause/stop, consumes a maneuver, calls the pre-action callback, obtains controller inputs, calls `act()`, advances the native environment, converts telemetry, calls the post-action callback and appends the record. It ends the episode through the recorder and validates public episode IDs across engine automatic resets.
5. Capture and platform updates are injected callbacks. This module does not import Isaac, Group 2 or the Dashboard to implement those services.
6. Every controller-input dict also carries `region_mode`, `target_attitude_valid` and `target_attitude` (N, 4 XYZW, identity on invalid rows): from the live `SegmentNBVPlanner.attitude_guidance` while it is active, from `ViewpointGoals.target_attitude` on rows flying an exported viewpoint goal, otherwise Total (False, False). Only an environment built with `viewpoint_camera=` (GPU BC batches; refused together with a live regional module) accepts `request_viewpoint_goal()` / `clear_viewpoint_goal()`, on addressed automatic Inspect/Hover rows without close-up, reserve or command delay. It never starts a Hover for a goal and refuses Continue while a completed final goal is active. `attitude_polar_cap` marks rows whose target attitude used the pole-cap rule; `hover_superseded_event` / `hover_superseded_command` record a Continue or Abort that replaced an unsettled Hover. The viewpoint and superseded fields reach `telemetry.jsonl` only; `telemetry.csv` keeps its 118 columns.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `InspectionEnvironment.__init__` | Method | 53 | Allocate task arrays; reset() selects the initial state and navigation goal. |
| `InspectionEnvironment.reset` | Method | 219 | Reset selected task histories and return initial kinematics for the caller to write into physics. |
| `InspectionEnvironment.build_policy_observation` | Method | 324 | Build the shared (N, 18) policy observation from kinematics and current task history. |
| `InspectionEnvironment._delay_observation` | Method | 343 | Return the observation from observation_delay_steps control steps ago (comms delay, D.3). |
| `InspectionEnvironment.compute_target_direction` | Method | 363 | Return desired camera pointing directions (N, 3) toward the visual target, in world axes. |
| `InspectionEnvironment.compute_camera_pointing` | Method | 382 | Return actual camera boresight (N, 3), pointing error in degrees (N,), and aligned flags (N,). |
| `InspectionEnvironment.get_controller_inputs` | Method | 391 | Attach current maneuver, navigation and pointing inputs without changing the supplied observation. |
| `InspectionEnvironment._target_attitude_inputs` | Method | 430 | Return region mode, target-attitude validity (N,) and target body quaternions (N, 4) for controllers. |
| `InspectionEnvironment.attitude_polar_cap` | Method | 462 | (N,) rows whose latest viewpoint target attitude used the pole-cap roll correction (batch only). |
| `InspectionEnvironment.request_inspection_task` | Method | 469 | Send a component task through the same optional uplink delay as other ground commands. |
| `InspectionEnvironment.segment_planner` | Method | 474 | Expose the optional planner to the shared controller without capturing an initial None reference. |
| `InspectionEnvironment._apply_inspection_task` | Method | 478 | Apply one task atomically to the live single-vehicle flight, without resetting coverage or physics. |
| `InspectionEnvironment._apply_region_history` | Method | 510 | Toggle passive historical observation without changing the current task or physical state. |
| `InspectionEnvironment.request_flight_command` | Method | 524 | Apply an eligible maneuver at the physical control boundary and return its acceptance status. |
| `InspectionEnvironment._deliver_due_commands` | Method | 565 | Apply queued ground commands due at or before step_id, oldest first, at a control boundary. |
| `InspectionEnvironment._apply_flight_command` | Method | 582 | Apply an eligible maneuver now; return acceptance, or the reason it no longer applies. |
| `InspectionEnvironment.request_viewpoint_goal` | Method | 656 | Give addressed automatic Inspect/Hover rows a new exported view goal; Hover rows continue toward it. |
| `InspectionEnvironment.clear_viewpoint_goal` | Method | 674 | Return addressed automatic Inspect/Hover rows to Total NBV; the batch twin of inspection_task total_nbv. |
| `InspectionEnvironment._viewpoint_rows` | Method | 692 | Rows that may change goals now: addressed, automatic Inspect/Hover, without close-up or reserve. |
| `InspectionEnvironment.close_up_points` | Method | 708 | Return the (N, 3) close-up points: the target radius along the designated or current direction. |
| `InspectionEnvironment.close_up_path_clearance_m` | Method | 718 | Return the (N,) smallest distance from the target to the straight segment from position to point. |
| `InspectionEnvironment.close_up_fuel_needed_kg` | Method | 725 | Estimate the (N,) propellant a close-up from here burns, from this episode's measured burn rate. |
| `InspectionEnvironment._begin_close_up` | Method | 740 | Start close-ups for an (N,) selection in INSPECT; return the (N,) mask refused (path or propellant). |
| `InspectionEnvironment._start_scheduled_close_up` | Method | 770 | Fire a scheduled close-up at the first INSPECT step at or after close_up_trigger_step. |
| `InspectionEnvironment._advance_close_up` | Method | 778 | Count settled hold steps, then retreat to the outer orbit; any safety flag retreats at once. |
| `InspectionEnvironment._close_up_telemetry` | Method | 803 | Close-up markers for telemetry.jsonl; telemetry.csv keeps its published column set. |
| `InspectionEnvironment.flight_state` | Method | 818 | Describe the current phase and legal controls, including the pre-action state used by capture. |
| `InspectionEnvironment.enable_interactive_recovery` | Method | 842 | Explicitly opt one interactive Scripted body into recovery; this is never a saved mission option. |
| `InspectionEnvironment.set_manual_control` | Method | 850 | Allow radius/contact safety recovery only during actual manual ownership or requested recovery. |
| `InspectionEnvironment.update_collision_observation` | Method | 858 | Receive this control step's real contact observation; absence of a monitor is explicitly unknown. |
| `InspectionEnvironment.recovery_status` | Method | 873 | Return authoritative interaction state without querying or changing physical state. |
| `InspectionEnvironment.note_runtime_failure` | Method | 880 | Latch native failure evidence without inventing a physical step or changing the last valid kinematics. |
| `InspectionEnvironment.request_manual_recovery` | Method | 887 | Begin one bounded retreat/return from the current real state; never reset body or task history. |
| `InspectionEnvironment._begin_abort` | Method | 913 | Start retreats for a boolean (N,) selection and preserve their original tangential motion. |
| `InspectionEnvironment.prepare_action` | Method | 936 | Clamp and delay normalized actions (N, 6), then return world-frame force in N and torque in N*m. |
| `InspectionEnvironment.physical_wrench` | Method | 970 | Rotate the valve wrench each physics substep; record its actual mean world-axis action. |
| `InspectionEnvironment.step` | Method | 989 | Evaluate supplied kinematics once per control step; return reward, terminated and time-out (N,). |
| `InspectionEnvironment._coverage_target_stop` | Method | 1106 | Rows whose flight ends at this step's qualified success; None when stop_on_coverage_target is off. |
| `InspectionEnvironment._freeze_inactive_histories` | Method | 1127 | Preserve completed rows while explicit batch callers continue other episodes without auto-reset. |
| `InspectionEnvironment._update_surface_survey` | Method | 1151 | Measure the current optical view, then select guidance for the next action after scoring this one. |
| `InspectionEnvironment._update_segment_task` | Method | 1183 | Record measured component coverage and trigger one physical Hover after task completion. |
| `InspectionEnvironment._update_viewpoint_goals` | Method | 1227 | Advance exported goals after scoring and record their jsonl fields on every row of every flight. |
| `InspectionEnvironment._advance_task_state` | Method | 1243 | Update task history and return shared geometry, progress and safety results. |
| `InspectionEnvironment._apply_interactive_safety` | Method | 1292 | Retain violations while selectively preventing native auto-reset during interactive ownership. |
| `InspectionEnvironment._advance_recovery` | Method | 1309 | Require a stable safe arrival at each sphere before automatically returning and resuming inspection. |
| `InspectionEnvironment._fail_recovery` | Method | 1335 | Latch an unsuccessful recovery without changing the body or clearing recorded violations. |
| `InspectionEnvironment._advance_maneuver` | Method | 1339 | Enter orbit/inspection control after arrival, without settling the request reward yet. |
| `InspectionEnvironment._settle_maneuver` | Method | 1366 | Settle each pending request once from physical outcomes, and return the measured hover error. |
| `InspectionEnvironment._advance_propellant_ledger` | Method | 1410 | Add this control step's impulse, propellant and delta-v to the episode ledger (D.4). |
| `InspectionEnvironment.hill_rotation` | Method | 1436 | Return the (3, 3) world-to-Hill rotation: rows are radial, along-track and cross-track in world axes. |
| `InspectionEnvironment.relative_motion_acceleration` | Method | 1442 | Return world-axis CW acceleration (N, 3) in m/s^2 for target-relative state; zero when disabled. |
| `InspectionEnvironment.relative_motion_force` | Method | 1458 | Return the world-axis force (N, 3) in N that produces the CW acceleration on the wet vehicle mass. |
| `InspectionEnvironment._check_propellant_reserve` | Method | 1462 | Start the abort retreat once the valve tank falls to the reserve; latch the rule for the episode. |
| `InspectionEnvironment._ledger_telemetry` | Method | 1483 | Cumulative ledger values for the step snapshot; propellant fields are NaN without a valve model. |
| `InspectionEnvironment._calculate_step_metrics` | Method | 1496 | Measure effort/pointing, settle request outcomes, then calculate reward and termination codes. |
| `InspectionEnvironment._build_step_telemetry` | Method | 1552 | Build the complete step snapshot without changing history or evaluating more rules. |
| `InspectionEnvironment._update_coverage_cycles` | Method | 1621 | Start new coverage cycles only after the completed-cycle snapshot has been assembled. |
| `InspectionEnvironment.set_abort_trigger_step` | Method | 1639 | Set the episode-local abort trigger for all environments; a negative step disables the trigger. |
| `InspectionEnvironment.set_episode_step_limit` | Method | 1643 | Set scalar or per-row deadlines; inactive rows retain their terminal deadline. |
| `InspectionEnvironment.compensate_manual_step` | Method | 1669 | Reserve one manual physics step without consuming the automatic flight budget. |
| `InspectionEnvironment.finish_inspection_tasks` | Method | 1678 | Close unfinished region visits and retain their history across native automatic reset. |
| `InspectionEnvironment.get_inspection_history` | Method | 1690 | Return this episode's visit ledger, including after the engine has reset its live planner. |
| `InspectionEnvironment.get_last_telemetry` | Method | 1697 | Return a copied terminal snapshot once, otherwise a copy of the latest evaluated control step. |
<a id="scripted-controller"></a>

### 3.6. `autonomous/controllers/scripted_controller.py`

**Source:** [autonomous/controllers/scripted_controller.py](../autonomous/controllers/scripted_controller.py) · 522 lines · 18 functions

**Responsibility:** Scripted translation and attitude control for the Group 3 inspection task.

**Policy use:** `Scripted`.

**Reading order:** Configuration/memory → reset → act → translation control → attitude control → camera attitude/up continuity → batched-input helpers.

**Classes / data structures:** `ScriptedFlightController`.

**Functional flow**

1. `act()` decodes the observation and phase inputs, computes target velocity, converts velocity error to bounded translation commands, computes attitude torque, and joins the six action components.
2. Inspection projects the planner's goal onto the tangent plane. Retreat/return use radial braking; outer orbit uses the shared circle-velocity formula. Hover brakes and returns to the saved position. All branches share velocity feedback, actuator limits and pointing control.
3. Attitude control constructs a target body quaternion from the desired camera sightline and a continuous up vector, derives a capped/braking turn rate and applies angular-velocity feedback. `reset()` clears camera-roll memory; task phases, coverage and abort history remain in the environment.
4. `act()` accepts the viewpoint guidance keys (`region_mode`, `target_attitude_valid`, `target_attitude`) and ignores them; `GuidedScriptedFlightController` (next section) applies them.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `ScriptedFlightController.__init__` | Method | 36 | Keep task limits separate from policy gains and initialize camera-roll memory. |
| `ScriptedFlightController.reset` | Method | 54 | Clear camera-roll memory for all environments, or zero selected rows of the existing batch. |
| `ScriptedFlightController.act` | Method | 66 | Return (N, 6) normalized world-frame force XYZ followed by torque XYZ. |
| `ScriptedFlightController._compute_target_velocity` | Method | 138 | Compute (N, 3) target velocity in m/s; later overrides take precedence. |
| `ScriptedFlightController._maneuver_radial_speed` | Method | 232 | Brake outward/inward maneuvers before arrival using available acceleration and radial error. |
| `ScriptedFlightController._inspection_tangent` | Method | 250 | Project the supplied goal onto the sphere's tangent plane; use a fallback at parallel directions. |
| `ScriptedFlightController._prepare_navigation_goal` | Method | 263 | Normalize and batch the planner's goal, using the caller's fallback for missing or zero goals. |
| `ScriptedFlightController._fallback_goal` | Method | 274 | Choose world Z or Y as a nonparallel fallback goal direction; this does not select an NBV. |
| `ScriptedFlightController._compute_torque_command` | Method | 285 | Return (N, 3) normalized world-frame torque; track the sightline or hold identity attitude. |
| `ScriptedFlightController.torque_for_attitude` | Method | 307 | Track a body-to-world XYZW target using the same bounded attitude law as Scripted flight. |
| `ScriptedFlightController.torque_for_angular_velocity` | Method | 360 | Convert a world-frame turn rate to physical torque, including the published inertia tensor. |
| `ScriptedFlightController._compute_target_angular_velocity` | Method | 398 | Return a world-frame turn-rate request (N, 3), capped and tapered through the braking angle. |
| `ScriptedFlightController._compute_target_body_quaternion` | Method | 420 | Build target body-to-world XYZW quaternions (N, 4) while keeping camera roll continuous. |
| `ScriptedFlightController._prepare_pointing_direction` | Method | 451 | Normalize each target sightline; a zero vector falls back to the current camera boresight. |
| `ScriptedFlightController._previous_camera_up` | Method | 464 | Read transported up; initialize missing/reset rows from the current body attitude. |
| `ScriptedFlightController._fallback_camera_up` | Method | 482 | Project a nonparallel world axis into the image plane when transported up becomes singular. |
| `ScriptedFlightController._inspection_mask` | Method | 496 | Normalize an environment-owned row flag (inspection, region mode, valid attitude) to (N,). |
| `ScriptedFlightController._batched_vector` | Method | 513 | Accept (3,) or (N, 3), matching the reference batch size, dtype and device. |

### `autonomous/controllers/guided_scripted_controller.py`

**Source:** [autonomous/controllers/guided_scripted_controller.py](../autonomous/controllers/guided_scripted_controller.py) · 75 lines · 4 functions

**Responsibility:** The BC learning teacher: `ScriptedFlightController` plus the per-row viewpoint guidance that arrives with the controller inputs (`region_mode`, `target_attitude_valid`, `target_attitude`).

**Policy use:** `Scripted` (learning teacher).

**Classes / data structures:** `GuidedScriptedFlightController`.

**Functional flow**

1. `act()` keeps this call's three guidance keys, runs the inherited Scripted law and clears them; `target_attitude_valid` without `target_attitude` is refused. Absent or all-False keys give exactly the Scripted actions.
2. `_inspection_tangent()` brakes `region_mode` rows by the remaining shell arc with `segment_scripted_controller.arc_braked_tangent`, the single owner of the regional braking law that the live `SegmentScriptedFlightController` also calls.
3. `_compute_target_body_quaternion()` tracks `target_attitude` on valid rows and sets the camera-up roll memory to the mission camera-up body axis under that attitude. Rows are selected with `torch.where`, with no host synchronisation.
4. It is the teacher of GPU batch flights (`batch_flight.run_batch_flights` default), batch and process DAgger labels (`batch_hooks`, `isaac_learning`) and `expert_relabel.MemorylessTeacher`. Live Scripted flights keep `SegmentScriptedFlightController`.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `GuidedScriptedFlightController.__init__` | Method | 28 | Build the Scripted controller; per-row guidance is held only during one act() call. |
| `GuidedScriptedFlightController.act` | Method | 33 | Return Scripted actions with this call's viewpoint guidance applied row by row. |
| `GuidedScriptedFlightController._inspection_tangent` | Method | 51 | Brake by the remaining shell arc on region_mode rows; other rows keep the constant-cruise tangent. |
| `GuidedScriptedFlightController._compute_target_body_quaternion` | Method | 59 | Track target_attitude on valid rows and keep its camera up as the roll memory after the view. |


<a id="ppo-controller"></a>

### 3.7. `autonomous/controllers/ppo_controller.py`

**Source:** [autonomous/controllers/ppo_controller.py](../autonomous/controllers/ppo_controller.py) · 136 lines · 5 functions

**Responsibility:** Load a compatible saved PPO actor and perform inference; reuse Scripted for explicit user maneuvers.

**Policy use:** `PPO`.

**Reading order:** Checkpoint-file validation → actor construction/loading → reset and act → artifact hashing.

**Classes / data structures:** `PPOFlightController`.

**Functional flow**

1. Construction resolves the checkpoint and agent configuration, loads the actor through the already-adapted RSL-RL environment, records artifact hashes and resets controller state.
2. `act()` checks the 18-D observations and 6-D actions. Only ABORT, OUTER_ORBIT, RETURN and HOVER rows use the common Scripted maneuver controller; normal inspection continues through PPO. Loading/inference failures remain errors.
3. This module owns model loading and inference, not the Isaac wrapper or a PPO training pipeline. Manual-maneuver support is not evidence that the saved model learned those maneuvers.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `checkpoint_files` | Function | 17 | Resolve and validate the saved checkpoint plus agent.yaml layout without importing Torch, RSL-RL or Kit. |
| `PPOFlightController.__init__` | Method | 40 | Load an actor using an already adapted RSL-RL environment. |
| `PPOFlightController.reset` | Method | 79 | Reset the loaded actor and shared manual-maneuver controller for a new episode. |
| `PPOFlightController.act` | Method | 88 | Infer bounded actions; replace explicit maneuver rows with shared Scripted control. |
| `_file_sha256` | Function | 133 | Hash the artifact bytes for provenance without loading the checkpoint or its dependencies. |

<a id="metrics"></a>

### 3.8. `autonomous/evaluation/metrics.py`

**Source:** [autonomous/evaluation/metrics.py](../autonomous/evaluation/metrics.py) · 447 lines · 14 functions

**Responsibility:** Compute episode statistics through one accumulator shared by live recording and offline telemetry recomputation.

**Policy use:** `Shared`.

**Reading order:** Telemetry value readers → offline episode/CSV entry points → online accumulator → benchmark gates → action comparison.

**Classes / data structures:** `OnlineEpisodeMetrics`.

**Functional flow**

1. Online recording calls `OnlineEpisodeMetrics.append()` once per real step. Abort events are paired by identity; hover count tracks continuous hover segments. Hover/abort step totals count their own phases, not outer orbit or return.
2. `recompute_episode_metrics()` groups CSV rows by episode ID and `compute_episode_metrics()` feeds the same accumulator. `summary()` reports cumulative measurements separately from lifecycle completion and uses the shared success rule.
3. Camera P95 uses equivalent interpolation: recorder-managed SQLite samples online and NumPy samples offline. `compute_gate_summary()` checks all five safety counts across nominal and abort episodes, including maximum activity range; `compare_actions()` only compares supplied actions. This module does not write output files.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_read_scalar` | Function | 24 | Read a float from a scalar or one-element container, using the supplied default for a missing field. |
| `_read_flag` | Function | 37 | Read a telemetry flag; missing/empty optional CSV fields from older producers default to false. |
| `_read_position` | Function | 45 | Read position_m with shape (3,), or fall back to the three flattened position fields in metres. |
| `compute_episode_metrics` | Function | 64 | Rebuild a summary with the same accumulator used during flight; current CSV rows need no config file. |
| `recompute_episode_metrics` | Function | 84 | Read complete telemetry.csv episodes in order and return derived summaries without writing files. |
| `OnlineEpisodeMetrics.__init__` | Method | 101 | Initialize episode totals and the small amount of state needed between consecutive steps. |
| `OnlineEpisodeMetrics.append` | Method | 140 | Consume one post-action step and return its eligible camera error, or None. |
| `OnlineEpisodeMetrics._record_recovery` | Method | 245 | Count physical recovery rows and identity-bound outcomes without clearing earlier failures. |
| `OnlineEpisodeMetrics.record_recovery_outcome` | Method | 256 | Set identity-bound recovery outcomes, including a runtime failure without another valid step. |
| `OnlineEpisodeMetrics._record_abort_events` | Method | 274 | Pair each retreat start with one completion; repeated success flags cannot count twice. |
| `OnlineEpisodeMetrics.set_outcome` | Method | 295 | Update lifecycle metadata without inventing a physics step or altering accumulated measurements. |
| `OnlineEpisodeMetrics.summary` | Method | 300 | Return dynamic totals; completion status is independent of whether the mission met its objective. |
| `compute_gate_summary` | Function | 321 | Aggregate episode summaries and evaluate the existing mission acceptance checks. |
| `compare_actions` | Function | 431 | Return per-axis differences of three finite normalized action batches with matching shape (N, 6). |

<a id="recorder"></a>

### 3.9. `autonomous/evaluation/recorder.py`

**Source:** [autonomous/evaluation/recorder.py](../autonomous/evaluation/recorder.py) · 1010 lines · 31 functions

**Responsibility:** Record each flight step, episode summary and run manifest without retaining full trajectories in memory.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `build_telemetry_row` | Function | 174 | Flatten one environment's telemetry into Python values using the recorded field names. |
| `_extract_env_value` | Function | 210 | Select one environment's value and convert NumPy scalars to ordinary Python values. |
| `_extract_env_vector` | Function | 223 | Select one environment's vector and convert its components to ordinary Python floats. |
| `_as_numpy` | Function | 232 | Move a tensor to CPU NumPy while leaving other values unchanged. |
| `_copy_surface_samples` | Function | 245 | Keep identical sample geometry and return each source's IDs in a union of adaptive viewpoints. |
| `_merge_surface_candidates` | Function | 284 | Append distinct adaptive viewpoints without renumbering the existing union's candidate IDs. |
| `_merge_surface_candidates.identity` | Function | 320 | Byte identity of one candidate across its candidate_* columns, used to find duplicate viewpoints. |
| `_remap_regional_candidates` | Function | 346 | Rebind regional navigation and completion references; original Total IDs retain their own namespace. |
| `_remap_regional_candidates.candidate_id` | Function | 351 | Map one source candidate reference to the merged numbering; blank and negative references stay, out-of-range ones raise. |
| `_remap_regional_candidates.remap` | Function | 365 | Recursively rebind Segment `navigation_goal_index` and `completion_view.candidate_index` in a record. |
| `_requires_surface_samples` | Function | 381 | Allow geometry-free Total inputs, but never discard the evidence behind accepted regional work. |
| `_requires_surface_samples.has_measurements` | Function | 392 | Treat recorded zero coverage as measurement; old numeric mode placeholders carry no such contract. |
| `merge_episode_recordings` | Function | 409 | Merge isolated sequential episode records without changing CSV columns, units or metric formulas. |
| `merge_episode_recordings.normalize_control_row` | Function | 443 | Upgrade older assisted-flight rows consistently in both merged CSV and JSONL. |
| `_build_run_gate` | Function | 551 | Apply one qualification contract to a recorded flight or a merged set of episode records. |
| `_gate_scene` | Function | 578 | The scene identity for gate.json: the manifest keeps the full survey provenance, whose per-mesh triangle spans |
| `FlightRunRecorder.__init__` | Method | 598 | Open run files and pointing-sample storage in args.out_dir, then publish provenance and initial status. |
| `FlightRunRecorder.update_runtime` | Method | 645 | Persist runtime metadata, including renderer readiness before a browser attempts to connect. |
| `FlightRunRecorder.record_surface_samples` | Method | 651 | Save optional geometry once and add lazy planner candidates without changing recorded sample IDs. |
| `FlightRunRecorder.record_inspection_tasks` | Method | 702 | Retain authoritative task/visit lifetimes, including commands between two physical samples. |
| `FlightRunRecorder._write_inspection_tasks` | Method | 714 | Combine measured legacy summaries with complete live command/visit history without changing old files. |
| `FlightRunRecorder.begin_episode` | Method | 725 | Start online statistics and mark the episode's starting offset in the JSONL stream. |
| `FlightRunRecorder.append` | Method | 735 | Record one step and return its enriched row; sync files at most once per second here. |
| `FlightRunRecorder.note_runtime_failure` | Method | 795 | Annotate the last valid step after a runtime error; never invent another physics sample. |
| `FlightRunRecorder.end_episode` | Method | 816 | Save a completed or interrupted episode; an empty episode produces no summary. |
| `FlightRunRecorder.export_episode` | Method | 839 | Freeze the latest finalized episode without resetting physics or closing the active recorder. |
| `FlightRunRecorder.flush` | Method | 896 | Sync numerical records, then publish a status snapshot for readers such as the Dashboard. |
| `FlightRunRecorder.finish` | Method | 931 | Save any unfinished episode, write the applicable gate and close recording resources. |
| `FlightRunRecorder._build_manifest` | Method | 951 | Describe the configuration, output locations and source files used by this run. |
| `FlightRunRecorder._write_episode_metrics` | Method | 983 | Replace the summary CSV only after the complete updated table is written and synced. |
| `FlightRunRecorder._compute_pointing_p95` | Method | 1000 | Interpolate the 95th percentile from the episode's sorted SQLite samples, matching NumPy's default. |

### 3.10. `interface/policy_registry.py`

**Source:** [interface/policy_registry.py](../interface/policy_registry.py) · 73 lines · 4 functions

**Responsibility:** Register policy names, availability and trusted integration modules.

**Policy use:** `Shared`.

**Reading order:** Integration dataclass → explicit registry → availability, lookup and lazy module loading.

**Classes / data structures:** `PolicyIntegration`.

**Functional flow**

1. `available_policy_names()` exposes implemented choices. `load_policy_module()` imports only registered integration paths after `get_policy()` validates the name.
2. Scripted, PPO and BC select explicit form/native adapters. BC model loading and physics checks live in its core modules.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `PolicyIntegration.available` | Method | 26 | Report implementation availability, independent of model quality or workstation capacity. |
| `get_policy` | Function | 53 | Resolve an implemented policy or report its specific unavailable/unknown reason. |
| `available_policy_names` | Function | 63 | Return the implemented controller names shared by CLI choices and other integration callers. |
| `load_policy_module` | Function | 68 | Load one trusted integration on demand; native Isaac imports remain inside its constructor. |

<a id="isaac-scripted"></a>

### 3.11. `interface/isaac/isaac_policy/isaac_scripted.py`

**Source:** [interface/isaac/isaac_policy/isaac_scripted.py](../interface/isaac/isaac_policy/isaac_scripted.py) · 30 lines · 2 functions

**Responsibility:** Construct the Scripted controller with the shared experiment overrides.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `resolve_checkpoint` | Function | 7 | Reject a model path because Scripted uses explicit core parameters, not a saved model. |
| `create_controller` | Function | 16 | Create Scripted from resolved core parameters and return its runtime description. |

### 3.12. `interface/isaac/isaac_policy/isaac_ppo.py`

**Source:** [interface/isaac/isaac_policy/isaac_ppo.py](../interface/isaac/isaac_policy/isaac_ppo.py) · 29 lines · 2 functions

**Responsibility:** Validate PPO model paths and adapt the native environment for core PPO inference.

**Policy use:** `PPO`.

**Reading order:** Checkpoint resolution → environment wrapper → controller construction.

**Functional flow**

1. `resolve_checkpoint()` delegates checkpoint and agent.yaml checks to the core `checkpoint_files()`. The GPU worker reads the same user-accessible files.
2. `create_controller()` wraps the existing environment for RSL-RL and constructs `PPOFlightController`. Model loading and inference remain in autonomous.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `resolve_checkpoint` | Function | 13 | Require a PPO model path and optionally resolve the core's checkpoint/config file contract. |
| `create_controller` | Function | 22 | Wrap the existing environment for RSL-RL, construct the core actor and return its metadata. |

<a id="isaac-scene-loader"></a>

### 3.13. `interface/isaac/isaac_scene_loader.py`

**Source:** [interface/isaac/isaac_scene_loader.py](../interface/isaac/isaac_scene_loader.py) · 188 lines · 4 functions

**Responsibility:** Assemble Simple or Group 1 scenes and return common object paths, task configuration and reference centers.

**Policy use:** `Shared`.

**Reading order:** Path/prim constants → LoadedScene → load_scene → path validation and Simple target replacement.

**Classes / data structures:** `LoadedScene`.

**Functional flow**

1. `load_scene()` checks only the selected input. Simple references its own scene and optionally replaces its target; Group 1 delegates its independent composition and zone-to-config conversion to its adapter. Both return `LoadedScene`.
2. `as_metadata()` exposes the contract to recording. For Group 1 scenes, `source_contract.runtime_assets` records the actual snapshot/root/manifest hash separately from the Inspector's original asset/physical identity. This is provenance only: relocation does not replace the BC model contract. The safety/task origin and visual target center remain separate; this module does not run a policy or advance physics.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `LoadedScene.as_metadata` | Method | 63 | Expose source paths, reference points and scene distances for logs and recorded artifacts. |
| `load_scene` | Function | 89 | Validate the selection, mount its assets and return the common load result. |
| `_resolve_usd_file` | Function | 157 | Expand and resolve a local USD path, then require an existing file; USD content is loaded separately. |
| `_replace_simple_target` | Function | 166 | Replace only Simple's target reference, preserving the Inspector and camera prims. |

<a id="isaac-physx-bridge"></a>

### 3.14. `interface/isaac/isaac_physx_bridge.py`

**Source:** [interface/isaac/isaac_physx_bridge.py](../interface/isaac/isaac_physx_bridge.py) · 535 lines · 31 functions

**Responsibility:** Isaac Lab / PhysX bridge for the Group 3 inspection environment.

**Policy use:** `Shared`.

**Reading order:** Engine configuration → native initialization/scene binding → explicit and framework reset → physics callbacks → public state/control access → state/evaluation/display helpers.

**Classes / data structures:** `IsaacInspectionEnvCfg`, `IsaacInspectionEnv`.

**Functional flow**

1. The Isaac Lab parent invokes `_setup_scene()` during initialization. Explicit `reset()` marks the reset type; `_reset_idx()` resets core history and writes the returned initial poses/velocities to PhysX.
2. Native `step()` invokes `_pre_physics_step()` and `_apply_action()` and advances physics. Reward/done callbacks both delegate through `_evaluate_task_step()` to the core's single step cache, so repeated callbacks do not advance task history twice.
3. Observation/display use the current physical state. `get_true_state()` returns the exchange contract, while `get_capture_snapshot()` reads uncached buffers for freeze validation. Maneuver requests are forwarded with fresh state; no second phase or success algorithm lives here. `build_environment_config()` enables component commands and the eight-family geometry for Scripted and BC flights in the JWST/Solar scenes, whatever a BC model's capability records say; PPO never receives them.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `build_environment_config` | Function | 77 | Resolve one native environment configuration after the caller starts Isaac. |
| `IsaacInspectionEnv.__init__` | Method | 139 | Initialize the native engine, then bind the core task, world-frame wrench buffers and flight display. |
| `IsaacInspectionEnv._create_task` | Method | 186 | Construct the ordinary core; explicit Stage 1 adapters may supply batched runtime parameters. |
| `IsaacInspectionEnv.close` | Method | 195 | Release contact callbacks and restore lamps before the native environment releases its scene. |
| `IsaacInspectionEnv._setup_scene` | Method | 207 | Load the selected USD and register its Inspector rigid body. |
| `IsaacInspectionEnv.reset` | Method | 252 | Mark an explicit episode reset so the core can distinguish it from the engine's automatic reset. |
| `IsaacInspectionEnv._reset_idx` | Method | 267 | Reset selected task histories and write their initial world poses/velocities into PhysX. |
| `IsaacInspectionEnv._pre_physics_step` | Method | 297 | Let the core apply actuator limits/delay, then broadcast its commands to the Inspector body buffers. |
| `IsaacInspectionEnv._apply_action` | Method | 306 | Apply the prepared world-frame wrench to the Inspector rigid body. |
| `IsaacInspectionEnv._get_dones` | Method | 341 | Return (N,) termination and time-out flags from the core's shared per-step evaluation. |
| `IsaacInspectionEnv._get_rewards` | Method | 347 | Return (N,) rewards from the same cached core evaluation used by the termination callback. |
| `IsaacInspectionEnv._get_observations` | Method | 353 | Use the same current state for display and the core's policy observation builder. |
| `IsaacInspectionEnv.get_controller_inputs` | Method | 363 | Forward the policy observation and current state to the core's controller-input adapter. |
| `IsaacInspectionEnv.get_last_telemetry` | Method | 368 | Return the core's recorded step, including a terminal step retained across automatic reset. |
| `IsaacInspectionEnv.request_flight_command` | Method | 373 | Forward a user maneuver and fresh physical state to the core's authoritative state check. |
| `IsaacInspectionEnv.flight_state` | Method | 377 | Expose the current core phase for user controls and pre-action image metadata. |
| `IsaacInspectionEnv.get_true_state` | Method | 381 | Return GT kinematics in the same target-relative contract as Group 2. |
| `IsaacInspectionEnv.get_capture_snapshot` | Method | 392 | Read uncached PhysX buffers so capture cannot hide an extra step. |
| `IsaacInspectionEnv.get_scene_metadata` | Method | 405 | Return the selected scene contract for benchmark provenance. |
| `IsaacInspectionEnv.set_abort_trigger_step` | Method | 415 | Forward the configured abort schedule to the core task. |
| `IsaacInspectionEnv.set_episode_step_limit` | Method | 420 | Forward an experiment's bounded deadline; core termination still owns native auto-reset. |
| `IsaacInspectionEnv.retire_flight_rows` | Method | 424 | Pin completed physical bodies at their recorded terminal pose until their next explicit reset. |
| `IsaacInspectionEnv.hold_retired_flight_rows` | Method | 443 | Reapply the terminal pose and zero wrench/velocity at every native physics substep boundary. |
| `IsaacInspectionEnv.compensate_manual_step` | Method | 457 | Keep native physical time advancing while manual control preserves the automatic budget. |
| `IsaacInspectionEnv.enable_interactive_recovery` | Method | 461 | Enable only the runtime's explicitly interactive Scripted recovery mode. |
| `IsaacInspectionEnv.set_manual_control` | Method | 465 | Tell the core whether commands are manually assisted before its native done callback runs. |
| `IsaacInspectionEnv.request_manual_recovery` | Method | 469 | Ask the core to start a bounded recovery from current native kinematics, without moving the body. |
| `IsaacInspectionEnv.note_runtime_failure` | Method | 473 | Finalize task safety/recovery state without accepting an invalid physical sample. |
| `IsaacInspectionEnv._read_inspector_state` | Method | 480 | Read batched Torch kinematics relative to the mission origin. |
| `IsaacInspectionEnv._evaluate_task_step` | Method | 498 | Delegate to the core's step cache; reward/done callbacks must not advance task history twice. |
| `IsaacInspectionEnv._update_visualization` | Method | 517 | Forward environment 0's world pose and core-computed camera pointing to the display adapter. |

<a id="isaac-camera-display"></a>

### 3.15. `interface/isaac/isaac_camera_display.py`

**Source:** [interface/isaac/isaac_camera_display.py](../interface/isaac/isaac_camera_display.py) · 677 lines · 27 functions

**Responsibility:** Manage overview/capture cameras, flight guides, display restoration and physics-safe rendering updates.

**Policy use:** `Shared`.

**Reading order:** Vector checks → overview/warm-up → flight visualization → capture camera/transforms → guide visibility → saved display state → physics guards → frame waits and the synchronous update driver.

**Classes / data structures:** `IsaacFlightVisualization`, `CaptureCamera`, `PausedRenderState`.

**Functional flow**

1. Overview selection computes and applies a view. `IsaacFlightVisualization` creates curves once and updates trail/boresight geometry. `CaptureCamera` delegates body-to-camera math to the core and verifies the viewport's actual camera view.
2. `PausedRenderState.restore_display()` is the single restoration implementation for camera, render product, resolution and saved renderer settings. It only writes changed values. `refresh_overview_steps()` restores them, temporarily permits display updates and waits for real frames while physics is paused.
3. `pause_physics_for_rendering()` saves physics/time/display state, pauses execution and yields the saved object. Its finally path reuses the same display restoration, checks physical state and clocks, and resumes with Fabric synchronization only after successful validation.
4. `drive_updates()` is the synchronous driver for rendering work sequences. It services native frame/readback futures through application updates and propagates errors back into the sequence. These guards preserve capture order and physics state; they do not establish that native WebRTC flicker has been eliminated.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_validate_vector3` | Function | 45 | Validate a finite 3D position or direction and return a tuple of three floats. |
| `select_overview_camera` | Function | 61 | Frame and select the scene's overview camera, returning the active viewport or None. |
| `configure_overview_camera` | Function | 89 | Move a USD camera to the shared overview and return its (eye, target) positions. |
| `overview_camera_view` | Function | 110 | Compute an oblique (eye, target) pair that frames the scene's outer range. |
| `warmup_overview_steps` | Function | 131 | Yield app-update requests until overview frames arrive while physics remains paused. |
| `capture_viewport_frame` | Function | 149 | Request one diagnostic PNG from the current viewport. |
| `IsaacFlightVisualization.__init__` | Method | 175 | Create the Inspector trail and camera-ray curves in the supplied USD stage. |
| `IsaacFlightVisualization.reset` | Method | 207 | Clear the previous episode's trail and write its initial world-space position. |
| `IsaacFlightVisualization.update` | Method | 218 | Update the visible trail and actual camera-boresight ray for one frame. |
| `IsaacFlightVisualization._append_trail` | Method | 248 | Append a world-space point when spacing permits and refresh the USD trail. |
| `IsaacFlightVisualization._write_trail` | Method | 260 | Write stored trail points and vertex counts into the USD curve attributes. |
| `IsaacFlightVisualization._define_curve` | Method | 282 | Create a linear USD curve and return its count, position and color attributes. |
| `CaptureCamera.__init__` | Method | 313 | Create an independent capture camera from the Inspector's authored calibration. |
| `CaptureCamera.sync_from_body_pose` | Method | 354 | Write and verify the capture camera's world transform from the current body pose. |
| `CaptureCamera.validate_rendered_view` | Method | 372 | Check the viewport's reported camera path and transform against the capture camera. |
| `CaptureCamera.close` | Method | 388 | Remove this temporary camera from the session layer if it still exists. |
| `build_usd_attachment_world_matrix` | Function | 399 | Compose a camera/light attachment world transform through core math and return a Gf.Matrix4d. |
| `hide_flight_guides` | Function | 415 | Temporarily hide the Group 3 flight guides while capture runs inside the context. |
| `PausedRenderState.__init__` | Method | 454 | Save camera/product/resolution and renderer values before capture, warm-up or a user pause. |
| `PausedRenderState.restore_display` | Method | 463 | Restore changed display values only; safe to recheck during unconditional guard cleanup. |
| `PausedRenderState.refresh_overview_steps` | Method | 484 | Restore all display settings, then yield until overview frames arrive with physics still paused. |
| `pause_physics_for_rendering` | Function | 506 | Pause physics for capture, warm-up or user pause, yielding the saved PausedRenderState. |
| `live_pause` | Function | 575 | Keep the application responsive during a user pause while guarding physics and time. |
| `_assert_physics_unchanged` | Function | 594 | Compare physical snapshots exactly and reject changed fields, values or counters. |
| `_refresh_fabric_after_resume` | Function | 608 | Refresh Fabric's render transforms after resume using the viewport's cached USD stage. |
| `wait_for_viewport_frames_steps` | Function | 633 | Yield app-update requests until delivered frames satisfy the viewport wait. |
| `drive_updates` | Function | 660 | Drive a shared work generator with synchronous application updates and return its result. |

<a id="isaac-simulation-adapter"></a>

### 3.16. `interface/isaac/isaac_simulation_adapter.py`

**Source:** [interface/isaac/isaac_simulation_adapter.py](../interface/isaac/isaac_simulation_adapter.py) · 675 lines · 23 functions

**Responsibility:** Assemble one native flight and own its resources/callbacks; reuse the core loop for flight decisions.

`run_isaac_simulation()` is the short entry point. `_IsaacFlightRun` holds this flight's environment,
controller, display, capture and writers; `prepare()` assembles them and the named episode/step methods
supply callbacks to `run_inspection()`. It does not create another policy loop or task state.
`_start_region_flow()` attaches `region_flow_driver.RegionFlowDriver` to one ordinary episode when
`JWST_REGION_FLOW` is set.

The adapter creates `U2FlightRecorder` for enabled ordinary Scripted/BC flights and BC sampling.
Internal Scripted teacher runs remain excluded. `on_transition_start()` records the chosen automatic,
manual or recovery action; `on_step_end()` joins it to actual post-step telemetry. Optional export errors
disable that export without changing flight commands. Failure recording uses completed physical rows.

`close()` finishes the learning writer, panel/control, capture and Solar resources, then attaches final
records/photos to U2 and closes the environment. Cleanup still attempts later resources if an earlier
close fails. The launcher owns the Isaac application; `run_interactive_session()` can start another flight.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `prepare_run_arguments` | Function | 32 | Resolve shared CLI/JSON settings and validate the selected policy once before acquiring Isaac. |
| `run_isaac_simulation` | Function | 51 | Assemble one native flight, run the shared loop and finalize it on completion, failure or cancellation. |
| `_IsaacFlightRun.__init__` | Method | 90 | Initialize ownership before native creation so any partially prepared flight can be closed. |
| `_IsaacFlightRun.prepare` | Method | 102 | Build metadata, controls, policy, display and writers in their existing native startup order. |
| `_IsaacFlightRun._start_region_flow` | Method | 181 | Attach the region check flow named by JWST_REGION_FLOW (off by default) to one ordinary flight episode. |
| `_IsaacFlightRun._configure_solar_dynamics` | Method | 192 | Attach optional external forces and start their writer before common recording begins. |
| `_IsaacFlightRun._start_handoff` | Method | 220 | Start passive U2 export when eligible; its failure must leave flight execution available. |
| `_IsaacFlightRun._record_handoff` | Method | 254 | Disable a failed optional export without changing flight commands, safety or stop handling. |
| `_IsaacFlightRun.on_episode_start` | Method | 277 | Reset background time, warm up the first overview and start capture; return False on warm-up stop. |
| `_IsaacFlightRun.on_step_start` | Method | 297 | Serve one-shot and scheduled photos on the simulation thread at the same pre-action boundary. |
| `_IsaacFlightRun._capture_inspection_context` | Method | 343 | Copy pre-action coverage/task facts, never the later action's post-state coverage. |
| `_IsaacFlightRun.on_transition_start` | Method | 349 | Record the already selected input/command; never rebuild an observation or query a policy. |
| `_IsaacFlightRun.on_step_end` | Method | 358 | Assess completed physics, commit its demonstration and link any pre-action image to telemetry. |
| `_IsaacFlightRun.on_episode_end` | Method | 381 | Assess the episode, qualify its demonstration and finalize its optional image archive. |
| `_IsaacFlightRun.on_episode_recorded` | Method | 390 | Publish immutable case outputs only after the common recorder finalized this episode. |
| `_IsaacFlightRun.record_failure` | Method | 396 | Save partial flight/recovery state using only completed physical rows for operator counters. |
| `_IsaacFlightRun.close` | Method | 423 | Close all per-flight writers, copy final U2 artifacts, then release the native environment. |
| `run_interactive_session` | Function | 460 | Keep Isaac alive between flights; closing the native app or receiving a signal ends the session. |
| `_create_manual_controls` | Function | 521 | Attach manual controls to ordinary Scripted flights; automated assessments and gate jobs stay automatic. |
| `_configure_output_paths` | Function | 539 | Set run identity and default metrics/image paths in args; preserve explicit manager/storage paths. |
| `_create_solar_scene` | Function | 567 | Attach Solar v3 presentation from its declared epoch and the verified frozen reference package. |
| `_create_group2_capture` | Function | 587 | Create optional truth-state RT/PT capture and describe it in args.runtime_metadata; otherwise return None. |
| `_warmup_overview` | Function | 654 | Drive overview frame waits with Kit updates; record readiness/error and return False on stop. |


### 3.17. `interface/isaac/isaac_solar_overview.py`

**Source:** [interface/isaac/isaac_solar_overview.py](../interface/isaac/isaac_solar_overview.py) · 246 lines · 8 functions

**Responsibility:** Own viewport navigation, labels and a native display fill light; keep orbital sampling and flight physics separate.

**Policy use:** `Shared`.

**Reading order:** Projection helper → initialization/overlay → view presets and close → native fill setup → camera writing/zoom → display callback.

**Functional flow**

1. `SolarOverview` binds the existing overview camera and adds JWST nearby, Solar system and logarithmic Zoom in a bottom-right panel. It subscribes to Kit display updates.
2. `set_view()` frames either the inspection area or the complete supplied orbit bounds. `_write_view()` uses a double-precision camera matrix and sets its navigation pivot.
3. `_on_frame()` keeps the solar view centred on the Sun, updates clipping, pixel-sized guides and projected labels, and turns the native fill toward the overview. It hides the fill for other active cameras; the existing capture guard hides its FlightVisuals parent during RT/PT capture. It never advances orbital or physics time.
4. `close()` releases the overlay, subscription and fill light before environment shutdown.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `project_label` | Function | 18 | Project a world point to normalized screen XY; return None behind or outside the camera. |
| `SolarOverview.__init__` | Method | 33 | Bind the overview camera, add two view presets and subscribe to display updates. |
| `SolarOverview.set_view` | Method | 96 | Frame either the local inspection area or every orbit provided by Group 1. |
| `SolarOverview.close` | Method | 121 | Release the subscription, panel and native fill light before the environment is destroyed. |
| `SolarOverview._create_view_light` | Method | 135 | Add a native camera-facing fill; the existing capture guard hides its FlightVisuals parent. |
| `SolarOverview._write_view` | Method | 156 | Write a double-precision camera transform and its navigation pivot. |
| `SolarOverview._zoom_changed` | Method | 175 | Change distance exponentially so one slider can cover metres through planetary orbits. |
| `SolarOverview._on_frame` | Method | 189 | Refresh overview-only guides and labels; never advance orbital time during rendering or Pause. |

<a id="group1-adapter"></a>

### 3.18. `interface/group1/group1_adapter.py`

**Source:** [interface/group1/group1_adapter.py](../interface/group1/group1_adapter.py) · 243 lines · 8 functions

**Responsibility:** Mount the Group 1 composition and translate its validated zone contract into core task configuration.

**Policy use:** `Shared`.

**Reading order:** Asset/version/zone constants → Group1SceneSpec → mounting → zone reading → core configuration → USD helpers.

**Classes / data structures:** `Group1SceneSpec`.

**Functional flow**

1. `mount_group1_scene()` validates metre/Z-up coordinates, references the selected `GROUP1_SCENE_FILES` composition, checks its Inspector and cameras, then reads the scene specification. Group 1 does not read Simple.

Scene selection: Dashboard offers **Simple / JWST / Roman / Solar**. Its Group 1 choices save `scene=group1` and
`group1_scene_mode=jwst|roman|solar`; configuration validation and `apply_to_args()` pass that choice through
`build_environment_config()` and `load_scene()` to `mount_group1_scene()`. The adapter selects
`jwst_scene.usda` (JWST), `roman_scene.usda` (Roman v3) or `solar_scene.usda` (JWST with Solar). Both shell
launchers pass `GROUP1_SCENE_MODE`; an empty USD override lets the selected mode choose its own file.
`_create_solar_scene()` constructs orbital playback only for Solar. JWST and Roman use the standard camera lifecycle.
All three compositions reference `inspector.usda` for the same published model and consumer-owned physics/camera.
The manifest records both the selected mode and resolved USD path. Physics, policy and CSV columns are shared.

JWST's local composition authors six soft fills with a 30000 reference; shared runtime initialization
uses +X/-X/+Y/-Y/+Z/-Z factors 1.75/1/2/1.75/1.75/2 for both CLI and Dashboard.
Reset restores these individual defaults; the group control sets a uniform factor. Close restores authored
references to prevent repeated-session multiplication. The composition reduces the existing Sun (66050),
and displays the star dome (2000) without using it for diffuse/specular lighting. Inspector lamps, physical
state and camera geometry stay shared. This visual preset does not change the Solar composition.
The six fill emitters use `visibleInPrimaryRay = false`, preserving illumination and shadow softness
while hiding their disks from RT/PT camera backgrounds.
`InspectionLighting` accepts shared `fill_brightness` and any subset of six `fill_<direction>_brightness`
fields (positive/negative X, Y and Z). The shared command validator enforces 0–2 for each fill. Group
settings apply before directional overrides, independently of argument order. Dashboard sliders use the
same fields as CLI, read per-light values from worker status, and display mixed group settings; Reset
restores startup values without exposing emitters.


2. `read_group1_scene_spec()` reuses one mount transform while reading five zone spheres. The dataclass validates their radii and shared center; `mission_config_from_group1()` delegates distance rules to the core.
3. The visual target center and safety origin are distinct. The USDA composition adds `published Inspector USD` and the `solar_system.usda` background to the published JWST. Scene assembly stays here; flight behavior stays in the core.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `Group1SceneSpec.__post_init__` | Method | 63 | Require ordered safety radii and component-survey spheres outside keep-out. |
| `Group1SceneSpec.as_metadata` | Method | 72 | Return scene provenance and distances as a JSON-serializable dictionary with the existing field names. |
| `mount_group1_scene` | Function | 80 | Reference the composed Group 1 scene, validate its Inspector/cameras and return its zone contract. |
| `read_group1_scene_spec` | Function | 129 | Read five authored zone spheres from an already-mounted world and validate their shared origin. |
| `mission_config_from_group1` | Function | 167 | Return core task configuration derived from Group 1's keep-out, standoff and outer radii. |
| `_resolve_usd_file` | Function | 184 | Resolve a local file to an absolute path or raise a labelled error; USD composition happens later. |
| `_read_zone_radius_and_center` | Function | 192 | Return (authored radius, mount-local center) in metres after checking sphere type and radius provenance. |
| `_target_visual_center` | Function | 227 | Measure only target render geometry; cameras, Inspector, lights and safety zones are excluded. |

<a id="group1-solar-system"></a>

### `interface/group1/group1_inspector.py`

**Source:** [interface/group1/group1_inspector.py](../interface/group1/group1_inspector.py) · 211 lines · 3 functions

**Responsibility:** Keep the pinned body, optics, collision and owned control/light settings together.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `inspector_mission` | Function | 41 | Apply the pinned body and Group 3 authority once, or explicitly opt into cold-gas valves. |
| `inspector_metadata` | Function | 89 | Describe the explicit physics override and coordinate conversion for receiving consumers. |
| `configure_inspector` | Function | 112 | Verify the source version, then author physical properties, collision bounds and the actual camera. |

### 3.19. Regional surface survey and Solar v3 adapters

Core optical visibility and measurement live in `surface_survey.py`; component view selection lives in `segment_nbv_planner.py`. Group 1 adapters only read
semantic geometry, optical calibration and published background ephemeris. See README for metric assumptions.

**autonomous/environment/surface_survey.py**

| Function / method | Line | Responsibility |
| --- | ---: | --- |
| `TriangleVisibility.__init__` | 23 |  |
| `TriangleVisibility.clear` | 48 | Return one unobstructed-segment flag per origin/target pair, using two-sided occluders. |
| `SurveyGeometry.from_triangles` | 111 | Area-stratify current labelled triangles; sample each configured region independently with triangle/barycentric provenance. |
| `SurfaceSurvey.__init__` | 160 |  |
| `SurfaceSurvey.reset` | 185 | Clear only selected episodes; scene sampling and the static visibility tree are shared. |
| `SurfaceSurvey.fractions` | 192 | Return cumulative area estimates (N, regions); hidden surfaces are not removed from the denominator. |
| `SurfaceSurvey.observe` | 198 | Count inspection/hover views inside the optical frustum at at most 2 cm per physical sensor pixel. |

**interface/group1/group1_survey.py**

| Function / method | Line | Responsibility |
| --- | ---: | --- |
| `read_target_meshes` | 25 | Yield current target render triangles in mount-local metres, with inherited semantic labels. |
| `read_surface_survey` | 77 | Read target-specific labels and current meshes, plus the configured camera's true extrinsics. |
| `jwst_eval_asset` | 239 | The evaluation mode's JWST root at the pinned published version its wrapper names; only this mode reads the pins. |
| `_read_region_contract` | 250 | Validate each published target's labels; Solar and JWST evaluation use the JWST target and its registry. |

**interface/group1/group1_solar_system.py**

| Function / method | Line | Responsibility |
| --- | ---: | --- |
| `SolarReferencePaths.__init__` | 30 |  |
| `SolarReferencePaths.position` | 52 | Return a linearly interpolated SSB position in metres within this body's recorded interval. |
| `SolarSystemScene.__init__` | 63 |  |
| `SolarSystemScene.update` | 99 | Sample v3 positions at 1:1 simulation time; translate by JWST and keep local axes fixed. |
| `SolarSystemScene.update_guides` | 132 | Size orbit lines and unresolved-body markers for the current overview; return visible marker names. |
| `SolarSystemScene.metadata` | 160 | Record the consumed asset, coordinates, approximation and fixed-frame matrix in run evidence. |
| `SolarSystemScene._make_guides` | 169 | Use only published curve coordinates; decimate long display paths without inventing closure. |
| `SolarSystemScene._bind_guide_material` | 195 | Share one emissive material between each orbit line and its unresolved-body marker. |
| `SolarSystemScene._matrix_attribute` | 213 | Keep one double-precision transform opinion; never animate the physics timeline. |


### `interface/group1/scene_composition.py`

**Source:** [interface/group1/scene_composition.py](../interface/group1/scene_composition.py) · 255 lines · 9 functions

**Responsibility:** Compose one Group 1 scene mode in memory through the flights' own `load_scene` path (pxr only, a CPU job) and report what it composes: composition errors, lighting (variant, preset, every light), zones, target prims, labels and survey triangles, the Inspector and cameras, asset input colour spaces and the published versions read in place. Two modes compare section by section; `--require-equal zones geometry inspector` is how the JWST evaluation mode is shown to change lighting and materials only.

| Function | Line | Purpose |
| --- | ---: | --- |
| `describe_scene` | 43 | Compose one mode through `load_scene` and return its sectioned report. |
| `compare_reports` | 156 | Compare two reports section by section and name the differing flattened keys. |
| `main` | 221 | CLI: `--scene-mode`, `--compare`, `--require-equal`, `--output`; writes the report atomically. |

### `interface/group1/viewpoint_table.py`

**Source:** [interface/group1/viewpoint_table.py](../interface/group1/viewpoint_table.py) · 315 lines · 14 functions

**Responsibility:** Single owner of a scene's exported viewpoint table: build it from the pinned Group 1 geometry with the real `SegmentNBVPlanner`, then write, read, identify and verify it. Only JWST and Solar have the labelled families; the repository holds `viewpoint_table_jwst.json` (301 witness views).

**Reading order:** Constants and `table_path` → build and export → write, read, identity and verify → fingerprint helpers → command line.

**Functional flow**

1. `export_viewpoint_table()` composes the pinned scene in memory with pxr through `load_scene(..., enable_region_inspection=True)` and calls `build_viewpoint_table()`, which starts the planner in Total and replaces one all-family task so each family's first shell augmentation runs as in a live task. Columns: region, source (witness or shell), target sample, position, unit direction, aim point, body rotation, optical up, predicted visible count and pole-cap flag; plus camera, `standoff_m`, planner constants, geometry fingerprints, provenance and `table_sha256`.
2. `main()` runs `python -m interface.group1.viewpoint_table --scene-mode jwst [--output PATH] [--check]` (a workstation CPU job with pxr and the pinned runtime assets; `--check` rebuilds and compares without writing). `write_viewpoint_table()` writes one field or candidate column per line, atomically.
3. `read_viewpoint_table()` checks schema, scene mode, `table_sha256` and column shapes and returns NumPy columns; `viewpoint_table_identity()` gives Stage 1's `{scene_mode, sha256}` (None without a file). `verify_viewpoint_table()` refuses a table whose camera mount, standoff, target triangles or runtime-asset manifest differ from the loaded scene; `isaac_bc_search` calls it before a viewpoint batch flies.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `table_path` | Function | 45 | The repository table for one scene mode; only JWST and Solar have the labelled component families. |
| `build_viewpoint_table` | Function | 55 | Tabulate the real planner's base witness views and first shell augmentation of all eight families. |
| `export_viewpoint_table` | Function | 116 | Compose the pinned scene in memory (pxr only, the flights' load_scene path) and build its table. |
| `table_sha256` | Function | 151 | Identity of the table's flight content (camera, shell radius, families and candidate columns). |
| `write_viewpoint_table` | Function | 158 | Publish one field (and one candidate column) per line: compact JSON that still diffs by field. |
| `write_viewpoint_table.compact` | Function | 160 | Compact JSON of one field or column, refusing non-finite numbers. |
| `read_viewpoint_table` | Function | 180 | Load a table (the scene mode's repository file by default) and check its schema, columns and identity. |
| `viewpoint_table_identity` | Function | 215 | {"scene_mode", "sha256"} of the scene's verified repository table, or None when it has no table. |
| `verify_viewpoint_table` | Function | 222 | Refuse a read table that does not describe the loaded scene: camera, shell radius, triangles, assets. |
| `triangles_sha256` | Function | 256 | The target-triangle digest the component surface scope contract also compares. |
| `triangles_summary` | Function | 261 | Vertex count and per-axis min, max, mean and RMS (metres) of the target triangles, as verification compares. |
| `_geometry_fingerprints` | Function | 268 | Geometry and sampling identities the table was built from (provenance entries absent on custom assets). |
| `_file_sha256` | Function | 286 | SHA-256 of a file's bytes. |
| `main` | Function | 293 | Export a table (or, with --check, rebuild and compare it with the saved one without writing). |


### 3.20. `interface/group2/group2_reader.py`

**Source:** [interface/group2/group2_reader.py](../interface/group2/group2_reader.py) · 297 lines · 17 functions

**Responsibility:** Read existing flat Factory datasets and validate paired image, camera and experiment metadata.

**Policy use:** `Shared`.

**Reading order:** Dataset contracts/types → frame input access → dataset lifecycle → artifact, pair, camera and identity validators.

**Classes / data structures:** `Group2ContractError`, `CameraMetadata`, `Group2ModelInput`, `Group2FrameBundle`, `Group2Dataset`.

**Functional flow**

1. Dataset construction loads the manifest. Iteration discovers numeric frame IDs and calls `load_frame()` lazily; each frame validates sidecars, RT/PT identity, camera data and artifact paths before returning a bundle.
2. `model_input()` checks RGB access and provides model inputs; depth loading is a separate explicit operation. This module reads external Factory releases, while this package's live cache and episode archives are read by group2_storage.py.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `Group2FrameBundle.rgb_path` | Method | 85 | Return the selected RGB path; reject unknown renderer names without decoding the image. |
| `Group2FrameBundle.require_readable_model_inputs` | Method | 93 | Check current read access for the selected RGB and, when requested, depth; return no data. |
| `Group2FrameBundle.model_input` | Method | 103 | Build model input after checking RGB access; depth is a path, not an eagerly checked/loaded array. |
| `Group2FrameBundle.load_depth` | Method | 111 | Load depth without pickle and require (height, width); retain the stored NumPy dtype. |
| `Group2Dataset.__init__` | Method | 127 | Resolve the release root, require its dataset directory and load the run manifest as an object. |
| `Group2Dataset.frame_ids` | Method | 135 | Discover and numerically sort frame sidecar IDs; reject filenames with non-integer suffixes. |
| `Group2Dataset.__len__` | Method | 145 | Count the currently discoverable sidecars without loading all frames. |
| `Group2Dataset.__iter__` | Method | 149 | Load frames lazily in numeric ID order, propagating each frame's contract errors. |
| `Group2Dataset.load_frame` | Method | 155 | Read four JSON sidecars, validate pair/camera/run identity and require the referenced artifacts. |
| `Group2Dataset._require_artifact_path` | Method | 184 | Return an existing artifact under dataset/; callers provide a filename, not a remote location. |
| `Group2Dataset._resolve_paired_rgb_path` | Method | 191 | Resolve a renderer's recorded RGB basename within this copied release and require the file. |
| `_validate_frame_pair` | Function | 203 | Require matching frame ID and five explicitly true pair controls; return (width, height). |
| `_read_camera_metadata` | Function | 216 | Select the pair's camera or the sole available camera, then validate its target, vectors and intrinsics. |
| `_read_experiment_identity` | Function | 243 | Read (run_id, seed), use existing manifest fallbacks and reject identity disagreements. |
| `_read_json_object` | Function | 263 | Require a file and decode a JSON object; wrap syntax errors while preserving filesystem errors. |
| `_read_finite_vector` | Function | 276 | Read a required one-dimensional numeric vector of the specified size and return finite floats. |
| `_parse_resolution` | Function | 286 | Parse a two-item list as positive integer (width, height), preserving the existing int conversion. |

<a id="group2-adapter"></a>

### 3.21. `interface/group2/group2_adapter.py`

**Source:** [interface/group2/group2_adapter.py](../interface/group2/group2_adapter.py) · 218 lines · 13 functions

**Responsibility:** Validate supplied perception predictions against the core state contract and serialize independent truth snapshots for capture.

**Policy use:** `Shared`.

**Reading order:** Model protocol/schema → estimate dataclass and accessors → prediction conversion/pair inference → truth copying/serialization → vector conversion helpers.

**Classes / data structures:** `PerceptionModel`, `PerceptionStateEstimate`.

**Functional flow**

1. `prediction_to_policy_observation()` validates a complete mapping through `PerceptionStateEstimate.from_mapping()`, builds `TargetRelativeState` and delegates the 18-D observation to the core. Missing position, attitude or velocity fields are errors, not invented values.
2. `predict_frame_states()` calls the supplied model for RT then PT and validates matching identities. `PerceptionModel.predict()` is a protocol, not an implemented perception model.
3. Current capture separately calls `serialize_inspector_state()` and `copy_inspector_state()` to record ground truth. This does not connect images to the active policy or write predictions into PhysX; no NBV/controller implementation lives here.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `PerceptionModel.predict` | Method | 37 | Return one complete versioned state prediction for the supplied image and frame metadata. |
| `PerceptionStateEstimate.from_mapping` | Method | 60 | Validate schema, identity and complete target-frame kinematics; never fill missing state fields. |
| `PerceptionStateEstimate.to_policy_observation` | Method | 94 | Build a (1, 18) core observation using caller-supplied coverage and abort status. |
| `PerceptionStateEstimate.position_target_m` | Method | 106 | Return the single predicted position as a tuple, in metres relative to the task origin. |
| `PerceptionStateEstimate.quaternion_target_xyzw` | Method | 111 | Return the single predicted body orientation as an XYZW quaternion tuple. |
| `PerceptionStateEstimate.linear_velocity_target_mps` | Method | 116 | Return the predicted linear velocity tuple in the shared target-frame axes, in m/s. |
| `PerceptionStateEstimate.angular_velocity_target_radps` | Method | 121 | Return the predicted angular velocity tuple in the shared target-frame axes, in rad/s. |
| `prediction_to_policy_observation` | Function | 129 | Validate one external prediction and delegate its observation construction to the core. |
| `predict_frame_states` | Function | 140 | Run the same model on RT then PT, require matching identities and return estimates in that order. |
| `copy_inspector_state` | Function | 163 | Validate a single NumPy-compatible Inspector state and return independent float32 arrays. |
| `serialize_inspector_state` | Function | 180 | Validate/copy one state and return its four component lists in the existing capture-record order. |
| `_prediction_to_target_state` | Function | 189 | Convert declared target-frame kinematics to a one-Inspector float64 core state without inventing values. |
| `_read_prediction_vector` | Function | 210 | Read one required finite prediction vector and return a tuple of the declared length. |

<a id="group2-capture"></a>

### 3.22. `interface/group2/group2_capture.py`

**Source:** [interface/group2/group2_capture.py](../interface/group2/group2_capture.py) · 613 lines · 21 functions

**Responsibility:** Capture and publish a matched RT/PT pair at the Inspector's frozen physical pose through Group 2's verified Factory.

**Policy use:** `Shared`.

**Reading order:** Public capture lifecycle → sensor/Factory/guard setup → paired-capture generator → Factory subclass → PNG completion wait.

**Classes / data structures:** `Group2Capture`, `build_viewport_factory_class.ViewportFactory`.

**Functional flow**

1. Construction verifies the pinned schema and Factory, creates an independent hidden sensor camera/render product and initializes storage. Failed initialization releases resources already acquired.
2. `capture()` drives one `_capture_frame_steps()` sequence: freeze physics, synchronize the camera from truth, hide guides, capture RT/PT, verify the actual view, restore guides, refresh the overview through PausedRenderState, exit the guard and validate unchanged physics, then publish the pair.
3. The Factory subclass selects only the two capture modes; it does not restore the overview itself. `_write_viewport_png_steps()` waits for completed readback and a decodable PNG. Publication follows validation, and ordinary capture failures are recorded.
4. `record_transition()` links the pre-action frame to the commanded action and resulting telemetry. It reuses `artifact_io.json_safe()` for unavailable telemetry values and does not change the controller input.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `Group2Capture.__init__` | Method | 94 | Create a hidden sensor, reviewed Factory renderer and storage; release acquired resources on failure. |
| `Group2Capture.begin_episode` | Method | 160 | Open storage for one episode while retaining stream-wide frame numbering. |
| `Group2Capture.capture` | Method | 165 | Synchronously drive one paired capture and return its published frame record. |
| `Group2Capture.record_transition` | Method | 174 | Link the captured frame, action and next-step telemetry; write unavailable measurements as JSON null. |
| `Group2Capture.end_episode` | Method | 184 | Finalize the current storage episode, preserving whether it completed or stopped early. |
| `Group2Capture.close` | Method | 189 | Release the sensor widget, camera and storage; attempt later releases even if an earlier one fails. |
| `Group2Capture._initialize_sensor_viewport` | Method | 224 | Create/synchronize the sensor camera and bind a hidden, independent render product while frozen. |
| `Group2Capture._initialize_factory` | Method | 241 | Configure the reviewed renderer to capture only paired RGB from the independent sensor viewport. |
| `Group2Capture._freeze_physics` | Method | 254 | Return the shared Isaac physics/display guard and its synchronous restoration update. |
| `Group2Capture._capture_frame_steps` | Method | 262 | Yield rendering updates, publish only after freeze validation, and record ordinary capture failures; marks the worker's memory before the freeze and after the guard. |
| `Group2Capture._memory_marks` | Method | 332 | The pair's memory marks in capture order: before the freeze, each renderer phase, after the guard. |
| `Group2Capture._build_frame_record` | Method | 340 | Build the pre-render record with unchanged fields/order and an isolated single-Inspector truth snapshot. |
| `Group2Capture._prepare_sensor_frame` | Method | 356 | Check truth/snapshot agreement, synchronize the camera and prepare staging/calibration while frozen. |
| `Group2Capture._group2_alignment` | Method | 382 | Build the available schema-v2 camera/pair fields from actual frozen render state. |
| `process_memory_mb` | Function | 49 | This process's resident set and its cgroup's charged memory in MiB (`memory.current`, `anon`/`file`/`shmem`); keys omitted where unreadable. |
| `note_memory` | Function | 79 | Store the process memory under a phase name and print it flushed (`capture memory:` lines in the worker log). |
| `render_cost_record` | Function | 427 | Return the last pair's per-renderer wall seconds with the settings they were measured at, or None (H.4). |
| `load_verified_factory_class` | Function | 448 | Verify both executable files, isolate Factory imports and leave shared source/cache paths untouched. |
| `_verified_schema_path` | Function | 483 | Verify the pinned schema bytes before recording its path/hash in capture metadata. |
| `build_viewport_factory_class` | Function | 491 | Create a Factory subclass bound to the sensor viewport, replacing the timeline-stopping movie backend; its pair generator marks the memory at each renderer phase. |
| `_write_viewport_png_steps` | Function | 578 | Request one new PNG, yield until readback/file completion and return its path after full decoding. |

<a id="group2-storage"></a>

### 3.23. `interface/group2/group2_storage.py`

**Source:** [interface/group2/group2_storage.py](../interface/group2/group2_storage.py) · 555 lines · 22 functions

**Responsibility:** Own live/archived image storage, retention, safe pair publication and flight_data.csv export.

**Policy use:** `Shared`.

**Reading order:** Layout/CSV/retention contracts → writer lifecycle → cache/retention/publication helpers → readers → CSV export → path/JSON/lock helpers → CLI.

**Classes / data structures:** `Group2Storage`.

**Functional flow**

1. Construction acquires writer locks and validates the cache. `begin_episode()` applies cadence-specific retention and initializes metadata/CSV. Each frame goes through staging, pair validation, archive/live publication, CSV/pointer updates and live-cache recycling.
2. `read_latest()` returns one record with both PNG byte strings; `run_archives()` lists owned archives. CSV append and stopped-archive rebuild share `flight_data_row()`. `main()` exports only a stopped archive to avoid racing the live writer.
3. Managed path checks reject links, junctions and escapes before removal or file access. `close()` releases locks. flight_data.csv is organized by captured image pairs, including episode and phase; it does not replace every-step telemetry.csv.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `Group2Storage.__init__` | Method | 62 | Validate the layout, acquire writer locks and clear abandoned live staging. |
| `Group2Storage.begin_episode` | Method | 111 | Apply retention first, then publish the new episode identity and empty CSV. |
| `Group2Storage.prepare_frame` | Method | 140 | Return an empty incoming directory for the next Factory RT/PT capture. |
| `Group2Storage.commit_pair` | Method | 148 | Validate and publish a complete pair, append its archive row, then recycle live files. |
| `Group2Storage.end_episode` | Method | 202 | Persist completed/interrupted status without deleting the episode's saved images. |
| `Group2Storage.close` | Method | 211 | Mark an unfinished episode interrupted, clear live files and release writer locks. |
| `Group2Storage._initialize_live_cache` | Method | 228 | Validate ownership before replacing the latest pointer and abandoned staging. |
| `Group2Storage._prepare_episode_retention` | Method | 246 | Validate matching archives, advance their sequence and evict before admitting an episode. |
| `Group2Storage._publish_pair_files` | Method | 285 | Stage both PNGs with metadata, publish any archive first, then publish the live directory. |
| `Group2Storage._remove_storage_path` | Method | 304 | Validate the full owned subtree before removal, rejecting links and Windows junctions. |
| `read_latest` | Function | 321 | Return one record and both PNG byte strings, or None during cache turnover. |
| `run_archives` | Function | 341 | List registered per-run archives by sequence; leave legacy and unrelated folders untouched. |
| `flight_data_row` | Function | 368 | Flatten verified body truth in CSV order, preserving target-frame units and xyzw attitude. |
| `initialize_flight_csv` | Function | 404 | Create and flush the header inside a new episode's staging directory. |
| `append_flight_row` | Function | 412 | Append one committed pair under the writer lock; roll back a failed CSV append. |
| `export_episode` | Function | 427 | Atomically rebuild a stopped episode's CSV, including after a writer crash. |
| `validate_storage_path` | Function | 476 | Return a child path inside the resolved root, rejecting links, junctions and escapes. |
| `_is_link_or_junction` | Function | 496 | Recognize symbolic links and Windows reparse points before filesystem operations. |
| `_write_json_atomic` | Function | 502 | Write finite JSON to a checked temporary file, then atomically replace its destination. |
| `_acquire_writer_lock` | Function | 511 | Acquire a nonblocking OS file lock and close its handle if another writer holds it. |
| `_is_finite_number` | Function | 535 | Accept finite Python integers/floats while excluding booleans. |
| `main` | Function | 542 | Export one stopped archive and report a concise CLI error without replacing a valid table. |

<a id="dashboard-scripted"></a>

### 3.24. `interface/dashboard/dashboard_policy/dashboard_scripted.py`

**Source:** [interface/dashboard/dashboard_policy/dashboard_scripted.py](../interface/dashboard/dashboard_policy/dashboard_scripted.py) · 107 lines · 1 functions

**Responsibility:** Expose Scripted control descriptors from shared settings.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `describe_controls` | Function | 94 | Return scene-specific bounds, grids and defaults; speed maxima follow the selected safety ceiling. |

### 3.25. `interface/dashboard/dashboard_policy/dashboard_ppo.py`

**Source:** [interface/dashboard/dashboard_policy/dashboard_ppo.py](../interface/dashboard/dashboard_policy/dashboard_ppo.py) · 12 lines · 0 functions

**Responsibility:** Describe PPO checkpoint input, inference guidance and unavailable controls as data for the shared form.

**Policy use:** `PPO`.

**Reading order:** Module explanation → DESCRIPTOR configuration.

**Functional flow**

1. `run_config.describe_policies()` copies `DESCRIPTOR`, adds registry availability and exposes it through the common /api/config route. The same frontend renders the result.
2. This is a data-only module: it defines no functions and does not copy the page or implement PPO inference.

**Function reference**

No handwritten functions. `DESCRIPTOR` is the module's public configuration object.

<a id="dashboard-config"></a>

### 3.26. `interface/run_config.py`

**Source:** [interface/run_config.py](../interface/run_config.py) · 894 lines · 25 functions

**Responsibility:** Validate run configuration against the shared parameter registry.

The passive `u2_handoff` boolean is shared by Dashboard, managed CLI and native startup. Explicit
`--u2-handoff` / `--no-u2-handoff` override saved settings; `--set u2_handoff=false` applies last. The
field does not become a mission/physics parameter. Teacher exclusion and BC sampling remain runtime
context decisions, rather than separate Dashboard and CLI rules.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `defaults` | Function | 99 | Return an independent JSON-ready configuration, with motion fields linked by core formulas. |
| `capture_option` | Function | 107 | Normalize the public A/B aliases into the single shared capture option contract. |
| `scripted_defaults` | Function | 115 | Read supported Scripted values from the core, applying the shared Inspector baseline when selected. |
| `motion_profiles` | Function | 124 | Expose scene-specific physical inputs to the UI; all limits derive from the same core configuration. |
| `validate_config` | Function | 152 | Validate v9 mode choices and scene ranges and speed relationships; preserve explicit historical run values and v7 omitted-field defaults. |
| `describe_policies` | Function | 190 | Describe all policy buttons and implemented forms without importing native engines or models. |
| `native_form_fields` | Function | 204 | Describe native fields from shared scene ranges, selected speed ceilings and command grids. |
| `mission_config` | Function | 252 | Build a core configuration from validated UI fields while preserving unspecified base parameters. |
| `refuse_stop_on_target` | Function | 291 | Refuse a configuration that stops on the coverage target where `use` (a learning path) needs full flights: called by `learning_requests.teacher_flight_config`, `p1_automl_search.validate_settings`, `native_flight_runner` and the PPO `training_config.normalize_request`. |
| `close_up_settings` | Function | 297 | Return the mission fields of the validated `close_up` section (C.4); empty when it is absent. |
| `_close_up_from_args` | Function | 312 | Write explicitly supplied C.4 launcher options into the `close_up` section. |
| `relative_motion_settings` | Function | 325 | Translate the E.1 launcher options into mission fields; omitted options keep the config defaults. |
| `apply_to_args` | Function | 347 | Use saved/default settings for omitted values; explicit episodes/seed/max-steps/continuous and controls override JSON, then --set applies last. Preserve abort/gate flags and versioned speed validation. |
| `_build_default_config` | Function | 542 | Build an owned base configuration; callers link motion fields only after their inputs are final. |
| `_normalize_config_input` | Function | 592 | Copy the input once, remove retired scheduling fields and upgrade minutes to exact control steps. |
| `_merge_config_fields` | Function | 667 | Merge the already-owned input copy into defaults and reject unknown fields with their full path. |
| `_limit_default_speeds` | Function | 681 | Fit omitted cruise defaults below a stricter ceiling; never change explicit requested speeds. |
| `_validate_run_settings` | Function | 694 | Check scene/policy selection, integer run limits and top-level boolean switches. |
| `_validate_close_up` | Function | 752 | Check the C.4 section's types and ranges; the radius against keep-out and standoff is checked by the core. |
| `_validate_stop_on_target` | Function | 780 | The stop on the coverage target ends only whole-target Total NBV success, never a scheduled close-up (C.4): refuse Segment NBV, a non-whole target and a close-up trigger. |
| `_validate_parameter_sections` | Function | 793 | Validate shared and policy-owned ranges, retaining inactive fields and legacy overrides. |
| `_apply_linked_motion_settings` | Function | 820 | Write torque/braking outputs using flight_math; do not duplicate physical formulas here. |
| `_validate_capture_settings` | Function | 836 | Validate capture switches, cadence, retention and image settings; disable capture when streaming is off. |
| `_validate_asset_paths` | Function | 866 | Check path text, delegate model requirements and optionally require the external Factory directory. |
| `_validate_number` | Function | 882 | Reject booleans/non-finite values and enforce bounds before returning the required numeric type. |

### 3.27. `interface/dashboard/dashboard_web.py`

**Source:** [interface/dashboard/dashboard_web.py](../interface/dashboard/dashboard_web.py) · 323 lines · 18 functions

**Responsibility:** Serve the shared page and HTTP routes for configuration, flight controls, telemetry, images and downloads.

**Policy use:** `Shared`.

**Reading order:** HTTP/cache contracts → server factory and nested handler → request routing → response/file helpers → request checks → server lifecycle and callbacks.

**Classes / data structures:** `make_server.DashboardRequestHandler`.

**Functional flow**

1. `run_server()` creates FlightTasks and the HTTP server, starts status polling and serves requests. The HTTP framework calls do_GET/do_POST, which share validation and dispatch to the appropriate route.
2. GET delegates queries/files to the flight manager; POST delegates start/control requests. Image manifests pin both RT/PT byte strings before returning URLs, preventing a mixed-step pair during cache turnover.
3. JSON/byte response helpers share headers; large artifact downloads stream in chunks. The polling function is a thread target and shutdown is a signal callback, not unused code just because direct callers are absent. No policy executes inside a request handler.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `make_server` | Function | 48 | Create an unstarted server with its own request token, handler and bounded image-pair cache. |
| `make_server.DashboardRequestHandler.do_GET` | Method | 63 | Read configuration, flight results, images, downloads or a static page. |
| `make_server.DashboardRequestHandler.do_POST` | Method | 67 | Create a flight or send a control command after owner/origin/token checks. |
| `make_server.DashboardRequestHandler._handle_request` | Method | 71 | Validate once, dispatch by method and preserve the existing HTTP error responses. |
| `make_server.DashboardRequestHandler._dispatch_get` | Method | 94 | Select a read endpoint and delegate image/file transfer to the response helpers. |
| `make_server.DashboardRequestHandler._dispatch_post` | Method | 146 | Read a bounded JSON body and delegate flight creation/control to FlightTasks. |
| `make_server.DashboardRequestHandler._send_pair_manifest` | Method | 190 | Pin both image byte strings before returning URLs for the same episode/control step. |
| `make_server.DashboardRequestHandler._send_pinned_image` | Method | 208 | Serve cached RT or PT bytes; an expired or different-run key requires a fresh manifest. |
| `make_server.DashboardRequestHandler._send_artifact_download` | Method | 217 | Stream an approved artifact in bounded chunks using the opened file's initial size. |
| `make_server.DashboardRequestHandler._send_static_file` | Method | 232 | Resolve a page beneath dashboard_static and reject missing or escaping paths. |
| `make_server.DashboardRequestHandler._validate_request` | Method | 242 | Check connection ownership and loopback Host; writes also require matching origin/token. |
| `make_server.DashboardRequestHandler._send_headers` | Method | 256 | Write shared HTTP status and security/cache headers, leaving the header block open. |
| `make_server.DashboardRequestHandler._send_bytes` | Method | 266 | Finish response headers and send bytes with an exact Content-Length. |
| `make_server.DashboardRequestHandler._send_json` | Method | 272 | Serialize recorder-normalized JSON without non-finite JSON numbers. |
| `make_server.DashboardRequestHandler.log_message` | Method | 277 | Suppress BaseHTTPRequestHandler access logging for dashboard polling requests. |
| `run_server` | Function | 286 | Serve requests, poll flight status and release HTTP resources on exit or failed startup. |
| `run_server.poll_flight_status` | Function | 293 | Refresh scheduler state periodically until shutdown; report polling errors and continue. |
| `run_server.request_server_shutdown` | Function | 301 | Request shutdown from another thread so the serving thread cannot deadlock on itself. |

<a id="dashboard-flights"></a>

### 3.28. `interface/flight_tasks.py`

**Source:** [interface/flight_tasks.py](../interface/flight_tasks.py) · 521 lines · 19 functions

**Responsibility:** Manage flight records, read results and apply cooperative pause/resume/stop commands.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `FlightTasks.__init__` | Method | 53 | Create the record root and backend; allow an isolated scheduler transport. |
| `FlightTasks.execute` | Method | 64 | Replace the command transport without replacing task state. |
| `FlightTasks.execute` | Method | 69 | Replace the command transport without replacing task state. |
| `FlightTasks.capabilities` | Method | 73 | Describe available backends, browser streaming and implemented policy choices. |
| `FlightTasks.start` | Method | 93 | Validate settings, persist a task and submit its GPU Slurm worker exactly once. |
| `FlightTasks.control` | Method | 142 | Publish a worker command; only cancel jobs that have not started executing. |
| `FlightTasks.poll` | Method | 194 | Periodically reconcile owned Slurm workers and retain historical result records. |
| `FlightTasks.get` | Method | 211 | Combine a task record with worker status, manifest and validated stream ports. |
| `FlightTasks.list` | Method | 290 | Return at most 100 task views, newest by creation time rather than file modification. |
| `FlightTasks.telemetry` | Method | 294 | Read complete JSONL records from a byte cursor, optionally stopping at an episode boundary. |
| `FlightTasks.artifact_path` | Method | 328 | Resolve an allowed download under its managed metrics or log directory. |
| `FlightTasks._child_artifact_path` | Method | 344 | Share managed-file checks between availability listings and actual downloads. |
| `FlightTasks.latest_pair` | Method | 364 | Return this run's latest managed RGB pair, falling back to its retained archives. |
| `FlightTasks.archives` | Method | 401 | List current and historical image episodes, marking which belong to this run. |
| `FlightTasks._run_directory` | Method | 441 | Resolve current and historical flight paths through the shared storage contract. |
| `FlightTasks._recent_run_ids` | Method | 445 | Select the newest durable IDs without reading display-only worker artifacts. |
| `FlightTasks._poll_slurm_worker` | Method | 453 | Reconcile scheduler state with durable worker completion, preserving partial results. |
| `FlightTasks._capture_run_id` | Method | 488 | Read the capture run basename from its manifest, accepting Windows and POSIX paths. |
| `FlightTasks._read_retained_pair` | Method | 494 | Choose the newest archived episode/step for this run and read both validated RGB files. |

<a id="dashboard-workstation"></a>

### 3.29. `interface/dashboard/dashboard_workstation.py`

**Source:** [interface/dashboard/dashboard_workstation.py](../interface/dashboard/dashboard_workstation.py) · 353 lines · 11 functions

**Responsibility:** Start, verify, reuse and stop owned CPU Dashboard API services; GPU workers belong to `interface/workstation_backend.py`.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `ensure_session` | Function | 28 | Reuse this checkout's API or submit one CPU job, then verify its live identity and port. |
| `open_api_session` | Function | 65 | Validate the recorded CPU allocation and hold its lock while yielding HTTP server settings. |
| `stop_session` | Function | 96 | Stop this checkout's verified CPU API; leave flight workers and saved results intact. |
| `_submit_api_job` | Function | 151 | Persist submission intent before sbatch; distinguish rejected and ambiguous outcomes. |
| `_wait_for_api_ready` | Function | 188 | Wait for a verified health response, reporting state changes without resubmitting. |
| `_read_api_job_state` | Function | 213 | Read the API job from queue/accounting and reject another member's record. |
| `_verified_api_port` | Function | 233 | Accept a ready port only when its live health response matches the saved service identity. |
| `write_json` | Function | 260 | Atomically write service JSON into an existing directory using exclusive temporary creation. |
| `private_service_directory` | Function | 275 | Validate member-owned, unlinked directories and enforce private service permissions. |
| `connection_uid` | Function | 297 | Read the connecting SSH user's Linux TCP socket UID for loopback HTTP ownership checks. |
| `main` | Function | 319 | Dispatch CPU API service start/stop flags; reserve startup stdout for the ready port. |

### 3.30. `launchers/run_autonomous.py`

**Source:** [launchers/run_autonomous.py](../launchers/run_autonomous.py) · 530 lines · 9 functions

**Responsibility:** Start Isaac and execute one autonomous inspection run.

When `--out-dir` is omitted, `build_parser()` uses the same personal output root as CLI/Dashboard,
normally `/data/scratch/<user>/jwst_output` on Linux. Native runs retain `<root>/<run-id>/metrics`;
explicit worker/task output paths retain their existing meaning.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `run_headless_episodes` | Function | 45 | Execute a managed headless batch with real bounded concurrency and unchanged per-episode physics. |
| `run_headless_episodes.execute_episode` | Function | 73 | Start the existing native launcher with this episode's seed and its own Kit cache. |
| `_headless_handoff_collection` | Function | 150 | Isolate parallel packages; retain missing/failed lists; log export I/O failure without changing flight results. |
| `_resolve_flight_device` | Function | 200 | Default Scripted/BC flight simulation to CPU after resolving the saved controller; preserve explicit device choices and PPO's CUDA default. |
| `main` | Function | 210 | Control an existing flight or launch Isaac; require-green runs a finite batch outside the reusable Live session, closes the app and returns the gate exit code. |
| `build_parser` | Function | 288 | Define shared native/managed continuous booleans and optional episode/seed/step overrides; main adds Isaac options after importing AppLauncher. |
| `_positive_int` | Function | 506 | Parse a strictly positive integer for counts and capture/display intervals. |
| `_boolean` | Function | 514 | Parse 1/0 or true/false for the native and managed continuous options; reject other spellings. |
| `_nonnegative_int` | Function | 521 | Parse a nonnegative integer, retaining zero as the disabled-abort value. |

<a id="run-dashboard"></a>

### 3.31. `launchers/run_dashboard.py`

**Source:** [launchers/run_dashboard.py](../launchers/run_dashboard.py) · 41 lines · 1 functions

**Responsibility:** Start the Dashboard HTTP API directly or within a verified workstation CPU API session.

**Policy use:** `Shared`.

**Reading order:** Import-root setup → main → `__main__`.

**Functional flow**

1. Direct mode parses output/port options and calls `dashboard_web.run_server()`. Internal --serve mode holds `open_api_session()` around the same server and releases its lock on exit.
2. This entry starts HTTP, not a flight or CPU job submission. The shell launcher manages CPU submission/reuse; Start run requests a flight, and the common Slurm backend remain in use.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `main` | Function | 19 | Start HTTP with local options or keep the workstation session lock for the entire server lifetime. |

### 3.32. `autonomous/behavior_cloning/flight_cases.py`

**Source:** [autonomous/behavior_cloning/flight_cases.py](../autonomous/behavior_cloning/flight_cases.py) · 869 lines · 39 functions

**Responsibility:** Validate repeatable flight experiments, generate the `nominal` / `maneuvers` / `viewpoint` cases and their weighted episode counts, and schedule commands through the existing core API: `ScenarioScheduler` for process flights, `BatchScenarioScheduler` for GPU batches, which also resolves exported viewpoint goals on device from the scene's viewpoint table.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `max_case_steps` | Function | 71 | Bound actual flight work for one base budget, shared by scheduling, receipts and resource estimates. |
| `maneuver_cycle_limits` | Function | 78 | Compile the one hover/retreat timing policy into control-step limits before flight execution. |
| `cycle_stay_steps` | Function | 85 | Planned outer-orbit stay per command: an Abort's next Return delay, added to its cycle limit; else 0. |
| `maneuver_deadline` | Function | 94 | Extend the base clock by real maneuver time, bounded by the cycle timeout and episode cap. |
| `command_ready` | Function | 111 | Apply identical command eligibility to Python booleans and per-flight tensor masks. |
| `hover_is_stable` | Function | 117 | Use one stability definition for both schedulers' required hover hold time. |
| `maneuver_budget_status` | Function | 123 | Build the shared externally recorded clocks without changing telemetry steps or physical time. |
| `validate_experiment` | Function | 131 | Return an owned, strict experiment; reject unknown parameters, impossible commands and invalid seeds. |
| `_validate_viewpoint_parameters` | Function | 237 | One goal: a table entry, a shell-arc band drawn at issue time, or a neighbour cone; final marks the last. |
| `_flies_viewpoints` | Function | 258 | Whether a case issues viewpoint goals or their release, which only GPU batches fly. |
| `_is_sha256` | Function | 265 | A lowercase hexadecimal SHA-256 digest. |
| `viewpoint_table_sha256` | Function | 270 | The table identity plans carry: a digest, Stage 1's {"scene_mode", "sha256"} or a loaded table. |
| `load_experiment` | Function | 278 | Load a UTF-8 plan without starting an engine or creating output. |
| `mixed_viewpoint_count` | Function | 283 | Mixed cases among a request's viewpoint cases: every MIXED_VIEWPOINT_EVERY-th one (suite and collection). |
| `scenario_suite` | Function | 288 | Build base-budget assessment cases: per repetition one case of each requested family, in family order. |
| `maneuver_cycles` | Function | 326 | 1-2 Hover and 1-2 Abort cycles in random order; the first Hover or the last Abort carries the special. |
| `maneuver_commands` | Function | 339 | Commands of planned (kind, stay_steps) cycles at stratified base-clock steps, each after the previous ends. |
| `pure_viewpoint_commands` | Function | 374 | A held-out or collected pure viewpoint case: 3-6 goals, each option drawn per case. |
| `viewpoint_commands` | Function | 380 | count exported view goals from the first Inspect step; each next goal follows the previous completion. |
| `mixed_viewpoint_commands` | Function | 420 | 1-2 near goals inside Total cruise at stratified base-clock steps, each released after its completion. |
| `_band_goal` | Function | 432 | A shell-arc band; the draw picks the entry, in table order, among those in the band at issue time. |
| `_families` | Function | 437 | Distinct supported families of a request, in the shared family order. |
| `selected_scenarios` | Function | 445 | Balance requested families in suite order, sharing exactly the worker's case allocation. |
| `episode_count_plan` | Function | 454 | Describe weighted per-family episode counts for a new collection, DAgger or assessment request. |
| `validate_episode_count` | Function | 474 | Reject unbalanced new allocations without changing historical plans or silently rounding user values; the message names the step's reason (family weights). |
| `ScenarioScheduler.__init__` | Method | 494 | Own a validated plan and episode-local schedule state. |
| `ScenarioScheduler.begin_episode` | Method | 501 | Reset dwell and event history for the requested one-based episode. |
| `ScenarioScheduler.end_reason` | Method | 520 | Why the case ended early: a budget failure, or task completion for an end_on_completion case. |
| `ScenarioScheduler.before_step` | Method | 524 | Schedule commands on the base clock and extend the physical deadline only for an active cycle. |
| `ScenarioScheduler._issue_command` | Method | 537 | Issue one legal command; leave unsupported or unexecuted requests visible in the receipt. |
| `ScenarioScheduler.after_step` | Method | 585 | Credit actual cycle steps, enforce timeouts, and retain events needed by the next command. |
| `ScenarioScheduler.budget_status` | Method | 612 | Expose both clocks without changing CSV steps or time-based assessment metrics. |
| `ScenarioScheduler.end_episode` | Method | 619 | Record schedule completion separately from physical maneuver success and normal episode termination. |
| `BatchScenarioScheduler.__init__` | Method | 655 | See the enclosing lifecycle contract. |
| `BatchScenarioScheduler._viewpoint_table` | Method | 716 | Device copies of the table's goals when some plan flies viewpoint goals; plans must name this table. |
| `BatchScenarioScheduler.before_step` | Method | 737 | Apply addressed commands and return each flight's current physical deadline. |
| `BatchScenarioScheduler._resolve_viewpoints` | Method | 786 | Each flight's goal for its current request: (direction, aim point, optical up, table entry), on device. |
| `BatchScenarioScheduler.after_step` | Method | 821 | Accumulate real maneuver time and events without transferring the state batch to Python. |
| `BatchScenarioScheduler.finish` | Method | 851 | Populate the existing scalar receipt builder once for one finished flight. |

### 3.33. `autonomous/behavior_cloning/flight_evaluation.py`

**Source:** [autonomous/behavior_cloning/flight_evaluation.py](../autonomous/behavior_cloning/flight_evaluation.py) · 534 lines · 22 functions

**Responsibility:** Shared physical flight indicators, fixed conditions and result aggregation. `FlightAssessment.finish()` reports per-kind `outcomes` (`requested`, `completed`, `interrupted`, `failed`) and `viewpoint_seconds`; `FAMILY_TIME_METRICS` times each family and skips a request kind one policy left entirely to planned interrupts. `AcceptanceLimits.hover_settled()` is the one Hover settle/hold test shared by `finish()`, `p2_collect_demonstrations.assess_demonstration()` and `p5_validate_flight.maneuver_outcomes()`; `abort_time_met()` reads the `abort_time` margin `finish()` records, for the latter two.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `scenario_family` | Function | 29 | The family of a case named <family>_<n>; retired family names of saved records pass through unchanged. |
| `AcceptanceLimits.for_mission` | Method | 49 | Freeze a physical-vehicle starting bar before search, retaining all geometric/safety requirements. |
| `AcceptanceLimits.__post_init__` | Method | 67 | Reject invalid limits before any flight is launched. |
| `AcceptanceLimits.hover_settled` | Method | 79 | Whether one recorded Hover segment settled within the settle limit and then held for the hold time. |
| `abort_time_met` | Function | 89 | Whether a recorded abort_time margin (seconds over maximum_abort_seconds, <= 0 passes) is finite and met. |
| `FlightAssessment.__init__` | Method | 98 | Start an independent assessment for one episode; scenario commands define its whole-task completion. |
| `FlightAssessment.append` | Method | 144 | Observe one completed physical step; detect gaps and measure continuous in-tolerance hover time. |
| `FlightAssessment._append_viewpoint` | Method | 227 | Count viewpoint goal outcomes and time each goal from its request to its completion (jsonl fields). |
| `FlightAssessment.task_complete` | Method | 242 | True once coverage (if required), every scheduled maneuver cycle and viewpoint goal are done. |
| `FlightAssessment._measure_reference_coverage` | Method | 246 | Measure visited patches at one frozen angle, reusing core visibility geometry without editing telemetry. |
| `FlightAssessment.finish` | Method | 261 | Return objective and explicit signed constraints (<=0 feasible), preserving failed-flight evidence. |
| `FlightAssessment._peak_limit_fractions` | Method | 335 | Peak speed and angular rate as fractions of this flight's own limits; None without mission limits. |
| `aggregate_assessments` | Function | 348 | Summarize diagnostic Policy rewards and worst constraints; the compare_* functions own candidate ranking. |
| `compare_flight_times` | Function | 361 | Rank matched measured cases by 50% worst-family and 50% mean-family time ratios (stage 5 BC vs teacher). |
| `compare_teacher_cost` | Function | 399 | Score a stage 1 teacher trial against the default on identical cases; lower is better, default = 1. |
| `_matched_cases` | Function | 457 | Pair each candidate case with the same-name, same-seed baseline case and name its scenario family. |
| `_time_rows` | Function | 475 | Build one case's per-metric time rows; a ratio exists only when both measured times are positive. |
| `_all_interrupted` | Function | 503 | Whether every request of this kind ended interrupted (recorded outcomes only; older records time all). |
| `_equivalent_impulse` | Function | 509 | Translation N*s plus attitude N*m*s over the lever arm, up to task completion; None when unmeasured. |
| `_positive` | Function | 518 | Accept only finite positive measurements as ratio terms. |
| `_quality_tiebreak` | Function | 523 | Tracking and pointing error; only resolves evaluation values within the 0.001 comparison resolution. |
| `candidate_rank` | Function | 529 | Prefer lower evaluation values, then lower errors/effort; retain historical reward ranking for reads. |

### 3.34. `autonomous/behavior_cloning/p1_automl_search.py`

**Source:** [autonomous/behavior_cloning/p1_automl_search.py](../autonomous/behavior_cloning/p1_automl_search.py) · 668 lines · 25 functions

**Responsibility:** Stage 1 teacher configuration, constrained TPE, time-and-impulse score against the measured baseline (`compare_teacher_cost`), top-candidate held-out validation and qualification. Settings v10 pin the scene's exported viewpoint table (`viewpoint_table_identity`) for viewpoint cases; scenes without one search nominal and maneuvers. `teacher_experiment.json` carries the held-out validation cases.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `speed_ceiling` | Function | 60 | Highest command on this speed's grid within fraction x limit; the tolerance absorbs float products. |
| `validation_policies` | Function | 65 | Count held-out validation policies for planning: the baseline plus up to `VALIDATION_CANDIDATES` (5) top search candidates. |
| `attitude_lever_arm_m` | Function | 70 | Lever arm that converts torque impulse to equivalent force impulse in teacher scoring only. |
| `viewpoint_table_identity` | Function | 82 | The scene's exported viewpoint table as studies record it, {"scene_mode", "sha256"}; None without one. |
| `search_cases` | Function | 93 | Mark search cases to end once the whole task is complete; held-out validation keeps full flights. |
| `teacher_control_space` | Function | 98 | Fit searched teacher speeds under their fraction of the sampled speed limit (TEACHER_SPEED_FRACTIONS). |
| `teacher_control_space.supplied` | Function | 109 | Whether the request set this field; defaults may be narrowed, supplied values may not. |
| `example_settings` | Function | 151 | Build a teacher search with scene-specific speed, ideal force and torque ranges. |
| `validate_settings` | Function | 179 | Freeze objective/scenario definitions and restrict search to registered control/planning/actuator bounds. |
| `_validate_viewpoint_table` | Function | 247 | Viewpoint cases fly the study's pinned table, which must still be the scene's current exported table. |
| `optimization_settings` | Function | 266 | Resolve UI search choices into a frozen study while preserving physical and acceptance requirements. |
| `run_study` | Function | 296 | Search and qualify a teacher with one runner on independent case sets; retain resumable artifacts. |
| `_run_study` | Function | 304 | Own proposals and receipts under one writer lock, including recovery after an interrupted tell. |
| `_validate_candidates` | Function | 419 | Fly the baseline, then each top search candidate, on the held-out cases; persist `validation.json` (`jwst-teacher-validation-v2`) after every policy so a restart never re-flies a measured policy. |
| `create_sampler` | Function | 457 | Create constrained TPE; objective and feasibility come from measured flight results. |
| `create_sampler.constraints` | Function | 459 | Return recorded signed flight margins to the sampler; unmeasured trials stay infeasible. |
| `ParameterSearch.__init__` | Method | 474 | Open an identical study or create a fresh one with the current controller as its first trial. |
| `ParameterSearch.ask` | Method | 549 | Return one proposal, retaining the sequential API for existing callers. |
| `ParameterSearch.ask_batch` | Method | 554 | Persist a bounded batch; recover unfinished proposals before sampling more. |
| `ParameterSearch._propose` | Method | 576 | Sample or recover one unregistered Optuna proposal, then durably publish its identity. |
| `ParameterSearch.record_attempt` | Method | 606 | Retain a native attempt separately from scientific results. |
| `ParameterSearch.tell` | Method | 618 | Record a measured objective and all signed constraint margins, then update the sampler. |
| `ParameterSearch.best` | Method | 645 | Select an actually feasible measurement; predicted performance never qualifies a teacher. |
| `ParameterSearch.ranked` | Method | 661 | Return up to `limit` measured feasible trials in selection order; the first equals `best()`. |
| `ParameterSearch._save` | Method | 666 | Publish a complete JSON progress receipt atomically. |

### 3.35. `autonomous/behavior_cloning/bc_model.py`

**Source:** [autonomous/behavior_cloning/bc_model.py](../autonomous/behavior_cloning/bc_model.py) · 595 lines · 26 functions

**Responsibility:** The BC input contract (44 stored policy inputs, `jwst-bc-policy-inputs-v2`), the derived 61-value state/error feature frame (`jwst-bc-state-error-v3`), the two-head MLP and validated checkpoint IO for v3 and v2 frames.

**Functional flow**

Freeze physics and normalization units in the mission contract (whole-target inspection; the inspection mode is not part of it) and rebuild a mission from a stored contract (`mission_from_contract`). `FeatureEncoder.pack()` validates and joins the 18-D observation, phase one-hot, public guidance and the viewpoint guidance (`region_mode`, `target_attitude_valid`, `target_attitude` with w ≥ 0, identity elsewhere) into one stored row; the three viewpoint keys come together or not at all, and without them every row is a Total row. `frame()` derives world-axis directions, standoff/abort/escape errors, the phase-selected target displacement with its braking shape, the planner goal's cruise tangent, velocity components, the boresight tilt error with remaining angle and rate cap (on valid target-attitude rows the full error to that attitude, roll included), inertia-weighted attitude/rate/sightline terms and the gyroscopic torque, then the regional braking columns (`region_inspect`, `goal_arc_tangent`, `goal_braking_tangent`; zero on Total rows) and `target_attitude_valid`. The teacher's force and torque laws are linear in these blocks. Nothing is kept between steps: no previous command, no history window. `BCNetwork` standardizes the frame with checkpointed training statistics and runs two ReLU heads of the searched sizes: the force head on the translation blocks (`FORCE_FEATURE_GROUPS`, 37 features) and the torque head on the rotation blocks (`TORQUE_FEATURE_GROUPS`, 32 features; phase one-hot in both), mirroring the teacher's laws so a rotation-only input change cannot move the force. `FRAME_LAYOUTS` / `frame_layout()` serve the v2 layout as the first 53 columns of the same frame: a v2 network (`BCNetwork(..., feature_schema)`) reads only those columns, and its encoder (`region_inputs=False`) refuses viewpoint rows. `read_checkpoint` accepts checkpoint schema `jwst-bc-mlp-v2` with a v2 or v3 feature schema whose frame size matches.

`FeatureEncoder._validate_values()` owns the common value checks. Ordinary calls retain Python errors; native CUDA batches can validate the same invariants with a device assertion. Assertion failure requires a fresh worker and leaves earlier completed case receipts available for explicit recovery.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `feature_indices` | Function | 125 | Frame column indices of the named feature groups, in frame order. |
| `frame_layout` | Function | 134 | (groups, frame size, force-head columns, torque-head columns) of a served frame schema. |
| `guided_rows` | Function | 147 | (N,) rows a viewpoint task steers: regional cruise braking or a valid target attitude. |
| `mission_contract` | Function | 163 | Freeze physics, action scaling and observation units; omit reward weights and episode duration. |
| `contract_hash` | Function | 182 | Hash a JSON-compatible contract deterministically, including nested inertia and axis definitions. |
| `mission_from_contract` | Function | 189 | Rebuild the mission constants the feature frame needs from a stored contract. |
| `FeatureEncoder.__init__` | Method | 213 | Bind the mission constants used for scaling; no per-episode state exists, so there is nothing to reset. |
| `FeatureEncoder.pack` | Method | 225 | Validate and join observation, phase and planner guidance into (N, INPUT_SIZE) rows. |
| `FeatureEncoder._guidance` | Method | 270 | Read the viewpoint keys as (N,) region and valid flags and (N, 4) w >= 0 targets, identity when invalid. |
| `FeatureEncoder._row_flags` | Method | 301 | One boolean per environment; numeric 0/1 flags are accepted and checked with the other values. |
| `FeatureEncoder.unpack` | Method | 311 | Rebuild the controller inputs a stored row came from, so a teacher can be queried on that state. |
| `FeatureEncoder.frame` | Method | 326 | Derive the (N, FRAME_SIZE) v3 feature frame; tensor-only so native GPU batches never synchronize. |
| `FeatureEncoder.encode` | Method | 417 | Validate the current inputs and return the frame the network consumes this control step. |
| `FeatureEncoder._body_axis` | Method | 423 | World-shaped batch of one body axis, used to rotate the fixed camera boresight. |
| `FeatureEncoder._perpendicular` | Method | 430 | Project world Z (or Y near the pole) perpendicular to forward; the teacher's singular-axis fallback. |
| `FeatureEncoder._inspection_tangent` | Method | 441 | Unit tangent of the planner's goal on the standoff sphere, with the teacher's parallel-goal fallback. |
| `FeatureEncoder._inertia_tensor` | Method | 456 | Body inertia tensor on the caller's device/dtype, cached; None for the isotropic Simple body. |
| `FeatureEncoder._inertia_product` | Method | 466 | J_world vector = R I_body R^T vector, the same rotate-multiply-rotate sequence as the teacher. |
| `FeatureEncoder._gyroscopic_torque` | Method | 475 | World-axis w x (I w) of the tensor body; zero for the isotropic body. |
| `FeatureEncoder._validate_values` | Method | 485 | Keep ordinary validation errors; native batches assert fatal invariants on their CUDA stream. |
| `BCNetwork.__init__` | Method | 510 | Construct both heads and the checkpointed training-only normalization buffers. |
| `BCNetwork._head` | Method | 527 | One output head: ReLU hidden layers ending in a tanh over three force or three torque axes. |
| `BCNetwork.forward` | Method | 535 | Standardize with the training statistics, then return three force and three torque commands per sample. |
| `read_checkpoint` | Function | 545 | Read and validate one tensor-only checkpoint on CPU before configuring the flight environment. |
| `model_from_checkpoint` | Function | 576 | Construct one inference network from a validated payload and strictly check all tensor shapes. |
| `load_checkpoint` | Function | 591 | Load a checkpoint for standalone inference/test callers that do not need mission setup first. |


### 3.36. `autonomous/behavior_cloning/p2_dataset.py`

**Source:** [autonomous/behavior_cloning/p2_dataset.py](../autonomous/behavior_cloning/p2_dataset.py) · 308 lines · 12 functions

**Responsibility:** Save the policy inputs (44 values), clean teacher command and pole-cap flag (`polar_cap`, read only by relabelling and the probes) of every control step as verified episode shards (v3); load inputs-v1 shards and earlier causal-window datasets as Total rows (`upgrade_v1_inputs`; dispatch by the manifest's schemas, never by width).

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `upgrade_v1_inputs` | Function | 36 | (N, 38) inputs recorded before viewpoint guidance -> (N, INPUT_SIZE) Total rows. |
| `merge_demonstration_batches` | Function | 42 | Join isolated native case recordings in requested order, preserving admission and shard hashes. |
| `DemonstrationWriter.__init__` | Method | 90 | Create a fresh dataset; existing files are never appended or overwritten accidentally. |
| `DemonstrationWriter.begin_episode` | Method | 113 | Start a new contiguous shard. |
| `DemonstrationWriter.before_action` | Method | 120 | Copy the policy inputs and the teacher's command before physics; commit after that step succeeds. |
| `DemonstrationWriter.after_step` | Method | 140 | Commit the pre-action pair after the corresponding physical step completes. |
| `DemonstrationWriter.append_encoded_block` | Method | 148 | Commit an owned CPU block packed on device, after every represented physics step succeeded. |
| `DemonstrationWriter.end_episode` | Method | 177 | Publish an episode shard and its qualification; incomplete/unsafe examples remain excluded by default. |
| `DemonstrationWriter.close` | Method | 211 | Preserve a partial shard after interruption and finalize the dataset status without deleting evidence. |
| `DemonstrationWriter._publish` | Method | 218 | Replace the manifest only after referenced episode files have been written. |
| `stored_input_layout` | Function | 223 | Return the shard array name, its row width, the columns holding the policy inputs for this manifest and |
| `load_demonstrations` | Function | 244 | Load only completed qualified shards; verify hashes, shapes, finite values and contiguous control steps. |

### 3.37. `autonomous/behavior_cloning/p3_train.py`

**Source:** [autonomous/behavior_cloning/p3_train.py](../autonomous/behavior_cloning/p3_train.py) · 528 lines · 18 functions

**Responsibility:** One-model training on frames derived from stored inputs plus expert-relabelled copies, with frozen data splits, GPU metrics, complete-epoch recovery, the feedback-sensitivity probes and reserved action evaluation. Sampling balances phase × viewpoint-guided strata (`phase_sampling_weights`, `bc_model.guided_rows`); a continuation parent from another frame layout is refused.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `action_error_scale` | Function | 49 | Return each command component's training-split RMS, floored, as the error scale of the objective. |
| `phase_sampling_weights` | Function | 54 | Oversample rare strata (phase, or phase x ``guided`` (N,) bool) by the inverse square root of their row |
| `split_episodes` | Function | 62 | Keep every episode sharing an initial-state seed in one split; never split neighboring control rows. |
| `PreparedTrainingData.__init__` | Method | 78 | Validate shards once, derive immutable feature frames from the stored inputs, freeze seed-disjoint splits |
| `PreparedTrainingData.rows` | Method | 134 | Concatenate one stored array (inputs, actions, phases, steps, polar_cap) over a split's recorded |
| `PreparedTrainingData.tensors` | Method | 139 | Prepare split tensors lazily: recorded rows first, then the relabelled copies (train and validation); the test split holds recorded rows only and is materialized only for the final evaluation. |
| `PreparedTrainingData.device_data` | Method | 151 | Reuse one device cache per worker; test rows stay on CPU until final evaluation. |
| `train_candidate` | Function | 162 | Train or explicitly resume complete epochs; continuation starts a distinct experiment from parent weights. |
| `_train_candidate` | Function | 191 | Own one model lifecycle under the output writer lock; only complete validated epochs can be committed. |
| `_train_candidate.commit` | Function | 278 | Snapshot the current completed epoch before callbacks can prune, stop or fail. |
| `evaluate_actions` | Function | 393 | Measure unweighted per-component and per-phase errors on an entire held-out split. |
| `evaluate_actions.reduce` | Function | 421 | Reduce one summed error table to row count and overall/force/torque MSE; a nonfinite sum stops the epoch. |
| `_require_finite` | Function | 441 | Keep the per-batch failure guard without reading CUDA scalars back to Python on the success path. |
| `_training_progress` | Function | 450 | Publish human-readable progress separately from the authoritative recovery generation. |
| `validate_continuation` | Function | 459 | Verify a selected parent before submission and return the immutable identity used at worker startup. |
| `_load_continuation` | Function | 474 | Warm-start compatible parent weights; optimizer, sampler and epoch counters remain fresh. |
| `_read_continuation` | Function | 481 | Read and validate parent weights once, rejecting a concurrent edit to their file or committed index. |
| `evaluate_final_test` | Function | 512 | Evaluate the selected checkpoint once using its frozen seed split; never use this to rank candidates. |

### 3.38. `autonomous/controllers/bc_controller.py`

**Source:** [autonomous/controllers/bc_controller.py](../autonomous/controllers/bc_controller.py) · 68 lines · 3 functions

**Responsibility:** Learned BC inference for every mission phase using the shared stateless feature encoder.

**Functional flow**

Validate checkpoint physics against the fully assembled mission. Each step packs the current state/guidance, derives the feature frame and evaluates the MLP; nothing is carried to the next step, so `reset()` only clears the optional inference snapshot. The same six bounded world-frame commands as Scripted are returned. A v3 checkpoint also follows viewpoint guidance (`region_mode`, `target_attitude_valid`, `target_attitude`); a v2 checkpoint reads the first 53 columns of the same frame and its encoder refuses guided rows, so it flies Total rows only. The optional inference snapshot records the checkpoint's own frame size and groups.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `BCFlightController.__init__` | Method | 22 | Check dynamics/units before any inference and prepare the same encoder used for demonstrations. |
| `BCFlightController.reset` | Method | 43 | The policy keeps no state between steps; only the optional inference snapshot is cleared. |
| `BCFlightController.act` | Method | 48 | Predict six normalized world-axis commands from the current state and public mission guidance. |


### 3.39. `interface/isaac/isaac_policy/isaac_bc.py`

**Source:** [interface/isaac/isaac_policy/isaac_bc.py](../interface/isaac/isaac_policy/isaac_bc.py) · 60 lines · 3 functions

**Responsibility:** BC checkpoint/configuration connection to the common native runtime.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `resolve_checkpoint` | Function | 10 | Require a single local model file; model deserialization is deferred to the flight worker. |
| `configure_mission` | Function | 22 | Restore trained force, torque, speed, cruise and planner settings before scene-contract validation. |
| `create_controller` | Function | 49 | Attach the learned policy to shared PhysX execution with no automatic Scripted maneuver substitution. |

### 3.40. `interface/dashboard/dashboard_policy/dashboard_bc.py`

**Source:** [interface/dashboard/dashboard_policy/dashboard_bc.py](../interface/dashboard/dashboard_policy/dashboard_bc.py) · 14 lines · 0 functions

**Responsibility:** BC policy registration and playback capabilities. The BC workbench owns learning forms; shared flight controls remain common.

**Functional flow**

DESCRIPTOR enables checkpoint input, explains learned maneuver actions and disables ja-thrust because the trained actuator budget is restored by the worker. It adds no separate page, physics or trainer.

This module contains the policy-neutral form descriptor, with no functions.


### 3.41. `launchers/run_cli.py`

**Source:** [launchers/run_cli.py](../launchers/run_cli.py) · 88 lines · 2 functions

**Responsibility:** Standard-library local/SSH transport. User values travel as JSON data; no physics or ML logic.

Remote requests default to `/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code`.
Explicit `--project` overrides `JWST_CLI_PROJECT`; these select SSH destinations only. Local Linux
execution uses the package containing the invoked module.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `main` | Function | 18 | Forward Windows or explicit `--host` requests to the workstation unless `--local` is set; otherwise execute the shared handler locally. |
| `forward_request` | Function | 60 | Send JSON on SSH stdin; quote only the remote directory and installed interpreter in shell syntax. |

### 3.42. `interface/cli_runtime.py`

**Source:** [interface/cli_runtime.py](../interface/cli_runtime.py) · 877 lines · 20 functions

**Responsibility:** Resolve CLI settings, controls and saved-result operations through shared Dashboard configuration, task managers and readers; no physics or ML algorithms.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_default_counts` | Function | 55 | One stage's default count for all three families from the shared plan, e.g. '192 = 48 nominal / ...'. |
| `_count_limits` | Function | 62 | One stage's allowed counts for all three families from the shared plan, e.g. '4..256 in steps of 4'. |
| `_span` | Function | 68 | A setting's shared integer bounds and default for help text, e.g. '1..500, default 200'. |
| `build_parser` | Function | 74 | Reuse native flight options and add workflow/resource operations; omitted values stay omitted. |
| `execute_cli` | Function | 265 | Validate on the execution host, then submit through the same managers used by the browser. |
| `default_cli_output_root` | Function | 407 | Use the same result root and explicit environment overrides as the Dashboard. |
| `flight_config` | Function | 412 | Apply explicit CLI values to a saved/default flight, then reuse the native validation/formulas. |
| `learning_body` | Function | 484 | Map stage options to the browser's request contract; reject flight options instead of ignoring them. |
| `_learning_flight_config` | Function | 556 | Show inherited mission settings without loading datasets or deserializing a model. |
| `_authored_study` | Function | 589 | Load frozen settings and plan resources for an authored or resumed stage-1 study. |
| `_result_operation` | Function | 617 | Expose Dashboard result/lifecycle operations through the same managers, with no new task fallback. |
| `_result_scene` | Function | 705 | Infer the sole recorded scene; leave explicit scene validation to the existing result reader. |
| `_print_artifact` | Function | 715 | Export only a manager-approved artifact, with bounded base64 chunks inside one SSH-safe JSON object. |
| `_use_latest_inputs` | Function | 738 | Fill each omitted input the stage starts from with the newest saved one, as the Dashboard's "Use latest". |
| `_print_learning_allocation` | Function | 756 | Explain effective shared plans on stderr while preserving machine-readable stdout JSON. |
| `_watch_flight` | Function | 786 | Watch the flight this command started, then close its streamed session when asked (flight and playback). |
| `_started_run` | Function | 811 | The run this submission flies; a reused live session starts it as a new run once the worker takes it. |
| `_await_session_close` | Function | 831 | Return the session's state once the worker has left (closed, failed) or, at the timeout, its current state. |
| `_watch` | Function | 842 | Print changed measured progress only; never invent percentages or stop a job on Ctrl+C. |
| `_print` | Function | 875 | Emit inspectable JSON for people and AI CLI clients. |

## Published integration contract

The active runtime snapshot is **`/data/groups/autonomous/runs/g3_runtime_20261003`**. It contains **429 files,
about 3.94 GB**: 161 Group 1 files, 265 Solar files and 3 Group 2 files. JWST v2, Roman v3,
Inspector v2 and all their runtime geometry, textures and star maps now resolve inside this snapshot.
Solar's referenced data and dynamics source are pinned there too; upstream release pointers are not followed.

`interface/runtime_assets.json` records deployment paths, source identities and actual copied-file hashes;
`interface/runtime_assets.py` resolves and checks them before use. `interface/group1/asset_lock.json`
remains the original vehicle/content baseline. Its hash and the Inspector physics contract are preserved
so relocation alone does not invalidate or relabel existing BC datasets/models. A missing or changed
snapshot file raises an error; there is no fallback to the latest shared file.

This freezes our cross-team runtime inputs, not Git branches, the public Isaac/Python environment,
drivers or platform services. The snapshot is a retained Group 3 consumer copy, not a new platform release.

The Inspector uses **162.098477 kg initial wet mass**, the matching COM/full inertia tensor, collision
box and PortNavigation camera. Source +Y maps to body -X; camera up maps to body +Z. The conservative
body collision box is **0.745 x 1.944 x 2.6595 m**, centred at body **(-0.0495, 0, 0) m**.
Our adapter disables nested bodies, colliders and joints before authoring one PhysX rigid body.

Group 3 owns the default ideal, independent world-axis limits: **8 N force and 6 N m torque**.
These are simulation control limits, not the tiny published cold-gas nozzle capabilities. Full-tensor
attitude dynamics remain active. New Approach / inspection / Abort defaults are **0.6 / 0.5 / 0.8 m/s**;
gain defaults are **0.35 / 0.8 / 1.5 / 0.8**. Safety limits stay **0.8 m/s and 10 deg/s**.
Braking is recomputed from the selected mass, force and speed:
`m*v^2/(2*F) + v*delay + 0.1`, giving **6.744 m at the 0.8 m/s limit** with **0.2 s** delay.
This is a conservative planning distance; instantaneous braking uses the actual flight state.
Dashboard, CLI, native Isaac and BC's teacher-search starting point consume the same defaults.
Explicit saved settings retain their choices. Simple retains its original body and controller defaults.

The four camera-facing lamps have a pinned **4000 K / 22-degree cone / 87,951.39 lm per lamp** baseline.
This owned simulation preset is four times the recorded source flux (21,987.85 lm), not a hardware claim.
The consumer enables `PhotometricAreaLightAPI`, which the source's numeric power attribute alone lacked.
Brightness controls scale that photometric power; zero switches off and Reset restores the baseline.
The environment owns one lighting adapter, shared by both control panels. After each physical state read,
it updates renderer-only lamp transforms from the actual body pose: Fabric does not reliably update the
USD parent transform. Local mounts are restored on close; headless runs skip this render work.
The fixed 16 mm camera, 2464 x 2056 sensor, 5 ms exposure, ISO 100 and f/8 are retained. Lighting changes
do not alter the force model or camera geometry. Renderer reference:
[NVIDIA physical lighting](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/lighting.html#physical-lighting).

The 28-valve cold-gas model remains an explicit programmatic reference through
`inspector_mission(base, use_published_thrusters=True)`; only that mode uses valve allocation, delay,
minimum pulses and finite nitrogen. Flights, datasets and checkpoints record the asset baseline and
physical contract. Existing 144 kg models/teachers remain on disk but must be regenerated for this body;
they are not relabelled as compatible. The earlier native evidence in the workspace's
`outputs/asset_baseline_2026-10-02/RESULTS.md` used the prior **0.45 m/s** inspection default;
it does not establish qualification of the new 0.50 m/s setting. Qualification limits remain unchanged.

Group 2 capture loads the reviewed `replicator.py` and `class_labels.py` from
`/data/groups/autonomous/runs/g3_runtime_20261003/group2/src/generation`, with both hashes checked before execution.
The third pinned Group 2 file is `group2/interface/synthetic_schema_v2.json`; its bytes are verified before
camera resources are created and its fixed path/hash are recorded with each pair. Known old default
Factory paths migrate to this copy in saved configurations, CLI and Dashboard. Explicit custom paths
remain available but still require the reviewed executable hashes. Its private
dependency is isolated from other installed `factory` packages. Default saved images are **2464 x 2056**;
the WebRTC overview remains 1920 x 1080. The reviewed Factory hash is `e5826747...`; schema v2 and
class-label bytes are unchanged. The live adapter explicitly selects viewport capture and retains its
own physics freeze, actual-camera validation and isolated sensor product. Upstream offline annotator
orchestration is not used to advance a live flight. No trained perception model is included.

The legacy `auto_capture/episode_*/flight_data.csv` format preserves its original state columns in order and
appends camera/provenance, regional context and GT fields. `group2_storage.py` defines the current header;
read columns by name. New Option A/B archives use the compact tables described in the
[Group 2 interface](../interface/group2/README.md). Structured cells in legacy CSVs contain JSON.
Image paths are relative to the episode folder. Camera positions are in world metres;
old x/y/z remain target-relative body-origin truth.
USD matrices use row vectors, translation in row 3, camera -Z forward and +Y up. `look_at` is a point on
the actual optical axis at target-centre range, not an estimated target pose. Offline CSV rebuild uses
the same serializer; historical records leave unavailable added fields empty.

Capture preserves schema-v2 **camera metadata and CounterfactualPair**; B/both additionally provides verified
semantic and component GT for supported camera-enabled scenes. Live capture does not generate randomized
materials or learned pose estimates. Our `telemetry.csv` and `episodes.csv` retain flight metrics and optional
regional coverage under their declared schemas. Perception PRs are not runtime dependencies for ground-truth BC.


### 3.43. `interface/learning_tasks.py`

**Source:** [interface/learning_tasks.py](../interface/learning_tasks.py) · 617 lines · 28 functions

**Responsibility:** Own registered learning history, account/path checks and job submission, cancellation and lifecycle state.

Request preparation stays in `learning_requests.py`; saved artifact/progress readers live in
[learning_results.py](../interface/learning_results.py). `get()` resolves the owned task and its status
before attaching display results. `has_active_job()` uses lifecycle receipts only, so it does not load
old training curves or flight comparisons while deciding whether a new job may start.
`start()` runs a region check only on a model published under this storage's model root; `overview()`
publishes `scenario_families`, each model's `segment_available`, `integer_ranges`
(every `INTEGER_RANGES` bound, for the sliders) and `stage_inputs` (the input kinds each stage sends), plus the
read-only rule values the workbench shows: `acceptance_limits` (the default `AcceptanceLimits`),
`capability_labels` and `command_family_labels`. It reads the task records once and passes them to
`learning_artifacts()`.
The module functions above the class are shared with the CLI: `learning_storages()` lists the registered roots,
`learning_records()` reads the owned requests and progress newest first (the timing history of both entry
points), `learning_artifacts()` yields reusable results in the **Use latest** order and `latest_artifact()`
takes the first of a kind (from the caller's `records` when it already read them). `check_learning_resources()`
holds the submission's read-only, estimate-based slice, partition-limit and account-policy checks, used by
`start()` and the CLI dry-run: with automatic GPU preparation each stage's estimated `wall_minutes` must fit the
batch MaxTime (the stage job itself is later sized from its measured GPU plan), otherwise the job's.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `scenario_episode_previews` | Function | 33 | Publish every selectable scenario set so browser ranges use the same rules as submissions. |
| `learning_history_roots` | Function | 40 | List this account's default and explicitly registered roots without creating directories. |
| `learning_storages` | Function | 47 | Registered result roots by key: the given output root first, then this account's history roots. |
| `_root_key` | Function | 62 | Namespace result IDs by registered root, including rare cross-root ID collisions. |
| `owned_learning_records` | Function | 67 | Yield (root key, storage, request path) of managed records this account owns in the registered roots. |
| `learning_records` | Function | 76 | Read every owned task's request and progress receipts, newest first, without Slurm or result readers. |
| `learning_artifacts` | Function | 99 | Yield reusable artifacts in the Dashboard's order, whose "Use latest" takes the first one of a kind. |
| `latest_artifact` | Function | 140 | The newest reusable artifact of one kind, exactly as the Dashboard's "Use latest" picks it, or None. |
| `check_learning_resources` | Function | 149 | Check a prepared request's time estimate against this account's GPU slices and Slurm limits; submit nothing. |
| `LearningTasks.__init__` | Method | 178 | Share the API's ownership lock, root and scheduler rather than creating a second service. |
| `LearningTasks._display_reference` | Method | 188 | Cache display-only artifact hashes by file metadata; submission always verifies afresh. |
| `LearningTasks.overview` | Method | 208 | Return actual job history and registered results, trimmed to the workbench's fields; no synthetic values. |
| `LearningTasks.status_history` | Method | 292 | Read owned task lifecycle states with Slurm reconciliation; malformed records block new submissions. |
| `LearningTasks.has_active_job` | Method | 307 | Check lifecycle state without assembling historical models, curves or native flight summaries. |
| `LearningTasks.register` | Method | 311 | Register an existing teacher/dataset/model without copying data or loading a model in the API. |
| `LearningTasks.start` | Method | 320 | Freeze inputs and submit one managed task; prepare each GPU workload before execution. |
| `LearningTasks._submit` | Method | 352 | Submit a prepared owned request; fresh runs and explicit recovery share one scheduler path. |
| `LearningTasks.status` | Method | 391 | Read lifecycle receipts and Slurm state without loading model summaries or flight result trees. |
| `LearningTasks.resume` | Method | 450 | Resume an owned stopped workflow with its frozen scientific settings and a new execution attempt. |
| `LearningTasks._prepare_resume_attempt` | Method | 468 | Archive execution evidence and freeze one attempt while holding the workflow writer lock. |
| `LearningTasks.recovery` | Method | 497 | Return the shared recovery decision used by task selection, CLI inspection and Resume. |
| `LearningTasks._recovery` | Method | 502 | Separate cheap history metadata from explicit verification without weakening worker identity checks. |
| `LearningTasks.get` | Method | 548 | Combine owned lifecycle state with recorded results for Dashboard and CLI inspection. |
| `LearningTasks.cancel` | Method | 557 | Cancel this owned allocation; already completed artifacts remain reusable. |
| `LearningTasks.log_tail` | Method | 574 | Include the current stage's actual error, with a bounded coordinator/worker log tail. |
| `LearningTasks.validation_traces` | Method | 587 | Read one recorded stage 5 comparison's per-seed traces on request; status polling never calls this. |
| `LearningTasks.playback` | Method | 594 | Start a saved BC model or its teacher on one seed in the live flight lifecycle, apart from assessment. |
| `LearningTasks._folder` | Method | 604 | Resolve only current or explicitly registered history roots, never caller-supplied paths. |


### 3.44. `launchers/run_bc_workflow.py`

**Source:** [launchers/run_bc_workflow.py](../launchers/run_bc_workflow.py) · 87 lines · 3 functions

**Responsibility:** Run requested BC stages inside the current GPU Slurm allocation.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `create_flight_runner` | Function | 24 | Inject execution controls while retaining each stage's frozen teacher and model configuration. |
| `main` | Function | 41 | Require a Slurm allocation before invoking any GPU workflow stage. |
| `main.stop_requested` | Function | 50 | Signal only requests a stop; training and flight owners persist at their safe boundaries. |

### 3.45. `autonomous/environment/parameter_settings.py`

**Source:** [autonomous/environment/parameter_settings.py](../autonomous/environment/parameter_settings.py) · 233 lines · 9 functions

**Responsibility:** Own shared flight-control names, units, ranges and application for Scripted and learned policies.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `parameter_rows` | Function | 74 | Broadcast a scalar or select per-environment runtime values, optionally as (N, 1). |
| `BatchedFlightConfig.__init__` | Method | 89 | Internal implementation. |
| `BatchedFlightConfig.__getattr__` | Method | 99 | Internal implementation. |
| `control_grid` | Function | 114 | Return the command resolution for a scene, retaining Simple's existing fine speed grid. |
| `control_range` | Function | 121 | Resolve operator bounds, including the selected safety ceiling for all cruise commands. |
| `snap_control_value` | Function | 133 | Align native-unit values to their command grid; angular grids use degree increments. |
| `control_space` | Function | 150 | Resolve a bounded search for every registered controller parameter in this scene. |
| `experiment_mission` | Function | 203 | Apply control limits and cruise context without relaxing the study's baseline safety ceilings. |
| `build_scripted_config` | Function | 219 | Build Scripted parameters from mission limits and optional overrides, recalculating braking distance. |

### 3.46. `autonomous/behavior_cloning/p3_automl_search.py`

**Source:** [autonomous/behavior_cloning/p3_automl_search.py](../autonomous/behavior_cloning/p3_automl_search.py) · 395 lines · 10 functions

**Responsibility:** Search BC training configurations against one frozen dataset split; rank by validation error, exclude candidates that failed the feedback-sensitivity gate, and publish the selected model.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `run_training_search` | Function | 30 | Run stage 3 on the allocated GPU and bind its model artifact to the verified dataset lineage. |
| `tune_bc` | Function | 61 | Run or explicitly resume TPE under one study writer; completed and interrupted trials keep their identity. |
| `_tune_bc` | Function | 76 | Own ask/tell receipts while numerical workers own epoch state and idempotent intermediate reports. |
| `publish_candidate` | Function | 240 | Copy one completed candidate into the standard model artifact layout and fix its playback path. |
| `candidate_hashes` | Function | 257 | Bind candidate weights and playback metadata to the search receipt before flight selection. |
| `require_training_study` | Function | 264 | A recorded AutoML search must retain its original database; never silently create a replacement. |
| `train_search_candidate` | Function | 319 | Train one proposed candidate in an isolated process and report pruning against the same frozen split. |
| `_train_search_candidate` | Function | 326 | Keep trial setup, epoch reporting and training inside the worker's cooperative signal lifetime. |
| `_train_search_candidate.report_epoch` | Function | 346 | Reconcile committed epochs and recheck pruning after a report/prune crash without conflicting values. |
| `finish_search_candidate` | Function | 386 | Let the study owner commit one finished candidate before updating its JSON receipt. |

### Optional published-valve actuation (2026-09-29)

`autonomous/environment/thruster_actuation.py` owns the policy-neutral allocator, valve delay, pulse
residual and finite-fuel lifecycle. The profile JSON contains the source-derived 6x28 wrench matrix,
twelve pure-axis limits and nonnegative duty solutions; its certificate is verified before use.

| Entry | Responsibility |
| --- | --- |
| `actuator_envelope()` | Verify the stored allocation certificate and return simultaneous isotropic force/torque budgets. |
| `ThrusterActuation.__init__()` / `reset()` | Load device-local geometry and reset selected spacecraft's delay, pulse and fuel state. |
| `ThrusterActuation.allocate()` | Mix pure-axis allocations; uniformly reduce an infeasible coupled request. |
| `ThrusterActuation.advance()` | Delay duty requests, integrate minimum pulses, account for fuel and return the mean body wrench. |
| `InspectionEnvironment.physical_wrench()` | Rotate the held body wrench each physics substep and retain applied world-wrench telemetry. |
| `FreeFlyerConfig.braking_reserve` / `braking_delay_s` / `settled_speed_tolerance_mps` | Shared physical planning inputs and completion tolerance. |
| `AcceptanceLimits.for_mission()` | Derive and freeze initial maneuver timing/settling requirements before search. |

`inspector_mission()` scales default ideal authority by mass and principal inertia; explicit valve
selection uses the stored source certificate. `control_space()` and `validate_settings()` validate
ideal search ranges. `build_scripted_config()` recalculates braking for every candidate.
`mission_contract()` records the chosen mode, body properties and command scales; switching modes
invalidates an existing checkpoint. `training_space()` defines the quantized 0.0001-0.001
learning-rate search with 0.0001 increments and shared 0.0003 starting value used by `train_candidate()`.

`DYNAMICS_PARAMETER_NAMES` centralizes force, torque and both speed limits shared by teacher/model comparison
and checkpoint restoration. Speed limits affect observation normalization; loading a model must restore them.
Angular units convert only in the shared BC frontend. The 14-field registry remains the source for proposal,
validation and selected/teacher tables; CSV fields and the 18-D state / 6-D action interfaces are unchanged.

### Quantized teacher proposals and automatic exploration (2026-09-30)

`initial_exploration_sets()` owns the derived warm-up count shared by the API and authored studies.
`control_grid()` resolves the scene's grids from `CONTROL_GRIDS`; `control_range()` resolves scene bounds
and selected speed ceilings. `snap_control_value()` and `control_space()` apply these same rules to native
values and descriptors. `DEFAULT_INSPECTION_SPEED_MPS` is 0.5. New run configs use v9; v7 stored values
and omitted-field defaults remain historical, while newly explicit CLI speed edits follow current rules.
`teacher_control_space()` validates initial commands and the conditional search bounds.
`validate_settings()` writes tuning-v10 settings for all 14 registered controls, including inspection speed.
`ParameterSearch.ask()` samples the safety ceiling before conditional Approach/Inspection/Abort ranges;
all three speeds remain searchable on the scene's grid. A one-value conditional interval is represented
as a real singleton rather than an invented wider range. `suggest_parameters()` accepts scene resolution
explicitly and returns native flight units. Study identity preserves dependencies and resolution;
incompatible prior studies need a new output directory. Historical teachers/checkpoints remain readable
and reusable under their recorded values, without rewriting files or applying a fixed 0.5 speed requirement.
The frontend only formats/displays values and commits edits; it does not choose flight parameters.
See HOW_TO_USE.md for the single total-budget control, 12,000-step default and exact search ranges.

### Coverage angle search and gain units (2026-09-30)

Coverage angle (`coverage_half_angle_deg`) remains a searched member of the 14-control registry. Scripted and BC
use 20-60 degrees, default 40, in 1-degree increments. BC has no manual Coverage angle editor;
AutoML searches its default range like the other controls. The removed Controller search space
editor stays removed. The selected angle appears in the parameter table and the Step 2 teacher
summary. Previously saved manual BC angle overrides are discarded; other workflow choices survive.
A one-set budget measures the default starting values.

The circled ? beside Mission scenarios explains the three families. In Step 1, Inspection (`nominal`) has
no command; Hover / Abort (`maneuvers`) flies a Hover with an early Continue, then a Hover left by an Abort after
the stable hold, a 100–300-step outer-orbit stay and Return; Viewpoints (`viewpoint`) flies 3–4 exported
viewpoint goals with a final Hover, without the coverage requirement. Continue requires a continuous stable hold
(default 5 s); Return follows completed retreat. Requests wait for legal phases and required prior completion.
All parameter sets reuse the same cases; selecting all three means three flights per set.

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
The same units appear in BC results. New teacher settings use tuning-v10 and browser storage v15.

### 3.47. `autonomous/behavior_cloning/p2_collect_demonstrations.py`

**Source:** [autonomous/behavior_cloning/p2_collect_demonstrations.py](../autonomous/behavior_cloning/p2_collect_demonstrations.py) · 385 lines · 10 functions

**Responsibility:** Plan and collect teacher demonstrations with weighted family quotas (`collection_quotas`: viewpoint counts twice, a quarter of its cases are mixed, about half of each family is perturbed), actual maneuver compensation and per-round replanning (`collection_round`), replacing only unsafe or incomplete flights. `goal_finishing()` keeps recovery perturbations off rows dwelling at a viewpoint goal.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `goal_finishing` | Function | 38 | (N,) rows dwelling at a viewpoint goal: region rows within GOAL_REACHED_DISTANCE_M of navigation_goal. |
| `RecoveryPerturbation.__init__` | Method | 57 | See the enclosing lifecycle contract. |
| `RecoveryPerturbation.apply` | Method | 71 | Return the actual normalized command; original teacher labels remain untouched. |
| `RecoveryPerturbation.after_step` | Method | 120 | Count only commands whose physics step succeeded, including interrupted burst lengths. |
| `RecoveryPerturbation.summary` | Method | 137 | Report planned mode separately from actual perturbations, including zero-burst episodes. |
| `collect_demonstrations` | Function | 145 | Fill weighted family quotas using actual maneuver compensation; replace only unsafe or incomplete examples. |
| `collection_quotas` | Function | 278 | Weighted per-family quotas of one collection request, its mixed viewpoint share and recovery splits. |
| `collection_round` | Function | 294 | Plan one round's missing cases in family order: missing[family] = {clean, perturbed} counts to fly. |
| `demonstration_scenarios` | Function | 318 | Freeze varied cycles, goals and base-clock trigger points; actual flights supply extra maneuver steps. |
| `assess_demonstration` | Function | 351 | Admit safe, complete demonstrations without requiring high coverage. |

### 3.48. `autonomous/behavior_cloning/p5_validate_flight.py`

**Source:** [autonomous/behavior_cloning/p5_validate_flight.py](../autonomous/behavior_cloning/p5_validate_flight.py) · 500 lines · 9 functions

**Responsibility:** Stage 5 paired flight selection, independent final assessment and DAgger before/after evidence. `model_capabilities()` turns the final comparison into per-family verdicts (`nominal`, `hover`, `abort_return`, `viewpoint`: true, false, or null when not flown), written to `comparison.json` and the final `training_report.json` before the model is pinned; `maneuver_outcomes()` reads recorded outcomes (`pass`, `pass_interrupted`, `fail`, `unknown`, `not_applicable`). On the process backend `assess_model()` skips the viewpoint family (`families_skipped`). Qualification rests on Total inspection alone: `assess_model()` sets `qualified` to the `nominal` verdict (development candidates and the final test, `training_final_qualified`), and `validate_model()` selects among qualified candidates by the number of passed capabilities, then `candidate_rank()`, then lower validation MSE; each candidate receipt also stores its `capabilities`. The module also owns the capability names and their verification status: `CAPABILITY_FAMILIES`, `REGION_CHECK_PREREQUISITES` (what each region check builds on, recorded in its receipt, never required), `CAPABILITIES`, `CAPABILITY_LABELS`, the command families `BC_FAMILIES` (`hover`, `abort_return`, `region_launch`, `region_switch`, each with its label and the capabilities it combines) and `BC_ALWAYS_UNSUPPORTED` (`close_up`). `model_command_support()` turns the Stage 5 record in `training_report.json` (older models: `training_final_qualified`, Total only) and the region-check receipts in `model_info.json` validations into `passed` / `failed` / `not_checked` states per capability and per family, for display; no state locks a command, and `unsupported_commands` is always `close_up`. `interface/learning_results.maneuver_support()` caches it for the Live and model views. `model_lineage()` and `seen_seeds()` give Stage 5 and the region checks the same teacher lineage and forbidden seeds.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `validate_model` | Function | 65 | Freeze development selection before final tests; resume committed work without selecting again. Only candidates whose Total inspection passed qualify; more passed capabilities, then `candidate_rank`, then lower validation MSE pick the winner. |
| `assess_model` | Function | 177 | Compare one BC policy and its teacher on identical initial states and maneuver schedules; `qualified` is the Total inspection (`nominal`) verdict alone. |
| `model_lineage` | Function | 313 | Verify a model and the teacher it learned from; the model's recorded lineage wins over a selected teacher. |
| `seen_seeds` | Function | 327 | Seeds an assessment of this model never reuses: excluded earlier, its training splits, its teacher's search. |
| `model_capabilities` | Function | 335 | Per-capability Stage 5 verdicts of the BC policy: True/False for a flown family, None when it was not flown. |
| `model_command_support` | Function | 361 | Verification status of a saved BC model's commands for display (`capabilities`, `families`: passed / failed / not_checked; `reason` only for unusable records); no state locks a command. |
| `maneuver_outcomes` | Function | 405 | Summarize complete requested cycles without changing recorded constraints or flight qualification. |
| `_recorded_outcomes` | Function | 458 | Group statuses from recorded per-kind outcomes: interrupted requests count as handled, not missing. |
| `comparison_curve` | Function | 490 | Keep a bounded first-episode display trace; CSV remains the source for full-resolution results. |

### `autonomous/behavior_cloning/p5_region_checks.py`

**Source:** [autonomous/behavior_cloning/p5_region_checks.py](../autonomous/behavior_cloning/p5_region_checks.py) · 499 lines · 34 functions

**Responsibility:** Post-publication checks of a BC model on the real component planner: `region_static` (launch every component region) and `region_dynamic` (four in-flight command flows). Owns the cases, the flow state machine that `interface/isaac/region_flow_driver.py` steps inside the flight, the case judgements and the receipt; it imports no interface or platform module (the native runner is injected).

**Reading order:** Constants and `REGION_FLOWS` → `RegionFlow` → case judgements → the two evaluators → plan, flight and seed helpers.

**Classes / data structures:** `RegionFlow`.

**Functional flow**

1. `workflow.run_workflow()` dispatches the purposes `region_static` / `region_dynamic` (stage `validate`, process backend) to `assess_region_static()` / `assess_region_dynamic()`. The teacher comes from `p5_validate_flight.model_lineage()`; `check_seeds()` shifts `REGION_CHECK_SEEDS` (50, 51) by 1000 until none is in `p5_validate_flight.seen_seeds()` (earlier exclusions, the model's training splits and its teacher's search).
2. `region_check_plan()` gives 16 static cases (8 regions × 2 seeds) or 8 dynamic cases (`total_then_region`, `region_hover_continue`, `region_abort_return`, `completion_to_neighbour` × 2 seeds). `check_flight(case, policy, model=None, *, teacher=None)` composes each ordinary Live flight of exactly one model or one exported teacher: Segment NBV on the case's regions (Total for `total_then_region`), `REGION_CHECK_STEPS` (16000) and region history on. `region_check_workload()` (cases, flights, steps) sizes the request estimate in `learning_requests` and the workload description in `workflow`; `component_flight_fields()` gives the Live inspection fields of a component flight to both and to `learning_requests.live_inspection_fields()`. `_fly()` calls `runner.run_live_flights()` for the teacher on every case, then for the model only where its teacher passed, and commits each judgement in a `StageCheckpoint`.
3. `RegionFlow` is pure: `observe(row)` records events, `next_command(step, state)` returns the next stage's command once its conditions hold (`FLOW_CONDITIONS`), `acknowledge()` advances on the worker's answer (within `ACKNOWLEDGEMENT_STEPS`, 200), `fail()` / `finish()` close the flow and `receipt()` is the JSON the driver writes as `region_flow_receipt.json`.
4. `static_case_result()` passes a case when the flight completed with zero safety events, the common and regional gate sections passed and exactly one task visited only the region. `dynamic_case_result()` requires a completed, safe flight, the flow done with every command accepted, each expected task passed with a settled completion Hover, and the flow's own check (Total before the task, the same visit after Hover, the visit frozen during retreat and kept after Return, or a switch from a completed Hover). `judge_flight()` reads the `JUDGED_RECORDS` of a finished flight (status, gate, inspection tasks, flow receipt; a missing one is `{}`) and applies the case's judgement; `_commit_flight()` and the Stage S entry `region_flow_driver.main()` both use it.
5. `_assess_region_check()` writes `region_static_check.json` / `region_dynamic_check.json` (`jwst-bc-region-check-v1`) with per-case teacher and BC results; `qualified` needs every case passed, teacher failures included. Before the first flight it commits the check's `background` once (so a resumed check keeps it): `capabilities_at_check` (the model's `model_command_support()` states) and `prerequisites_not_passed` (the `p5_validate_flight.REGION_CHECK_PREREQUISITES` of the purpose that had not passed); both go into the receipt and never change the judgement, and no capability state blocks a check. `workflow` records it in the model's `model_info.json` through `task_storage.record_model_validation()`.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_task` | Function | 53 | An in-flight component task at the checked coverage target (the client gate refuses others for BC). |
| `region_flow` | Function | 88 | The flow file one dynamic case hands to its native flight (JWST_REGION_FLOW). |
| `validate_region_flow` | Function | 95 | Return an owned flow definition; reject unknown commands, conditions, regions or duplicate stages. |
| `RegionFlow.__init__` | Method | 132 | Start at the first stage of a validated flow definition (region_flow output or its JSON copy). |
| `RegionFlow.active` | Method | 142 | Whether stages remain and nothing failed. |
| `RegionFlow.done` | Method | 147 | Whether the last stage held without a failure. |
| `RegionFlow.observe` | Method | 151 | Record one completed control step's true events (a recorded telemetry row). |
| `RegionFlow.next_command` | Method | 155 | Return (command, parameters) to send at boundary step, or None; command-free stages advance at once. |
| `RegionFlow.acknowledge` | Method | 180 | Record the worker's answer to the pending command; acceptance starts the next stage at this step. |
| `RegionFlow.fail` | Method | 192 | End the flow with a reason (client gate refusal, missing acknowledgement); a pending command is kept. |
| `RegionFlow.finish` | Method | 200 | Record how the episode ended; a flow still waiting for a stage fails there. |
| `RegionFlow.receipt` | Method | 206 | The JSON flow evidence dynamic_case_result judges. |
| `RegionFlow._holds` | Method | 215 | Whether every condition of a stage holds at this boundary. |
| `RegionFlow._advance` | Method | 233 | Begin the next stage at this boundary; only later rows' events count for it. |
| `static_case_result` | Function | 239 | Judge one component launch from its status.json, gate.json and inspection_tasks.json. |
| `dynamic_case_result` | Function | 258 | Judge one command flow: completed flight, zero safety events, every command accepted, the flow done, each |
| `judge_flight` | Function | 298 | Judge one check case's finished flight from the JUDGED_RECORDS in its metrics directory (missing ones are {}). |
| `assess_region_static` | Function | 307 | Launch every component region at the check seeds; the model qualifies when every case passes. |
| `assess_region_dynamic` | Function | 312 | Fly every command flow at the check seeds; the model qualifies when every case passes. |
| `region_check_plan` | Function | 317 | The fixed cases of one check: every region (static) or every flow (dynamic), each at every seed. |
| `region_check_workload` | Function | 328 | Flights of one check: every core case, flown by each check policy (the teacher, then the model). |
| `component_flight_fields` | Function | 334 | The Live inspection fields of a component (Segment NBV) flight on the given regions. |
| `check_flight` | Function | 343 | The ordinary Live flight one check case asks the native runner for, apart from its directory. |
| `check_seeds` | Function | 357 | Shift the check seeds together until none trained, validated or searched the model (as Stage 5 does). |
| `_assess_region_check` | Function | 367 | Fly the teacher on every case, then the model where its teacher passed; commit each flight, then the receipt, which also records `capabilities_at_check` and `prerequisites_not_passed` (background only). |
| `_fly` | Function | 431 | Fly one policy's uncommitted cases as ordinary Live flights; commit each flight's judgement when it ends. |
| `_fly.finished` | Function | 441 | Judge and commit one finished flight (the runner may call this from its worker threads). |
| `_commit_flight` | Function | 455 | Judge one flight from its metrics directory and pin the records the judgement read. |
| `_attempt_directory` | Function | 464 | A fresh attempt directory name for an uncommitted flight; earlier attempts stay as evidence. |
| `_result` | Function | 471 | A case verdict: passed only when every check is exactly True, with the names of the checks that were not. |
| `_safe` | Function | 477 | Zero recorded safety failures and contact steps. |
| `_visit` | Function | 482 | The (task, visit) identity a snapshot recorded, or None. |
| `_completion_view` | Function | 489 | The recorded completion view of a gate task row's first visit (inspection_tasks.json), or {}. |
| `_finite` | Function | 497 | A finite real number (not bool). |


### 3.49. `autonomous/behavior_cloning/workflow.py`

**Source:** [autonomous/behavior_cloning/workflow.py](../autonomous/behavior_cloning/workflow.py) · 409 lines · 7 functions

**Responsibility:** Dispatch BC stages under one writer, verify committed outputs, and describe actual backend work for resource planning. `MODEL_CHECK_PURPOSES` (`cpu_compatibility`, `region_static`, `region_dynamic`) are validate-only, process-backend checks of one published model, evaluated by `p5_validate_flight.assess_model` and `p5_region_checks`. It owns the time-budget schema (`TIME_BUDGET_SCHEMA`, v2; `ACCEPTED_TIME_BUDGET_SCHEMAS` also reads v1 records): `worker_wall_minutes()` takes a worker's job time from the recorded budget, else from the manual `wall_minutes`. Region-check workloads come from `p5_region_checks.region_check_workload()`.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `artifact_reference` | Function | 46 | Read a user's selected published result and pin its small metadata files by hash. |
| `verify_reference` | Function | 83 | Reject edited metadata after submission; dataset shards and weights are checked by their own loaders. |
| `describe_learning_workload` | Function | 91 | Describe stage work and its independent lanes without moving scheduling into the learning core. |
| `completed_stage` | Function | 260 | Verify a managed stage handoff before allocating a GPU merely to rediscover its completion. |
| `worker_wall_minutes` | Function | 274 | The job time a worker runs under: its recorded automatic time budget, else the request's manual minutes. |
| `run_workflow` | Function | 286 | Execute requested stages in order; advance only after a reusable result passes its own checks. |
| `_run_workflow` | Function | 292 | Run under exclusive ownership; each completed stage is a verified durable handoff. |

### 3.50. `autonomous/behavior_cloning/automl_settings.py`

**Source:** [autonomous/behavior_cloning/automl_settings.py](../autonomous/behavior_cloning/automl_settings.py) · 101 lines · 4 functions

**Responsibility:** Define BC training choices and the shared TPE sampling helpers for the two AutoML stages.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `initial_exploration_sets` | Function | 28 | Allocate initial exploration from the total budget; users only choose the total set count. |
| `training_space` | Function | 35 | Validate quantized/categorical BC choices; data splits and evaluation gates stay fixed. |
| `suggest_parameters` | Function | 73 | Sample continuous, quantized or categorical choices with optional scene-specific resolution; return native units. |
| `require_optuna` | Function | 92 | Load the optional search dependency only in an experiment worker, never during API startup. |

### 3.51. `interface/task_storage.py`

**Source:** [interface/task_storage.py](../interface/task_storage.py) · 365 lines · 21 functions

**Responsibility:** Shared minute task IDs, classified CLI output folders and safe historical lookup.

**Reading order:** Naming contracts → root/layout → task creation and lookup → record discovery → path checks.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `default_output_root` | Function | 27 | Share one personal output root; honor explicit legacy overrides without moving their contents. |
| `group2_run_paths` | Function | 40 | Resolve shared delivery defaults for managed or standalone identities without creating directories. |
| `exclusive_file` | Function | 56 | Hold a nonblocking POSIX lock throughout a shared submission, model export or API service lifetime. |
| `TaskStorage.__init__` | Method | 74 | Resolve a root without creating it, so CLI previews and history reads remain read-only. |
| `TaskStorage.learning_root` | Method | 83 | Return the destination for new learning tasks and their artifact registry. |
| `TaskStorage.model_root` | Method | 88 | Return the separate directory for complete reusable BC model bundles. |
| `TaskStorage.profile_root` | Method | 93 | Keep resource measurements separate from flights and learning artifacts. |
| `TaskStorage.history_roots` | Method | 98 | Read former default locations only for the corresponding personal default output root. |
| `TaskStorage.capture_root` | Method | 111 | Resolve a Scripted flight's shared capture directory without creating empty image folders. |
| `TaskStorage.handoff_root` | Method | 117 | Keep passive U2 records beside captures, independent of image cadence or retention. |
| `TaskStorage.handoff_packages` | Method | 126 | Present existing delivery manifests without reading flight streams or following linked directories. |
| `TaskStorage._scripted_group2_root` | Method | 175 | Validate one managed Scripted identity before resolving its cross-team result directory. |
| `TaskStorage.history_boundary` | Method | 182 | Return the allowed current or historical root containing an unlinked managed path. |
| `TaskStorage.models` | Method | 192 | Discover complete published bundles only; training checkpoints remain inside learning tasks. |
| `TaskStorage.publish_model` | Method | 200 | Export one immutable model bundle with provenance; never replace an earlier stage's model. |
| `TaskStorage.record_model_validation` | Method | 250 | Register backend-specific receipts; model checks (CPU compatibility, region checks) never replace main qualification, and each records its own purpose slot that the capability status reads. |
| `TaskStorage.create` | Method | 283 | Reserve a minute-stamped directory atomically; retry numeric suffixes on collisions. |
| `TaskStorage.directory` | Method | 298 | Resolve new or legacy IDs, rejecting ambiguous copies, links and paths outside the root. |
| `TaskStorage.records` | Method | 326 | Find only managed records at known depths; never scan datasets or checkpoint subtrees. |
| `TaskStorage.artifact_registries` | Method | 348 | Include existing Dashboard and CLI learning registries without relocating artifact paths. |
| `TaskStorage._checked` | Method | 353 | Reject symlink/junction traversal in every managed path component beneath this root. |

### 3.52. `gpu/gpu_limits.py`

**Source:** [gpu/gpu_limits.py](../gpu/gpu_limits.py) · 99 lines · 5 functions

**Responsibility:** Read effective account resource limits and validate the same requests for CLI and Dashboard.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `awarded_memory_bytes` | Function | 14 | Bound one training worker by the inherited Slurm memory grant, not whole-card free memory. |
| `account_limits` | Function | 36 | Return the published effective user policy; never substitute a different user's entitlement. |
| `validate_resources` | Function | 54 | Validate requests before submission; the scheduler remains authoritative for availability. |
| `site_plan_rules` | Function | 75 | Read site-published plan knobs without weakening them through process environment overrides. |
| `site_plan_rules.number` | Function | 84 | Reject malformed or nonpositive numeric platform settings. |

### 3.53. `gpu/gpu_plan.py`

**Source:** [gpu/gpu_plan.py](../gpu/gpu_plan.py) · 504 lines · 13 functions

**Responsibility:** Measure bounded real workloads, reuse fresh evidence, and validate plans with the site's checker. A BC stage's fingerprint also hashes `p5_region_checks.py`, `interface/learning_requests.py` and `interface/learning_results.py`, which every BC worker and its flights import.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `source_fingerprint` | Function | 32 | Hash the complete application for API reuse; GPU profiles use a separate workload fingerprint. |
| `workload_source_fingerprint` | Function | 49 | Hash execution sources/assets only; ignore Dashboard presentation and unrelated learning stages. |
| `_runtime_asset_identity` | Function | 112 | Pin measured scene dependencies without invalidating numerical profiles for capture/model updates. |
| `workload_identity` | Function | 138 | Bind reusable measurements to code, runtime, account policy and a complete workload description. |
| `official_plan_comment` | Function | 164 | Validate workload agreement and delegate authoritative acceptance to jwst-gpu-plan. |
| `select_plan` | Function | 193 | Select actual measured concurrency under the requested budget; never inflate slices or measurements. |
| `prepare_plan` | Function | 250 | Reuse matching fresh evidence or schedule a bounded interactive profile, then check the derived plan. |
| `load_fresh_profile` | Function | 298 | Reject missing, expired, mismatched or altered evidence without refreshing its measurement time. |
| `measure_workload` | Function | 315 | Measure process VRAM and device utilization while executing real, isolated production-code samples. |
| `_process_children` | Function | 356 | Find descendants of this measurement worker without treating other users' GPU processes as ours. |
| `_gpu_sample` | Function | 373 | Read only the allocated GPU; keep device utilization separate from per-process memory. |
| `_resident_memory_mib` | Function | 395 | Conservatively sum this worker's process RSS, retaining shared pages in each process's footprint. |
| `measure_point` | Function | 408 | Run one real sample per worker concurrently, retaining raw samples and normalized unit durations. |

### 3.54. `gpu/slurm_jobs.py`

**Source:** [gpu/slurm_jobs.py](../gpu/slurm_jobs.py) · 321 lines · 21 functions

**Responsibility:** Submit and observe owned Slurm jobs; never import Dashboard, Isaac or learning algorithms.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `run_command` | Function | 24 | Run a checked command with captured text and a timeout; allow a backend transport override. |
| `_slurm_seconds` | Function | 30 | Read Slurm's D-HH:MM:SS or HH:MM:SS duration without treating unavailable values as zero. |
| `current_user` | Function | 39 | Resolve the OS account name used for API ownership and scheduler checks. |
| `clean_job_environment` | Function | 48 | Drop inherited Slurm allocation/resource overrides and GPU visibility/budget values. |
| `SlurmJobs.__init__` | Method | 71 | Bind project/output roots and an injectable scheduler command transport. |
| `SlurmJobs.enable_existing_allocation` | Method | 79 | Reuse only a running GPU allocation verified by Slurm, never a CPU API allocation or guessed GPU ID. |
| `SlurmJobs.validate_allocation` | Method | 104 | Reject an undersized existing allocation before creating a task or launching a worker. |
| `SlurmJobs.submit_gpu` | Method | 115 | Submit through automatic preparation when needed, or reuse a verified allocation. |
| `SlurmJobs._run_allocated` | Method | 169 | Keep the allocated CLI in the foreground, print durable progress and retain the complete worker log. |
| `SlurmJobs.capabilities` | Method | 195 | Report scheduler availability without starting a worker. |
| `SlurmJobs.limits` | Method | 199 | Read this account's effective policy on each new request rather than cache stale grants. |
| `SlurmJobs.validate_request` | Method | 203 | Apply account and borrowed-allocation checks shared by every user-facing entry. |
| `SlurmJobs.needs_plan` | Method | 209 | Detect the site's checker or an explicit measured-plan request without invoking a workload. |
| `SlurmJobs.job_command` | Method | 213 | Build one validated argument vector for CPU preparation, measurements or production workers. |
| `SlurmJobs.submit_recorded` | Method | 235 | Persist intent before submission and retain ambiguous outcomes instead of silently retrying. |
| `SlurmJobs.cancel_job` | Method | 258 | Signal or cancel an owned child allocation after checking the scheduler's current owner. |
| `SlurmJobs.request_preparation_stop` | Method | 271 | Ask the coordinator to stop owned children; borrowed allocations never enter this path. |
| `SlurmJobs.partition_time_limit` | Method | 282 | Read MaxTime in minutes; zero is unlimited and None means the limit could not be checked. |
| `SlurmJobs.query_job` | Method | 302 | Read a flight's accounting state, treating an absent record as still pending. |
| `SlurmJobs.cancel_pending` | Method | 313 | Cancel only a still-pending flight job; running workers receive file-based stop requests. |
| `SlurmJobs._execute_command` | Method | 318 | Apply the common timeout/check/output contract through this backend's transport. |

### 3.55. `launchers/run_gpu_task.py`

**Source:** [launchers/run_gpu_task.py](../launchers/run_gpu_task.py) · 449 lines · 11 functions

**Responsibility:** Internal resource coordinator and measured worker entry shared by Dashboard and CLI.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `describe_workload` | Function | 24 | Translate existing task metadata into real independent units and a bounded resource sample. |
| `run_measurement_unit` | Function | 65 | Exercise the existing numerical trainer or native flight path; never publish samples as accepted results. |
| `coordinate` | Function | 191 | Prepare and submit stages sequentially, retaining one user-facing task and separate child receipts. |
| `coordinate.on_stop` | Function | 201 | Turn coordinator signals into a durable stop, then close only its owned children. |
| `coordinate.update` | Function | 210 | Publish preparation progress independently of flight metrics and BC algorithm progress. |
| `coordinate.cancelled` | Function | 216 | Respect both user cancellation and the coordinator allocation's stopping signal. |
| `coordinate.wait_job` | Function | 223 | Observe one recorded child; allow cooperative flight stop before cancelling a stuck worker. |
| `execute_worker` | Function | 360 | Execute only inside a verified GPU allocation and publish a separate completion receipt. |
| `execute_worker.stop_worker` | Function | 375 | Preserve normal flight stop semantics; interrupted learning retains its stage artifacts. |
| `main` | Function | 421 | Dispatch internal coordination/measurement/worker modes; public options remain in run_cli. |
| `main.unit_command` | Function | 433 | Save a resource sample description and invoke the same isolated unit entry. |

### BC runtime dependencies

**Source:** [runtime_dependencies.py](../autonomous/behavior_cloning/runtime_dependencies.py)

| Function | Purpose |
| --- | --- |
| `enable_learning_packages()` | Append personal add-ons after platform packages; no automatic installation. |
| `check_learning_dependencies(stages)` | Check CPU imports, the Optuna pin and compatible transitive requirements before GPU preparation; return actual versions and paths. |


## 2026-10-01 BC recovery and independent history

`p2_collect_demonstrations.py` now assigns clean/perturbed collection quotas and owns `RecoveryPerturbation`.
`run_inspection()` applies its optional action transform between teacher inference and physics. The Isaac
adapter resets and commits the recovery state; `DemonstrationWriter.before_action()` stores the pre-action
policy inputs and the clean teacher label, while the executed command stays in telemetry. Saved metadata contains
actual perturbation counts and durations.
`LearningTasks` reads registered, account-owned Dashboard/CLI history roots with distinct root/task keys;
`bc_workbench.js` selects and restores a separate record for each stage, including failed development
comparisons. Reading history does not launch flights. Stage 5 shows Teacher and BC only (verdict, scope, three
tiles, per-seed coverage and translation-effort curves, BC − teacher differences, flight checks); its per-seed
data come from `GET /api/learning/<id>/validation-traces`. The sixth **Live flight** view is not a pipeline
step: it posts `/api/learning/playback` with policy, seed, steps and `region_history` (the box, on by default where
the model's scene has component regions; in flight the same box sends `region_history`), and draws six charts from
the shared telemetry poll:
- `renderLiveCoverage`: total coverage, with a Total / 8 regions switch over the recorded `*_sample_coverage`;
- `renderLiveInspection`: the latest inspection task, each selected region's `region_visit_coverage` from 0 %
  on the task clock, against the 95 % target;
- standoff error, camera pointing error, cumulative translation effort, and relative speed with the speed limit
  as a dashed line.
Its Regional inspection mode adds `inspection_mode=segment_total_nbv` and `segment_regions`; the teacher and a
BC model alike may start it, and receive in-flight component commands, when the model's scene allows Segment
NBV (`segment_available`). For a BC model the Step 6 note shows each command family's verification status
(`maneuver_support.families`), which never disables a control. Stage 5 also shows the capability tags and
region-check receipts. The optional DAgger stage
is described below.


### Roman target integration (2026-10-02)

Dashboard and `run_cli --scene roman` store `scene=group1`, `group1_scene_mode=roman`.
`GROUP1_SCENE_FILES` maps Roman to its independent `roman_scene.usda`. `load_scene()` forwards the
same mode to `read_surface_survey()`; `_read_region_contract()` selects and validates the target's own
published labels. Roman uses primary/secondary mirror and solar-array-sunshield classes. Solar still
uses JWST geometry/labels and is the only mode that starts the Solar display runtime.
`optimization_settings()` retains Roman in its frozen base config. Collection, model training and flight
validation retain artifact lineage; model physics/observation compatibility is checked before inference.
GPU scheduling, control, recording and capture stay in their existing common owners.

### Inspection mode call boundaries — 2026-10-15

`run_config` owns shared Total/regional mode, regions and threshold validation. New regional tasks require
sequential/per-region; old global/aggregate settings are rejected for launch while historical result readers
retain their meaning. `normalize_inspection_command()` is the common CLI/Dashboard/Isaac command contract:
`mode=segment_total_nbv` with regions/target starts fresh visits; `mode=total_nbv` returns to original guidance.
`SegmentTask` is immutable task intent. `replace_task()` creates new visit identities and clears only fresh
visit progress/planning attempts, including bounded repair/retry budgets. `SegmentNBVPlanner.update()`
counts valid active-region images during travel after the selection boundary. At the coverage threshold
it retains the component goal with status `finishing`; completion needs arrival within 1 m and the goal's
aim sample visible in a current measurement. `_repair_candidates()` appends at most 24 validated oblique
views per pass, for at most three passes; `_recover_goal()` also allows at most four useful once-only
retries. Candidate prefixes remain stable. `_complete_visit()` freezes the verified completion view and
fresh counts; neither prediction nor reaching a goal earns coverage.
`telemetry()` exposes the fresh semantic marker, active mode, visit lifecycle/counts/fraction and historical
eight-family fractions. `SurveyGeometry.visible_samples()` is shared by prediction and measurement;
`SurfaceSurvey.observe(requested=...)` returns real current observations, including historically seen points
required by a fresh visit. `requested_samples()` also requests the current aim sample after it has been
covered, including for completed tasks returning from Abort. Its episode-wide historical bitmap
accumulates only while `track_history=True`;
disabling history freezes the bitmap without preventing requested fresh-visit measurements.

`SegmentScriptedFlightController` dispatches by active mode, adds regional goal arrival braking and reuses
the original Scripted guidance for Total. `InspectionEnvironment.request_inspection_task()` owns legal
runtime switching in both directions; `flight_state()` exposes only available commands. Original direction
coverage continues under its existing rules during regional flight. `flight_loop._consume_flight_command()`
publishes authoritative delayed acknowledgements. Switching preserves episode/physics/safety state;
Pause/Resume does not create another visit. Completion Hover, including after Abort/Return, requires the
current reached goal and newly observed aim sample. Exhausted finite search uses safe Hover but leaves
the visit incomplete. The JSON ledger's `completion_view_rule` and `completion_view` expose this evidence;
formal all-region 95% capability still requires native qualification.

`_nearby_candidates()` proposes views from the current shell direction and 10/25-degree arcs rather than
requiring a sample-normal position. `_choose_goal()` refreshes those views on ordinary replans before the
wider fallback; `_best_goal()` ranks all useful views by one coverage-gain/travel-and-turn-cost score.
`_search_shell_candidates()` supplements normal seeds with distributed camera positions over the whole
shell; initialization and three bounded repair passes cache accepted views rather than rescan every step. All use `SurveyGeometry.visible_samples`, append stable candidate IDs and retain the
512-point/95% contract. Per-visit `nearby_searches` bounds work to 32 calls, at most 12 new views per call.
`goal_observed` prevents arrival dwell from replacing an actual target frame; measured transit gains can
retire a now-satisfied goal. `completion_allowed` lets the environment reject completion during manual
Hover until the fixed anchor and actual settled position agree with the component view. The regional
metric accumulator retains a prior physical settling event only during the same uninterrupted Hover/task.

Dashboard `telemetry.js` selects recorded Total or a specific fresh visit, retains task/visit boundary events
during display decimation and preserves old cumulative-result interpretation. `charts.js` renders the
visit zero baseline, target and start marker on the episode time axis. `app.js` keeps chart/history viewing
separate from `inspection_task` commands; user chart selection survives polling.

`component_gt.write_component_gt()` validates colors/classes and creates stable family masks.
`ComponentSemanticLayer` attaches/removes anonymous runtime USD labels. `export_factory()` validates
completed paired captures and writes portable Group 2 files plus seed-grouped splits/provenance.
Existing `group2_capture`, storage and U2 recorders own capture lifetime, atomic storage and image indexing.
`FlightRunRecorder.record_surface_samples()` writes the stable sample manifest. Telemetry v13, episode
metrics v14 and task-history v2 retain fresh visits and previous task outcomes. Group 2 frame/flight-data/U2
context receives the same pre-action visit metadata without changing semantic labels or masks. See
[SEGMENT_NBV.md](../SEGMENT_NBV.md) for output locations, formulas, commands and qualification limits.

### 3.56. `interface/learning_requests.py`

**Source:** [interface/learning_requests.py](../interface/learning_requests.py) · 615 lines · 23 functions

**Responsibility:** Shared BC settings validation, artifact selection and allocation time planning for Dashboard and CLI, plus the Live flight configuration (`live_flight_config()`: a saved BC model or its teacher on one seed, Total or Segment NBV through `live_inspection_fields()`; `teacher_flight_config()` folds a teacher's exported parameters, also for the CLI preview). `SETTINGS` owns the defaults (three families; 192 / 96 / 48 episodes, scaled to the selected families by `learning_episode_plan()`; 200 trials, batch 8, 6 GPU slices, DAgger on), `INTEGER_RANGES` every integer bound (published to the Dashboard), `STAGE_INPUTS` the input kind each stage starts from and `fixed_learning_settings()` the startup trials, collection rounds and patience the server forces; `estimate_learning_time()` plans each stage's native launches (`STARTUP_SECONDS_PER_LAUNCH`), planned case steps (`planned_case_steps()`, `PLANNED_MANEUVER_STEPS`) at `GPU_BATCH_STEP_SECONDS` / `PROCESS_STEP_SECONDS`, training sample-epochs and DAgger retraining, scales it by the median measured/planned ratio of up to ten matching v2 budgets (`_history_factors()`) and records the estimate × `TIME_SAFETY_FACTOR` per stage (schema `workflow.TIME_BUDGET_SCHEMA`; with automatic GPU preparation each stage job is then sized from its measured GPU plan); `available_scenarios()` narrows the default families to those the scene can fly. `_require_region_check_scene()` accepts a region check for any model trained in JWST or Solar, whatever its capability states, region-check estimates use `p5_region_checks.region_check_workload()`, and `prepare_learning_request()` refuses `u2_handoff` for region checks (only the CPU compatibility check records U2). No job submission or presentation logic.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `available_scenarios` | Function | 89 | Families a scene can fly, in SCENARIOS order: viewpoint goals need the scene's exported viewpoint table. |
| `validate_learning_settings` | Function | 97 | Bound user-editable workflow options before creating a job or invoking native code. |
| `fixed_learning_settings` | Function | 171 | Settings the server derives or fixes for every new request, replacing a different supplied value. |
| `learning_base_config` | Function | 177 | Resolve the same scene defaults used by the worker without loading Torch, Optuna or Isaac. |
| `plan_learning_episodes` | Function | 184 | Resolve scheduled allocations from the artifact entering the pipeline, then its generated successors. |
| `learning_episode_plan` | Function | 212 | The core episode plan of a new request plus its ``default`` count, as Dashboard and CLI publish it. |
| `_scenario_names` | Function | 224 | Read unique known families from recorded scenario names, retaining the shared display order. |
| `_learning_lineage` | Function | 234 | Select the entering artifact; irrelevant pickers cannot override a future generated teacher/model. |
| `estimate_learning_time` | Function | 245 | Plan each stage's GPU time from its native launches, flights and samples, then add one safety factor. |
| `estimate_learning_time.case_steps` | Function | 274 | Planned steps of every case one policy flies in a stage: the resolved allocation, else an even split. |
| `estimate_learning_time.launches` | Function | 284 | Control steps of each native launch: up to `capacity` comparable cases, as long as the longest. |
| `planned_case_steps` | Function | 372 | Planned control steps of one case: its base steps plus the family's planned maneuver time, within the cap. |
| `_history_factors` | Function | 378 | Measured/planned ratios of a stage in the ten newest completed same-resource tasks. |
| `prepare_learning_request` | Function | 402 | Resolve a browser or CLI request once, including artifact identity and automatic time budgeting. |
| `live_flight_config` | Function | 481 | Resolve one Live flight: a saved BC model or its teacher on one seed and the stage 5 case budget; region history defaults on where the flown scene has the component regions. |
| `live_inspection_fields` | Function | 521 | Validate one Live flight's inspection task and return its configuration fields. |
| `segment_flight_available` | Function | 547 | Whether run_config accepts a Segment NBV Live flight of this saved model; its scene decides. |
| `_regional_scene` | Function | 561 | Whether a flight configuration's scene has the eight component regions: JWST or Solar. |
| `_require_region_check_scene` | Function | 566 | A region check flies a model trained in the JWST or Solar scene, whatever its capability states. |
| `teacher_flight_config` | Function | 572 | Fold a teacher's exported parameters into its saved Scripted configuration, as its stage flights apply them. |
| `_model_teacher` | Function | 591 | A model's teacher: its recorded lineage, else the teacher of the stage 5 comparison that published it. |
| `_published_assessment` | Function | 597 | The stage 5 comparison that published this model, or {} when the model records none for itself. |
| `_case_budget` | Function | 605 | Stage 5's recorded case budget, else the teacher's; a BC flight needs neither, so unreadable lineage is skipped. |

## Native manual control additions (2026-10-02)

FlightControl now belongs to `interface/flight_control.py`; Dashboard only forwards its requests.

### `autonomous/controllers/manual_controller.py`

**Source:** [autonomous/controllers/manual_controller.py](../autonomous/controllers/manual_controller.py) - 208 lines - 11 methods

**Responsibility:** Target-relative translation, camera-relative attitude control, finite-force braking and recovery using Scripted gains and force limits. No physical pose writes.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `ManualFlightController.__init__` | Method | 20 | Initialize shared Scripted limits and manual rates. |
| `ManualFlightController.reset` | Method | 28 | Clear only manual episode memory; preserve selected rates across episodes. |
| `ManualFlightController.can_take_over` | Method | 40 | Automatic maneuvers own their flight until completion; ordinary approach/hold/inspection can yield. |
| `ManualFlightController.handle` | Method | 45 | Apply a validated request at the action boundary and return whether automatic memory must reset. |
| `ManualFlightController.release` | Method | 84 | Yield action ownership without clearing the episode's manual-assistance evidence. |
| `ManualFlightController._hold` | Method | 92 | Capture real position and attitude as targets; finite force and torque brake the vehicle. |
| `ManualFlightController.status` | Method | 102 | Expose actual mode, input rates and limits without importing UI or command transport. |
| `ManualFlightController.manual_action` | Method | 110 | Follow renewable target-relative movement input; expiry brakes, camera turns never rotate movement axes. |
| `ManualFlightController.movement_axes` | Method | 171 | Project the takeover camera-up reference onto the current target tangent plane, independent of attitude. |
| `ManualFlightController.recovery_action` | Method | 183 | Brake toward the retreat sphere, then return radially using the selected Scripted gains and limits. |
| `ManualFlightController.camera_axes` | Method | 198 | Return forward/right/up in world axes for either supported fixed inspection-camera mount. |

### `interface/flight_control.py`

**Source:** [interface/flight_control.py](../interface/flight_control.py) · 449 lines · 22 functions

**Responsibility:** Shared durable flight commands for CLI, Dashboard and native Isaac controls; no simulation imports. `require_bc_flight_settings()` is the BC launch rule of `FlightTasks.start` and `flight_session.request_session`: any saved model may fly Total or Segment NBV, a component launch at the checked 95 % target and never a timed close-up. `_require_checked_region_target()` holds that target for component tasks at launch and in flight. `available_flight_commands()` and `FlightControl.request()` remove only `p5_validate_flight.BC_ALWAYS_UNSUPPORTED` (`close_up`, refused with its own reason) from a BC flight (`_bc_flight()`); a model's capability records never remove a command. `bc_maneuver_support()` returns the model's verification status (`p5_validate_flight.model_command_support()`, read through `learning_results.flight_maneuver_support()`) for display only.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `available_flight_commands` | Function | 27 | Share worker-authoritative permissions across CLI and both UIs, with a conservative headless fallback. |
| `bc_maneuver_support` | Function | 75 | Command verification status of the flight's BC model, for display; None for other controllers. |
| `require_bc_flight_settings` | Function | 87 | Refuse BC launch settings no BC model flies: one rule for Dashboard, CLI and the native session. |
| `FlightControl.__init__` | Method | 106 | Bind the command file and install cooperative stop handlers on the main thread. |
| `FlightControl.request` | Method | 130 | Publish lifecycle state or a one-shot maneuver bound to the current episode and retreat. |
| `FlightControl.request_photo` | Method | 193 | Reserve one photo request across Dashboard, CLI and Isaac without queuing repeated clicks. |
| `FlightControl.publish_capture` | Method | 211 | Expose photo readiness and saved results without changing flight control or automatic cadence. |
| `FlightControl.consume_photo_request` | Method | 220 | Accept the reserved request once at a physical step boundary, rejecting stale episode requests. |
| `FlightControl.finish_photo` | Method | 235 | Keep the last successful photo identity and release the one-shot reservation after completion. |
| `FlightControl.request_operator` | Method | 247 | Queue a discrete request or replace a short-lived input, bound to one live manual session. |
| `FlightControl.operator_requests` | Method | 271 | Consume discrete commands once and poll held input without producing a heartbeat file history. |
| `FlightControl.publish_operator` | Method | 298 | Publish the worker's authoritative controls state for the native panel and external CLI. |
| `FlightControl.acknowledge_operator` | Method | 305 | Retain command outcomes; continuous input is represented by commanded actions in telemetry. |
| `FlightControl.consume_flight_request` | Method | 312 | Read a maneuver once; rejected or superseded requests are never retried after phase changes. |
| `FlightControl.command` | Method | 320 | Read the latest command; a process signal overrides it with an irreversible stop. |
| `FlightControl.checkpoint` | Method | 337 | Block at a paused step, service display updates and return whether flight may continue. |
| `FlightControl.close` | Method | 363 | Restore every process signal handler replaced by this control instance. |
| `FlightControl._request_stop_from_signal` | Method | 378 | Latch a stop request; saving and shutdown occur later at the worker's control boundary. |
| `parse_command_parameters` | Function | 385 | Decode live CLI values once; KEY=VALUE flags avoid nested JSON quoting in Windows PowerShell. |
| `validate_operator_parameters` | Function | 407 | Validate CPU-side units and finite limits before a request reaches the physical controller. |
| `_bc_flight` | Function | 439 | Whether a flight configuration runs the BC controller. |
| `_require_checked_region_target` | Function | 444 | A BC component task (at launch or in flight) uses only the coverage target its region checks measured. |

### `interface/isaac/isaac_flight_controls.py`

**Source:** [interface/isaac/isaac_flight_controls.py](../interface/isaac/isaac_flight_controls.py) · 588 lines · 27 functions

**Responsibility:** Compact native Isaac flight panel; buttons send the same durable commands as the CLI. For BC the component coverage target stays at the checked 95 %.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `IsaacFlightControls.__init__` | Method | 14 | Build the native panel and bind its fields to shared flight configuration and worker state. |
| `IsaacFlightControls._config_group` | Method | 119 | Keep common configuration in a compact group; actual validation remains in run_config. |
| `IsaacFlightControls._change_scene` | Method | 134 | Apply the chosen scene actuator/gain/speed bounds together and refresh native draft fields. |
| `IsaacFlightControls._config_fields` | Method | 153 | Bind native widgets to a draft only; a running flight's validated configuration never changes. |
| `IsaacFlightControls._set_config` | Method | 208 | Update the draft on current scene grids; limit edits clamp inherited speed commands while preserving lower saved values. |
| `IsaacFlightControls._set_region` | Method | 239 | Edit the component task draft; application still requires an explicit worker request. |
| `IsaacFlightControls._apply_segment_task` | Method | 248 | Submit the same task payload as CLI and Dashboard, leaving the live state to the worker. |
| `IsaacFlightControls._reload_fields` | Method | 253 | Reflect scene-dependent draft values without firing a second round of edits. |
| `IsaacFlightControls._direction_row` | Method | 270 | Create direction buttons; translation stays selected, while rotation follows a press/release gesture. |
| `IsaacFlightControls._rate` | Method | 291 | Build a bounded rate control whose real upper limit is supplied by the worker. |
| `IsaacFlightControls._send` | Method | 301 | Publish a request and expose rejection without hiding failures in a frame callback. |
| `IsaacFlightControls._press` | Method | 324 | Select translation or begin held rotation, then send the combined motion request. |
| `IsaacFlightControls._send_motion` | Method | 339 | Send translation and held rotation together with a short input lease; rejection clears the local request. |
| `IsaacFlightControls._release_turn` | Method | 348 | Release rotation without clearing selected translation. |
| `IsaacFlightControls._release` | Method | 355 | Clear both motion requests and optionally send a zero command. |
| `IsaacFlightControls._motion_text` | Method | 364 | Describe worker-confirmed translation or rotation, rather than an unacknowledged local request. |
| `IsaacFlightControls._toggle_light` | Method | 377 | Toggle the selected light group using its worker-reported brightness. |
| `IsaacFlightControls._light_changed` | Method | 381 | Send an edited brightness without echoing values received during a panel refresh. |
| `IsaacFlightControls._hover_command` | Method | 385 | Choose Hover or Continue inspection from the worker phase. |
| `IsaacFlightControls._abort_command` | Method | 389 | Choose Abort or Return to inspect from the worker phase. |
| `IsaacFlightControls._start_or_toggle_pause` | Method | 393 | Start an idle session with its draft configuration, or pause/resume the active flight. |
| `IsaacFlightControls._on_frame` | Method | 400 | Read authoritative worker state and refresh input leases, flight controls, session controls and capture status. |
| `IsaacFlightControls._update_motion_lease` | Method | 415 | Handle command acknowledgements and renew input only while the panel is focused and the worker permits it. |
| `IsaacFlightControls._refresh_flight_controls` | Method | 458 | Display confirmed motion, step counters and currently available flight maneuvers (Hover and Abort / Return by phase, for BC as for Scripted). |
| `IsaacFlightControls._refresh_session_controls` | Method | 507 | Reflect the shared session reservation and lock next-flight settings until the current flight ends. |
| `IsaacFlightControls._refresh_capture_and_settings` | Method | 555 | Show photo progress and synchronize speed and lighting controls from the worker. |
| `IsaacFlightControls.close` | Method | 579 | Revoke input, release frame callbacks and destroy the window before closing the simulator. |

### `interface/isaac/isaac_lighting.py`

**Source:** [interface/isaac/isaac_lighting.py](../interface/isaac/isaac_lighting.py) · 154 lines · 6 functions

**Responsibility:** Own session brightness and follow the real rigid body with renderer-only lamp transforms.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `InspectionLighting.__init__` | Method | 19 | Collect authored references and apply the shared directional fill preset. |
| `InspectionLighting.bind_pose` | Method | 73 | Cache lamp mounts and author world-space light transforms, independent of Fabric's stale USD pose. |
| `InspectionLighting.sync_pose` | Method | 90 | Move only renderer lights to the actual body pose; never write a rigid-body state. |
| `InspectionLighting.close` | Method | 97 | Restore lamp mounts and authored fill references before another session. |
| `InspectionLighting.apply` | Method | 106 | Apply group settings first, then directional overrides; reset restores the startup appearance. |
| `InspectionLighting.status` | Method | 139 | Report directional factors and their mean for the single group slider; mark unequal fills as mixed. |

### `interface/group2/manual_capture.py`

**Source:** [interface/group2/manual_capture.py](../interface/group2/manual_capture.py) · 94 lines · 4 functions

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `ManualCaptureStorage.__init__` | Method | 23 | Initialize owned state. |
| `ManualCaptureStorage.prepare_frame` | Method | 29 | Use a private staging directory so failed renders never appear as saved photos. |
| `ManualCaptureStorage.commit_pair` | Method | 35 | Save both images and verified state, then append one CSV row and publish the latest pointer. |
| `ManualCaptureStorage.close` | Method | 89 | Remove only this writer's temporary render files; permanent photos are never evicted. |


## Interactive-session and Solar additions (2026-10-02)

| Module | Responsibility / main functions |
| --- | --- |
| `interface/flight_session.py` | `request_session` reserves Start or latches Close; `FlightSession` owns new result folders. `isaac_simulation_adapter.run_interactive_session` clears first-launch overrides before applying the next validated draft and recreating its environment. |
| `interface/run_config.py` | `native_form_fields` describes native fields using existing parameter ranges; shared validation checks Solar eligibility. |
| `interface/isaac/isaac_flight_controls.py` | Builds native groups, edits the next-flight draft and sends common commands; owns no force or mission algorithm. |
| `interface/dashboard/dashboard_static/flight_controls.js` | Browser groups, bounded held-input leases and current operator state. |
| `autonomous/environment/orbital_dynamics.py` | `differential_gravity` computes stable relative point-mass acceleration. |
| `interface/group1/group1_solar_dynamics.py` | `SolarDynamics.sample` reads the published ephemeris; `wrench` translates environmental physics to our local COM force/torque; `metadata` freezes reproducibility identity. |
| `interface/isaac/isaac_physx_bridge.py` | Adds an external wrench once per physics substep without mutating commanded thruster buffers. |

The existing BC model, dataset, search and controller owners remain unchanged. Their shared mission contract
now optionally contains external dynamics identity; it is omitted for existing zero-orbit missions.

### `interface/runtime_assets.py`

**Source:** [interface/runtime_assets.py](../interface/runtime_assets.py) · 313 lines

**Responsibility:** Resolve the complete retained runtime snapshot and reject missing, altered or escaped
files. `runtime_assets.json` owns deployment identity; the old Group 1 lock remains the BC physical baseline.
Each manifest record preserves both its original source/hash and the actual copied-file hash. Relocated
USD/config references can change copied bytes without changing the original vehicle/content contract.
A second document, `published_assets.json`, pins published versions a wrapper reads in place from their own
version folder (`jwst_eval`), by version path and the sha256 of the version's `PUBLICATION_MANIFEST.csv` and
`PUBLICATION.json`; the snapshot inventory and its digest stay unchanged.

| Function | Line | Purpose |
| --- | ---: | --- |
| `runtime_asset_path` | 38 | Return a named snapshot path without requiring workstation files on a local UI/test host. |
| `runtime_asset_record` | 46 | Return provenance for one listed snapshot file, using its absolute or snapshot-relative path. |
| `runtime_assets_metadata` | 61 | Identify actual runtime storage separately from historical model/physics provenance. |
| `verify_runtime_assets` | 68 | Reject missing, modified, escaped or incomplete copies before importing/composing a component. |
| `published_asset_names` | 95 | List the published versions a wrapper may compose as `@locked:NAME@` beside the snapshot entries. |
| `published_asset_path` | 101 | Return a pinned published version's root layer at its own version path, reading no workstation file. |
| `published_assets_metadata` | 107 | Identify pinned published versions by version path and manifest digest for flight and table provenance. |
| `verify_published_asset` | 120 | Refuse a pinned version read through a pointer, a candidate, a moved folder, any changed closure row or any changed recorded input. |
| `canonical_group2_factory_root` | 192 | Migrate only known legacy defaults; explicit custom Factory directories keep their meaning. |
| `_read_manifest` | 200 | Read deployment metadata lazily, validating paths before callers can import any snapshot code. |
| `_read_published` | 234 | Read the published-version pins, refusing any path that is not a version folder under the assets root. |
| `_contained_path` | 293 | Reject lexical escapes and symlinks targeting anything outside this snapshot. |
| `_validate_relative_path` | 302 | Require canonical portable inventory paths without performing repeated filesystem lookups. |
| `_is_digest` | 311 | Accept only complete hexadecimal SHA-256 values in the committed inventory. |

### `interface/group1/asset_baseline.py`

**Source:** [interface/group1/asset_baseline.py](../interface/group1/asset_baseline.py) · 122 lines · 6 functions

**Responsibility:** Resolve copied deployment assets while retaining the original vehicle/content identity for models and datasets.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `asset_path` | Function | 22 | Return a named, fixed runtime dependency; no source assets are downloaded or updated here. |
| `baseline_metadata` | Function | 27 | Retain the original baseline/root/hash in flight, teacher, dataset and model provenance. |
| `verify_assets` | Function | 32 | Check every runtime layer/texture and frozen raw dependency before native scene composition. |
| `published_scene_assets` | Function | 55 | Name the pinned published versions a wrapper composes in place; a wrapper with only snapshot tokens (`SNAPSHOT_REFERENCES`) never reads the pins. |
| `_without_snapshot_references` | Function | 70 | Drop the snapshot entries' locked references, leaving only names the published pins must resolve. |
| `bind_scene_assets` | Function | 77 | Resolve authored locked references in memory, leaving source USD files and published assets untouched; a published version is verified before it binds. |


## Additions and changed contracts (2026-10-03)

- `p4_dagger.py`: `run_dagger()` owns sequential BC rollouts and teacher-labelled retraining;
  `aggregate_training_data()` preserves original held-out groups and admits new seeds only to training.
- `p2_dataset.py`: separate DAgger sample admission keeps finite committed states even when a flight fails;
  ordinary teacher collection retains its own qualification rules.
- `p3_train.PreparedTrainingData`: supports a verified frozen split in aggregate manifests.
- `workflow.run_workflow`: five stages, per-stage artifacts, central model publication and qualification receipt.
- `TaskStorage`: `learning_root`, `model_root`, `profile_root`, `capture_root()`, `handoff_root()`, `models()`,
  `publish_model()`, `record_model_validation()` and `history_boundary()` own layout/provenance, not algorithms.
- `InspectionEnvironment.compensate_manual_step()`: extends the episode deadline by one real manual step;
  `IsaacFreeFlyerEnv` forwards this to the same core. Safety termination and actual step/time counters remain active.
- `OnlineEpisodeMetrics.append()` and `FlightRunRecorder.append()` expose cumulative manual and automatic
  counts in both CSVs. `merge_episode_recordings()` also normalizes older rows into the current contract.

## Manual recovery and contact evidence (2026-10-03)

- `InspectionEnvironment.enable_interactive_recovery()` opts one standalone Scripted body into the runtime
  mode. `set_manual_control()` marks current ownership; `request_manual_recovery()` requires that ownership.
- `_apply_interactive_safety()` retains all violations while suppressing keep-out/contact auto-reset only
  during manual ownership or recovery. Maximum range and invalid physical state remain terminal.
- `_advance_recovery()` requires stable arrival at the outer orbit, then at inspection standoff. It preserves
  episode and coverage history. `_fail_recovery()` records timeout/budget failure before telemetry is built.
- `ManualFlightController.movement_axes()` fixes tangent reference at takeover; camera turns do not remap it.
  `manual_action()` controls tangent radius and inward/outward speed. `recovery_action()` applies bounded
  force at the selected Abort/Approach speeds; it never writes body state.
- `IsaacPhysXEnvironment` proxies ownership/recovery to the core before native done callbacks. A single
  `compensate_manual_step()` extends the automatic allowance while preserving actual simulation time.
- `InspectorContactMonitor` in `interface/isaac/isaac_contact_monitor.py` adds a session-layer report sensor,
  filters native events to Inspector/target pairs, reads each control-step contact snapshot and releases
  subscriptions on close. Startup enables `/physics/disableContactProcessing=false` through Isaac Lab's
  settings manager and confirms it before subscribing. Failed setup remains unavailable/null, independently
  of radius flags; a subscription alone did not enable reports under the CPU startup default.
- `OnlineEpisodeMetrics._record_recovery()` counts outcomes by episode-local recovery identity. `append()`
  accumulates manual/automatic steps, contact steps/segments and sticky safety failure. Online and CSV replay
  use the same implementation. Telemetry v13 / episode v14 retain these fields and accept prior headers.
- Native and browser controls use authoritative operator feedback. Manual commands are locked during
  recovery; Pause/Stop remain available. The coverage card separates original Total direction cycles from
  fresh regional visits, with historical surface coverage listed independently.

### `interface/isaac/isaac_contact_monitor.py`

**Source:** [interface/isaac/isaac_contact_monitor.py](../interface/isaac/isaac_contact_monitor.py) · 129 lines · 7 functions

**Responsibility:** Observe actual Inspector/target contact and keep unavailable evidence distinct from no contact.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `InspectorContactMonitor.__init__` | Method | 10 | Configure a session-layer report sensor and identify the Inspector and target colliders. |
| `InspectorContactMonitor.start` | Method | 55 | Enable contact processing, confirm readback, then subscribe; failure leaves evidence unavailable. |
| `InspectorContactMonitor.snapshot` | Method | 76 | Return contact observed during this control step or persistent touching, or null when unavailable. |
| `InspectorContactMonitor.reset` | Method | 82 | Clear previous-episode pair and step evidence after a physical reset. |
| `InspectorContactMonitor.close` | Method | 87 | Release the subscription and clear evidence before the scene is destroyed. |
| `InspectorContactMonitor.metadata` | Method | 101 | Report capability, source, Inspector identity, target count and any unavailable reason. |
| `InspectorContactMonitor._on_contact` | Method | 106 | Filter native reports by stage and Inspector/target pair; a decoding failure makes evidence unknown. |

## Scenario-dependent learning controls (2026-10-03)

- `flight_cases.episode_count_plan()` and `validate_episode_count()` own balanced new episode totals.
- `learning_requests.plan_learning_episodes()` resolves the entering teacher/dataset/model lineage;
  `prepare_learning_request()` fills omitted defaults and checks only scheduled stages.
- `learning_results.artifact_episode_plans()` supplies saved-artifact ranges;
  `learning_tasks.scenario_episode_previews()` supplies the 15 possible nonempty current selections.
- `cli_runtime._print_learning_allocation()` explains actual counts on stderr without changing JSON stdout.
- `p4_dagger.run_dagger()` uses independent `dagger_epochs` for every round's maximum training passes;
  `workflow.describe_learning_workload()` includes that value in DAgger measurement identity.
- `bc_workbench.js` consumes backend plans for number/range controls and the remaining-pipeline preview.
  Its source-specific plans preserve saved lineage when unrelated current selections change.

## Christian's validation and PPO integration (2026-10-03)

| File / entry | Responsibility |
| --- | --- |
| `autonomous/evaluation/coverage_validation.py: validate, main` | Independent angle/area oracles and known trajectory cases; numerical and optional visual evidence in `scripted/validation`. |
| `autonomous/ppo/training_config.py: normalize_request, build_runner_config, check_dependencies` | Validated training budgets/recipe, current RSL-RL actor/critic configuration and environment metadata checks before submission. |
| `autonomous/ppo/recovery.py: run_recovery` | Bounded supervision of owned trainer processes, immutable checkpoint snapshot, exact-load/update/transition evidence and failure retention. |
| `interface/isaac/isaac_ppo_training.py: run_training` | Starts Kit, builds the shared current environment, counts real vector transitions and calls the installed OnPolicyRunner. |
| `interface/isaac/runtime_bootstrap.py: prepare_isaac_runtime` | Shared version metadata and isolated cache preparation without importing Torch before Kit. Used by native flight and PPO training launchers. |
| `launchers/run_ppo_training.py: prepare_request, submit, run_worker` | Public CLI, configuration precedence, fresh output reservation, shared Slurm submission and internal allocated worker dispatch. |
| `launchers/run_gpu_task.py: describe_workload, run_measurement_unit, coordinate, execute_worker` | Adds PPO as one dependent learner; profiles bounded real updates, reuses measured plans and retains worker receipts. |

No production metric formulas or Scripted/BC algorithms were replaced. The validator is an analytical
CPU check, while native training/recovery still requires workstation verification. Training and recovery
directories never replace previous output; checkpoint bundles remain compatible with the existing PPO
inference layout (`model_*.pt` with sibling `params/agent.yaml`).


### 3.57. `autonomous/environment/flight_loop.py`

**Source:** [autonomous/environment/flight_loop.py](../autonomous/environment/flight_loop.py) · 262 lines · 4 functions

**Responsibility:** Drive the common episode lifecycle and consume operator commands at the physical control-step boundary.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `run_inspection` | Function | 15 | Drive an engine-backed environment through episodes with optional platform callbacks. |
| `_consume_flight_command` | Function | 175 | Apply one legal maneuver before scheduling or capture; retain the authoritative acknowledgement. |
| `record_inspection_artifacts` | Function | 210 | Persist lazy geometry and task identities, including two commands before a measured control row. |
| `_process_operator_input` | Function | 225 | Apply reset, mode and lighting requests before selecting this step's manual or automatic action. |


### 3.58. `autonomous/evaluation/artifact_io.py`

**Source:** [autonomous/evaluation/artifact_io.py](../autonomous/evaluation/artifact_io.py) · 64 lines · 4 functions

**Responsibility:** Read result JSON and publish it atomically; telemetry null conversion and strict training validation are explicit choices.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `read_json` | Function | 13 | Use the default only for a missing file; malformed or unreadable evidence remains an error. |
| `json_safe` | Function | 21 | Replace non-finite floats in telemetry dictionaries/lists with JSON null. |
| `atomic_json` | Function | 32 | Publish one complete, synced JSON file; training callers explicitly reject non-finite values. |
| `_retry_windows_sharing` | Function | 56 | Allow a concurrent Windows reader/replace to release its handle; permanent denials still raise. |


### 3.59. `interface/workstation_backend.py`

**Source:** [interface/workstation_backend.py](../interface/workstation_backend.py) · 292 lines · 14 functions

**Responsibility:** Submit Headless/WebRTC GPU workers and own stream-port leases for both Dashboard and CLI.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `WorkstationBackend.submission_guard` | Method | 30 | Serialize Dashboard and CLI submissions sharing one result root across Linux processes. |
| `WorkstationBackend.submit_flight` | Method | 36 | Save settings and submit one headless or streamed GPU job, retaining uncertain submission state. |
| `WorkstationBackend.output_folder` | Method | 115 | Resolve current metrics or historical results; external paths are restricted to the retired archive root. |
| `WorkstationBackend.image_paths` | Method | 126 | Return retention/cache roots from managed layouts, never worker status paths. |
| `WorkstationBackend.manual_image_path` | Method | 148 | Pair central auto/manual trees while preserving each historical run's sibling capture layout. |
| `WorkstationBackend._worker_config` | Method | 158 | Copy settings for one scene; disable Simple capture without changing the original configuration. |
| `StreamLease.__init__` | Method | 171 | Keep the ownership socket open for the lifetime of the streaming worker. |
| `StreamLease.acquire` | Method | 176 | Reserve one cross-user slot whose actual TCP and UDP ports are both free. |
| `StreamLease.close` | Method | 197 | Release the abstract-socket reservation when its streaming worker has exited. |
| `resolve_stream_host` | Function | 203 | Resolve the worker's Tailscale IPv4 address or validate an explicit connection address. |
| `stream_worker` | Function | 220 | Own a GPU job's stream ports, run Isaac, and save startup failures without losing flight results. |
| `main` | Function | 277 | Run the existing streamed worker shell mode; API startup remains a separate CPU service. |


### 3.60. `interface/isaac/native_flight_runner.py`

**Source:** [interface/isaac/native_flight_runner.py](../interface/isaac/native_flight_runner.py) · 486 lines · 16 functions

**Responsibility:** Run isolated native BC sampling/assessment processes and clean up owned children on cancellation or failure.

`run_bc_workflow.main()` binds the managed handoff root and learning-task directory through its runner
factory. BC child directories map to the same relative stage/trial/round/case path under
`group2/u2_handoff/bc/<learning-id>/`. `_run_serial()` labels validation, candidate selection and DAgger
sampling, and disables handoffs for its internal Scripted teachers. Numerical training epochs do not
call this runner. A standalone runner keeps its package inside the explicit trial directory.
`run()` refuses viewpoint cases (GPU batches only). `run_live_flights()` flies the region checks' ordinary
Live flights, one `run_autonomous` process each (`JWST_GPU_WORKERS` at once); `live_check_flight_config()`
composes them through `learning_requests.live_flight_config()` (Stage S teacher flights through
`teacher_flight_config()` and `live_inspection_fields()`), headless and without images, U2 or a timed
close-up. A flow flight sets `JWST_REGION_FLOW`.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `live_check_flight_config` | Function | 32 | One check flight's validated Live configuration: headless, no images or U2, no timed close-up. |
| `NativeFlightRunner.__init__` | Method | 70 | Keep the native interpreter/arguments separate from the CPU optimizer environment. |
| `NativeFlightRunner.native_runtime_identity` | Method | 91 | Pin the actual native interpreter/packages once, without importing Isaac or acquiring a GPU. |
| `NativeFlightRunner.run` | Method | 110 | Run independent cases with measured concurrency, isolated processes and stable output order. |
| `NativeFlightRunner.run.run_case` | Function | 138 | Give each native case a separate output and optional demonstration destination. |
| `NativeFlightRunner.run_live_flights` | Method | 171 | Fly ordinary Live configurations (no --flight-experiment, no scheduler), one native process per flight. |
| `NativeFlightRunner.run_live_flights.run_flight` | Function | 193 | Write one flight's run_config.json in its new directory and run it as its own run_autonomous process. |
| `NativeFlightRunner._run_checkpointed` | Method | 232 | Attach case receipts to the original process grouping and shared environment reset lifecycle. |
| `NativeFlightRunner._run_checkpointed.run_group` | Function | 274 | Use the ordinary launcher; each completed episode is frozen without rebuilding its stage. |
| `NativeFlightRunner._run_checkpointed.run_group.commit_finished_cases` | Function | 295 | See the enclosing lifecycle contract. |
| `NativeFlightRunner._commit_case_attempt` | Method | 335 | Adopt a physically complete matching attempt, including the child-complete/receipt-write crash gap. |
| `NativeFlightRunner._run_serial` | Method | 358 | Run real PhysX through run_autonomous; a crash/missing receipt is an infrastructure failure. |
| `NativeFlightRunner._prepare_serial_command` | Method | 372 | Write one existing native flight's inputs; application reuse does not alter its parsed arguments. |
| `NativeFlightRunner._read_assessment` | Method | 411 | Verify the existing native receipt before either scalar or application-reuse callers score it. |
| `NativeFlightRunner._execute_native` | Method | 425 | Bound startup separately from flight time and stop owned children on interruption or failure. |
| `NativeFlightRunner._stop_native_workers` | Method | 473 | Prevent later cases from starting and close this runner's active native processes only. |


### `interface/isaac/region_flow_driver.py`

**Source:** [interface/isaac/region_flow_driver.py](../interface/isaac/region_flow_driver.py) · 151 lines · 7 functions

**Responsibility:** Deliver a `region_dynamic` flow's commands inside one ordinary native flight. `p5_region_checks.RegionFlow` decides; this driver sends, acknowledges and publishes the receipt. It also holds the Stage S teacher-only developer entry.

**Classes / data structures:** `RegionFlowDriver`.

**Functional flow**

1. `NativeFlightRunner.run_live_flights()` writes `flow.json` and sets `JWST_REGION_FLOW`; `isaac_simulation_adapter` attaches the driver to a single ordinary episode, never a learning or assessment flight.
2. `after_step(row)` lets the flow observe each recorded row. `before_step(episode, step)` acknowledges an answered request from the recorder's `last_flight_command`, asks `next_command(step, flight_state())`, flushes the recorder and sends the command with `FlightControl.request`, the same client gate as CLI, Dashboard and the Isaac panel; a refusal fails the flow.
3. `finish()` closes the flow once, at the episode end or with the runtime error that ended the flight. The receipt (`RegionFlow.receipt()` plus `requests` and `flight_error`) is rewritten atomically beside `gate.json` whenever it changes.
4. `main()` (Stage S): `python -m interface.isaac.region_flow_driver --teacher TEACHER_DIRECTORY --output NEW_DIRECTORY` flies the teacher through the dynamic flows (`p5_region_checks.check_flight(case, "teacher", teacher=...)`), judges each flight with the checks' own `judge_flight()` and writes only `stage_s_summary.json`.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `RegionFlowDriver.__init__` | Method | 39 | Load the flow, bind the environment, flight control and recorder, and place the receipt beside the gate. |
| `RegionFlowDriver.before_step` | Method | 51 | Acknowledge an answered request, then send the flow's next command at this pre-action boundary. |
| `RegionFlowDriver.after_step` | Method | 79 | Let the flow observe this completed control step's recorded row. |
| `RegionFlowDriver.finish` | Method | 85 | Close the flow once: at the episode end, or with the runtime error that ended the flight. |
| `RegionFlowDriver._publish` | Method | 94 | Rewrite the receipt only when its content changed. |
| `_plain` | Function | 103 | JSON-safe Python values (the regional flight state carries NumPy scalars), so the flow judges plain numbers. |
| `main` | Function | 115 | Fly an exported teacher through the region flows and judge each flight; writes no model records. |


### 3.61. `interface/isaac/isaac_learning.py`

**Source:** [interface/isaac/isaac_learning.py](../interface/isaac/isaac_learning.py) · 199 lines · 12 functions

**Responsibility:** Connect the core BC experiment scheduler, teacher labels, demonstrations and assessments to simulator callbacks.

During DAgger, `record_action()` already queries the teacher (`GuidedScriptedFlightController`) at the
BC-visited state. If the handoff requests labels, it copies that existing result into
`handoff_teacher_action`. The passive export writes this to a separate restricted `teacher_labels.jsonl`;
the executed action remains the learner's. Enabling the export never adds a second teacher call or puts its
labels into BC inputs.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `prepare_learning_arguments` | Function | 18 | Validate a flight experiment or recording request before the caller starts Isaac. |
| `FlightLearningHooks.__init__` | Method | 55 | Bind the run arguments, experiment plan, acceptance limits and scheduler; enabled only with a plan or dataset. |
| `FlightLearningHooks.start_recording` | Method | 70 | Create the optional writer after common recording is ready; the caller retains cleanup ownership. |
| `FlightLearningHooks.begin_episode` | Method | 103 | Reset only learning accumulators after the shared flight loop starts an episode. |
| `FlightLearningHooks.before_action` | Method | 116 | Honor a workflow/Slurm stop at a pre-physics boundary without dropping completed transitions. |
| `FlightLearningHooks.record_action` | Method | 125 | Store the policy inputs with the teacher's command; the executed (perturbed or BC) command stays in telemetry. |
| `FlightLearningHooks.transform_action` | Method | 142 | Delegate seeded teacher perturbations; the learner's DAgger action is never replaced. |
| `FlightLearningHooks.after_step` | Method | 146 | Assess completed physics and commit its demonstration at the existing post-step boundary. |
| `FlightLearningHooks.end_episode` | Method | 155 | Apply the core's qualification rules without changing safety termination or partial-data retention. |
| `FlightLearningHooks.write_assessment` | Method | 177 | Attach the same durable assessment report after the core loop finalizes its recorder. |
| `FlightLearningHooks.assessment_report` | Method | 185 | Build the authoritative assessment for the whole run or one finalized episode snapshot. |
| `FlightLearningHooks.close` | Method | 196 | Finalize any writer before the shared adapter releases controls and native resources. |


### 3.62. `autonomous/environment/orbital_dynamics.py`

**Source:** [autonomous/environment/orbital_dynamics.py](../autonomous/environment/orbital_dynamics.py) · 49 lines · 2 functions

**Responsibility:** Own engine-independent target-relative gravity and Solar force/torque calculations.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `differential_gravity` | Function | 7 | Return a(target + relative) - a(target), avoiding subtraction of near-equal accelerations. |
| `solar_radiation_wrench` | Function | 30 | Return inertial force (N) and COM torque (N m) for the existing projected-box SRP model. |


### 3.63. `interface/flight_session.py`

**Source:** [interface/flight_session.py](../interface/flight_session.py) · 166 lines · 9 functions

**Responsibility:** Exchange durable Start/Close requests and allocate per-flight results without importing the native simulator.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `session_directory` | Function | 24 | Resolve a session pointer written by the worker; never follow arbitrary external paths. |
| `read_session` | Function | 37 | Return authoritative session state alongside the immutable individual flight status. |
| `request_session` | Function | 46 | Reserve Start once across processes, or latch an irreversible session-close request. |
| `FlightSession.__init__` | Method | 77 | See the surrounding module contract. |
| `FlightSession.bind` | Method | 88 | Link a new flight to its original session without modifying an older flight's files. |
| `FlightSession.closing` | Method | 95 | Read the latched close request, independent of ordinary per-flight Stop. |
| `FlightSession.publish` | Method | 99 | Publish transitions immediately and a lightweight heartbeat at most once per second. |
| `FlightSession.next_config` | Method | 109 | Consume an exclusive Start only for the current idle revision, rejecting replayed requests. |
| `FlightSession.new_flight` | Method | 127 | Create a fresh managed result and inherit only this session's allocation and stream receipt. |


### 3.64. `interface/group2/u2_recording.py`

**Source:** [interface/group2/u2_recording.py](../interface/group2/u2_recording.py) · 415 lines · 18 functions

**Responsibility:** Observe an actual native flight and build a separate handoff package. It never advances
physics, changes observations, injects a fault or chooses an action.

**Functional flow:** Begin with the actual reset state; copy pre-step input/command; append the real
post-step state; finalize each episode; copy original numerical artifacts and index photos; hash and close
the package. Truth rows are `s0..sN`; observations and commands cover the `N` completed transitions.
An attempted action without a post-state is marked incomplete instead of creating a fabricated row.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `U2FlightRecorder.__init__` | Method | 47 | Reserve an empty package directory, retain source metadata and write its provisional contract. |
| `U2FlightRecorder.begin_episode` | Method | 71 | Start a separate episode using its actual reset state, seed and phase. |
| `U2FlightRecorder.record_action` | Method | 101 | Copy the actual input/final requested action; retain BC inference context and separate teacher labels when present. |
| `U2FlightRecorder.after_step` | Method | 134 | Join the completed state and actual applied wrench to the pending input/action, then append events. |
| `U2FlightRecorder.end_episode` | Method | 208 | Retain valid transitions and distinguish completed, interrupted and incomplete-action episodes. |
| `U2FlightRecorder.attach_artifacts` | Method | 239 | Copy original top-level CSV/JSON/JSONL/SQLite files into flight_records (JSON host paths reduced to basenames, original hash kept) and write photos_index.json relative to each capture root. |
| `U2FlightRecorder.close` | Method | 227 | Finalize partial episodes and hash every package file; preserve error/status and permit repeated close. |
| `U2FlightRecorder._write_manifest` | Method | 365 | Record source identity, package hashes, artifact copies and the provisional acceptance boundary. |

`flight_records/` preserves the existing telemetry, episode summaries, gate, configuration and other
available numerical files. Original output stays in place. `photos_index.json` points to existing retained
RT/PT and manual photos; images are not embedded and the index explicitly requires those external files.
Headless can therefore have a complete numerical package with no photos.


### 3.65. `interface/group2/u2_native_validation.py`

**Source:** [interface/group2/u2_native_validation.py](../interface/group2/u2_native_validation.py) · 343 lines · 8 functions

**Responsibility:** Validate new `group3-u2-native-package-v2` and legacy v1 without rerunning its policy or simulation.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `validate_native_package` | Function | 46 | Check package completeness, safe paths, hashes and each actual recorded episode. |
| `_validate_episode` | Function | 126 | Check identity, contiguous timing, state/action alignment, episode lifecycle and optional BC/teacher streams. |
| `consume_native` | Function | 267 | Build causal observation windows without reading restricted truth or future rows as inputs. |
| `_close` | Function | 299 | A finite number within tolerance of the expected value. |
| `_finite_fields` | Function | 307 | Every named field of a row is finite. |
| `_finite_vector` | Function | 311 | A list of exactly `length` finite non-bool numbers. |
| `_finite_tree` | Function | 316 | A JSON tree whose floats are all finite. |
| `_valid_bc_context` | Function | 326 | Validate recorded BC input shape without re-deriving features or running model inference. |

Native v2 requires finite receipt time equal to acquisition/availability time on valid rows, with
`sensor_latency_modelled=false` in the manifest. Legacy native v1 keeps its old blank-receipt contract.
Neither format claims measured sensor/network latency. Passing the validator is not receiving-team acceptance.


### 3.66. `interface/group2/u2_validation.py`

**Source:** [interface/group2/u2_validation.py](../interface/group2/u2_validation.py) · 686 lines · 29 functions

**Responsibility:** Own shared stream columns, safe package lookup and validation dispatch for native packages, parallel collections and synthetic fixtures.

Synthetic validation stays in this file. `_validate_fixture()` checks prerequisites, then calls the
metadata/truth, observation, command and event/fault helpers in order. They share one `Report`; check
names, order, tolerances and malformed-data handling remain unchanged. Native validation still dispatches
to `u2_native_validation.py`, and the `generate` / `validate` / `consume` commands keep their behavior.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `build_contract` | Function | 142 | Describe every fixture file, column, unit, frame and timing rule in machine-readable form. |
| `Report` | Class | 216 | Collect (check_id, status, message) triples; status is PASS, FAIL or SKIP. |
| `safe_package_path` | Function | 261 | Keep declared files below the package, including after symlink resolution. |
| `validate_fixture` | Function | 294 | Validate one synthetic fixture; malformed input becomes a failed report rather than a traceback. |
| `_validate_fixture` | Function | 303 | Check synthetic streams in dependency order, stopping only at unsafe prerequisites. |
| `_same_time` | Function | 324 | Compare a recorded timestamp with its expected value using the contract tolerance in seconds. |
| `_validate_fixture_metadata_truth` | Function | 329 | Read exact-column streams and check identity, truth states and timing before dependent checks. |
| `_validate_fixture_observations` | Function | 385 | Check masks, causal input indices and scaling; return dropout rows and resolved scaling validity. |
| `_validate_fixture_commands` | Function | 448 | Check command causality, actuation delay and wrench scaling; stop if actions are not numeric. |
| `_validate_fixture_events` | Function | 494 | Match ordered phase/fault events to truth and the declared observation-dropout window. |
| `validate_package` | Function | 541 | Dispatch native packages or verify complete synthetic manifests and both fixture streams. |
| `_validate_collection` | Function | 604 | Validate finalized parallel-worker results without following nested collections. |
| `consume` | Function | 640 | Count causal masked windows only after validation; scoring labels never enter input windows. |


### 3.67. `interface/group2/u2_handoff.py`

**Source:** [interface/group2/u2_handoff.py](../interface/group2/u2_handoff.py) · 501 lines · 8 functions

**Responsibility:** Preserve the explicit offline `generate`, `validate` and `consume` workflow. `generate`
uses a simple stand-in integrator and creates nominal/dropout fixtures. It is not called by Dashboard,
the flight recorder, BC inference or Isaac physics. Its fixture success is not native-flight evidence.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `StandInRigidBody.advance` | Method | 55 | Advance the offline fixture's simple rigid-body state. |
| `simulate` | Function | 86 | Run the core task/Scripted policy with explicit synthetic fault settings on that stand-in. |
| `generate` | Function | 252 | Create separate nominal/fault fixtures, contract, tools and content hashes. |
| `main` | Function | 455 | Dispatch explicit generation or the shared package validator/causal consumer. |

Real-flight exports default off and are enabled by shared `u2_handoff` configuration, including the
Dashboard export checkbox, CLI `--u2-handoff` / `--no-u2-handoff`, and managed flight `--set u2_handoff=true`.
They are unrelated to the synthetic
generator's fault settings. Managed paths and the exact runtime order are in
[EXECUTION_FLOW_AI_read.md](EXECUTION_FLOW_AI_read.md#331-native-flight-handoff-and-offline-u2-fixtures).

### 3.68. `interface/learning_results.py`

**Source:** [interface/learning_results.py](../interface/learning_results.py) · 876 lines · 29 functions

**Responsibility:** Read recorded BC results for Dashboard and CLI without submitting jobs or changing saved artifacts.

`read_learning_results()` adds stage receipts, candidate selection, collection progress and flight
activity to the task already checked by `LearningTasks`. Summary readers preserve the saved teacher/model
lineage and distinguish action-error selection from flight qualification. History-root ownership and
scheduler state stay in `learning_tasks.py`; this module never imports the task manager.
`validation_traces()` samples the teacher's and BC's recorded `telemetry.csv` for every paired Stage 5 seed on
request (never during polling), caches parsed files in memory by path/size/mtime and never writes files;
viewpoint and maneuvers cases also read `telemetry.jsonl` (viewpoint arc and attitude error, events) through
the episode offsets (`jwst-bc-validation-traces-v2`). `original_bc` is not read. `maneuver_support()` caches
`p5_validate_flight.model_command_support()`, a BC model's verification status, by the size and modification
time of the model's two records: the Stage 5 capability record in `training_report.json` (older models:
`training_final_qualified` gives Total only) and the region checks in `model_info.json` validations give the
`passed` / `failed` / `not_checked` states of the families `hover`, `abort_return`, `region_launch` (viewpoint and
region_static) and `region_switch` (also region_dynamic). The states are for display and lock no command.
`flight_maneuver_support()` reads it for a running BC flight (`FlightTasks` adds it to the flight status as
`maneuver_support`), and `model_checks()` exposes the region-check receipts, including their
`capabilities_at_check` and `prerequisites_not_passed`.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `read_learning_results` | Function | 105 | Attach recorded stage details to an owned task after its lifecycle state has been resolved. |
| `optimization_summary` | Function | 206 | Present frozen search receipts or a verified teacher's executable parameters, never live form edits. |
| `overview_view` | Function | 247 | Trim LearningTasks.overview to what the workbench reads; every kept value is the recorded one. |
| `_view` | Function | 268 | Project one recorded value by an overview spec; absent keys stay absent and other shapes pass unchanged. |
| `feedback_gate_summary` | Function | 282 | Reduce a stored feedback-sensitivity result to the status and failures the Dashboard and CLI show. |
| `relabelled_rows` | Function | 291 | Count the expert-relabelled copies a training report learned from, per split; None for older reports. |
| `training_summary` | Function | 300 | Present recorded model choices and search ranges, distinguishing action-error and flight selection. |
| `maneuver_support` | Function | 364 | A saved BC model's command verification status (model_command_support), cached per file state; display only. |
| `flight_maneuver_support` | Function | 371 | Verification status of the BC model a flight runs; None for Scripted (including teachers) and PPO flights. |
| `model_checks` | Function | 378 | Recorded post-publication region checks of a model: status, backend and the receipt's bounded rows. |
| `_model_directory` | Function | 402 | A checkpoint's model directory; os.path.isdir is False on any OSError, so an unreadable path reads its parent. |
| `_file_stamp` | Function | 408 | Size and modification time key the support cache; None for a missing or unreadable file. |
| `_maneuver_support` | Function | 418 | Cached `model_command_support` result for one state of the two records; the stamps only key the cache. |
| `recovery_summary` | Function | 423 | Read owned checkpoint metadata; explicit verification uses the original checkpoint owners. |
| `artifact_episode_plans` | Function | 508 | Read saved dataset/model lineage once; absent legacy lineage cannot supply inferred scenarios. |
| `comparison_maneuver_outcomes` | Function | 521 | Enrich in-memory display episodes from recorded cases without rewriting comparison artifacts. |
| `validation_batch` | Function | 533 | Name one recorded stage 5 comparison: the final assessment or a development candidate index. |
| `validation_traces` | Function | 542 | Sample teacher and BC telemetry for every paired seed of one recorded comparison; never writes files. |
| `_telemetry_samples` | Function | 601 | Read one recorded telemetry CSV once per file state; the stat values only key the cache. |
| `_close_episode` | Function | 640 | Keep the episode's last row even off the stride, then freeze the arrays shared through the cache. |
| `_attach_jsonl_samples` | Function | 650 | Add jsonl-only viewpoint curves and event marks on the CSV grid; return what is missing, else None. |
| `_jsonl_samples` | Function | 673 | Read one episode's jsonl rows once per file state: the CSV grid and last row, plus every event row. |
| `_jsonl_row` | Function | 699 | Decode one kept jsonl row into the viewpoint samples and the event marks of its episode. |
| `_json_number` | Function | 709 | Keep finite numbers at the CSV reader's precision; null (no active goal) and NaN become None. |
| `_number` | Function | 718 | Parse one recorded value; empty and non-finite values become None, other text is an error. |
| `_paired_differences` | Function | 729 | BC minus teacher at the steps both flights recorded; the page only draws these values. |
| `flight_batch_progress` | Function | 740 | Read case-level native receipts without loading telemetry or treating a partial flight as complete. |
| `_checkpoint_case_paths` | Function | 775 | Resolve only an owned case's committed or latest attempt; retain legacy layout readers separately. |
| `learning_flight_activity` | Function | 817 | Locate the current known workflow batch and expose serial/parallel progress using existing receipts. |


### 3.69. `interface/isaac/bc_search_runner.py`

**Source:** [interface/isaac/bc_search_runner.py](../interface/isaac/bc_search_runner.py) · 290 lines · 8 functions

**Responsibility:** Execute Stage 1/2/4/5 compatible GPU batches with stable case identities, recovery receipts and bounded native capacity. A viewpoint batch checks the scene's table before Isaac starts and adds its sha256 to the case identity; `validate_batch_capabilities()` refuses Segment NBV configurations.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `measure_flight_batch` | Function | 29 | Measure stage 2/4/5 batches with representative plans shortened to `PROFILE_BASE_STEPS` (500) and no scheduled maneuvers, including encoded demonstration writes; scale to the full base budget. |
| `measure_search_batch` | Function | 67 | Exercise the stage 1 GPU scene capacity with the study's plans shortened the same way; scale the measured batch time to the full base budget. Plans at or below 500 steps keep the complete-plan profile. |
| `_profile_scenario` | Function | 101 | Shorten one base-budget plan to a fixed-length profile flight with no scheduled commands. |
| `_profile_scale` | Function | 115 | Scale a measured batch (longest row) to the full base budget; maneuver steps of an unshortened plan are not scaled. |
| `BatchSearchRunner.run` | Method | 128 | Use the same executor for Scripted collection/search and learned BC/DAgger playback. |
| `BatchSearchRunner.run_batch` | Method | 132 | Submit a bounded parameter/scenario product; completed case receipts are reusable after interruption. |
| `BatchSearchRunner._commit_completed_case` | Method | 240 | Adopt only a complete, matching native attempt; unsafe completed flights are still valid results. |
| `validate_batch_capabilities` | Function | 267 | Refuse unsupported combinations before Isaac starts, without silently disabling requested features. |

### 3.70. `interface/isaac/isaac_bc_search.py`

**Source:** [interface/isaac/isaac_bc_search.py](../interface/isaac/isaac_bc_search.py) · 292 lines · 9 functions

**Responsibility:** Assemble the existing native scene, contacts and policy for BC search, collection, DAgger and validation batches. `batch_viewpoint_table()` loads the scene's exported table when a case names it; the task verifies it against the loaded survey geometry and mission standoff and receives `viewpoint_camera`.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_create_environment` | Function | 15 | Reuse scene/rigid-body assembly; add native monitors to every clone before PhysX initializes. |
| `_create_environment.SearchPhysicsEnvironment._create_task` | Method | 26 | See the enclosing lifecycle contract. |
| `_create_environment.SearchPhysicsEnvironment._setup_scene` | Method | 54 | Install each cloned body's contact report before solver initialization. |
| `_create_environment.SearchPhysicsEnvironment.close` | Method | 67 | Release extra subscriptions before closing the shared scene. |
| `run_batch` | Function | 88 | Assemble native resources, then delegate device-side flight execution to the BC core. |
| `run_batch.physics_step` | Function | 164 | Apply the whole device batch; CPU callbacks report contacts but do not compute flight state. |
| `batch_viewpoint_table` | Function | 202 | The scene's checked viewpoint table when some case names one (viewpoint-family cases), else None. |
| `main` | Function | 223 | Start one headless Isaac application for compatible BC cases, validating capabilities before startup. |
| `main.request_stop` | Function | 273 | Only set a flag in the signal handler; tensor flush and writer cleanup occur in the loop. |

### 3.71. `autonomous/environment/surface_survey.py`

**Source:** [autonomous/environment/surface_survey.py](../autonomous/environment/surface_survey.py) · 494 lines · 19 functions

**Responsibility:** Geometric regional coverage and optical visibility, independent of USD and the renderer. Its float64 torch twins `aim_camera_rotation_batch()` and `pole_guided_optical_up()` serve batched viewpoint goals.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `TriangleVisibility.__init__` | Method | 31 | See the enclosing lifecycle contract. |
| `TriangleVisibility.__init__.build` | Function | 40 | See the enclosing lifecycle contract. |
| `TriangleVisibility.clear` | Method | 56 | Return one unobstructed-segment flag per origin/target pair, using two-sided occluders. |
| `aim_camera_rotation` | Function | 102 | Aim the calibrated optical centre at a surface point, keeping one explicit optical up direction. |
| `_row_norm` | Function | 140 | Torch row norms as the square root of summed squares, like NumPy's vector norm. |
| `aim_camera_rotation_batch` | Function | 147 | Torch float64 twin of aim_camera_rotation for (N, 3) body positions and target points. |
| `pole_guided_optical_up` | Function | 193 | Torch float64 twin of SegmentNBVPlanner.attitude_guidance's optical up choice for (N,) rows. |
| `SurveyGeometry.__post_init__` | Method | 262 | Keep legacy detail measurements unchanged; explicitly identify optional visible-surface coverage. |
| `SurveyGeometry.from_triangles` | Method | 279 | Area-stratify current labelled triangles; sample each configured region independently with triangle/barycentric provenance. |
| `SurveyGeometry.visible_samples` | Method | 338 | Evaluate actual or proposed camera poses with the same optical and occlusion rules. |
| `SurveyGeometry.visible_sample_pairs` | Method | 357 | Test paired sample/pose rows with the same clarity and full-mesh rays as actual observation. |
| `SurveyGeometry._optical_validity` | Method | 379 | One scalar/paired optical rule: allowed face angle, resolved surface scale and camera frame. |
| `SurfaceSurvey.__init__` | Method | 392 | See the enclosing lifecycle contract. |
| `SurfaceSurvey.reset` | Method | 399 | Clear only selected episodes; scene sampling and the static visibility tree are shared. |
| `SurfaceSurvey.fractions` | Method | 405 | Return cumulative area estimates (N, regions); hidden surfaces are not removed from the denominator. |
| `SurfaceSurvey.observe` | Method | 411 | Count inspection/hover views inside the optical frustum at at most 2 cm per physical sensor pixel. |
| `TensorSurfaceSurvey.__init__` | Method | 444 | See the enclosing lifecycle contract. |
| `TensorSurfaceSurvey.fractions` | Method | 460 | Use the same full-area denominator for every environment and region. |
| `TensorSurfaceSurvey.observe` | Method | 464 | Evaluate the same optical thresholds and BVH endpoints for the complete active batch. |

### 3.72. `autonomous/environment/surface_visibility_gpu.py`

**Source:** [autonomous/environment/surface_visibility_gpu.py](../autonomous/environment/surface_visibility_gpu.py) · 108 lines · 3 functions

**Responsibility:** GPU BC traversal of the shared float64 visibility BVH; geometry and occlusion rules remain shared.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_clear_segments` | Function | 13 | Internal implementation. |
| `TensorTriangleVisibility.__init__` | Method | 70 | Internal implementation. |
| `TensorTriangleVisibility.clear` | Method | 99 | Return (N, P) flags for N origins and P fixed targets on the current Torch stream. |

### `autonomous/environment/viewpoint_goals.py`

**Source:** [autonomous/environment/viewpoint_goals.py](../autonomous/environment/viewpoint_goals.py) · 261 lines · 16 functions

**Responsibility:** Per-row exported viewpoint goals of GPU BC batches: goal state, navigation/pointing/target-attitude overrides, the arrival, dwell and timeout proxy and the viewpoint `telemetry.jsonl` fields. It never selects a goal, measures coverage or starts a Hover; the batch scheduler decides what follows each event.

**Policy use:** `Shared` (batched learning flights only).

**Reading order:** Idle telemetry and helpers → construction and goal lifecycle → guidance overrides → per-step update.

**Classes / data structures:** `ViewpointGoals`.

**Functional flow**

1. `InspectionEnvironment(..., viewpoint_camera=...)` builds `ViewpointGoals` from the optical mount (`camera_rotation` optical→body, `camera_offset_m`). `request_viewpoint_goal()` calls `assign()` (shell direction, aim point, optical up; the goal sits at direction × `standoff_m`) and `clear_viewpoint_goal()` calls `release()`; replacing or releasing an unfinished goal sets `viewpoint_superseded_event`.
2. While a goal is active, `navigation()` holds the radial and flies toward the goal direction in Inspect, `pointing_target()` aims the optical centre at the aim point in Inspect and Hover, and `target_attitude()` solves the body attitude with `surface_survey.aim_camera_rotation_batch` and the pole-cap up of `pole_guided_optical_up`. It returns valid rows, XYZW targets (identity elsewhere) and pole-cap rows; with `active` as `region_mode` they become the controller inputs `region_mode`, `target_attitude_valid`, `target_attitude` and the environment's `attitude_polar_cap`.
3. `update()` advances unfinished goals in INSPECT only. Within `GOAL_REACHED_DISTANCE_M` (1 m) of the goal, a camera aligned with the aim point on a survey measurement step and `GOAL_DWELL_S` (2 s) of continuous arrival complete the goal; `GOAL_TIMEOUT_S` (120 s) of INSPECT steps fires a one-shot timeout and keeps the goal. Hover and retreat freeze both timers; leaving the radius resets the dwell. A completed goal stays active until it is replaced or released (`final_completed()` marks completed final goals).
4. Per-step work uses `torch.where` only, with no host synchronisation (`_matrix_quaternion_xyzw` evaluates the shared conversion's four branches without masked writes). `update()` returns the eight `VIEWPOINT_STEP_FIELDS` and four `VIEWPOINT_EVENT_FIELDS`; `idle_viewpoint_telemetry()` supplies them (inactive, id −1, NaN geometry) for flights without goals. The recorder writes them to `telemetry.jsonl` only.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `idle_viewpoint_telemetry` | Function | 24 | Viewpoint jsonl fields for flights without exported goals: inactive, id -1, NaN geometry, no events. |
| `idle_viewpoint_telemetry.zeros` | Function | 26 | Zero tensor of one value per environment on the batch device. |
| `_norm` | Function | 39 | Row norms of (N, k) vectors, as a plain square root of the summed squares. |
| `_matrix_quaternion_xyzw` | Function | 44 | flight_math.rotation_matrix_to_quaternion_xyzw without its boolean-mask writes, which sync a CUDA batch. |
| `ViewpointGoals.__init__` | Method | 88 | Validate the optical mount (camera_rotation optical->body, camera_offset_m in body metres) and allocate. |
| `ViewpointGoals.__init__.zeros` | Function | 103 | Zero state tensor of the given shape on the batch device. |
| `ViewpointGoals.reset` | Method | 117 | Clear selected episodes, including their request and completion counters. |
| `ViewpointGoals.assign` | Method | 123 | Write new goals on rows (N,) and return the rows written; non-finite or unsolvable goals are refused. |
| `ViewpointGoals.assign.rows_of` | Function | 130 | Broadcast one assigned value to every environment row. |
| `ViewpointGoals.release` | Method | 157 | Deactivate goals on rows (N,); return the rows that had one. An unfinished goal is recorded superseded. |
| `ViewpointGoals._restart` | Method | 167 | Start a goal's arrival evidence and timers from zero; episode counters are kept. |
| `ViewpointGoals.final_completed` | Method | 174 | Rows whose active final goal is complete: only a new goal or a release leaves their Hover. |
| `ViewpointGoals.navigation` | Method | 181 | Radial hold on goal rows, the goal direction while inspecting; other rows keep Total NBV unchanged. |
| `ViewpointGoals.pointing_target` | Method | 187 | Aim the optical centre, not the body origin, at the goal's aim point in Inspect and Hover. |
| `ViewpointGoals.target_attitude` | Method | 194 | Return valid rows, target body quaternions (N, 4) in the observation dtype, and pole-cap rows. |
| `ViewpointGoals.update` | Method | 220 | Advance one evaluated control step and return its jsonl fields (VIEWPOINT_STEP/EVENT_FIELDS). |


### 3.73. `autonomous/behavior_cloning/batch_flight.py`

**Source:** [autonomous/behavior_cloning/batch_flight.py](../autonomous/behavior_cloning/batch_flight.py) · 145 lines · 2 functions

**Responsibility:** Tensor flight execution and bounded telemetry/learning buffers for Stage 1/2/4/5, independent of Isaac scene assembly. The default controller is `GuidedScriptedFlightController`; `viewpoint_table=` hands the scene's table to `BatchScenarioScheduler`, and each row's pole-cap flag goes to the learning hooks.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `run_batch_flights` | Function | 24 | Execute one independently seeded episode per row; never reset a finished physical body. |
| `run_batch_flights.flush` | Function | 49 | Bulk transfer numeric fields, then feed unchanged CPU recorders and assessment accumulators. |

### 3.74. `autonomous/behavior_cloning/workflow_checkpoint.py`

**Source:** [autonomous/behavior_cloning/workflow_checkpoint.py](../autonomous/behavior_cloning/workflow_checkpoint.py) · 257 lines · 22 functions

**Responsibility:** CPU-only scientific plans, source/runtime identity, single-writer locks and committed stage/case receipts.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `fingerprint` | Function | 21 | Hash a JSON contract independently of dictionary insertion order. |
| `file_hash` | Function | 27 | Hash large shards incrementally instead of holding another copy in memory. |
| `case_identifier` | Function | 36 | Name one case by its frozen plan position and complete scientific inputs, never a device slot. |
| `source_fingerprint` | Function | 42 | Pin the BC implementation, shared flight rules, native bridge and exported viewpoint tables of this worker. |
| `source_files` | Function | 49 | The files source_fingerprint hashes under one package root, in a stable order. |
| `scientific_options` | Function | 69 | Exclude only execution controls; seeds, data, policies and backend remain frozen. |
| `runtime_identity` | Function | 78 | Pin discoverable numerical/runtime versions without importing GPU libraries in the coordinator. |
| `stop_requested` | Function | 90 | Read cooperative cancellation outside signal handlers and notify spawned workers via a file. |
| `raise_if_stopping` | Function | 99 | Stop at a committed stage/round boundary; checkpoints remain available for explicit resume. |
| `artifact_hashes` | Function | 105 | Record exact files under supplied outputs; never hash a receipt's own checkpoint directory. |
| `verify_hashes` | Function | 117 | Reject missing or edited committed artifacts instead of trusting a stale completion flag. |
| `run_lock` | Function | 126 | Hold an OS lock for one workflow writer; process death releases it without stale-lock recovery. |
| `StageCheckpoint.__init__` | Method | 159 | Freeze a new stage contract or verify that explicit recovery targets the identical plan. |
| `StageCheckpoint.open_saved` | Method | 178 | Inspect an existing plan without creating it or comparing a CPU API's runtime to its GPU worker. |
| `StageCheckpoint.load` | Method | 199 | Read a verified commit, or return None if publication never completed. |
| `StageCheckpoint.commit` | Method | 210 | Publish a result after all referenced output files exist and can be hashed. |
| `StageCheckpoint._validate_name` | Method | 218 | Keep named receipt paths inside their stage checkpoint directory. |
| `CaseCheckpoint.__init__` | Method | 228 | Bind the original case order to stable IDs and the common stage commit protocol. |
| `CaseCheckpoint.pending` | Method | 234 | Return unfinished original positions, preserving deterministic aggregate ordering. |
| `CaseCheckpoint.load` | Method | 238 | Verify the committed result for one original case position. |
| `CaseCheckpoint.commit` | Method | 242 | Publish one completed case under its stable identity after hashing its artifacts. |
| `CaseCheckpoint.attempt_directory` | Method | 246 | Allocate a fresh attempt; keep crash leftovers separate from committed scientific results. |

### 3.75. `autonomous/behavior_cloning/training_checkpoint.py`

**Source:** [autonomous/behavior_cloning/training_checkpoint.py](../autonomous/behavior_cloning/training_checkpoint.py) · 315 lines · 15 functions

**Responsibility:** Durable initialization provenance, complete epoch generations, optimizer/RNG recovery and cooperative worker signals.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `training_stop_requested` | Function | 36 | Read the shared cooperative stop request; signal handlers themselves need not perform file I/O. |
| `training_signal_handlers` | Function | 44 | Convert worker stop signals into a cooperative request, restoring the caller's handlers on return. |
| `training_signal_handlers.request_stop` | Function | 49 | Set only process-local state; the normal training loop performs durable writes. |
| `training_identity` | Function | 66 | Bind recovery to verified data, fixed splits, numerical settings and the code that consumes them. |
| `training_initialization` | Function | 97 | Freeze initialization provenance before epoch zero; never infer it from an uncommitted generation. |
| `require_initial_epoch_replay` | Function | 116 | Allow only an interrupted first epoch-zero publication; missing committed history remains an error. |
| `capture_random_state` | Function | 128 | Serialize Python, NumPy, Torch and the separate CPU sampling stream using safe tensor primitives. |
| `restore_random_state` | Function | 139 | Restore only after constructing model, optimizer and data so setup cannot consume resumed randomness. |
| `cpu_snapshot` | Function | 152 | Detach a consistent CPU copy of model/optimizer state before the next update can mutate it. |
| `atomic_torch_save` | Function | 165 | Sync one temporary tensor file before publishing it in the same filesystem. |
| `save_training_checkpoint` | Function | 181 | Commit latest/previous/best generations; a failed index update leaves previous pointers valid. |
| `load_training_checkpoint` | Function | 205 | Return the latest verified epoch, falling back once to its predecessor when the file is damaged. |
| `inspect_training_recovery` | Function | 239 | Describe retained recovery state; load/hash tensors only for an explicit selection or Resume. |
| `_generation_matches` | Function | 298 | Do not retain a corrupted generation as the only fallback after recovery repaired the latest epoch. |
| `_sync_directory` | Function | 308 | Persist directory entries on POSIX; Windows file syncing is handled before atomic replacement. |

### 3.76. `autonomous/behavior_cloning/training_data.py`

**Source:** [autonomous/behavior_cloning/training_data.py](../autonomous/behavior_cloning/training_data.py) · 106 lines · 3 functions

**Responsibility:** Injected-budget data residency and fixed CPU normalization without changing CPU sampling order.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `DeviceTrainingData.__init__` | Method | 18 | Choose residency using current free memory; explicit CUDA requests fail rather than silently fallback. |
| `DeviceTrainingData.normalization` | Method | 64 | Use one CPU population reduction regardless of placement; recovery reuses its saved statistics. |
| `DeviceTrainingData.batch` | Method | 77 | Gather exactly the CPU sampler's rows, transferring a bounded batch only when rows are not resident. |

### 3.77. `autonomous/behavior_cloning/batch_hooks.py`

**Source:** [autonomous/behavior_cloning/batch_hooks.py](../autonomous/behavior_cloning/batch_hooks.py) · 204 lines · 8 functions

**Responsibility:** Batched policy inputs, teacher labels (`GuidedScriptedFlightController`), pole-cap flags and seeded recovery perturbations (never on rows finishing a viewpoint goal); shared modules retain flight and admission rules.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `BatchRecoveryPerturbation.__init__` | Method | 26 | Read each case's recovery plan and seed its own Python RNG so burst events match the scalar path. |
| `BatchRecoveryPerturbation.apply` | Method | 43 | Return perturbed commands; teacher targets remain unchanged and no counter commits before physics. |
| `BatchRecoveryPerturbation.after_step` | Method | 100 | Commit device counters after physics; advance CPU RNG only for successfully completed bursts. |
| `BatchRecoveryPerturbation.summary` | Method | 119 | Produce the scalar writer's unchanged recovery report, including partial completed bursts. |
| `BatchLearningHooks.__init__` | Method | 135 | Bind the per-case hooks; the encoder, teacher and recovery batches exist only when a case records samples. |
| `BatchLearningHooks.before_action` | Method | 162 | Capture the pre-action policy inputs and labels; the perturbed command reaches physics unchanged. |
| `BatchLearningHooks.after_physics` | Method | 181 | Commit only physical successes; exceptions leave the final pending pair unrecorded. |
| `BatchLearningHooks.flush` | Method | 192 | Copy a whole completed block and let the existing writer enforce shard/schema invariants. |

### 3.78. `autonomous/behavior_cloning/p4_dagger.py`

**Source:** [autonomous/behavior_cloning/p4_dagger.py](../autonomous/behavior_cloning/p4_dagger.py) · 226 lines · 2 functions

**Responsibility:** Transactional DAgger rounds with frozen held-out groups, resumable aggregate retraining and the feedback gate after every retraining.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `aggregate_training_data` | Function | 26 | Copy verified original/new shards and add only BC rollout seeds to the frozen training partition. |
| `run_dagger` | Function | 72 | Run a bounded sequence of BC rollouts and retraining; return the last completed round's model. |

### 3.79. `interface/isaac/isaac_bc_cases.py`

**Source:** [interface/isaac/isaac_bc_cases.py](../interface/isaac/isaac_bc_cases.py) · 78 lines · 5 functions

**Responsibility:** Publish completed-case snapshots and markers from the original native environment/reset lifecycle.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `ProcessCasePublisher.__init__` | Method | 21 | Verify the exact grouped plan before accepting any output from this native child. |
| `ProcessCasePublisher.install_stop_handlers` | Method | 36 | Translate native termination/preemption into the existing cooperative control-boundary stop. |
| `ProcessCasePublisher.install_stop_handlers.request_stop` | Function | 38 | See the enclosing lifecycle contract. |
| `ProcessCasePublisher.close` | Method | 46 | Restore application-owned signal handlers after this flight releases its checkpoint publisher. |
| `ProcessCasePublisher.publish` | Method | 52 | Snapshot finalized metrics and one dataset shard without closing the ongoing native flight. |

### 3.80. `autonomous/behavior_cloning/feedback_probes.py`

**Source:** [autonomous/behavior_cloning/feedback_probes.py](../autonomous/behavior_cloning/feedback_probes.py) · 331 lines · 14 functions

**Responsibility:** Measure whether a trained BC policy reacts to state errors like the memoryless teacher (`GuidedScriptedFlightController`); the result gates model publication in stage 3 and after each DAgger retraining.

**Functional flow**

Sample up to 2048 held-out recorded rows per stratum (`STRATA`: Total and viewpoint-guided rows, each in Inspect and Hover; pole-cap rows leave the guided strata; `probe_strata`, deterministic in PROBE_SEED; a stratum with fewer than 500 rows is `not_evaluated` and not applied). The channel references are the teacher's linear responses to the smallest velocity and angular-rate probes, computed from the recorded gains and mission constants (`channel_reference`). Perturb the stored inputs with the fixed probe set (velocity, attitude, angular rate, pointing, roll and roll rate about the boresight, range, navigation goal, coverage; on guided strata roll joins the attitude family and guided Inspect rows add goal-arc probes) using the primitives owned by `expert_relabel`, re-derive the frame and compare the model's response with the memoryless teacher's. A probe that leaves fewer than 100 unsaturated rows is skipped and listed. Where the teacher responds, the per-row gain ratio must lie in the configured bands; where it is quiet, the model may deviate from the teacher's response by at most a tenth of the reference. Each stratum also records the memoryless-teacher replay floor and the damping balance; the report adds a per-phase data-support diagnostic with per-axis attitude and rate spreads. The status fails when any stratum fails; `require_feedback_gate` refuses a failed result.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_axis_vector` | Function | 56 | (N, 3) zeros with ``value`` in one world axis. |
| `probe_set` | Function | 63 | Name, kind, gain-band family and perturbation of every probe of one stratum, in evaluation order. |
| `_stratum_masks` | Function | 109 | (N,) CPU row mask of every stratum; ``inputs`` None means Total rows, ``polar_cap`` None no pole-cap row. |
| `probe_strata` | Function | 121 | {stratum: (rows in the stratum, the CPU indices it perturbs)}, the sample deterministic in PROBE_SEED. |
| `probe_row_indices` | Function | 131 | Every row the gate perturbs, sorted; training keeps them out of its relabelled copies. |
| `channel_reference` | Function | 137 | The teacher's linear response to the smallest velocity and angular-rate probes, in normalized command units. |
| `_quantiles` | Function | 150 | Median, 10th and 90th percentile of a tensor (all None when empty). |
| `probe_feedback_sensitivity` | Function | 158 | Compare model and memoryless-teacher responses to input perturbations on held-out rows, per stratum. |
| `_probe_stratum` | Function | 210 | Judge one stratum: per-probe gains or the quiet rule, then the damping balance of its torque probes. |
| `_probe_stratum.model_actions` | Function | 220 | The BC model's commands for packed input rows. |
| `_data_support` | Function | 282 | Report how much attitude- and speed-error content the training rows hold, per phase (diagnostic only); |
| `require_feedback_gate` | Function | 316 | Refuse to publish a model whose stored feedback-sensitivity result failed; absent or not evaluated passes. |
| `_median` | Function | 323 | Median of the non-None values, or None when there are none. |
| `_fmt` | Function | 330 | Four-decimal text for a gate message; n/a for None. |

### 3.81. `autonomous/behavior_cloning/expert_relabel.py`

**Source:** [autonomous/behavior_cloning/expert_relabel.py](../autonomous/behavior_cloning/expert_relabel.py) · 326 lines · 22 functions

**Responsibility:** Perturb stored policy inputs off the teacher's own trajectory and label them with the recorded teacher (`GuidedScriptedFlightController`: the Scripted law plus viewpoint guidance) run memorylessly; the one implementation behind the gate's probes and the stage 3 training copies.

**Functional flow**

The perturbation primitives (`rotate_attitude`, `shift_velocity`, `shift_angular_rate`, `rotate_pointing`, `shift_range`, `rotate_goal`, `shift_coverage`, `rotate_goal_arc`, `rotate_target_attitude`; scalar, one-element or per-row magnitudes) and `pointing_unit` act on the stored 44-value row and never touch the observation columns the frame and the teacher ignore. `MemorylessTeacher` builds the recorded configuration and resets before every batched call; DAgger labels (`isaac_learning.record_action`, `batch_hooks`) are memoryless the same way. `relabel_perturbed_rows` requests a seeded `RELABEL_FRACTION` of a split's recorded rows as copies (parents from every recorded phase, never from the excluded gate rows), draws each perturbation kind independently with continuous random magnitudes from `RELABEL_RANGES`, adds `HOVER_RANGE_COPIES` range-only copies of every Hover parent after all other draws (schema `jwst-bc-expert-relabel-v3`; Total copies are unchanged), labels the copies, drops copies left identical to their parent and copies whose label saturates, and returns rows, labels, parent phases and a report (counts incl. unchanged and saturated, kinds, parent hash) that `p3_train.PreparedTrainingData` stores in the split report. Pole-cap rows never get attitude or target-attitude perturbations; on valid target-attitude rows the pointing kind turns the target attitude, and the goal-arc kind applies to regional Inspect rows without abort.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `relabel_settings` | Function | 74 | The fixed training-time relabelling rule, recorded in every training report and policy checkpoint. |
| `_column` | Function | 81 | Broadcast a scalar or one-element magnitude, or reshape a per-row (N,) / (N, 1) one, to (N, 1) like ``like``. |
| `quaternion_product` | Function | 87 | Hamilton product of XYZW quaternions, (N, 4) each. |
| `rotate_about` | Function | 95 | Rodrigues rotation of (N, 3) vectors about unit axes (N, 3) by a scalar or per-row angle in degrees. |
| `perpendicular_axis` | Function | 103 | A unit axis perpendicular to ``unit`` (N, 3), rotated from a fixed reference by a scalar or per-row angle. |
| `boresight_axes` | Function | 111 | Camera boresight (body -X) in world axes and two world axes perpendicular to it. |
| `pointing_unit` | Function | 120 | The planner's pointing direction (IN_POINTING) as a world unit vector, the axis pointing probes turn about. |
| `rotate_attitude` | Function | 126 | Rotate the stored attitude about world unit axes (N, 3) by a scalar or per-row angle; keep w >= 0. |
| `shift_velocity` | Function | 136 | Add a world-axis velocity change (N, 3) in m/s to the stored normalized velocity. |
| `shift_angular_rate` | Function | 144 | Add a world-axis angular-rate change (N, 3), as a fraction of the angular velocity limit. |
| `rotate_pointing` | Function | 151 | Rotate the planner's pointing direction about world unit axes (N, 3) by a scalar or per-row angle. |
| `shift_range` | Function | 158 | Move the stored position along its radial direction by a scalar or per-row distance in metres. |
| `rotate_goal` | Function | 167 | Rotate the planner's navigation goal about the radial direction by a scalar or per-row angle. |
| `rotate_goal_arc` | Function | 176 | Turn the navigation goal along its great circle through the radial: the remaining arc grows by ``degrees``. |
| `target_boresight` | Function | 196 | Camera boresight (body -X) of the stored target attitude, in world axes. |
| `rotate_target_attitude` | Function | 203 | Rotate the stored target attitude of target-attitude rows about world unit axes (N, 3); keep w >= 0. |
| `shift_coverage` | Function | 215 | Change the stored coverage fraction (which neither the frame nor the teacher reads). |
| `MemorylessTeacher.__init__` | Method | 227 | Build the guided Scripted controller from the recorded teacher parameters on the encoder's mission. |
| `MemorylessTeacher.act` | Method | 233 | Commands for stored policy-input rows (N, INPUT_SIZE), evaluated in batches with a reset before each. |
| `relabel_perturbed_rows` | Function | 242 | Copy a seeded sample of recorded rows, perturb each copy off the teacher's manifold and relabel it. |
| `relabel_perturbed_rows.uniform` | Function | 277 | Uniform samples in [low, high) from the relabelling generator. |
| `relabel_perturbed_rows.masked` | Function | 280 | Keep a perturbation only on rows whose kind column is selected; zero elsewhere. |

## Three coverage views and gate contract — 2026-10-15

| Owner / entry | Contract |
| --- | --- |
| `metrics.load_inspection_history` | Validate optional v1/v2 history and match v2 run identity before replay/publication. |
| `OnlineEpisodeMetrics.summary` | Preserve original CSV metrics; attach JSON-only mode, visit and Hover evidence. |
| `metrics.compute_regional_gate` | Verify fresh counts, thresholds, command history and completion; never use historical coverage. |
| `metrics.compute_gate_summary` | Return Common/Total/Regional sections and preserve legacy pure Total checks. |
| `recorder._build_run_gate` | Apply full-run qualification eligibility separately from section/task outcomes. |
| `recorder._copy_surface_samples` | Preserve verified sample/candidate geometry on export; reject incompatible merged geometry. |
| `FlightTasks.get` / `artifact_path` | Share saved verdicts and checked available files between CLI and Dashboard. |
| `telemetry.regionHistorySeries` / `regionLabel` | Build eight independent cumulative chart series and component labels. |
| `gate_view.renderGate` / `regionalGateRows` | Display saved sections and task/visit results without recomputing acceptance. |
| `qualify.read_run` / `compare_additive_schema` | Preserve component evidence and explicitly distinguish byte vs original-field equality. |

## Optional regional module (2026-10-15)

`RegionalInspection` owns lazy eight-family geometry, the optional history ledger and planner activation.
Default Total uses the original directional planner and two-family survey. `inspection_task` and
`region_history` use the same validated control-boundary protocol in CLI, Dashboard and Isaac.
`flight_control.available_flight_commands` is shared by request validation, the Dashboard API and native
controls. It honors current worker lists, retains legacy maneuver fallback, and requires explicit evidence
for optional regional commands when no current list exists.
`record_inspection_artifacts` saves geometry on first activation and candidate evidence when available.
`RegionalEpisodeMetrics` owns fresh-visit evidence and the conditional regional gate; common/Total
formulas stay in `metrics.py`. See [controls, outputs and limitations](../SEGMENT_NBV.md).

### Component inspection-surface scope and shared optics

| Owner / entry | Responsibility |
| --- | --- |
| `group1_survey.apply_component_surface_scope` | Validate pinned identities and apply the selected scope once before observer/planner construction. |
| `surface_exposure.sample_inspectable_exterior` | Freeze 512 unique points per family with verified safe-shell camera witnesses; stage changes atomically. |
| `surface_exposure.SurfaceExposure` / `closed_mesh_normal_signs` | Preserve exact topology and measurement-normal orientation; legacy scope contracts retain their enclosure/contact classification. |
| `surface_survey.aim_camera_rotation` | Solve calibrated optical aim with the rotated mounting offset and one optical up direction. |
| `SurveyGeometry.visible_sample_pairs` / `_optical_validity` | Share real optical/ray rules between bulk witness validation and scalar actual observation. |
| `SegmentNBVPlanner._build_witness_candidates` | Validate and import every sample's usable camera without crediting coverage. |
| `SegmentNBVPlanner.attitude_guidance` | Return the locked goal's calibrated regional camera attitude for active Inspect/Hover. |
| `SegmentScriptedFlightController._compute_target_body_quaternion` | Apply regional attitude through existing physical torque control; preserve Total and other phase paths. |

The optional policy `jwst-component-clear-exterior-v3` defines the region as its clear, externally
inspectable surface population. It keeps raw points with a qualifying camera witness and replaces the
others using deterministic area-distributed proposals on original triangles of the same eight-family
region. Hidden membrane layers may therefore move to an exposed layer without changing the target asset
or a triangle's semantic label. Points are never moved off a real mesh face or duplicated to fill a quota.
Each region retains 512 distinct points, and 95% still requires 487 actual observations.

`interface/group1/component_surface_scope.json` pins the target triangles, mesh/semantic spans and registry.
`group1_survey.apply_component_surface_scope` delegates to `surface_exposure.sample_inspectable_exterior`.
Confirmed enclosure and installation contacts are vetoed before camera tests, including surfaces
closer than the optical ray endpoint tolerance. Uncertain cases still require a real clear witness.
The sampler tests 96 distributed shell sites plus six axes per family, using the configured mission
standoff radius and the area-weighted family centroid as camera aim. Every retained/replacement point
has a witness that passes the same calibrated angle, resolution, field-of-view and full-mesh ray tests
as observations. Missing a finite witness defines exclusion from this declared inspection scope; it does
not establish that the point is physically internal or invisible from every possible position.

This population is frozen before flight and never changes in response to coverage, elapsed time or gate
results. `inspection_witnesses` records camera body positions, aim points, body rotations and per-sample
view IDs. `inspection_scope` records sampling parameters, radius, source/camera hashes, old/new triangle
and barycentric identities, replacement counts and witness hash. Exhausted proposals fail configuration
instead of reducing the denominator. Older scope contracts/results retain their original identities.

Coverage is `eligible_sample_count_fraction`. Original labelled-area weights remain normalization only;
`eligible_area_m2=null` states that an exact exterior area has not been integrated. A witnessed point is
visible from at least one declared view, not from all directions. Full original opaque occlusion triangles,
G1 assets, G2 semantic labels/GT, original Total, Roman and BC remain unchanged. Asset fingerprint mismatch
records `inspection_scope_status.applied=false`; it cannot claim the v3 exterior guarantee.

The regional planner initializes from the saved camera witnesses, preserving every sample's usable
view. It validates the shell radius, camera rotations, runtime aim agreement and actual visibility of
assigned samples before accepting them. Shared views can cover many points; the 4096 samples are not
4096 flight destinations. Gain counts only observations still needed for the visit threshold
and is ranked against travel and pointing cost. Bounded nearby/full-shell
search and useful retries available for actual residuals. Candidate IDs stay append-only.

`component_clear_v2` requires incidence at most 75 degrees and projected surface resolution at most
0.02 m/pixel: distance / (minimum focal pixels * incidence cosine). Authored sidedness, camera FOV and
full original-mesh occlusion still apply. The legacy `surface_detail_v1` retains its original calculation.
`SurveyGeometry.visible_samples` and `visible_sample_pairs` share the scalar optical predicate;
`TensorSurfaceSurvey` implements the same rule for tensor observations.

`surface_survey.aim_camera_rotation` includes the rotated camera mounting offset and fixed goal optical
up. Predictions and normal regional guidance retain this calibrated attitude. Near its pointing pole,
`SegmentNBVPlanner.attitude_guidance` uses the current real camera up for a smooth local roll correction;
the candidate endpoint still restores the verified pose. `SegmentScriptedFlightController` supplies the
current quaternion through the same controller call. Only active regional Inspect/Hover rows use this
logic; other phases and Total delegate to the original controller. Existing
torque limits, braking, speed, safe radius and episode length are unchanged. Predicted visibility never
adds coverage; actual camera observations and final arrival/Hover evidence remain necessary.

`SurfaceSurvey.last_measured` distinguishes actual empty observations from cadence gaps. Measured,
reached, zero-progress views retain the existing per-visit failure feedback; new commands reset it.

## Qualification tool, Group 2 deliveries and session close (2026-10-19)

The `qualify/` package is the team's acceptance recipe as one command (`launchers/run_qualify.py`, class `Qualifier`). Every
external call goes through `execute`, so `tests/qualify/` runs the whole flow against a fake scheduler whose flights are real
recorder outputs. Guide: `qualify/README.md`.

| Owner / entry | Responsibility |
| --- | --- |
| `recipe.Flight`, `recipe.SMOKES`, `recipe.SMOKE_EXPECTATIONS` | One bounded flight (scene, seed, abort, extra launcher arguments); the twelve capability smokes and what each must record (`smoke-stop-on-target`, judged by `runs.stop_on_target_reasons`, is the one that ends before its budget); `max_steps`, `gpu_slices` and `images` default to None, None and False (`MAX_STEPS`, `slurm.GPU_SLICES`, no images), and only `smoke-perception-gate` and its ungated twin `smoke-perception-gate-ungated` (`GATE_SMOKE`, `GATE_TWIN`) set them. |
| `recipe.Campaign`, `recipe.CAMPAIGNS`, `recipe.segment_campaigns` | A capability at the gate's scale: the 100 seeds per scene with one feature on; the nine regional campaigns are generated per family. |
| `recipe.CaptureSmoke`, `recipe.CAPTURE_SMOKE`, `recipe.Level` | The capture smoke's settings (400 steps, cadence 10, both options, U2 handoff, 2 slices, 45 min); what each level runs. |
| `recipe.u2_export_flights` | The gate's flights of one scene with `--u2-handoff` added. |
| `baseline.load_baseline`, `build_pointer`, `compare_additive_schema` | The pointer with per-run hashes; byte identity first, the known additive-schema projection second. |
| `runs.read_run`, `judge_flight`, `judge_smoke`, `campaign_metrics`, `u2_reasons` | Read a run directory; judge a gate flight, a smoke, a flight with the export on; the metrics a campaign compares. |
| `slurm.Slurm.submit` / `states` / `wait` | Submit (waiting a minute and retrying on the QOS submit cap), read `sacct`, poll until terminal. |
| `slurm.FLIGHT_WRAPPER`, `write_flight_wrapper`, `flight_job`, `flight_environment` | The generated per-flight script: measures wall and VRAM, reads completion from `status.json`, clears its run directory on `SLURM_RESTART_COUNT`; `--open-mode=append`; a visualized flight's environment pins `KIT_ENVIRONMENT` (`HEADLESS`, `ENABLE_CAMERAS`, `XR` at 0). |
| `slurm.launcher_arguments` | The arguments the wrapper and `sbatch/run_batch.sbatch` hand the launcher from one job environment; a test runs both real scripts to keep it equal. |
| `slurm.startup_abort`, `read_measure`, `write_plan` | The Isaac startup-abort signature (exit 134, no `status.json`, under a minute); the measure file; the plan the batch flights carry. |
| `capture.cli_argv`, `cli_environment`, `run`, `layout`, `read_archive`, `export_commands`, `validator_commands`, `counts`, `judge` | The capture smoke: drive the CLI without the driver's `SLURM_*` variables and with an output root of its own (`cli_root` under the smoke's folder, so an active learning job elsewhere does not block the flight), find the archives, read pairs and timing, export A (with the U2 package) and B, run the shipped validators, judge pairs, validators and manifest bytes per pair. |
| `perception_gate_smoke.prepare`, `launcher_refusal`, `launcher_exit_refusal` | The gate smoke's CPU preflight: the spec (a `--gate-spec` must carry the pinned calibration and theta) and the launcher's own pre-Kit gate checks on the job's arguments; a launcher that still exits 2 without `status.json` is read as RED. |
| `perception_gate_smoke.gate_reasons`, `twin_reasons` | The replay of the gate smoke's ledgers against its own archive and telemetry, its byte equality with the ungated twin, and the twin's own check (ungated, same captures). |
| `u2_dataset.assemble`, `camera_record`, `shared_inputs`, `private_path_hits`, `reproduce_record` | The trajectory dataset: episode files per flight, `camera.json`, `index.csv`, data card, `REPRODUCE.json`; the private-path scan. |
| `report.verdict`, `finalize`, `render_summary`, `publish` | GREEN / RED / INCOMPLETE / MEASURED; the Markdown summary; the small files copied to the team folder. |
| `Qualifier.fly`, `fly_gate_set`, `refly_startup_aborts`, `run_flights`, `run_campaign`, `run_u2_export`, `run_capture_smoke` | Submit through the window; the measurement flights then the batch set; one recorded re-fly per startup abort; the three run modes and the capture smoke. |

Group 2 deliveries and the U2 package, changes of 2026-10-18/19:

| Owner / entry | Responsibility |
| --- | --- |
| `capture_delivery._scene_identity` | The manifest entry keeps the scene without its source contract, named by SHA-256; the full record stays in `frame.json`. |
| `delivery_export.portable_paths`, `EMBEDDED_HOST_PATH` | A host path becomes its basename whether it is a whole value, embedded in a longer string or a dictionary key; prim paths and URLs untouched. |
| `u2_recording.U2FlightRecorder.attach_artifacts`, `_portable_copy` | Flight-record copies are path-portable for JSON/JSONL and byte-identical otherwise; each entry carries `source`, `source_sha256`, `sha256`, `bytes`, `portable`; the photo index is relative to each capture root. |
| `flight_tasks.FlightTasks.control("close_session")` | On a running session: latch the close and stop the flight cooperatively; cancel the job only for an idle or starting worker. |
| `cli_runtime._await_session_close`, `CLOSE_WAIT_S` | `--wait` returns when the session has left its open states (30 min cap). |
| `task_storage.default_output_root`, `SCRATCH_ROOT` | `/data/scratch/<user>/jwst_output` only when `/data/scratch` exists; otherwise `<project>/output`. |

## BC defaults, time budget and Dashboard / CLI parity (2026-10-20)

`learning_requests.SETTINGS` holds the new defaults: 200 parameter sets, collection 192 (48 / 48 / 96, 24 mixed),
DAgger 3 rounds of 96 (32 per family) and validation 48 (16 per family); fewer families keep the count per family
weight unit (96 / 64 / 32 for nominal and maneuvers). The server side is in the tables of `learning_requests.py`,
`learning_tasks.py`, `cli_runtime.py` and `flight_cases.py` above. The browser side, in
`interface/dashboard/dashboard_static/bc_workbench.js`:

| Owner / entry | Responsibility |
| --- | --- |
| `BCWorkbench.applyRanges()` | Once, on the first overview and before the partition maximum narrows GPU slices: min/max of every `[data-setting]` / `[data-range]` input from `overview.integer_ranges`; markup bounds remain only for unpublished keys. The three episode counts take their plan's bounds. |
| `BCWorkbench.renderEpisodePlans()` | Without a plan (no family, or a source error) the count fields stay disabled by `lock()` and fall back to the `integer_ranges` bounds with step 1. |
| `BCWorkbench.applySettings()` | Removes `patience`, `collection_rounds` and `startup_trials`, so a request never carries a server-fixed value. |
| `BCWorkbench.inputs(stage)` | Sends only the kinds `overview.stage_inputs[stage]` names (DAgger reads the DAgger model picker, validate the validate picker); an unchosen picker sends the newest artifact of its kind. |
| `matrixTable(columns, rows, cellClass, shown)`, `BCWorkbench.foldedTable(key, columns, rows, {latest})`, `tableRows` | A table over 12 rows shows 12 (a ranking its latest) and a `data-action="rows"` toggle; `expandedTables` keeps the choice across the 4 s redraw. Used by `renderRanking()`, `renderTimeComparison(node, result, key)` (rows name the seed) and `renderTeacherCost(node, result, key)`. |
| `BCWorkbench.renderValidationTraces()`, `seedButtons` | Above 24 paired seeds one `select#bc-seed-select` with an optgroup per family, marking seeds where BC did not qualify; the thin coverage lines show the selected seed's family only. |
| `daggerEffect().groups`, `renderGapChart(svg, before, after, color, groups)` | Each family's case numbers; every case gets an equal slot and several families get dashed, labelled bands. |
| `BCWorkbench.renderMonitors()`, `BCWorkbench.render()` | The active-flight list is 220 px high and keeps its scroll position; the running collection status reads its round total from `task.settings.collection_rounds`. |
| `BCWorkbench.acceptanceLimit(result, key)`, `renderHelpLimits()`, `limitHelpTexts` | The Stage 5 criteria, the per-seed coverage target and the help-text numbers (`data-acceptance-limit`) use the result's own `limits`, else `overview.acceptance_limits`; a limit known to neither shows `—`. |
| `capabilityTags(capabilities, labels)` | Capability tags named by `overview.capability_labels`; Step 6 lists every `overview.command_family_labels` family with its verification state from `maneuver_support.families` (passed / failed / not_checked), plus the server's `support.reason` only when the model records could not be used. The states never disable a control. |
| `impulseGaps(episodes, teacher)`, `qualifiedByFamily(episodes, families)` | Per-case BC/teacher translation-impulse gaps and per-family qualified counts, shared by `validationView()` and `daggerEffect()`. |
