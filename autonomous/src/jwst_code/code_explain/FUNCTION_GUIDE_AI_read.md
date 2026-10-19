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
Roman remains original Total NBV with its own labels; regional BC remains unsupported.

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
│  │  └─ inspection_environment.py         # Authoritative task state, physical-step evaluation and reset
│  ├─ controllers/
│  │  ├─ scripted_controller.py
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
│  │  ├─ p5_validate_flight.py             # Candidate flight selection and final paired assessment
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
│  ├─ isaac/
│  │  ├─ isaac_scene_loader.py              # Assemble the selected scene, Inspector and camera paths
│  │  ├─ isaac_physx_bridge.py              # Shared native environment config, rigid-body state and PhysX steps
│  │  ├─ isaac_contact_monitor.py           # Session-only native contact evidence; unknown when unavailable
│  │  ├─ isaac_camera_display.py            # Manage cameras, guides, display restoration and physics guards
│  │  ├─ isaac_flight_controls.py           # Native Flight controls panel and input callbacks
│  │  ├─ isaac_lighting.py                  # Session-only Inspector lamp and scene-fill brightness
│  │  ├─ isaac_solar_overview.py            # Near/solar views, bottom-right controls, native fill and labels
│  │  ├─ native_flight_runner.py          # Owned BC case execution, durable receipts and bounded cleanup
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
│  │  └─ group1_scene/
│  │     ├─ jwst_scene.usda                 # Published JWST plus published Inspector and the original overview camera
│  │     ├─ roman_scene.usda                # Independent Roman v3 target composition
│  │     ├─ inspector.usda                  # Published visual reference; runtime authors physics and optics
│  │     ├─ solar_scene.usda               # Compose published JWST, our satellite, cameras and background
│  │     ├─ inspector_profile.json          # Reviewed published specification values and source hash
│  │     └─ solar_system.usda               # Background bodies and lighting
│  ├─ group2/
│  │  ├─ group2_reader.py                   # Read Factory datasets and validate paired frame metadata
│  │  ├─ group2_adapter.py                  # Convert supplied predictions/snapshots to the shared state contract
│  │  ├─ group2_capture.py                  # Capture RT/PT pairs at the Inspector's physical pose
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

**Source:** [autonomous/environment/definitions.py](../autonomous/environment/definitions.py) · 623 lines · 17 functions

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
| `RewardWeights.__post_init__` | Method | 144 | Keep signed maneuver settings valid for both direct Python use and Dashboard runs. |
| `FreeFlyerConfig.__post_init__` | Method | 258 | Check configuration constraints before the task uses these values. |
| `FreeFlyerConfig.validate_close_up_radius` | Method | 356 | Require an explicit close-up radius strictly between keep-out + tolerance and standoff - tolerance. |
| `FreeFlyerConfig.close_up_target_radius_m` | Method | 371 | Close-up radius in metres; the default sits midway between the keep-out shell and the standoff. |
| `FreeFlyerConfig.abort_orbit_radius_m` | Method | 376 | Place the holding circle beyond clearance with room remaining inside the outer safety boundary. |
| `FreeFlyerConfig.angular_braking_angle_rad` | Method | 382 | Conservative scalar stop angle plus two degrees and configured physical-actuator delay. |
| `FreeFlyerConfig.braking_reserve` | Method | 395 | Retain 20 percent braking headroom for pulsing/control tracking on physical valves. |
| `FreeFlyerConfig.settled_speed_tolerance_mps` | Method | 400 | Require near-zero motion relative to the physical vehicle's smaller speed envelope. |
| `FreeFlyerConfig.braking_delay_s` | Method | 405 | Inspector planning includes transport/control delay, plus valve delay when valves are selected. |
| `ScriptedControllerConfig.__post_init__` | Method | 450 | Check the propellant-saving settings; the remaining fields are checked by the run configuration. |
| `TargetRelativeState.to_policy_observation` | Method | 481 | Build (N, 18) observations, broadcasting scalar coverage/abort inputs. |
| `as_float_array` | Function | 526 | Convert numeric or boolean arrays to floats using their existing backend. |
| `_concatenate` | Function | 532 | Join observation components using their existing array backend. |
| `_as_column` | Function | 542 | Turn one (N,) signal into an (N, 1) observation column. |
| `_broadcast_signal` | Function | 548 | Expand one scalar mission signal to the kinematic batch size. |
| `build_observation` | Function | 562 | Assemble (N, 18) policy observations in the OBS_* field order. |
| `build_telemetry` | Function | 611 | Pack required telemetry fields and the observation version for recording. |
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

**Source:** [autonomous/environment/task_rules.py](../autonomous/environment/task_rules.py) · 306 lines · 13 functions

**Responsibility:** Shared task rules for the Group 3 environment and all of its policies.

**Policy use:** `Shared`.

**Reading order:** Maneuver contracts → array helpers → scene-radius configuration → coverage and command/success rules → progress → safety and orbit completion → cycle completion → termination codes → one-time and total reward.

**Functional flow**

1. `update_mission_progress()` calculates phase and directional coverage results. The environment separately calls `evaluate_safety_and_outcome()`, then uses the reward, termination and cycle helpers; they are not one automatically chained function.
2. `FLIGHT_COMMAND_PHASES` supplies the same eligibility rules to controls and execution. `episode_success()` requires cumulative unique coverage above the configured threshold (95% by default), no episode-wide safety violations and completion of every accepted abort. Success is independent of ending the episode.
3. Coverage is a sampled-direction proxy, not measured image visibility or mesh occlusion. Scene loading remains in Group 1; this module only receives zone radii. A completed coverage cycle resets cycle history later in the environment, not inside these rules.
4. `orbit_cruise_complete()` supplies the shared arrival-and-motion test for Abort and both inspection resumes. The environment owns one-time settlement; `compute_maneuver_reward()` maps its events to signed scores, and `compute_reward()` combines those scores with the appropriate flight and safety terms.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_copy_array` | Function | 41 | Copy a NumPy array or Torch tensor before changing its entries. |
| `_constant_bool_mask` | Function | 46 | Return all-true or all-false values with the reference boolean array's shape. |
| `derive_config_from_scene_zones` | Function | 58 | Derive a new task configuration from supplied scene radii in metres. |
| `visible_patch_mask` | Function | 89 | Return a boolean (V, P) mask for V views and P proxy surface directions. |
| `allowed_flight_commands` | Function | 112 | Expose legal user maneuvers; the environment rechecks these rules at the execution boundary. |
| `episode_success` | Function | 120 | Evaluate cumulative success for scalars or arrays, independently of episode termination. |
| `update_mission_progress` | Function | 125 | Calculate this step's phase, abort, hold counter and coverage results. |
| `evaluate_safety_and_outcome` | Function | 183 | Return per-environment safety flags, success flags and termination state. |
| `orbit_cruise_complete` | Function | 220 | Confirm radius, settled radial motion and actual cruising for all three orbit-entry requests. |
| `cycle_completion_mask` | Function | 234 | Return (N,) flags for a completed continuous-inspection coverage cycle. |
| `compute_termination_codes` | Function | 248 | Return (N,) numeric termination codes with the step counter's backend/type. |
| `compute_maneuver_reward` | Function | 265 | Sum signed one-time outcomes from (N, 4) event arrays; the environment prevents repeated settlement. |
| `compute_reward` | Function | 274 | Return the shared per-step score for any controller. |

<a id="nbv-planner"></a>

### 3.4. `autonomous/environment/nbv_planner.py`

**Source:** [autonomous/environment/nbv_planner.py](../autonomous/environment/nbv_planner.py) · 227 lines · 9 functions

**Responsibility:** NBV candidate scoring, goal locking and reselection for the inspection task.

**Policy use:** `Shared`.

**Reading order:** Array helpers → candidate scoring/selection → planner initialization/reset → goal locking → per-step goal update.

**Classes / data structures:** `NBVPlanner`.

**Functional flow**

1. `NBVPlanner.__init__()` creates fixed candidate directions using `fibonacci_sphere()`. `select_and_lock_goal()` calls `select_next_view()`, which scores new proxy coverage against angular travel and stores the selected direction.
2. `update_locked_goal()` reselects only eligible INSPECT environments whose goal has been reached or exhausted. Initial states and new coverage cycles explicitly request a goal through the environment.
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

**Source:** [autonomous/environment/inspection_environment.py](../autonomous/environment/inspection_environment.py) · 1335 lines · 49 functions

**Responsibility:** Group 3 inspection state, close-up maneuvers, actuator processing and reset/step evaluation.

**Policy use:** `Shared`.

**Reading order:** Initialize/reset → observation and controller inputs → manual commands/phase snapshot → delayed actions → step evaluation and maneuvers → coverage cycles → recording access. The caller drives these methods from `autonomous/environment/flight_loop.py`.

**Classes / data structures:** `InspectionEnvironment`.

**Functional flow**

1. `request_flight_command()` checks the current phase at a real control boundary. Hover saves that position as a fixed target; Abort preserves the prior tangent direction. Invalid or stale commands are rejected instead of waiting for a later phase.
2. `step()` first checks its step cache, then advances task state. It enables ordinary scoring on the first INSPECT step; this per-environment flag stays on until reset, while safety penalties always apply. `_calculate_step_metrics()` measures effort/pointing, settles pending maneuver outcomes and computes reward. The environment then updates cumulative coverage and safety/success and builds telemetry. `_build_step_telemetry()` is the single complete snapshot builder; events and cycle coverage are recorded before their per-step clearing or rollover.
3. Arrival first fixes the outer-circle plane or resumes inspection control. `_settle_maneuver()` then confirms real cruise motion, or the fixed Hover point and speed, before emitting a one-time outcome. Safety is checked before success. Hover, outer orbit and return keep the episode clock and history; success does not stop the flight.
4. `autonomous.environment.flight_loop.run_inspection()` resets the episode, honors pause/stop, consumes a maneuver, calls the pre-action callback, obtains controller inputs, calls `act()`, advances the native environment, converts telemetry, calls the post-action callback and appends the record. It ends the episode through the recorder and validates public episode IDs across engine automatic resets.
5. Capture and platform updates are injected callbacks. This module does not import Isaac, Group 2 or the Dashboard to implement those services.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `InspectionEnvironment.__init__` | Method | 47 | Allocate task arrays; reset() selects the initial state and navigation goal. |
| `InspectionEnvironment.reset` | Method | 186 | Reset selected task histories and return initial kinematics for the caller to write into physics. |
| `InspectionEnvironment.build_policy_observation` | Method | 286 | Build the shared (N, 18) policy observation from kinematics and current task history. |
| `InspectionEnvironment._delay_observation` | Method | 305 | Return the observation from observation_delay_steps control steps ago (comms delay, D.3). |
| `InspectionEnvironment.compute_target_direction` | Method | 325 | Return desired camera pointing directions (N, 3) toward the visual target, in world axes. |
| `InspectionEnvironment.compute_camera_pointing` | Method | 340 | Return actual camera boresight (N, 3), pointing error in degrees (N,), and aligned flags (N,). |
| `InspectionEnvironment.get_controller_inputs` | Method | 349 | Attach current maneuver, navigation and pointing inputs without changing the supplied observation. |
| `InspectionEnvironment.request_flight_command` | Method | 377 | Apply an eligible maneuver at the physical control boundary and return its acceptance status. |
| `InspectionEnvironment._deliver_due_commands` | Method | 405 | Apply queued ground commands due at or before step_id, oldest first, at a control boundary. |
| `InspectionEnvironment._apply_flight_command` | Method | 417 | Apply an eligible maneuver now; return acceptance, or the reason it no longer applies. |
| `InspectionEnvironment.close_up_points` | Method | 472 | Return the (N, 3) close-up points: the target radius along the designated or current direction. |
| `InspectionEnvironment.close_up_path_clearance_m` | Method | 482 | Return the (N,) smallest distance from the target to the straight segment from position to point. |
| `InspectionEnvironment.close_up_fuel_needed_kg` | Method | 489 | Estimate the (N,) propellant a close-up from here burns, from this episode's measured burn rate. |
| `InspectionEnvironment._begin_close_up` | Method | 504 | Start close-ups for an (N,) selection in INSPECT; return the (N,) mask refused (path or propellant). |
| `InspectionEnvironment._start_scheduled_close_up` | Method | 534 | Fire a scheduled close-up at the first INSPECT step at or after close_up_trigger_step. |
| `InspectionEnvironment._advance_close_up` | Method | 542 | Count settled hold steps, then retreat to the outer orbit; any safety flag retreats at once. |
| `InspectionEnvironment._close_up_telemetry` | Method | 567 | Close-up markers for telemetry.jsonl; telemetry.csv keeps its published column set. |
| `InspectionEnvironment.flight_state` | Method | 582 | Describe the current phase and legal controls, including the pre-action state used by capture. |
| `InspectionEnvironment.enable_interactive_recovery` | Method | 596 | Explicitly opt one interactive Scripted body into recovery; this is never a saved mission option. |
| `InspectionEnvironment.set_manual_control` | Method | 604 | Allow radius/contact safety recovery only during actual manual ownership or requested recovery. |
| `InspectionEnvironment.update_collision_observation` | Method | 612 | Receive this control step's real contact observation; absence of a monitor is explicitly unknown. |
| `InspectionEnvironment.recovery_status` | Method | 627 | Return authoritative interaction state without querying or changing physical state. |
| `InspectionEnvironment.note_runtime_failure` | Method | 634 | Latch native failure evidence without inventing a physical step or changing the last valid kinematics. |
| `InspectionEnvironment.request_manual_recovery` | Method | 641 | Begin one bounded retreat/return from the current real state; never reset body or task history. |
| `InspectionEnvironment._begin_abort` | Method | 667 | Start retreats for a boolean (N,) selection and preserve their original tangential motion. |
| `InspectionEnvironment.prepare_action` | Method | 690 | Clamp and delay normalized actions (N, 6), then return world-frame force in N and torque in N*m. |
| `InspectionEnvironment.physical_wrench` | Method | 724 | Rotate the valve wrench each physics substep; record its actual mean world-axis action. |
| `InspectionEnvironment.step` | Method | 743 | Evaluate supplied kinematics once per control step; return reward, terminated and time-out (N,). |
| `InspectionEnvironment._freeze_inactive_histories` | Method | 848 | Preserve completed rows while explicit batch callers continue other episodes without auto-reset. |
| `InspectionEnvironment._update_surface_survey` | Method | 869 | Measure the current optical view, then select guidance for the next action after scoring this one. |
| `InspectionEnvironment._advance_task_state` | Method | 901 | Update task history and return shared geometry, progress and safety results. |
| `InspectionEnvironment._apply_interactive_safety` | Method | 947 | Retain violations while selectively preventing native auto-reset during interactive ownership. |
| `InspectionEnvironment._advance_recovery` | Method | 964 | Require a stable safe arrival at each sphere before automatically returning and resuming inspection. |
| `InspectionEnvironment._fail_recovery` | Method | 990 | Latch an unsuccessful recovery without changing the body or clearing recorded violations. |
| `InspectionEnvironment._advance_maneuver` | Method | 994 | Enter orbit/inspection control after arrival, without settling the request reward yet. |
| `InspectionEnvironment._settle_maneuver` | Method | 1021 | Settle each pending request once from physical outcomes, and return the measured hover error. |
| `InspectionEnvironment._advance_propellant_ledger` | Method | 1064 | Add this control step's impulse, propellant and delta-v to the episode ledger (D.4). |
| `InspectionEnvironment.hill_rotation` | Method | 1090 | Return the (3, 3) world-to-Hill rotation: rows are radial, along-track and cross-track in world axes. |
| `InspectionEnvironment.relative_motion_acceleration` | Method | 1096 | Return world-axis CW acceleration (N, 3) in m/s^2 for target-relative state; zero when disabled. |
| `InspectionEnvironment.relative_motion_force` | Method | 1112 | Return the world-axis force (N, 3) in N that produces the CW acceleration on the wet vehicle mass. |
| `InspectionEnvironment._check_propellant_reserve` | Method | 1116 | Start the abort retreat once the valve tank falls to the reserve; latch the rule for the episode. |
| `InspectionEnvironment._ledger_telemetry` | Method | 1137 | Cumulative ledger values for the step snapshot; propellant fields are NaN without a valve model. |
| `InspectionEnvironment._calculate_step_metrics` | Method | 1150 | Measure effort/pointing, settle request outcomes, then calculate reward and termination codes. |
| `InspectionEnvironment._build_step_telemetry` | Method | 1206 | Build the complete step snapshot without changing history or evaluating more rules. |
| `InspectionEnvironment._update_coverage_cycles` | Method | 1273 | Start new coverage cycles only after the completed-cycle snapshot has been assembled. |
| `InspectionEnvironment.set_abort_trigger_step` | Method | 1291 | Set the episode-local abort trigger for all environments; a negative step disables the trigger. |
| `InspectionEnvironment.set_episode_step_limit` | Method | 1295 | Set scalar or per-row deadlines; inactive rows retain their terminal deadline. |
| `InspectionEnvironment.compensate_manual_step` | Method | 1321 | Reserve one manual physics step without consuming the automatic flight budget. |
| `InspectionEnvironment.get_last_telemetry` | Method | 1330 | Return a copied terminal snapshot once, otherwise a copy of the latest evaluated control step. |
<a id="scripted-controller"></a>

### 3.6. `autonomous/controllers/scripted_controller.py`

**Source:** [autonomous/controllers/scripted_controller.py](../autonomous/controllers/scripted_controller.py) · 516 lines · 18 functions

**Responsibility:** Scripted translation and attitude control for the Group 3 inspection task.

**Policy use:** `Scripted`.

**Reading order:** Configuration/memory → reset → act → translation control → attitude control → camera attitude/up continuity → batched-input helpers.

**Classes / data structures:** `ScriptedFlightController`.

**Functional flow**

1. `act()` decodes the observation and phase inputs, computes target velocity, converts velocity error to bounded translation commands, computes attitude torque, and joins the six action components.
2. Inspection projects the planner's goal onto the tangent plane. Retreat/return use radial braking; outer orbit uses the shared circle-velocity formula. Hover brakes and returns to the saved position. All branches share velocity feedback, actuator limits and pointing control.
3. Attitude control constructs a target body quaternion from the desired camera sightline and a continuous up vector, derives a capped/braking turn rate and applies angular-velocity feedback. `reset()` clears camera-roll memory; task phases, coverage and abort history remain in the environment.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `ScriptedFlightController.__init__` | Method | 36 | Keep task limits separate from policy gains and initialize camera-roll memory. |
| `ScriptedFlightController.reset` | Method | 54 | Clear camera-roll memory for all environments, or zero selected rows of the existing batch. |
| `ScriptedFlightController.act` | Method | 66 | Return (N, 6) normalized world-frame force XYZ followed by torque XYZ. |
| `ScriptedFlightController._compute_target_velocity` | Method | 135 | Compute (N, 3) target velocity in m/s; later overrides take precedence. |
| `ScriptedFlightController._maneuver_radial_speed` | Method | 229 | Brake outward/inward maneuvers before arrival using available acceleration and radial error. |
| `ScriptedFlightController._inspection_tangent` | Method | 247 | Project the supplied goal onto the sphere's tangent plane; use a fallback at parallel directions. |
| `ScriptedFlightController._prepare_navigation_goal` | Method | 260 | Normalize and batch the planner's goal, using the caller's fallback for missing or zero goals. |
| `ScriptedFlightController._fallback_goal` | Method | 271 | Choose world Z or Y as a nonparallel fallback goal direction; this does not select an NBV. |
| `ScriptedFlightController._compute_torque_command` | Method | 282 | Return (N, 3) normalized world-frame torque; track the sightline or hold identity attitude. |
| `ScriptedFlightController.torque_for_attitude` | Method | 304 | Track a body-to-world XYZW target using the same bounded attitude law as Scripted flight. |
| `ScriptedFlightController.torque_for_angular_velocity` | Method | 357 | Convert a world-frame turn rate to physical torque, including the published inertia tensor. |
| `ScriptedFlightController._compute_target_angular_velocity` | Method | 395 | Return a world-frame turn-rate request (N, 3), capped and tapered through the braking angle. |
| `ScriptedFlightController._compute_target_body_quaternion` | Method | 417 | Build target body-to-world XYZW quaternions (N, 4) while keeping camera roll continuous. |
| `ScriptedFlightController._prepare_pointing_direction` | Method | 448 | Normalize each target sightline; a zero vector falls back to the current camera boresight. |
| `ScriptedFlightController._previous_camera_up` | Method | 461 | Read transported up; initialize missing/reset rows from the current body attitude. |
| `ScriptedFlightController._fallback_camera_up` | Method | 479 | Project a nonparallel world axis into the image plane when transported up becomes singular. |
| `ScriptedFlightController._inspection_mask` | Method | 493 | Normalize the environment-owned inspection flag to (N,); None means no inspection motion. |
| `ScriptedFlightController._batched_vector` | Method | 507 | Accept (3,) or (N, 3), matching the reference batch size, dtype and device. |

<a id="ppo-controller"></a>

### 3.7. `autonomous/controllers/ppo_controller.py`

**Source:** [autonomous/controllers/ppo_controller.py](../autonomous/controllers/ppo_controller.py) · 128 lines · 5 functions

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
| `checkpoint_files` | Function | 16 | Resolve and validate the saved checkpoint plus agent.yaml layout without importing Torch, RSL-RL or Kit. |
| `PPOFlightController.__init__` | Method | 39 | Load an actor using an already adapted RSL-RL environment. |
| `PPOFlightController.reset` | Method | 76 | Reset the loaded actor and shared manual-maneuver controller for a new episode. |
| `PPOFlightController.act` | Method | 85 | Infer and validate bounded 6-D actor actions; replace only explicit retreat, outer-orbit, return and Hover rows with shared Scripted maneuver control. |
| `_file_sha256` | Function | 125 | Hash the artifact bytes for provenance without loading the checkpoint or its dependencies. |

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

**Source:** [autonomous/evaluation/recorder.py](../autonomous/evaluation/recorder.py) · 705 lines · 19 functions

**Responsibility:** Record each flight step, episode summary and run manifest without retaining full trajectories in memory.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `build_telemetry_row` | Function | 164 | Flatten one environment's telemetry into Python values using the recorded field names. |
| `_extract_env_value` | Function | 196 | Select one environment's value and convert NumPy scalars to ordinary Python values. |
| `_extract_env_vector` | Function | 209 | Select one environment's vector and convert its components to ordinary Python floats. |
| `_as_numpy` | Function | 218 | Move a tensor to CPU NumPy while leaving other values unchanged. |
| `merge_episode_recordings` | Function | 231 | Merge isolated sequential episode records without changing CSV columns, units or metric formulas. |
| `merge_episode_recordings.normalize_control_row` | Function | 261 | Upgrade older assisted-flight rows consistently in both merged CSV and JSONL. |
| `_build_run_gate` | Function | 349 | Apply one qualification contract to a recorded flight or a merged set of episode records. |
| `FlightRunRecorder.__init__` | Method | 379 | Open run files and pointing-sample storage in args.out_dir, then publish provenance and initial status. |
| `FlightRunRecorder.update_runtime` | Method | 425 | Persist runtime metadata, including renderer readiness before a browser attempts to connect. |
| `FlightRunRecorder.begin_episode` | Method | 431 | Start online statistics and mark the episode's starting offset in the JSONL stream. |
| `FlightRunRecorder.append` | Method | 441 | Record one step and return its enriched row; sync files at most once per second here. |
| `FlightRunRecorder.note_runtime_failure` | Method | 499 | Annotate the last valid step after a runtime error; never invent another physics sample. |
| `FlightRunRecorder.end_episode` | Method | 520 | Save a completed or interrupted episode; an empty episode produces no summary. |
| `FlightRunRecorder.export_episode` | Method | 543 | Freeze the latest finalized episode without resetting physics or closing the active recorder. |
| `FlightRunRecorder.flush` | Method | 593 | Sync numerical records, then publish a status snapshot for readers such as the Dashboard. |
| `FlightRunRecorder.finish` | Method | 627 | Save any unfinished episode, write the applicable gate and close recording resources. |
| `FlightRunRecorder._build_manifest` | Method | 647 | Describe the configuration, output locations and source files used by this run. |
| `FlightRunRecorder._write_episode_metrics` | Method | 679 | Replace the summary CSV only after the complete updated table is written and synced. |
| `FlightRunRecorder._compute_pointing_p95` | Method | 695 | Interpolate the 95th percentile from the episode's sorted SQLite samples, matching NumPy's default. |

### 3.10. `interface/policy_registry.py`

**Source:** [interface/policy_registry.py](../interface/policy_registry.py) · 73 lines · 4 functions

**Responsibility:** Register policy names, availability and trusted integration modules.

**Policy use:** `Shared`.

**Reading order:** Integration dataclass → explicit registry → availability, lookup and lazy module loading.

**Classes / data structures:** `PolicyIntegration`.

**Functional flow**

1. `available_policy_names()` exposes implemented choices. `load_policy_module()` imports only registered integration paths after `get_policy()` validates the name.
2. Scripted, PPO and BC select explicit form/native adapters. BC model loading, history and physics checks live in its core modules.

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

**Source:** [interface/isaac/isaac_physx_bridge.py](../interface/isaac/isaac_physx_bridge.py) · 524 lines · 31 functions

**Responsibility:** Isaac Lab / PhysX bridge for the Group 3 inspection environment.

**Policy use:** `Shared`.

**Reading order:** Engine configuration → native initialization/scene binding → explicit and framework reset → physics callbacks → public state/control access → state/evaluation/display helpers.

**Classes / data structures:** `IsaacInspectionEnvCfg`, `IsaacInspectionEnv`.

**Functional flow**

1. The Isaac Lab parent invokes `_setup_scene()` during initialization. Explicit `reset()` marks the reset type; `_reset_idx()` resets core history and writes the returned initial poses/velocities to PhysX.
2. Native `step()` invokes `_pre_physics_step()` and `_apply_action()` and advances physics. Reward/done callbacks both delegate through `_evaluate_task_step()` to the core's single step cache, so repeated callbacks do not advance task history twice.
3. Observation/display use the current physical state. `get_true_state()` returns the exchange contract, while `get_capture_snapshot()` reads uncached buffers for freeze validation. Maneuver requests are forwarded with fresh state; no second phase or success algorithm lives here.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `build_environment_config` | Function | 74 | Resolve one native environment configuration after the caller starts Isaac. |
| `IsaacInspectionEnv.__init__` | Method | 131 | Initialize the native engine, then bind the core task, world-frame wrench buffers and flight display. |
| `IsaacInspectionEnv._create_task` | Method | 178 | Construct the ordinary core; explicit Stage 1 adapters may supply batched runtime parameters. |
| `IsaacInspectionEnv.close` | Method | 185 | Release contact callbacks and restore lamps before the native environment releases its scene. |
| `IsaacInspectionEnv._setup_scene` | Method | 197 | Load the selected USD and register its Inspector rigid body. |
| `IsaacInspectionEnv.reset` | Method | 241 | Mark an explicit episode reset so the core can distinguish it from the engine's automatic reset. |
| `IsaacInspectionEnv._reset_idx` | Method | 256 | Reset selected task histories and write their initial world poses/velocities into PhysX. |
| `IsaacInspectionEnv._pre_physics_step` | Method | 286 | Let the core apply actuator limits/delay, then broadcast its commands to the Inspector body buffers. |
| `IsaacInspectionEnv._apply_action` | Method | 295 | Apply the prepared world-frame wrench to the Inspector rigid body. |
| `IsaacInspectionEnv._get_dones` | Method | 330 | Return (N,) termination and time-out flags from the core's shared per-step evaluation. |
| `IsaacInspectionEnv._get_rewards` | Method | 336 | Return (N,) rewards from the same cached core evaluation used by the termination callback. |
| `IsaacInspectionEnv._get_observations` | Method | 342 | Use the same current state for display and the core's policy observation builder. |
| `IsaacInspectionEnv.get_controller_inputs` | Method | 352 | Forward the policy observation and current state to the core's controller-input adapter. |
| `IsaacInspectionEnv.get_last_telemetry` | Method | 357 | Return the core's recorded step, including a terminal step retained across automatic reset. |
| `IsaacInspectionEnv.request_flight_command` | Method | 362 | Forward a user maneuver and fresh physical state to the core's authoritative state check. |
| `IsaacInspectionEnv.flight_state` | Method | 366 | Expose the current core phase for user controls and pre-action image metadata. |
| `IsaacInspectionEnv.get_true_state` | Method | 370 | Return GT kinematics in the same target-relative contract as Group 2. |
| `IsaacInspectionEnv.get_capture_snapshot` | Method | 381 | Read uncached PhysX buffers so capture cannot hide an extra step. |
| `IsaacInspectionEnv.get_scene_metadata` | Method | 394 | Return the selected scene contract for benchmark provenance. |
| `IsaacInspectionEnv.set_abort_trigger_step` | Method | 404 | Forward the configured abort schedule to the core task. |
| `IsaacInspectionEnv.set_episode_step_limit` | Method | 409 | Forward an experiment's bounded deadline; core termination still owns native auto-reset. |
| `IsaacInspectionEnv.retire_flight_rows` | Method | 413 | Pin completed physical bodies at their recorded terminal pose until their next explicit reset. |
| `IsaacInspectionEnv.hold_retired_flight_rows` | Method | 432 | Reapply the terminal pose and zero wrench/velocity at every native physics substep boundary. |
| `IsaacInspectionEnv.compensate_manual_step` | Method | 446 | Keep native physical time advancing while manual control preserves the automatic budget. |
| `IsaacInspectionEnv.enable_interactive_recovery` | Method | 450 | Enable only the runtime's explicitly interactive Scripted recovery mode. |
| `IsaacInspectionEnv.set_manual_control` | Method | 454 | Tell the core whether commands are manually assisted before its native done callback runs. |
| `IsaacInspectionEnv.request_manual_recovery` | Method | 458 | Ask the core to start a bounded recovery from current native kinematics, without moving the body. |
| `IsaacInspectionEnv.note_runtime_failure` | Method | 462 | Finalize task safety/recovery state without accepting an invalid physical sample. |
| `IsaacInspectionEnv._read_inspector_state` | Method | 469 | Read batched Torch kinematics relative to the mission origin. |
| `IsaacInspectionEnv._evaluate_task_step` | Method | 487 | Delegate to the core's step cache; reward/done callbacks must not advance task history twice. |
| `IsaacInspectionEnv._update_visualization` | Method | 506 | Forward environment 0's world pose and core-computed camera pointing to the display adapter. |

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

**Source:** [interface/isaac/isaac_simulation_adapter.py](../interface/isaac/isaac_simulation_adapter.py) · 617 lines · 21 functions

**Responsibility:** Assemble one native flight and own its resources/callbacks; reuse the core loop for flight decisions.

`run_isaac_simulation()` is the short entry point. `_IsaacFlightRun` holds this flight's environment,
controller, display, capture and writers; `prepare()` assembles them and the named episode/step methods
supply callbacks to `run_inspection()`. It does not create another policy loop or task state.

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
| `prepare_run_arguments` | Function | 31 | Resolve shared CLI/JSON settings and validate the selected policy once before acquiring Isaac. |
| `run_isaac_simulation` | Function | 50 | Assemble one native flight, run the shared loop and finalize it on completion, failure or cancellation. |
| `_IsaacFlightRun.__init__` | Method | 89 | Initialize ownership before native creation so any partially prepared flight can be closed. |
| `_IsaacFlightRun.prepare` | Method | 100 | Build metadata, controls, policy, display and writers in their existing native startup order. |
| `_IsaacFlightRun._configure_solar_dynamics` | Method | 176 | Attach optional external forces and start their writer before common recording begins. |
| `_IsaacFlightRun._start_handoff` | Method | 204 | Start passive U2 export when eligible; its failure must leave flight execution available. |
| `_IsaacFlightRun._record_handoff` | Method | 238 | Disable a failed optional export without changing flight commands, safety or stop handling. |
| `_IsaacFlightRun.on_episode_start` | Method | 261 | Reset background time, warm up the first overview and start capture; return False on warm-up stop. |
| `_IsaacFlightRun.on_step_start` | Method | 280 | Serve one-shot and scheduled photos on the simulation thread at the same pre-action boundary. |
| `_IsaacFlightRun.on_transition_start` | Method | 322 | Record the already selected input/command; never rebuild an observation or query a policy. |
| `_IsaacFlightRun.on_step_end` | Method | 331 | Assess completed physics, commit its demonstration and link any pre-action image to telemetry. |
| `_IsaacFlightRun.on_episode_end` | Method | 352 | Assess the episode, qualify its demonstration and finalize its optional image archive. |
| `_IsaacFlightRun.on_episode_recorded` | Method | 359 | Publish immutable case outputs only after the common recorder finalized this episode. |
| `_IsaacFlightRun.record_failure` | Method | 365 | Save partial flight/recovery state using only completed physical rows for operator counters. |
| `_IsaacFlightRun.close` | Method | 386 | Close all per-flight writers, copy final U2 artifacts, then release the native environment. |
| `run_interactive_session` | Function | 423 | Keep Isaac alive between flights; closing the native app or receiving a signal ends the session. |
| `_create_manual_controls` | Function | 481 | Attach manual controls to ordinary Scripted flights; automated assessments and gate jobs stay automatic. |
| `_configure_output_paths` | Function | 499 | Set run identity and default metrics/image paths in args; preserve explicit manager/storage paths. |
| `_create_solar_scene` | Function | 519 | Attach Solar v3 presentation from its declared epoch and the verified frozen reference package. |
| `_create_group2_capture` | Function | 539 | Create optional truth-state RT/PT capture and describe it in args.runtime_metadata; otherwise return None. |
| `_warmup_overview` | Function | 596 | Drive overview frame waits with Kit updates; record readiness/error and return False on stop. |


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
| `read_target_meshes` | 21 | Yield current target render triangles in mount-local metres, with inherited semantic labels. |
| `read_surface_survey` | 73 | Read target-specific labels and current meshes, plus the configured camera's true extrinsics. |
| `_read_region_contract` | 114 | Validate each published target's labels; Solar uses the JWST target and its own background only. |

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

**Source:** [interface/group2/group2_capture.py](../interface/group2/group2_capture.py) · 460 lines · 17 functions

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
| `Group2Capture.__init__` | Method | 50 | Create a hidden sensor, reviewed Factory renderer and storage; release acquired resources on failure. |
| `Group2Capture.begin_episode` | Method | 100 | Open storage for one episode while retaining stream-wide frame numbering. |
| `Group2Capture.capture` | Method | 105 | Synchronously drive one paired capture and return its published frame record. |
| `Group2Capture.record_transition` | Method | 114 | Link the captured frame, action and next-step telemetry; write unavailable measurements as JSON null. |
| `Group2Capture.end_episode` | Method | 124 | Finalize the current storage episode, preserving whether it completed or stopped early. |
| `Group2Capture.close` | Method | 129 | Release the sensor widget, camera and storage; attempt later releases even if an earlier one fails. |
| `Group2Capture._initialize_sensor_viewport` | Method | 151 | Create/synchronize the sensor camera and bind a hidden, independent render product while frozen. |
| `Group2Capture._initialize_factory` | Method | 168 | Configure the reviewed renderer to capture only paired RGB from the independent sensor viewport. |
| `Group2Capture._freeze_physics` | Method | 181 | Return the shared Isaac physics/display guard and its synchronous restoration update. |
| `Group2Capture._capture_frame_steps` | Method | 189 | Yield rendering updates, publish only after freeze validation, and record ordinary capture failures. |
| `Group2Capture._build_frame_record` | Method | 242 | Build the pre-render record with unchanged fields/order and an isolated single-Inspector truth snapshot. |
| `Group2Capture._prepare_sensor_frame` | Method | 257 | Check truth/snapshot agreement, synchronize the camera and prepare staging/calibration while frozen. |
| `Group2Capture._group2_alignment` | Method | 283 | Build the available schema-v2 camera/pair fields from actual frozen render state. |
| `load_verified_factory_class` | Function | 329 | Verify both executable files, isolate Factory imports and leave shared source/cache paths untouched. |
| `_verified_schema_path` | Function | 363 | Verify the pinned schema bytes before recording its path/hash in capture metadata. |
| `build_viewport_factory_class` | Function | 371 | Create a Factory subclass bound to the sensor viewport, replacing the timeline-stopping movie backend. |
| `_write_viewport_png_steps` | Function | 425 | Request one new PNG, yield until readback/file completion and return its path after full decoding. |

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

**Source:** [interface/run_config.py](../interface/run_config.py) · 651 lines · 19 functions

**Responsibility:** Validate run configuration against the shared parameter registry.

The passive `u2_handoff` boolean is shared by Dashboard, managed CLI and native startup. Explicit
`--u2-handoff` / `--no-u2-handoff` override saved settings; `--set u2_handoff=false` applies last. The
field does not become a mission/physics parameter. Teacher exclusion and BC sampling remain runtime
context decisions, rather than separate Dashboard and CLI rules.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `defaults` | Function | 86 | Return an independent JSON-ready configuration, with motion fields linked by core formulas. |
| `scripted_defaults` | Function | 94 | Read supported Scripted values from the core, applying the shared Inspector baseline when selected. |
| `motion_profiles` | Function | 103 | Expose scene-specific physical inputs to the UI; all limits derive from the same core configuration. |
| `validate_config` | Function | 131 | Validate v9 mode choices and scene ranges and speed relationships; preserve explicit historical run values and v7 omitted-field defaults. |
| `describe_policies` | Function | 166 | Describe all policy buttons and implemented forms without importing native engines or models. |
| `native_form_fields` | Function | 180 | Describe native fields from shared scene ranges, selected speed ceilings and command grids. |
| `mission_config` | Function | 223 | Build a core configuration from validated UI fields while preserving unspecified base parameters. |
| `apply_to_args` | Function | 245 | Use saved/default settings for omitted values; explicit episodes/seed/max-steps/continuous and controls override JSON, then --set applies last. Preserve abort/gate flags and versioned speed validation. |
| `_build_default_config` | Function | 398 | Build an owned base configuration; callers link motion fields only after their inputs are final. |
| `_normalize_config_input` | Function | 436 | Copy the input once, remove retired scheduling fields and upgrade minutes to exact control steps. |
| `_merge_config_fields` | Function | 505 | Merge the already-owned input copy into defaults and reject unknown fields with their full path. |
| `_limit_default_speeds` | Function | 519 | Fit omitted cruise defaults below a stricter ceiling; never change explicit requested speeds. |
| `_validate_run_settings` | Function | 532 | Check scene/policy selection, integer run limits and top-level boolean switches. |
| `_validate_parameter_sections` | Function | 559 | Validate shared and policy-owned ranges, retaining inactive fields and legacy overrides. |
| `_apply_linked_motion_settings` | Function | 586 | Write torque/braking outputs using flight_math; do not duplicate physical formulas here. |
| `_validate_capture_settings` | Function | 602 | Validate capture switches, cadence, retention and image settings; disable capture when streaming is off. |
| `_validate_asset_paths` | Function | 623 | Check path text, delegate model requirements and optionally require the external Factory directory. |
| `_validate_number` | Function | 639 | Reject booleans/non-finite values and enforce bounds before returning the required numeric type. |

### 3.27. `interface/dashboard/dashboard_web.py`

**Source:** [interface/dashboard/dashboard_web.py](../interface/dashboard/dashboard_web.py) · 306 lines · 18 functions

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
| `make_server` | Function | 45 | Create an unstarted server with its own request token, handler and bounded image-pair cache. |
| `make_server.DashboardRequestHandler.do_GET` | Method | 60 | Read configuration, flight results, images, downloads or a static page. |
| `make_server.DashboardRequestHandler.do_POST` | Method | 64 | Create a flight or send a control command after owner/origin/token checks. |
| `make_server.DashboardRequestHandler._handle_request` | Method | 68 | Validate once, dispatch by method and preserve the existing HTTP error responses. |
| `make_server.DashboardRequestHandler._dispatch_get` | Method | 91 | Select a read endpoint and delegate image/file transfer to the response helpers. |
| `make_server.DashboardRequestHandler._dispatch_post` | Method | 140 | Read a bounded JSON body and delegate flight creation/control to FlightTasks. |
| `make_server.DashboardRequestHandler._send_pair_manifest` | Method | 173 | Pin both image byte strings before returning URLs for the same episode/control step. |
| `make_server.DashboardRequestHandler._send_pinned_image` | Method | 191 | Serve cached RT or PT bytes; an expired or different-run key requires a fresh manifest. |
| `make_server.DashboardRequestHandler._send_artifact_download` | Method | 200 | Stream an approved artifact in bounded chunks using the opened file's initial size. |
| `make_server.DashboardRequestHandler._send_static_file` | Method | 215 | Resolve a page beneath dashboard_static and reject missing or escaping paths. |
| `make_server.DashboardRequestHandler._validate_request` | Method | 225 | Check connection ownership and loopback Host; writes also require matching origin/token. |
| `make_server.DashboardRequestHandler._send_headers` | Method | 239 | Write shared HTTP status and security/cache headers, leaving the header block open. |
| `make_server.DashboardRequestHandler._send_bytes` | Method | 249 | Finish response headers and send bytes with an exact Content-Length. |
| `make_server.DashboardRequestHandler._send_json` | Method | 255 | Serialize recorder-normalized JSON without non-finite JSON numbers. |
| `make_server.DashboardRequestHandler.log_message` | Method | 260 | Suppress BaseHTTPRequestHandler access logging for dashboard polling requests. |
| `run_server` | Function | 269 | Serve requests, poll flight status and release HTTP resources on exit or failed startup. |
| `run_server.poll_flight_status` | Function | 276 | Refresh scheduler state periodically until shutdown; report polling errors and continue. |
| `run_server.request_server_shutdown` | Function | 284 | Request shutdown from another thread so the serving thread cannot deadlock on itself. |

<a id="dashboard-flights"></a>

### 3.28. `interface/flight_tasks.py`

**Source:** [interface/flight_tasks.py](../interface/flight_tasks.py) · 474 lines · 17 functions

**Responsibility:** Manage flight records, read results and apply cooperative pause/resume/stop commands.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `FlightTasks.__init__` | Method | 47 | Create the record root and backend; allow an isolated scheduler transport. |
| `FlightTasks.execute` | Method | 63 | Return the backend command transport used by scheduler operations. |
| `FlightTasks.execute` | Method | 63 | Replace the command transport without replacing task state. |
| `FlightTasks.capabilities` | Method | 67 | Describe available backends, browser streaming and implemented policy choices. |
| `FlightTasks.start` | Method | 87 | Validate settings, persist a task and submit its GPU Slurm worker exactly once. |
| `FlightTasks.control` | Method | 135 | Publish a worker command; only cancel jobs that have not started executing. |
| `FlightTasks.poll` | Method | 180 | Periodically reconcile owned Slurm workers and retain historical result records. |
| `FlightTasks.get` | Method | 197 | Combine a task record with worker status, manifest and validated stream ports. |
| `FlightTasks.list` | Method | 256 | Return at most 100 task views, newest by creation time rather than file modification. |
| `FlightTasks.telemetry` | Method | 260 | Read complete JSONL records from a byte cursor, optionally stopping at an episode boundary. |
| `FlightTasks.artifact_path` | Method | 294 | Resolve an allowed download under its managed metrics or log directory. |
| `FlightTasks.latest_pair` | Method | 319 | Return this run's latest managed RGB pair, falling back to its retained archives. |
| `FlightTasks.archives` | Method | 356 | List current and historical image episodes, marking which belong to this run. |
| `FlightTasks._run_directory` | Method | 394 | Resolve current and historical flight paths through the shared storage contract. |
| `FlightTasks._recent_run_ids` | Method | 398 | Select the newest durable IDs without reading display-only worker artifacts. |
| `FlightTasks._poll_slurm_worker` | Method | 406 | Reconcile scheduler state with durable worker completion, preserving partial results. |
| `FlightTasks._capture_run_id` | Method | 441 | Read the capture run basename from its manifest, accepting Windows and POSIX paths. |
| `FlightTasks._read_retained_pair` | Method | 447 | Choose the newest archived episode/step for this run and read both validated RGB files. |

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

**Source:** [launchers/run_autonomous.py](../launchers/run_autonomous.py) · 481 lines · 9 functions

**Responsibility:** Start Isaac and execute one autonomous inspection run.

When `--out-dir` is omitted, `build_parser()` uses the same personal output root as CLI/Dashboard,
normally `/data/scratch/<user>/jwst_output` on Linux. Native runs retain `<root>/<run-id>/metrics`;
explicit worker/task output paths retain their existing meaning.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `run_headless_episodes` | Function | 45 | Execute a managed headless batch with real bounded concurrency and unchanged per-episode physics. |
| `_headless_handoff_collection` | Function | 150 | Isolate parallel packages; retain missing/failed lists; log export I/O failure without changing flight results. |
| `_resolve_flight_device` | Function | 198 | Default Scripted/BC flight simulation to CPU after resolving the saved controller; preserve explicit device choices and PPO's CUDA default. |
| `main` | Function | 208 | Control an existing flight or launch Isaac; require-green runs a finite batch outside the reusable Live session, closes the app and returns the gate exit code. |
| `build_parser` | Function | 286 | Define shared native/managed continuous booleans and optional episode/seed/step overrides; main adds Isaac options after importing AppLauncher. |
| `_positive_int` | Function | 457 | Parse a strictly positive integer for counts and capture/display intervals. |
| `_boolean` | Function | 465 | Parse 1/0 or true/false for the native and managed continuous options; reject other spellings. |
| `_nonnegative_int` | Function | 472 | Parse a nonnegative integer, retaining zero as the disabled-abort value. |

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

**Source:** [autonomous/behavior_cloning/flight_cases.py](../autonomous/behavior_cloning/flight_cases.py) · 550 lines · 24 functions

**Responsibility:** Validate repeatable flight experiments and schedule maneuvers through the existing core API.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `max_case_steps` | Function | 41 | Bound actual flight work for one base budget, shared by scheduling, receipts and resource estimates. |
| `maneuver_cycle_limits` | Function | 48 | Compile the one hover/retreat timing policy into control-step limits before flight execution. |
| `maneuver_deadline` | Function | 55 | Extend the base clock by real maneuver time, bounded by the cycle timeout and episode cap. |
| `command_ready` | Function | 72 | Apply identical command eligibility to Python booleans and per-flight tensor masks. |
| `hover_is_stable` | Function | 78 | Use one stability definition for both schedulers' required hover hold time. |
| `maneuver_budget_status` | Function | 84 | Build the shared externally recorded clocks without changing telemetry steps or physical time. |
| `validate_experiment` | Function | 92 | Return an owned, strict experiment; reject unknown parameters, impossible commands and invalid seeds. |
| `load_experiment` | Function | 182 | Load a UTF-8 plan without starting an engine or creating output. |
| `scenario_suite` | Function | 187 | Build fractional-base-step assessment cases or historical varied-delay cases. |
| `selected_scenarios` | Function | 238 | Balance requested families in suite order, sharing exactly the worker's case allocation. |
| `episode_count_plan` | Function | 251 | Describe equal per-family episode counts for a new collection, DAgger or assessment request. |
| `validate_episode_count` | Function | 270 | Reject unequal new allocations without changing historical plans or silently rounding user values. |
| `ScenarioScheduler.__init__` | Method | 286 | Own a validated plan and episode-local schedule state. |
| `ScenarioScheduler.begin_episode` | Method | 293 | Reset dwell and event history for the requested one-based episode. |
| `ScenarioScheduler.end_reason` | Property | 311 | Why the case ended early: a budget failure, or task completion for an end_on_completion case. |
| `ScenarioScheduler.before_step` | Method | 315 | Schedule commands on the base clock and extend the physical deadline only for an active cycle. |
| `ScenarioScheduler._issue_command` | Method | 327 | Issue one legal command; leave unsupported or unexecuted requests visible in the receipt. |
| `ScenarioScheduler.after_step` | Method | 369 | Credit actual cycle steps, enforce timeouts, and retain events needed by the next command. |
| `ScenarioScheduler.budget_status` | Method | 394 | Expose both clocks without changing CSV steps or time-based assessment metrics. |
| `ScenarioScheduler.end_episode` | Method | 401 | Record schedule completion separately from physical maneuver success and normal episode termination. |
| `BatchScenarioScheduler.__init__` | Method | 428 | See the enclosing lifecycle contract. |
| `BatchScenarioScheduler.before_step` | Method | 472 | Apply addressed commands and return each flight's current physical deadline. |
| `BatchScenarioScheduler.after_step` | Method | 505 | Accumulate real maneuver time and events without transferring the state batch to Python. |
| `BatchScenarioScheduler.finish` | Method | 534 | Populate the existing scalar receipt builder once for one finished flight. |

### 3.33. `autonomous/behavior_cloning/flight_evaluation.py`

**Source:** [autonomous/behavior_cloning/flight_evaluation.py](../autonomous/behavior_cloning/flight_evaluation.py) · 460 lines · 17 functions

**Responsibility:** Shared physical flight indicators, fixed conditions and result aggregation.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `AcceptanceLimits.for_mission` | Method | 33 | Freeze a physical-vehicle starting bar before search, retaining all geometric/safety requirements. |
| `AcceptanceLimits.__post_init__` | Method | 51 | Reject invalid limits before any flight is launched. |
| `FlightAssessment.__init__` | Method | 67 | Start an independent assessment for one episode; scenario commands define its whole-task completion. |
| `FlightAssessment.append` | Method | 103 | Observe one completed physical step; detect gaps and measure continuous in-tolerance hover time. |
| `FlightAssessment.task_complete` | Property | 175 | True once coverage and every scheduled maneuver cycle have been observed in this episode. |
| `FlightAssessment._measure_reference_coverage` | Method | 179 | Measure visited patches at one frozen angle, reusing core visibility geometry without editing telemetry. |
| `FlightAssessment.finish` | Method | 194 | Return objective and signed constraints (<=0 feasible); reject five violation counts, collision steps or latched safety_failed. |
| `FlightAssessment._peak_limit_fractions` | Method | 264 | Peak speed and angular rate as fractions of this flight's own limits; None without mission limits. |
| `aggregate_assessments` | Function | 277 | Summarize diagnostic Policy rewards and worst constraints; the compare_* functions own candidate ranking. |
| `compare_flight_times` | Function | 304 | Rank matched measured cases by 50% worst-family and 50% mean-family time ratios (stage 5 BC vs teacher). |
| `compare_teacher_cost` | Function | 341 | Score a stage 1 teacher trial against the default on identical cases; lower is better, default = 1. |
| `_matched_cases` | Function | 398 | Pair each candidate case with the same-name, same-seed baseline case and name its scenario family. |
| `_time_rows` | Function | 416 | Build one case's per-metric time rows; a ratio exists only when both measured times are positive. |
| `_equivalent_impulse` | Function | 435 | Translation N*s plus attitude N*m*s over the lever arm, up to task completion; None when unmeasured. |
| `_positive` | Function | 444 | Accept only finite positive measurements as ratio terms. |
| `_quality_tiebreak` | Function | 449 | Tracking and pointing error; only resolves evaluation values within the 0.001 comparison resolution. |
| `candidate_rank` | Function | 455 | Prefer lower evaluation values, then lower errors/effort; retain historical reward ranking for reads. |

### 3.34. `autonomous/behavior_cloning/p1_automl_search.py`

**Source:** [autonomous/behavior_cloning/p1_automl_search.py](../autonomous/behavior_cloning/p1_automl_search.py) · 622 lines · 23 functions

**Responsibility:** Stage 1 teacher configuration, constrained TPE, time-and-impulse score against the measured baseline (`compare_teacher_cost`), top-candidate held-out validation and qualification.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `speed_ceiling` | Function | 58 | Highest command on this speed's grid within fraction x limit; the tolerance absorbs float products. |
| `validation_policies` | Function | 63 | Count held-out validation policies for planning: the baseline plus up to `VALIDATION_CANDIDATES` (5) top search candidates. |
| `attitude_lever_arm_m` | Function | 68 | Lever arm that converts torque impulse to equivalent force impulse in teacher scoring only. |
| `search_cases` | Function | 80 | Mark search cases to end once the whole task is complete; held-out validation keeps full flights. |
| `teacher_control_space` | Function | 85 | Fit searched teacher speeds under their fraction of the sampled speed limit (TEACHER_SPEED_FRACTIONS). |
| `teacher_control_space.supplied` | Function | 96 | Whether the request set this field; defaults may be narrowed, supplied values may not. |
| `example_settings` | Function | 138 | Build a teacher search with scene-specific speed, ideal force and torque ranges. |
| `validate_settings` | Function | 158 | Freeze objective/scenario definitions and restrict search to registered control/planning/actuator bounds. |
| `optimization_settings` | Function | 224 | Resolve UI search choices into a frozen study while preserving physical and acceptance requirements. |
| `run_study` | Function | 248 | Search and qualify a teacher with one runner on independent case sets; retain resumable artifacts. |
| `_run_study` | Function | 256 | Own proposals and receipts under one writer lock; after the search, validate the top candidates and export the feasible one with the lowest validated score S (`result.json` lists every validated candidate). |
| `_validate_candidates` | Function | 373 | Fly the baseline, then each top search candidate, on the held-out cases; persist `validation.json` (`jwst-teacher-validation-v2`) after every policy so a restart never re-flies a measured policy. |
| `create_sampler` | Function | 411 | Create constrained TPE; objective and feasibility come from measured flight results. |
| `create_sampler.constraints` | Function | 413 | Return recorded signed flight margins to the sampler; unmeasured trials stay infeasible. |
| `ParameterSearch.__init__` | Method | 428 | Open an identical study or create a fresh one with the current controller as its first trial. |
| `ParameterSearch.ask` | Method | 503 | Return one proposal, retaining the sequential API for existing callers. |
| `ParameterSearch.ask_batch` | Method | 508 | Persist a bounded batch; recover unfinished proposals before sampling more. |
| `ParameterSearch._propose` | Method | 530 | Sample or recover one unregistered Optuna proposal, then durably publish its identity. |
| `ParameterSearch.record_attempt` | Method | 560 | Retain a native attempt separately from scientific results. |
| `ParameterSearch.tell` | Method | 572 | Record a measured objective and all signed constraint margins, then update the sampler. |
| `ParameterSearch.best` | Method | 599 | Select an actually feasible measurement; predicted performance never qualifies a teacher. |
| `ParameterSearch.ranked` | Method | 615 | Return up to `limit` measured feasible trials in selection order; the first equals `best()`. |
| `ParameterSearch._save` | Method | 620 | Publish a complete JSON progress receipt atomically. |

### 3.35. `autonomous/behavior_cloning/bc_model.py`

**Source:** [autonomous/behavior_cloning/bc_model.py](../autonomous/behavior_cloning/bc_model.py) · 453 lines · 22 functions

**Responsibility:** The BC input contract (38 stored policy inputs), the derived 53-value state/error feature frame, the two-head MLP and validated checkpoint IO.

**Functional flow**

Freeze physics and normalization units in the mission contract and rebuild a mission from a stored contract (`mission_from_contract`). `FeatureEncoder.pack()` validates and joins the 18-D observation, phase one-hot and public guidance into one stored row; `frame()` derives world-axis directions, standoff/abort/escape errors, the phase-selected target displacement with its braking shape, the planner goal's cruise tangent, velocity components, the boresight tilt error with remaining angle and rate cap, inertia-weighted attitude/rate/sightline terms and the gyroscopic torque. The teacher's force and torque laws are linear in these blocks. Nothing is kept between steps: no previous command, no history window. `BCNetwork` standardizes the frame with checkpointed training statistics and runs two ReLU heads of the searched sizes: the force head on the translation blocks (`FORCE_FEATURE_GROUPS`, 30 features) and the torque head on the rotation blocks (`TORQUE_FEATURE_GROUPS`, 31 features; phase one-hot in both), mirroring the teacher's laws so a rotation-only input change cannot move the force. `read_checkpoint` refuses any other checkpoint schema (`jwst-bc-mlp-v2`), feature schema or frame size.

`FeatureEncoder._validate_values()` owns the common value checks. Ordinary calls retain Python errors; native CUDA batches can validate the same invariants with a device assertion. Assertion failure requires a fresh worker and leaves earlier completed case receipts available for explicit recovery.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `feature_indices` | Function | 96 | Frame column indices of the named feature groups, in frame order. |
| `mission_contract` | Function | 115 | Freeze physics, action scaling and observation units; omit reward weights and episode duration. |
| `contract_hash` | Function | 131 | Hash a JSON-compatible contract deterministically, including nested inertia and axis definitions. |
| `mission_from_contract` | Function | 138 | Rebuild the mission constants the feature frame needs from a stored contract. |
| `FeatureEncoder.__init__` | Method | 162 | Bind the mission constants used for scaling; no per-episode state exists, so there is nothing to reset. |
| `FeatureEncoder.pack` | Method | 169 | Validate and join observation, phase and planner guidance into (N, INPUT_SIZE) rows. |
| `FeatureEncoder.unpack` | Method | 209 | Rebuild the controller inputs a stored row came from, so a teacher can be queried on that state. |
| `FeatureEncoder.frame` | Method | 221 | Derive the (N, FRAME_SIZE) feature frame; tensor-only so native GPU batches never synchronize. |
| `FeatureEncoder.encode` | Method | 288 | Validate the current inputs and return the frame the network consumes this control step. |
| `FeatureEncoder._body_axis` | Method | 294 | World-shaped batch of one body axis, used to rotate the fixed camera boresight. |
| `FeatureEncoder._perpendicular` | Method | 301 | Project world Z (or Y near the pole) perpendicular to forward; the teacher's singular-axis fallback. |
| `FeatureEncoder._inspection_tangent` | Method | 312 | Unit tangent of the planner's goal on the standoff sphere, with the teacher's parallel-goal fallback. |
| `FeatureEncoder._inertia_tensor` | Method | 327 | Body inertia tensor on the caller's device/dtype, cached; None for the isotropic Simple body. |
| `FeatureEncoder._inertia_product` | Method | 337 | J_world vector = R I_body R^T vector, the same rotate-multiply-rotate sequence as the teacher. |
| `FeatureEncoder._gyroscopic_torque` | Method | 346 | World-axis w x (I w) of the tensor body; zero for the isotropic body. |
| `FeatureEncoder._validate_values` | Method | 356 | Keep ordinary validation errors; native batches assert fatal invariants on their CUDA stream. |
| `BCNetwork.__init__` | Method | 378 | Construct both heads and the checkpointed training-only normalization buffers. |
| `BCNetwork._head` | Method | 393 |  |
| `BCNetwork.forward` | Method | 401 | Standardize with the training statistics, then return three force and three torque commands per sample. |
| `read_checkpoint` | Function | 408 | Read and validate one tensor-only checkpoint on CPU before configuring the flight environment. |
| `model_from_checkpoint` | Function | 437 | Construct one inference network from a validated payload and strictly check all tensor shapes. |
| `load_checkpoint` | Function | 449 | Load a checkpoint for standalone inference/test callers that do not need mission setup first. |


### 3.36. `autonomous/behavior_cloning/p2_dataset.py`

**Source:** [autonomous/behavior_cloning/p2_dataset.py](../autonomous/behavior_cloning/p2_dataset.py) · 278 lines · 11 functions

**Responsibility:** Save the policy inputs and clean teacher command of every control step as verified episode shards (v3); read earlier causal-window datasets by slicing their stored frames to the same inputs.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `merge_demonstration_batches` | Function | 33 | Join isolated native case recordings in requested order, preserving admission and shard hashes. |
| `DemonstrationWriter.__init__` | Method | 81 | Create a fresh dataset; existing files are never appended or overwritten accidentally. |
| `DemonstrationWriter.begin_episode` | Method | 104 | Start a new contiguous shard. |
| `DemonstrationWriter.before_action` | Method | 110 | Copy the policy inputs and the teacher's command before physics; commit after that step succeeds. |
| `DemonstrationWriter.after_step` | Method | 125 | Commit the pre-action pair after the corresponding physical step completes. |
| `DemonstrationWriter.append_encoded_block` | Method | 133 | Commit an owned CPU block packed on device, after every represented physics step succeeded. |
| `DemonstrationWriter.end_episode` | Method | 159 | Publish an episode shard and its qualification; incomplete/unsafe examples remain excluded by default. |
| `DemonstrationWriter.close` | Method | 192 | Preserve a partial shard after interruption and finalize the dataset status without deleting evidence. |
| `DemonstrationWriter._publish` | Method | 199 | Replace the manifest only after referenced episode files have been written. |
| `stored_input_layout` | Function | 204 | Return the shard array name, its row width and the columns holding the policy inputs for this manifest. |
| `load_demonstrations` | Function | 220 | Load only completed qualified shards; verify hashes, shapes, finite values and contiguous control steps. |
### 3.37. `autonomous/behavior_cloning/p3_train.py`

**Source:** [autonomous/behavior_cloning/p3_train.py](../autonomous/behavior_cloning/p3_train.py) · 513 lines · 18 functions

**Responsibility:** One-model training on frames derived from stored inputs plus expert-relabelled copies, with frozen data splits, GPU metrics, complete-epoch recovery, the feedback-sensitivity probes and reserved action evaluation.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `action_error_scale` | Function | 46 | Return each command component's training-split RMS, floored, as the error scale of the objective. |
| `phase_sampling_weights` | Function | 51 | Oversample rare phases by the inverse square root of their row count; inspection keeps most draws. |
| `split_episodes` | Function | 57 | Keep every episode sharing an initial-state seed in one split; never split neighboring control rows. |
| `PreparedTrainingData.__init__` | Method | 73 | Validate shards once, derive immutable feature frames from the stored inputs, freeze seed-disjoint splits and relabel a seeded sample of each learning split. |
| `PreparedTrainingData.rows` | Method | 125 | Concatenate one stored array (inputs, actions, phases, steps) over a split's recorded episodes only. |
| `PreparedTrainingData.tensors` | Method | 129 | Prepare split tensors lazily: recorded rows first, then the relabelled copies (train and validation); the test split holds recorded rows only and is materialized only for the final evaluation. |
| `PreparedTrainingData.device_data` | Method | 141 | Reuse one device cache per worker; test rows stay on CPU until final evaluation. |
| `train_candidate` | Function | 152 | Train or explicitly resume complete epochs; continuation starts a distinct experiment from parent weights. |
| `_train_candidate` | Function | 181 | Own one model lifecycle under the output writer lock; only complete validated epochs can be committed. |
| `_train_candidate.commit` | Function | 267 | Snapshot the current completed epoch before callbacks can prune, stop or fail. |
| `evaluate_actions` | Function | 381 | Measure unweighted per-component and per-phase errors on an entire held-out split. |
| `evaluate_actions.reduce` | Function | 409 |  |
| `_require_finite` | Function | 429 | Keep the per-batch failure guard without reading CUDA scalars back to Python on the success path. |
| `_training_progress` | Function | 438 | Publish human-readable progress separately from the authoritative recovery generation. |
| `validate_continuation` | Function | 447 | Verify a selected parent before submission and return the immutable identity used at worker startup. |
| `_load_continuation` | Function | 462 | Warm-start compatible parent weights; optimizer, sampler and epoch counters remain fresh. |
| `_read_continuation` | Function | 469 | Read and validate parent weights once, rejecting a concurrent edit to their file or committed index. |
| `evaluate_final_test` | Function | 497 | Evaluate the selected checkpoint once using its frozen seed split; never use this to rank candidates. |
### 3.38. `autonomous/controllers/bc_controller.py`

**Source:** [autonomous/controllers/bc_controller.py](../autonomous/controllers/bc_controller.py) · 60 lines · 3 functions

**Responsibility:** Learned BC inference for every mission phase using the shared stateless feature encoder.

**Functional flow**

Validate checkpoint physics against the fully assembled mission. Each step packs the current state/guidance, derives the feature frame and evaluates the MLP; nothing is carried to the next step, so `reset()` only clears the optional inference snapshot. The same six bounded world-frame commands as Scripted are returned.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `BCFlightController.__init__` | Method | 20 | Check dynamics/units before any inference and prepare the same encoder used for demonstrations. |
| `BCFlightController.reset` | Method | 38 | The policy keeps no state between steps; only the optional inference snapshot is cleared. |
| `BCFlightController.act` | Method | 43 | Predict six normalized world-axis commands from the current state and public mission guidance. |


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

**Source:** [interface/dashboard/dashboard_policy/dashboard_bc.py](../interface/dashboard/dashboard_policy/dashboard_bc.py) · 13 lines · 0 functions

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

**Source:** [interface/cli_runtime.py](../interface/cli_runtime.py) · 658 lines · 14 functions

**Responsibility:** Resolve CLI settings, controls and saved-result operations through shared Dashboard configuration, task managers and readers; no physics or ML algorithms.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `build_parser` | Function | 38 | Reuse native flight options and add workflow/resource operations; omitted values stay omitted. |
| `execute_cli` | Function | 167 | Validate on the execution host, then submit through the same managers used by the browser. |
| `default_cli_output_root` | Function | 294 | Use the same result root and explicit environment overrides as the Dashboard. |
| `flight_config` | Function | 299 | Apply explicit CLI values to a saved/default flight, then reuse the native validation/formulas. |
| `learning_body` | Function | 371 | Map stage options to the browser's request contract; reject flight options instead of ignoring them. |
| `_learning_flight_config` | Function | 432 | Show inherited mission settings without loading datasets or deserializing a model. |
| `_authored_study` | Function | 460 | Load frozen settings and plan resources for an authored or resumed stage-1 study. |
| `_result_operation` | Function | 488 | Expose Dashboard result/lifecycle operations through the same managers, with no new task fallback. |
| `_result_scene` | Function | 563 | Infer the sole recorded scene; leave explicit scene validation to the existing result reader. |
| `_print_artifact` | Function | 573 | Export only a manager-approved artifact, with bounded base64 chunks inside one SSH-safe JSON object. |
| `_learning_history` | Function | 596 | Read bounded durable timing records without creating a manager/output directory for dry-run. |
| `_print_learning_allocation` | Function | 605 | Explain effective shared plans on stderr while preserving machine-readable stdout JSON. |
| `_watch` | Function | 626 | Print changed measured progress only; never invent percentages or stop a job on Ctrl+C. |
| `_print` | Function | 656 | Emit inspectable JSON for people and AI CLI clients. |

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

**Source:** [interface/learning_tasks.py](../interface/learning_tasks.py) · 516 lines · 23 functions

**Responsibility:** Own registered learning history, account/path checks and job submission, cancellation and lifecycle state.

Request preparation stays in `learning_requests.py`; saved artifact/progress readers live in
[learning_results.py](../interface/learning_results.py). `get()` resolves the owned task and its status
before attaching display results. `has_active_job()` uses lifecycle receipts only, so it does not load
old training curves or flight comparisons while deciding whether a new job may start.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `assessment_allocations` | Function | 29 | Expose balanced per-policy counts from the worker's shared scenario-count contract. |
| `scenario_episode_previews` | Function | 34 | Publish every selectable scenario set so browser ranges use the same rules as submissions. |
| `learning_history_roots` | Function | 41 | List this account's default and explicitly registered roots without creating directories. |
| `LearningTasks.__init__` | Method | 51 | Share the API's ownership lock, root and scheduler rather than creating a second service. |
| `LearningTasks._root_key` | Method | 67 | Namespace result IDs by registered root, including rare cross-root ID collisions. |
| `LearningTasks._history_records` | Method | 71 | Read managed records only from registered roots and this account's owned request files. |
| `LearningTasks._display_reference` | Method | 79 | Cache display-only artifact hashes by file metadata; submission always verifies afresh. |
| `LearningTasks.overview` | Method | 99 | Return actual job history and registered results; no synthetic progress or metrics. |
| `LearningTasks.status_history` | Method | 193 | Read owned task states and timing receipts; malformed records block unsafe new submissions. |
| `LearningTasks.has_active_job` | Method | 208 | Check lifecycle state without assembling historical models, curves or native flight summaries. |
| `LearningTasks.register` | Method | 212 | Register an existing teacher/dataset/model without copying data or loading a model in the API. |
| `LearningTasks.start` | Method | 221 | Freeze inputs and submit one managed task; prepare each GPU workload before execution. |
| `LearningTasks._submit` | Method | 255 | Submit a prepared owned request; fresh runs and explicit recovery share one scheduler path. |
| `LearningTasks.status` | Method | 294 | Read lifecycle receipts and Slurm state without loading model summaries or flight result trees. |
| `LearningTasks.resume` | Method | 353 | Resume an owned stopped workflow with its frozen scientific settings and a new execution attempt. |
| `LearningTasks._prepare_resume_attempt` | Method | 371 | Archive execution evidence and freeze one attempt while holding the workflow writer lock. |
| `LearningTasks.recovery` | Method | 400 | Return the shared recovery decision used by task selection, CLI inspection and Resume. |
| `LearningTasks._recovery` | Method | 405 | Separate cheap history metadata from explicit verification without weakening worker identity checks. |
| `LearningTasks.get` | Method | 451 | Combine owned lifecycle state with recorded results for Dashboard and CLI inspection. |
| `LearningTasks.cancel` | Method | 460 | Cancel this owned allocation; already completed artifacts remain reusable. |
| `LearningTasks.log_tail` | Method | 477 | Include the current stage's actual error, with a bounded coordinator/worker log tail. |
| `LearningTasks.playback` | Method | 490 | Start the chosen BC model in the existing live flight lifecycle, separate from paired assessment. |
| `LearningTasks._folder` | Method | 503 | Resolve only current or explicitly registered history roots, never caller-supplied paths. |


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
`validate_settings()` writes tuning-v8 settings for all 14 registered controls, including inspection speed.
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
The same units appear in BC results. New teacher settings use tuning-v8 and browser storage v11.

### 3.47. `autonomous/behavior_cloning/p2_collect_demonstrations.py`

**Source:** [autonomous/behavior_cloning/p2_collect_demonstrations.py](../autonomous/behavior_cloning/p2_collect_demonstrations.py) · 338 lines · 7 functions

**Responsibility:** Plan and collect balanced teacher demonstrations with actual maneuver compensation, replacing only unsafe or incomplete flights.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `RecoveryPerturbation.__init__` | Method | 35 | See the enclosing lifecycle contract. |
| `RecoveryPerturbation.apply` | Method | 49 | Return the actual normalized command; original teacher labels remain untouched. |
| `RecoveryPerturbation.after_step` | Method | 96 | Count only commands whose physics step succeeded, including interrupted burst lengths. |
| `RecoveryPerturbation.summary` | Method | 113 | Report planned mode separately from actual perturbations, including zero-burst episodes. |
| `collect_demonstrations` | Function | 121 | Balance validated families using actual maneuver compensation; replace only unsafe or incomplete examples. |
| `demonstration_scenarios` | Function | 265 | Freeze varied cycle counts/order and base-clock trigger points; actual flights supply extra steps. |
| `assess_demonstration` | Function | 298 | Admit safe, complete demonstrations without requiring high coverage. |

### 3.48. `autonomous/behavior_cloning/p5_validate_flight.py`

**Source:** [autonomous/behavior_cloning/p5_validate_flight.py](../autonomous/behavior_cloning/p5_validate_flight.py) · 324 lines · 4 functions

**Responsibility:** Stage 5 paired flight selection, independent final assessment and DAgger before/after evidence.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `validate_model` | Function | 26 | Freeze development selection before final tests; resume committed work without selecting again. |
| `assess_model` | Function | 133 | Compare one BC policy and its teacher on identical initial states and maneuver schedules. |
| `maneuver_outcomes` | Function | 264 | Summarize complete requested cycles without changing recorded constraints or flight qualification. |
| `comparison_curve` | Function | 314 | Keep a bounded first-episode display trace; CSV remains the source for full-resolution results. |

### 3.49. `autonomous/behavior_cloning/workflow.py`

**Source:** [autonomous/behavior_cloning/workflow.py](../autonomous/behavior_cloning/workflow.py) · 385 lines · 6 functions

**Responsibility:** Dispatch BC stages under one writer, verify committed outputs, and describe actual backend work for resource planning.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `artifact_reference` | Function | 35 | Read a user's selected published result and pin its small metadata files by hash. |
| `verify_reference` | Function | 70 | Reject edited metadata after submission; dataset shards and weights are checked by their own loaders. |
| `describe_learning_workload` | Function | 78 | Describe stage work and its independent lanes without moving scheduling into the learning core. |
| `completed_stage` | Function | 243 | Verify a managed stage handoff before allocating a GPU merely to rediscover its completion. |
| `run_workflow` | Function | 257 | Execute requested stages in order; advance only after a reusable result passes its own checks. |
| `_run_workflow` | Function | 263 | Run under exclusive ownership; each completed stage is a verified durable handoff. |

### 3.50. `autonomous/behavior_cloning/automl_settings.py`

**Source:** [autonomous/behavior_cloning/automl_settings.py](../autonomous/behavior_cloning/automl_settings.py) · 103 lines · 4 functions

**Responsibility:** Define BC training choices and the shared TPE sampling helpers for the two AutoML stages.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `initial_exploration_sets` | Function | 30 | Allocate initial exploration from the total budget; users only choose the total set count. |
| `training_space` | Function | 37 | Validate quantized/categorical BC choices; data splits and evaluation gates stay fixed. |
| `suggest_parameters` | Function | 75 | Sample continuous, quantized or categorical choices with optional scene-specific resolution; return native units. |
| `require_optuna` | Function | 94 | Load the optional search dependency only in an experiment worker, never during API startup. |

### 3.51. `interface/task_storage.py`

**Source:** [interface/task_storage.py](../interface/task_storage.py) · 326 lines · 20 functions

**Responsibility:** Shared minute task IDs, classified CLI output folders and safe historical lookup.

**Reading order:** Naming contracts → root/layout → task creation and lookup → record discovery → path checks.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `default_output_root` | Function | 26 | Share one personal output root; honor explicit legacy overrides without moving their contents. |
| `exclusive_file` | Function | 38 | Hold a nonblocking POSIX lock throughout a shared submission, model export or API service lifetime. |
| `TaskStorage.__init__` | Method | 56 | Resolve a root without creating it, so CLI previews and history reads remain read-only. |
| `TaskStorage.learning_root` | Method | 65 | Return the destination for new learning tasks and their artifact registry. |
| `TaskStorage.model_root` | Method | 70 | Return the separate directory for complete reusable BC model bundles. |
| `TaskStorage.profile_root` | Method | 75 | Keep resource measurements separate from flights and learning artifacts. |
| `TaskStorage.history_roots` | Method | 80 | Read former default locations only for the corresponding personal default output root. |
| `TaskStorage.capture_root` | Method | 93 | Resolve a Scripted flight's shared capture directory without creating empty image folders. |
| `TaskStorage.handoff_root` | Method | 99 | Keep passive U2 records beside captures, independent of image cadence or retention. |
| `TaskStorage.handoff_packages` | Method | 108 | Present existing delivery manifests without reading flight streams or following linked directories. |
| `TaskStorage._scripted_group2_root` | Method | 140 | Validate one managed Scripted identity before resolving its cross-team result directory. |
| `TaskStorage.history_boundary` | Method | 147 | Return the allowed current or historical root containing an unlinked managed path. |
| `TaskStorage.models` | Method | 157 | Discover complete published bundles only; training checkpoints remain inside learning tasks. |
| `TaskStorage.publish_model` | Method | 165 | Export one immutable model bundle with provenance; never replace an earlier stage's model. |
| `TaskStorage.record_model_validation` | Method | 215 | Register backend-specific receipts; compatibility checks never replace main qualification. |
| `TaskStorage.create` | Method | 244 | Reserve a minute-stamped directory atomically; retry numeric suffixes on collisions. |
| `TaskStorage.directory` | Method | 259 | Resolve new or legacy IDs, rejecting ambiguous copies, links and paths outside the root. |
| `TaskStorage.records` | Method | 287 | Find only managed records at known depths; never scan datasets or checkpoint subtrees. |
| `TaskStorage.artifact_registries` | Method | 309 | Include existing Dashboard and CLI learning registries without relocating artifact paths. |
| `TaskStorage._checked` | Method | 314 | Reject symlink/junction traversal in every managed path component beneath this root. |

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

**Source:** [gpu/gpu_plan.py](../gpu/gpu_plan.py) · 500 lines · 13 functions

**Responsibility:** Measure bounded real workloads, reuse fresh evidence, and validate plans with the site's checker.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `source_fingerprint` | Function | 32 | Hash the complete application for API reuse; GPU profiles use a separate workload fingerprint. |
| `workload_source_fingerprint` | Function | 49 | Hash execution sources/assets only; ignore Dashboard presentation and unrelated learning stages. |
| `_runtime_asset_identity` | Function | 108 | Pin measured scene dependencies without invalidating numerical profiles for capture/model updates. |
| `workload_identity` | Function | 134 | Bind reusable measurements to code, runtime, account policy and a complete workload description. |
| `official_plan_comment` | Function | 160 | Validate workload agreement and delegate authoritative acceptance to jwst-gpu-plan. |
| `select_plan` | Function | 189 | Select actual measured concurrency under the requested budget; never inflate slices or measurements. |
| `prepare_plan` | Function | 246 | Reuse matching fresh evidence or schedule a bounded interactive profile, then check the derived plan. |
| `load_fresh_profile` | Function | 294 | Reject missing, expired, mismatched or altered evidence without refreshing its measurement time. |
| `measure_workload` | Function | 311 | Measure process VRAM and device utilization while executing real, isolated production-code samples. |
| `_process_children` | Function | 352 | Find descendants of this measurement worker without treating other users' GPU processes as ours. |
| `_gpu_sample` | Function | 369 | Read only the allocated GPU; keep device utilization separate from per-process memory. |
| `_resident_memory_mib` | Function | 391 | Conservatively sum this worker's process RSS, retaining shared pages in each process's footprint. |
| `measure_point` | Function | 404 | Run one real sample per worker concurrently, retaining raw samples and normalized unit durations. |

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
adapter resets and commits the recovery state; `DemonstrationWriter.before_action()` separates the clean
label from executed action history. Saved metadata contains actual perturbation counts and durations.
`LearningTasks` reads registered, account-owned Dashboard/CLI history roots with distinct root/task keys;
`bc_workbench.js` selects and restores a separate record for each stage, including failed development
comparisons. Reading history does not launch flights. The optional DAgger stage is described below.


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

**Source:** [interface/learning_requests.py](../interface/learning_requests.py) · 341 lines · 7 functions

**Responsibility:** Shared BC settings validation, artifact selection and allocation time planning for Dashboard and CLI. No job submission or presentation logic.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `validate_learning_settings` | Function | 47 | Bound user-editable workflow options before creating a job or invoking native code. |
| `learning_base_config` | Function | 109 | Resolve the same scene defaults used by the worker without loading Torch, Optuna or Isaac. |
| `plan_learning_episodes` | Function | 116 | Resolve scheduled allocations from the artifact entering the pipeline, then its generated successors. |
| `_scenario_names` | Function | 144 | Read unique known families from recorded scenario names, retaining the shared display order. |
| `_learning_lineage` | Function | 152 | Select the entering artifact; irrelevant pickers cannot override a future generated teacher/model. |
| `estimate_learning_time` | Function | 163 | Plan one allocation from bounded work, input metadata and completed same-resource stage timings. |
| `prepare_learning_request` | Function | 271 | Resolve a browser or CLI request once, including artifact identity and automatic time budgeting. |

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

**Source:** [interface/flight_control.py](../interface/flight_control.py) · 389 lines · 18 functions

**Responsibility:** Shared durable flight commands for CLI, Dashboard and native Isaac controls; no simulation imports.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `FlightControl.__init__` | Method | 74 | Bind the command file and install cooperative stop handlers on the main thread. |
| `FlightControl.request` | Method | 98 | Publish lifecycle state or a one-shot maneuver bound to the current episode and retreat. |
| `FlightControl.request_photo` | Method | 146 | Reserve one photo request across Dashboard, CLI and Isaac without queuing repeated clicks. |
| `FlightControl.publish_capture` | Method | 164 | Expose photo readiness and saved results without changing flight control or automatic cadence. |
| `FlightControl.consume_photo_request` | Method | 173 | Accept the reserved request once at a physical step boundary, rejecting stale episode requests. |
| `FlightControl.finish_photo` | Method | 188 | Keep the last successful photo identity and release the one-shot reservation after completion. |
| `FlightControl.request_operator` | Method | 200 | Queue a discrete request or replace a short-lived input, bound to one live manual session. |
| `FlightControl.operator_requests` | Method | 224 | Consume discrete commands once and poll held input without producing a heartbeat file history. |
| `FlightControl.publish_operator` | Method | 251 | Publish the worker's authoritative controls state for the native panel and external CLI. |
| `FlightControl.acknowledge_operator` | Method | 258 | Retain command outcomes; continuous input is represented by commanded actions in telemetry. |
| `FlightControl.consume_flight_request` | Method | 265 | Read a maneuver once; rejected or superseded requests are never retried after phase changes. |
| `FlightControl.command` | Method | 273 | Read the latest command; a process signal overrides it with an irreversible stop. |
| `FlightControl.checkpoint` | Method | 290 | Block at a paused step, service display updates and return whether flight may continue. |
| `FlightControl.close` | Method | 316 | Restore every process signal handler replaced by this control instance. |
| `FlightControl._request_stop_from_signal` | Method | 331 | Latch a stop request; saving and shutdown occur later at the worker's control boundary. |
| `parse_command_parameters` | Function | 338 | Decode live CLI values once; KEY=VALUE flags avoid nested JSON quoting in Windows PowerShell. |
| `validate_operator_parameters` | Function | 360 | Validate CPU-side units and finite limits before a request reaches the physical controller. |

### `interface/isaac/isaac_flight_controls.py`

**Source:** [interface/isaac/isaac_flight_controls.py](../interface/isaac/isaac_flight_controls.py) · 472 lines · 25 functions

**Responsibility:** Compact native Isaac flight panel; buttons send the same durable commands as the CLI.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `IsaacFlightControls.__init__` | Method | 13 | Build the native panel and bind its fields to shared flight configuration and worker state. |
| `IsaacFlightControls._config_group` | Method | 99 | Keep common configuration in a compact group; actual validation remains in run_config. |
| `IsaacFlightControls._change_scene` | Method | 114 | Apply the chosen scene actuator/gain/speed bounds together and refresh native draft fields. |
| `IsaacFlightControls._config_fields` | Method | 129 | Bind native widgets to a draft only; a running flight's validated configuration never changes. |
| `IsaacFlightControls._set_config` | Method | 163 | Update the draft on current scene grids; limit edits clamp inherited speed commands while preserving lower saved values. |
| `IsaacFlightControls._reload_fields` | Method | 189 | Reflect scene-dependent draft values without firing a second round of edits. |
| `IsaacFlightControls._direction_row` | Method | 204 | Create direction buttons; translation stays selected, while rotation follows a press/release gesture. |
| `IsaacFlightControls._rate` | Method | 225 | Build a bounded rate control whose real upper limit is supplied by the worker. |
| `IsaacFlightControls._send` | Method | 235 | Publish a request and expose rejection without hiding failures in a frame callback. |
| `IsaacFlightControls._press` | Method | 257 | Select translation or begin held rotation, then send the combined motion request. |
| `IsaacFlightControls._send_motion` | Method | 272 | Send translation and held rotation together with a short input lease; rejection clears the local request. |
| `IsaacFlightControls._release_turn` | Method | 281 | Release rotation without clearing selected translation. |
| `IsaacFlightControls._release` | Method | 288 | Clear both motion requests and optionally send a zero command. |
| `IsaacFlightControls._motion_text` | Method | 297 | Describe worker-confirmed translation or rotation, rather than an unacknowledged local request. |
| `IsaacFlightControls._toggle_light` | Method | 310 | Toggle the selected light group using its worker-reported brightness. |
| `IsaacFlightControls._light_changed` | Method | 314 | Send an edited brightness without echoing values received during a panel refresh. |
| `IsaacFlightControls._hover_command` | Method | 318 | Choose Hover or Continue inspection from the worker phase. |
| `IsaacFlightControls._abort_command` | Method | 322 | Choose Abort or Return to inspect from the worker phase. |
| `IsaacFlightControls._start_or_toggle_pause` | Method | 326 | Start an idle session with its draft configuration, or pause/resume the active flight. |
| `IsaacFlightControls._on_frame` | Method | 333 | Read authoritative worker state and refresh input leases, flight controls, session controls and capture status. |
| `IsaacFlightControls._update_motion_lease` | Method | 348 | Handle command acknowledgements and renew input only while the panel is focused and the worker permits it. |
| `IsaacFlightControls._refresh_flight_controls` | Method | 378 | Display confirmed motion, step counters and currently available flight maneuvers. |
| `IsaacFlightControls._refresh_session_controls` | Method | 419 | Update Start/Pause/Resume, Stop/Close and next-flight settings from session state. |
| `IsaacFlightControls._refresh_capture_and_settings` | Method | 439 | Show photo progress and synchronize speed and lighting controls from the worker. |
| `IsaacFlightControls.close` | Method | 463 | Revoke input, release frame callbacks and destroy the window before closing the simulator. |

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

**Source:** [interface/runtime_assets.py](../interface/runtime_assets.py) · 141 lines

**Responsibility:** Resolve the complete retained runtime snapshot and reject missing, altered or escaped
files. `runtime_assets.json` owns deployment identity; the old Group 1 lock remains the BC physical baseline.
Each manifest record preserves both its original source/hash and the actual copied-file hash. Relocated
USD/config references can change copied bytes without changing the original vehicle/content contract.

| Function | Line | Purpose |
| --- | ---: | --- |
| `runtime_asset_path` | 22 | Return a named snapshot path without requiring workstation files on a local UI/test host. |
| `runtime_asset_record` | 30 | Return provenance for one listed snapshot file, using its absolute or snapshot-relative path. |
| `runtime_assets_metadata` | 45 | Identify actual runtime storage separately from historical model/physics provenance. |
| `verify_runtime_assets` | 52 | Reject missing, modified, escaped or incomplete copies before importing/composing a component. |
| `canonical_group2_factory_root` | 79 | Migrate only known legacy defaults; explicit custom Factory directories keep their meaning. |
| `_read_manifest` | 87 | Read deployment metadata lazily, validating paths before callers can import any snapshot code. |
| `_contained_path` | 121 | Reject lexical escapes and symlinks targeting anything outside this snapshot. |
| `_validate_relative_path` | 130 | Require canonical portable inventory paths without performing repeated filesystem lookups. |
| `_is_digest` | 139 | Accept only complete hexadecimal SHA-256 values in the committed inventory. |

### `interface/group1/asset_baseline.py`

**Source:** [interface/group1/asset_baseline.py](../interface/group1/asset_baseline.py) · 87 lines · 4 functions

**Responsibility:** Resolve copied deployment assets while retaining the original vehicle/content identity for models and datasets.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `asset_path` | Function | 17 | Return a named, fixed runtime dependency; no source assets are downloaded or updated here. |
| `baseline_metadata` | Function | 22 | Retain the original baseline/root/hash in flight, teacher, dataset and model provenance. |
| `verify_assets` | Function | 27 | Check every runtime layer/texture and frozen raw dependency before native scene composition. |
| `bind_scene_assets` | Function | 50 | Resolve authored locked references in memory, leaving source USD files and published assets untouched. |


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

**Source:** [interface/isaac/native_flight_runner.py](../interface/isaac/native_flight_runner.py) · 380 lines · 13 functions

**Responsibility:** Run isolated native BC sampling/assessment processes and clean up owned children on cancellation or failure.

`run_bc_workflow.main()` binds the managed handoff root and learning-task directory through its runner
factory. BC child directories map to the same relative stage/trial/round/case path under
`group2/u2_handoff/bc/<learning-id>/`. `_run_serial()` labels validation, candidate selection and DAgger
sampling, and disables handoffs for its internal Scripted teachers. Numerical training epochs do not
call this runner. A standalone runner keeps its package inside the explicit trial directory.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `NativeFlightRunner.__init__` | Method | 32 | Keep the native interpreter/arguments separate from the CPU optimizer environment. |
| `NativeFlightRunner.native_runtime_identity` | Method | 49 | Pin the actual native interpreter/packages once, without importing Isaac or acquiring a GPU. |
| `NativeFlightRunner.run` | Method | 68 | Run independent cases with measured concurrency, isolated processes and stable output order. |
| `NativeFlightRunner.run.run_case` | Function | 93 | Give each native case a separate output and optional demonstration destination. |
| `NativeFlightRunner._run_checkpointed` | Method | 126 | Attach case receipts to the original process grouping and shared environment reset lifecycle. |
| `NativeFlightRunner._run_checkpointed.run_group` | Function | 168 | Use the ordinary launcher; each completed episode is frozen without rebuilding its stage. |
| `NativeFlightRunner._run_checkpointed.run_group.commit_finished_cases` | Function | 189 | See the enclosing lifecycle contract. |
| `NativeFlightRunner._commit_case_attempt` | Method | 229 | Adopt a physically complete matching attempt, including the child-complete/receipt-write crash gap. |
| `NativeFlightRunner._run_serial` | Method | 252 | Run real PhysX through run_autonomous; a crash/missing receipt is an infrastructure failure. |
| `NativeFlightRunner._prepare_serial_command` | Method | 266 | Write one existing native flight's inputs; application reuse does not alter its parsed arguments. |
| `NativeFlightRunner._read_assessment` | Method | 305 | Verify the existing native receipt before either scalar or application-reuse callers score it. |
| `NativeFlightRunner._execute_native` | Method | 319 | Bound startup separately from flight time and stop owned children on interruption or failure. |
| `NativeFlightRunner._stop_native_workers` | Method | 367 | Prevent later cases from starting and close this runner's active native processes only. |


### 3.61. `interface/isaac/isaac_learning.py`

**Source:** [interface/isaac/isaac_learning.py](../interface/isaac/isaac_learning.py) · 197 lines · 12 functions

**Responsibility:** Connect the core BC experiment scheduler, teacher labels, demonstrations and assessments to simulator callbacks.

During DAgger, `record_action()` already queries the Scripted teacher at the BC-visited state. If the
handoff requests labels, it copies that existing result into `handoff_teacher_action`. The passive export
writes this to a separate restricted `teacher_labels.jsonl`; the executed action and BC history remain
the learner's. Enabling the export never adds a second teacher call or puts its labels into BC inputs.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `prepare_learning_arguments` | Function | 18 | Validate a flight experiment or recording request before the caller starts Isaac. |
| `FlightLearningHooks.__init__` | Method | 55 |  |
| `FlightLearningHooks.start_recording` | Method | 70 | Create the optional writer after common recording is ready; the caller retains cleanup ownership. |
| `FlightLearningHooks.begin_episode` | Method | 102 | Reset only learning accumulators after the shared flight loop starts an episode. |
| `FlightLearningHooks.before_action` | Method | 115 | Honor a workflow/Slurm stop at a pre-physics boundary without dropping completed transitions. |
| `FlightLearningHooks.record_action` | Method | 124 | Store the policy inputs with the teacher's command; the executed (perturbed or BC) command stays in telemetry. |
| `FlightLearningHooks.transform_action` | Method | 140 | Delegate seeded teacher perturbations; the learner's DAgger action is never replaced. |
| `FlightLearningHooks.after_step` | Method | 144 | Assess completed physics and commit its demonstration at the existing post-step boundary. |
| `FlightLearningHooks.end_episode` | Method | 153 | Apply the core's qualification rules without changing safety termination or partial-data retention. |
| `FlightLearningHooks.write_assessment` | Method | 175 | Attach the same durable assessment report after the core loop finalizes its recorder. |
| `FlightLearningHooks.assessment_report` | Method | 183 | Build the authoritative assessment for the whole run or one finalized episode snapshot. |
| `FlightLearningHooks.close` | Method | 194 | Finalize any writer before the shared adapter releases controls and native resources. |


### 3.62. `autonomous/environment/orbital_dynamics.py`

**Source:** [autonomous/environment/orbital_dynamics.py](../autonomous/environment/orbital_dynamics.py) · 49 lines · 2 functions

**Responsibility:** Own engine-independent target-relative gravity and Solar force/torque calculations.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `differential_gravity` | Function | 7 | Return a(target + relative) - a(target), avoiding subtraction of near-equal accelerations. |
| `solar_radiation_wrench` | Function | 30 | Return inertial force (N) and COM torque (N m) for the existing projected-box SRP model. |


### 3.63. `interface/flight_session.py`

**Source:** [interface/flight_session.py](../interface/flight_session.py) · 163 lines · 9 functions

**Responsibility:** Exchange durable Start/Close requests and allocate per-flight results without importing the native simulator.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `session_directory` | Function | 23 | Resolve a session pointer written by the worker; never follow arbitrary external paths. |
| `read_session` | Function | 36 | Return authoritative session state alongside the immutable individual flight status. |
| `request_session` | Function | 45 | Reserve Start once across processes, or latch an irreversible session-close request. |
| `FlightSession.__init__` | Method | 75 | See the surrounding module contract. |
| `FlightSession.bind` | Method | 86 | Link a new flight to its original session without modifying an older flight's files. |
| `FlightSession.closing` | Method | 93 | Read the latched close request, independent of ordinary per-flight Stop. |
| `FlightSession.publish` | Method | 97 | Publish transitions immediately and a lightweight heartbeat at most once per second. |
| `FlightSession.next_config` | Method | 107 | Consume an exclusive Start only for the current idle revision, rejecting replayed requests. |
| `FlightSession.new_flight` | Method | 125 | Create a fresh managed result and inherit only this session's allocation and stream receipt. |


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
| `validate_native_package` | Function | 43 | Check package completeness, safe paths, hashes and each actual recorded episode. |
| `_validate_episode` | Function | 123 | Check identity, contiguous timing, state/action alignment, episode lifecycle and optional BC/teacher streams. |
| `consume_native` | Function | 264 | Build causal observation windows without reading restricted truth or future rows as inputs. |
| `_valid_bc_context` | Function | 323 | Check the recorded model-input/history dimensions without reconstructing history or invoking the MLP. |

Native v2 requires finite receipt time equal to acquisition/availability time on valid rows, with
`sensor_latency_modelled=false` in the manifest. Legacy native v1 keeps its old blank-receipt contract.
Neither format claims measured sensor/network latency. Passing the validator is not receiving-team acceptance.


### 3.66. `interface/group2/u2_validation.py`

**Source:** [interface/group2/u2_validation.py](../interface/group2/u2_validation.py) · 685 lines · 29 functions

**Responsibility:** Own shared stream columns, safe package lookup and validation dispatch for native packages, parallel collections and synthetic fixtures.

Synthetic validation stays in this file. `_validate_fixture()` checks prerequisites, then calls the
metadata/truth, observation, command and event/fault helpers in order. They share one `Report`; check
names, order, tolerances and malformed-data handling remain unchanged. Native validation still dispatches
to `u2_native_validation.py`, and the `generate` / `validate` / `consume` commands keep their behavior.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `build_contract` | Function | 142 | Describe every fixture file, column, unit, frame and timing rule in machine-readable form. |
| `Report` | Class | 212 | Collect (check_id, status, message) triples; status is PASS, FAIL or SKIP. |
| `safe_package_path` | Function | 260 | Keep declared files below the package, including after symlink resolution. |
| `validate_fixture` | Function | 293 | Validate one synthetic fixture; malformed input becomes a failed report rather than a traceback. |
| `_validate_fixture` | Function | 302 | Check synthetic streams in dependency order, stopping only at unsafe prerequisites. |
| `_same_time` | Function | 323 | Compare a recorded timestamp with its expected value using the contract tolerance in seconds. |
| `_validate_fixture_metadata_truth` | Function | 328 | Read exact-column streams and check identity, truth states and timing before dependent checks. |
| `_validate_fixture_observations` | Function | 384 | Check masks, causal input indices and scaling; return dropout rows and resolved scaling validity. |
| `_validate_fixture_commands` | Function | 447 | Check command causality, actuation delay and wrench scaling; stop if actions are not numeric. |
| `_validate_fixture_events` | Function | 493 | Match ordered phase/fault events to truth and the declared observation-dropout window. |
| `validate_package` | Function | 540 | Dispatch native packages or verify complete synthetic manifests and both fixture streams. |
| `_validate_collection` | Function | 603 | Validate finalized parallel-worker results without following nested collections. |
| `consume` | Function | 639 | Count causal masked windows only after validation; scoring labels never enter input windows. |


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

**Source:** [interface/learning_results.py](../interface/learning_results.py) · 485 lines · 11 functions

**Responsibility:** Read recorded BC results for Dashboard and CLI without submitting jobs or changing saved artifacts.

`read_learning_results()` adds stage receipts, candidate selection, collection progress and flight
activity to the task already checked by `LearningTasks`. Summary readers preserve the saved teacher/model
lineage and distinguish action-error selection from flight qualification. History-root ownership and
scheduler state stay in `learning_tasks.py`; this module never imports the task manager.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `read_learning_results` | Function | 19 | Attach recorded stage details to an owned task after its lifecycle state has been resolved. |
| `optimization_summary` | Function | 117 | Present frozen search receipts or a verified teacher's executable parameters, never live form edits. |
| `feedback_gate_summary` | Function | 158 | Reduce a stored feedback-sensitivity result to the status and failures the Dashboard and CLI show. |
| `relabelled_rows` | Function | 167 | Count the expert-relabelled copies a training report learned from, per split; None for older reports. |
| `training_summary` | Function | 176 | Present recorded model choices and search ranges, distinguishing action-error and flight selection. |
| `recovery_summary` | Function | 239 | Read owned checkpoint metadata; explicit verification uses the original checkpoint owners. |
| `artifact_episode_plans` | Function | 324 | Read saved dataset/model lineage once; absent legacy lineage cannot supply inferred scenarios. |
| `comparison_maneuver_outcomes` | Function | 337 | Enrich in-memory display episodes from recorded cases without rewriting comparison artifacts. |
| `flight_batch_progress` | Function | 349 | Read case-level native receipts without loading telemetry or treating a partial flight as complete. |
| `_checkpoint_case_paths` | Function | 384 | Resolve only an owned case's committed or latest attempt; retain legacy layout readers separately. |
| `learning_flight_activity` | Function | 426 | Locate the current known workflow batch and expose serial/parallel progress using existing receipts. |


### 3.69. `interface/isaac/bc_search_runner.py`

**Source:** [interface/isaac/bc_search_runner.py](../interface/isaac/bc_search_runner.py) · 277 lines · 8 functions

**Responsibility:** Execute Stage 1/2/4/5 compatible GPU batches with stable case identities, recovery receipts and bounded native capacity.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `measure_flight_batch` | Function | 29 | Measure stage 2/4/5 batches with representative plans shortened to `PROFILE_BASE_STEPS` (500) and no scheduled maneuvers, including encoded demonstration writes; scale to the full base budget. |
| `measure_search_batch` | Function | 68 | Exercise the stage 1 GPU scene capacity with the study's plans shortened the same way; scale the measured batch time to the full base budget. Plans at or below 500 steps keep the complete-plan profile. |
| `_profile_scenario` | Function | 102 | Shorten one base-budget plan to a fixed-length profile flight without scheduled maneuvers. |
| `_profile_scale` | Function | 112 | Scale a measured batch (longest row) to the full base budget; maneuver steps of an unshortened plan are not scaled. |
| `BatchSearchRunner.run` | Method | 125 | Use the same executor for Scripted collection/search and learned BC/DAgger playback. |
| `BatchSearchRunner.run_batch` | Method | 129 | Submit a bounded parameter/scenario product; completed case receipts are reusable after interruption. |
| `BatchSearchRunner._commit_completed_case` | Method | 231 | Adopt only a complete, matching native attempt; unsafe completed flights are still valid results. |
| `validate_batch_capabilities` | Function | 258 | Refuse unsupported combinations before Isaac starts, without silently disabling requested features. |

### 3.70. `interface/isaac/isaac_bc_search.py`

**Source:** [interface/isaac/isaac_bc_search.py](../interface/isaac/isaac_bc_search.py) · 253 lines · 8 functions

**Responsibility:** Assemble the existing native scene, contacts and policy for BC search, collection, DAgger and validation batches.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_create_environment` | Function | 15 | Reuse scene/rigid-body assembly; add native monitors to every clone before PhysX initializes. |
| `_create_environment.SearchPhysicsEnvironment._create_task` | Method | 22 | See the enclosing lifecycle contract. |
| `_create_environment.SearchPhysicsEnvironment._setup_scene` | Method | 43 | Install each cloned body's contact report before solver initialization. |
| `_create_environment.SearchPhysicsEnvironment.close` | Method | 56 | Release extra subscriptions before closing the shared scene. |
| `run_batch` | Function | 77 | Assemble native resources, then delegate device-side flight execution to the BC core. |
| `run_batch.physics_step` | Function | 146 | Apply the whole device batch; CPU callbacks report contacts but do not compute flight state. |
| `main` | Function | 184 | Start one headless Isaac application for compatible BC cases, validating capabilities before startup. |
| `main.request_stop` | Function | 234 | Only set a flag in the signal handler; tensor flush and writer cleanup occur in the loop. |

### 3.71. `autonomous/environment/surface_survey.py`

**Source:** [autonomous/environment/surface_survey.py](../autonomous/environment/surface_survey.py) · 364 lines · 15 functions

**Responsibility:** Geometric regional coverage and optical visibility, independent of USD and the renderer.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `TriangleVisibility.__init__` | Method | 32 | See the enclosing lifecycle contract. |
| `TriangleVisibility.__init__.build` | Function | 41 | See the enclosing lifecycle contract. |
| `TriangleVisibility.clear` | Method | 57 | Return one unobstructed-segment flag per origin/target pair, using two-sided occluders. |
| `SurveyGeometry.from_triangles` | Method | 120 | Area-stratify current labelled triangles; sample each configured region independently with triangle/barycentric provenance. |
| `SurfaceSurvey.__init__` | Method | 170 | See the enclosing lifecycle contract. |
| `SurfaceSurvey.reset` | Method | 195 | Clear only selected episodes; scene sampling and the static visibility tree are shared. |
| `SurfaceSurvey.fractions` | Method | 202 | Return cumulative area estimates (N, regions); hidden surfaces are not removed from the denominator. |
| `SurfaceSurvey.observe` | Method | 208 | Count inspection/hover views inside the optical frustum at at most 2 cm per physical sensor pixel. |
| `TensorSurfaceSurvey.__init__` | Method | 285 | See the enclosing lifecycle contract. |
| `TensorSurfaceSurvey.fractions` | Method | 302 | Use the same full-area denominator for every environment and region. |
| `TensorSurfaceSurvey.observe` | Method | 306 | Evaluate the same optical thresholds and BVH endpoints for the complete active batch. |

### 3.72. `autonomous/environment/surface_visibility_gpu.py`

**Source:** [autonomous/environment/surface_visibility_gpu.py](../autonomous/environment/surface_visibility_gpu.py) · 108 lines · 3 functions

**Responsibility:** GPU BC traversal of the shared float64 visibility BVH; geometry and occlusion rules remain shared.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_clear_segments` | Function | 13 | Internal implementation. |
| `TensorTriangleVisibility.__init__` | Method | 70 | Internal implementation. |
| `TensorTriangleVisibility.clear` | Method | 99 | Return (N, P) flags for N origins and P fixed targets on the current Torch stream. |

### 3.73. `autonomous/behavior_cloning/batch_flight.py`

**Source:** [autonomous/behavior_cloning/batch_flight.py](../autonomous/behavior_cloning/batch_flight.py) · 140 lines · 2 functions

**Responsibility:** Tensor flight execution and bounded telemetry/learning buffers for Stage 1/2/4/5, independent of Isaac scene assembly.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `run_batch_flights` | Function | 22 | Execute one independently seeded episode per row; never reset a finished physical body. `end_on_completion` rows end on the first step their host assessment reports the whole task complete (rows are then flushed every step). |
| `run_batch_flights.flush` | Function | 45 | Bulk transfer numeric fields, then feed unchanged CPU recorders and assessment accumulators. |

### 3.74. `autonomous/behavior_cloning/workflow_checkpoint.py`

**Source:** [autonomous/behavior_cloning/workflow_checkpoint.py](../autonomous/behavior_cloning/workflow_checkpoint.py) · 244 lines · 21 functions

**Responsibility:** CPU-only scientific plans, source/runtime identity, single-writer locks and committed stage/case receipts.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `fingerprint` | Function | 21 | Hash a JSON contract independently of dictionary insertion order. |
| `file_hash` | Function | 27 | Hash large shards incrementally instead of holding another copy in memory. |
| `case_identifier` | Function | 36 | Name one case by its frozen plan position and complete scientific inputs, never a device slot. |
| `source_fingerprint` | Function | 42 | Pin the BC implementation, shared flight rules and native bridge used by this worker. |
| `scientific_options` | Function | 56 | Exclude only execution controls; seeds, data, policies and backend remain frozen. |
| `runtime_identity` | Function | 65 | Pin discoverable numerical/runtime versions without importing GPU libraries in the coordinator. |
| `stop_requested` | Function | 77 | Read cooperative cancellation outside signal handlers and notify spawned workers via a file. |
| `raise_if_stopping` | Function | 86 | Stop at a committed stage/round boundary; checkpoints remain available for explicit resume. |
| `artifact_hashes` | Function | 92 | Record exact files under supplied outputs; never hash a receipt's own checkpoint directory. |
| `verify_hashes` | Function | 104 | Reject missing or edited committed artifacts instead of trusting a stale completion flag. |
| `run_lock` | Function | 113 | Hold an OS lock for one workflow writer; process death releases it without stale-lock recovery. |
| `StageCheckpoint.__init__` | Method | 146 | Freeze a new stage contract or verify that explicit recovery targets the identical plan. |
| `StageCheckpoint.open_saved` | Method | 165 | Inspect an existing plan without creating it or comparing a CPU API's runtime to its GPU worker. |
| `StageCheckpoint.load` | Method | 186 | Read a verified commit, or return None if publication never completed. |
| `StageCheckpoint.commit` | Method | 197 | Publish a result after all referenced output files exist and can be hashed. |
| `StageCheckpoint._validate_name` | Method | 205 | Keep named receipt paths inside their stage checkpoint directory. |
| `CaseCheckpoint.__init__` | Method | 215 | Bind the original case order to stable IDs and the common stage commit protocol. |
| `CaseCheckpoint.pending` | Method | 221 | Return unfinished original positions, preserving deterministic aggregate ordering. |
| `CaseCheckpoint.load` | Method | 225 | Verify the committed result for one original case position. |
| `CaseCheckpoint.commit` | Method | 229 | Publish one completed case under its stable identity after hashing its artifacts. |
| `CaseCheckpoint.attempt_directory` | Method | 233 | Allocate a fresh attempt; keep crash leftovers separate from committed scientific results. |

### 3.75. `autonomous/behavior_cloning/training_checkpoint.py`

**Source:** [autonomous/behavior_cloning/training_checkpoint.py](../autonomous/behavior_cloning/training_checkpoint.py) · 315 lines · 15 functions

**Responsibility:** Durable initialization provenance, complete epoch generations, optimizer/RNG recovery and cooperative worker signals.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `training_stop_requested` | Function | 36 | Read the shared cooperative stop request; signal handlers themselves need not perform file I/O. |
| `training_signal_handlers` | Function | 44 | Convert worker stop signals into a cooperative request, restoring the caller's handlers on return. |
| `training_signal_handlers.request_stop` | Function | 49 | Set only process-local state; the normal training loop performs durable writes. |
| `training_identity` | Function | 66 | Bind recovery to verified data, fixed splits, numerical settings and the code that consumes them. |
| `training_initialization` | Function | 96 | Freeze initialization provenance before epoch zero; never infer it from an uncommitted generation. |
| `require_initial_epoch_replay` | Function | 115 | Allow only an interrupted first epoch-zero publication; missing committed history remains an error. |
| `capture_random_state` | Function | 127 | Serialize Python, NumPy, Torch and the separate CPU sampling stream using safe tensor primitives. |
| `restore_random_state` | Function | 138 | Restore only after constructing model, optimizer and data so setup cannot consume resumed randomness. |
| `cpu_snapshot` | Function | 151 | Detach a consistent CPU copy of model/optimizer state before the next update can mutate it. |
| `atomic_torch_save` | Function | 164 | Sync one temporary tensor file before publishing it in the same filesystem. |
| `save_training_checkpoint` | Function | 180 | Commit latest/previous/best generations; a failed index update leaves previous pointers valid. |
| `load_training_checkpoint` | Function | 204 | Return the latest verified epoch, falling back once to its predecessor when the file is damaged. |
| `inspect_training_recovery` | Function | 238 | Describe retained recovery state; load/hash tensors only for an explicit selection or Resume. |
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

**Source:** [autonomous/behavior_cloning/batch_hooks.py](../autonomous/behavior_cloning/batch_hooks.py) · 196 lines · 8 functions

**Responsibility:** Batched policy inputs, Scripted labels and seeded recovery perturbations; shared modules retain flight and admission rules.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `BatchRecoveryPerturbation.__init__` | Method | 26 |  |
| `BatchRecoveryPerturbation.apply` | Method | 43 | Return perturbed commands; teacher targets remain unchanged and no counter commits before physics. |
| `BatchRecoveryPerturbation.after_step` | Method | 98 | Commit device counters after physics; advance CPU RNG only for successfully completed bursts. |
| `BatchRecoveryPerturbation.summary` | Method | 117 | Produce the scalar writer's unchanged recovery report, including partial completed bursts. |
| `BatchLearningHooks.__init__` | Method | 133 |  |
| `BatchLearningHooks.before_action` | Method | 160 | Capture the pre-action policy inputs and labels; the perturbed command reaches physics unchanged. |
| `BatchLearningHooks.after_physics` | Method | 174 | Commit only physical successes; exceptions leave the final pending pair unrecorded. |
| `BatchLearningHooks.flush` | Method | 185 | Copy a whole completed block and let the existing writer enforce shard/schema invariants. |
### 3.78. `autonomous/behavior_cloning/p4_dagger.py`

**Source:** [autonomous/behavior_cloning/p4_dagger.py](../autonomous/behavior_cloning/p4_dagger.py) · 224 lines · 2 functions

**Responsibility:** Transactional DAgger rounds with frozen held-out groups, resumable aggregate retraining and the feedback gate after every retraining.

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `aggregate_training_data` | Function | 25 | Copy verified original/new shards and add only BC rollout seeds to the frozen training partition. |
| `run_dagger` | Function | 71 | Run a bounded sequence of BC rollouts and retraining; return the last completed round's model. |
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

**Source:** [autonomous/behavior_cloning/feedback_probes.py](../autonomous/behavior_cloning/feedback_probes.py) · 261 lines · 11 functions

**Responsibility:** Measure whether a trained BC policy reacts to state errors like the memoryless Scripted teacher; the result gates model publication in stage 3 and after each DAgger retraining.

**Functional flow**

Sample up to 2048 held-out recorded inspection rows (`probe_row_indices`, deterministic in PROBE_SEED; fewer than 500: `not_evaluated`, gate not applied). The channel references are the teacher's linear responses to the smallest velocity and angular-rate probes, computed from the recorded gains and mission constants (`channel_reference`). Perturb the stored inputs with the fixed probe set (velocity, attitude, angular rate, pointing, roll and roll rate about the boresight, range, navigation goal, coverage) using the primitives owned by `expert_relabel`, re-derive the frame and compare the model's response with the memoryless teacher's. A probe that leaves fewer than 100 unsaturated rows is skipped and listed. Where the teacher responds, the per-row gain ratio must lie in the configured bands; where it is quiet, the model may deviate from the teacher's response by at most a tenth of the reference. The report also records the memoryless-teacher replay floor, the damping balance and a per-phase data-support diagnostic with per-axis attitude and rate spreads. `require_feedback_gate` refuses a failed result.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_axis_vector` | Function | 48 | (N, 3) zeros with ``value`` in one world axis. |
| `probe_set` | Function | 55 | Name, kind, gain-band family and perturbation of every probe, in evaluation order. |
| `probe_row_indices` | Function | 90 | The inspection rows the gate perturbs, deterministic in PROBE_SEED; training keeps them out of its copies. |
| `channel_reference` | Function | 99 | The teacher's linear response to the smallest velocity and angular-rate probes, in normalized command units. |
| `_quantiles` | Function | 112 |  |
| `probe_feedback_sensitivity` | Function | 120 | Compare model and memoryless-teacher responses to input perturbations on held-out inspection rows. |
| `probe_feedback_sensitivity.model_actions` | Function | 155 |  |
| `_data_support` | Function | 215 | Report how much attitude- and speed-error content the training rows hold, per phase (diagnostic only). |
| `require_feedback_gate` | Function | 246 | Refuse to publish a model whose stored feedback-sensitivity result failed; absent or not evaluated passes. |
| `_median` | Function | 253 |  |
| `_fmt` | Function | 260 |  |
### 3.81. `autonomous/behavior_cloning/expert_relabel.py`

**Source:** [autonomous/behavior_cloning/expert_relabel.py](../autonomous/behavior_cloning/expert_relabel.py) · 233 lines · 19 functions

**Responsibility:** Perturb stored policy inputs off the teacher's own trajectory and label them with the recorded Scripted teacher run memorylessly; the one implementation behind the gate's probes and the stage 3 training copies.

**Functional flow**

The perturbation primitives (`rotate_attitude`, `shift_velocity`, `shift_angular_rate`, `rotate_pointing`, `shift_range`, `rotate_goal`, `shift_coverage`; scalar, one-element or per-row magnitudes) and `pointing_unit` act on the stored 38-value row and never touch the observation columns the frame and the teacher ignore. `MemorylessTeacher` builds the recorded configuration and resets before every batched call; DAgger labels (`isaac_learning.record_action`, `batch_hooks`) are memoryless the same way. `relabel_perturbed_rows` requests a seeded `RELABEL_FRACTION` of a split's recorded rows as copies (parents from every recorded phase, never from the excluded gate rows), draws each perturbation kind independently with continuous random magnitudes from `RELABEL_RANGES`, labels the copies, drops copies left identical to their parent and copies whose label saturates, and returns rows, labels, parent phases and a report (counts incl. unchanged and saturated, kinds, parent hash) that `p3_train.PreparedTrainingData` stores in the split report.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `relabel_settings` | Function | 53 | The fixed training-time relabelling rule, recorded in every training report and policy checkpoint. |
| `_column` | Function | 60 | Broadcast a scalar or one-element magnitude, or reshape a per-row (N,) / (N, 1) one, to (N, 1) like ``like``. |
| `quaternion_product` | Function | 66 | Hamilton product of XYZW quaternions, (N, 4) each. |
| `rotate_about` | Function | 74 | Rodrigues rotation of (N, 3) vectors about unit axes (N, 3) by a scalar or per-row angle in degrees. |
| `perpendicular_axis` | Function | 82 | A unit axis perpendicular to ``unit`` (N, 3), rotated from a fixed reference by a scalar or per-row angle. |
| `boresight_axes` | Function | 90 | Camera boresight (body -X) in world axes and two world axes perpendicular to it. |
| `pointing_unit` | Function | 99 | The planner's pointing direction (IN_POINTING) as a world unit vector, the axis pointing probes turn about. |
| `rotate_attitude` | Function | 105 | Rotate the stored attitude about world unit axes (N, 3) by a scalar or per-row angle; keep w >= 0. |
| `shift_velocity` | Function | 115 | Add a world-axis velocity change (N, 3) in m/s to the stored normalized velocity. |
| `shift_angular_rate` | Function | 123 | Add a world-axis angular-rate change (N, 3), as a fraction of the angular velocity limit. |
| `rotate_pointing` | Function | 130 | Rotate the planner's pointing direction about world unit axes (N, 3) by a scalar or per-row angle. |
| `shift_range` | Function | 137 | Move the stored position along its radial direction by a scalar or per-row distance in metres. |
| `rotate_goal` | Function | 146 | Rotate the planner's navigation goal about the radial direction by a scalar or per-row angle. |
| `shift_coverage` | Function | 155 | Change the stored coverage fraction (which neither the frame nor the teacher reads). |
| `MemorylessTeacher.__init__` | Method | 166 |  |
| `MemorylessTeacher.act` | Method | 171 | Commands for stored policy-input rows (N, 38), evaluated in batches with a reset before each. |
| `relabel_perturbed_rows` | Function | 180 | Copy a seeded sample of recorded rows, perturb each copy off the teacher's manifold and relabel it. |
| `relabel_perturbed_rows.uniform` | Function | 203 |  |
| `relabel_perturbed_rows.masked` | Function | 206 |  |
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
| `recipe.Flight`, `recipe.SMOKES`, `recipe.SMOKE_EXPECTATIONS` | One bounded flight (scene, seed, abort, extra launcher arguments); the eight capability smokes and what each must record. |
| `recipe.Campaign`, `recipe.CAMPAIGNS`, `recipe.segment_campaigns` | A capability at the gate's scale: the 100 seeds per scene with one feature on; the nine regional campaigns are generated per family. |
| `recipe.CaptureSmoke`, `recipe.CAPTURE_SMOKE`, `recipe.Level` | The capture smoke's settings (400 steps, cadence 10, both options, U2 handoff, 2 slices, 45 min); what each level runs. |
| `recipe.u2_export_flights` | The gate's flights of one scene with `--u2-handoff` added. |
| `baseline.load_baseline`, `build_pointer`, `compare_additive_schema` | The pointer with per-run hashes; byte identity first, the known additive-schema projection second. |
| `runs.read_run`, `judge_flight`, `judge_smoke`, `campaign_metrics`, `u2_reasons` | Read a run directory; judge a gate flight, a smoke, a flight with the export on; the metrics a campaign compares. |
| `slurm.Slurm.submit` / `states` / `wait` | Submit (waiting a minute and retrying on the QOS submit cap), read `sacct`, poll until terminal. |
| `slurm.FLIGHT_WRAPPER`, `write_flight_wrapper`, `flight_job` | The generated per-flight script: measures wall and VRAM, reads completion from `status.json`, clears its run directory on `SLURM_RESTART_COUNT`; `--open-mode=append`. |
| `slurm.startup_abort`, `read_measure`, `write_plan` | The Isaac startup-abort signature (exit 134, no `status.json`, under a minute); the measure file; the plan the batch flights carry. |
| `capture.cli_argv`, `cli_environment`, `run`, `layout`, `read_archive`, `export_commands`, `validator_commands`, `counts`, `judge` | The capture smoke: drive the CLI without the driver's `SLURM_*` variables, find the archives, read pairs and timing, export A (with the U2 package) and B, run the shipped validators, judge pairs, validators and manifest bytes per pair. |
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
