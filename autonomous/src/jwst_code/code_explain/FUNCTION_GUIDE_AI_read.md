# JWST Code Structure and Function Guide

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
├─ interface/                                        # Engine, team-data, UI and workstation adapters
│  ├─ isaac/
│  │  ├─ isaac_policy/
│  │  │  ├─ isaac_bc.py                              # Restore trained control limits and attach the core BC controller.
│  │  │  ├─ isaac_ppo.py                             # Declare PPO model files and adapt the native environment for core PPO inference.
│  │  │  └─ isaac_scripted.py                        # Validate Scripted-specific inputs and construct the core Scripted controller for the common Isaac runtime.
│  │  ├─ isaac_camera_display.py                     # Manage overview/capture cameras, flight guides, display restoration and physics-safe rendering updates.
│  │  ├─ isaac_physx_bridge.py                       # Connect the shared task to Isaac Lab: load the rigid body, read real state, apply world-frame force/torque and expose native callbacks.
│  │  ├─ isaac_scene_loader.py                       # Assemble Simple or Group 1 scenes and return common object paths, task configuration and reference centers.
│  │  ├─ isaac_solar_overview.py                       # Own near/solar presets, bottom-right controls, native fill and labels.
│  │  └─ isaac_simulation_adapter.py                 # Assemble environment, selected policy, recording, display and optional capture around the shared core loop.
│  ├─ group1/
│  │  ├─ README.md
│  │  ├─ group1_adapter.py                           # Mount the Group 1 composition and translate its zone contract into core task configuration.
│  │  ├─ group1_solar_system.py                       # Sample orbit data into fixed JWST-centred axes; update background bodies, lights and guides.
│  │  └─ group1_scene/                               # group1_scene.usda combines published JWST, published Inspector USD, cameras, solar_system.usda and solar_system_data.usdc.
│  ├─ group2/
│  │  ├─ README.md
│  │  ├─ group2_adapter.py                           # Validate supplied perception predictions against the core state contract and serialize independent truth snapshots for capture.
│  │  ├─ group2_capture.py                           # Capture and publish a matched RT/PT pair at the Inspector's frozen physical pose through Group 2's verified Factory.
│  │  ├─ group2_reader.py                            # Read existing flat Factory datasets and validate paired image, camera and experiment metadata.
│  │  └─ group2_storage.py                           # Own live/archived image storage, retention, safe pair publication and flight_data.csv export.
│  ├─ dashboard/
│  │  ├─ dashboard_policy/
│  │  │  ├─ dashboard_bc.py                          # Register BC playback capabilities; workbench controls are in bc_workbench.js.
│  │  │  ├─ dashboard_ppo.py                         # Describe PPO checkpoint input, inference guidance and unavailable controls as data for the shared form.
│  │  │  └─ dashboard_scripted.py                    # Describe Scripted form controls, allowed ranges and defaults taken from core configuration.
│  │  ├─ dashboard_static/                           # One shared frontend for all policies
│  │  │  ├─ vendor/
│  │  │  │  ├─ LICENSE.txt
│  │  │  │  ├─ README.md
│  │  │  │  ├─ package.json
│  │  │  │  └─ stream.js
│  │  │  ├─ bc_workbench.js                          # BC workflow forms, live progress and artifact selectors.
│  │  │  ├─ bc_workbench.css
│  │  │  ├─ app.js
│  │  │  ├─ brand.png
│  │  │  ├─ charts.js                                 # Render shared telemetry plots, score detail/full ranges and real-point readouts.
│  │  │  ├─ index.html
│  │  │  ├─ parameters.js
│  │  │  ├─ stream_state.js
│  │  │  ├─ style.css
│  │  │  ├─ telemetry.js
│  │  │  ├─ viewer.css
│  │  │  ├─ viewer.html
│  │  │  └─ viewer.js
│  │  ├─ README.md
│  │  ├─ dashboard_config.py                         # Assemble, validate and upgrade Dashboard settings, then convert them into core configuration and launch arguments.
│  │  ├─ dashboard_learning.py                       # Own learning requests, pinned inputs, jobs and saved artifacts.
│  │  ├─ dashboard_flights.py                        # Manage flight records, saved-result access and the shared pause/resume/stop and one-shot maneuver protocol.
│  │  ├─ dashboard_web.py                            # Serve the shared page and HTTP routes for configuration, flight controls, telemetry, images and downloads.
│  │  └─ dashboard_workstation.py                    # Manage CPU API sessions and dispatch flight workers through Slurm, including stream ports, shared output paths and ownership checks.
│  ├─ policy_registry.py                             # Register policy names, availability, trusted integration modules and the data contract for required model files.
│  ├─ cli_runtime.py                                 # Resolve CLI settings and dispatch shared flight/learning managers.
│  └─ task_storage.py                                # Generate minute task IDs and locate classified/legacy results safely.
├─ gpu/                                    # Shared resource preparation and scheduler lifecycle
│  ├─ gpu_limits.py                       # Effective account policy and slices/time validation
│  ├─ gpu_plan.py                         # Real bounded measurements, evidence reuse and checked plans
│  └─ slurm_jobs.py                       # Submit/query/cancel jobs and verify allocation reuse
│
├─ launchers/                                        # Direct Python entry points
│  ├─ run_gpu_task.py                                # Internal resource coordinator, samples and GPU workers.
│  ├─ run_bc_workflow.py                             # Execute independent or sequential BC learning stages inside Slurm.
│  ├─ run_cli.py                                    # Unified PowerShell/workstation command entry.
│  ├─ run_autonomous.py                              # Provide the simulation CLI: validate options, start/close Isaac or send a control command to an existing flight.
│  └─ run_dashboard.py                               # Start the Dashboard HTTP API directly or within a verified workstation CPU API session.
├─ sbatch/                                           # Workstation submission and startup scripts
│  ├─ run_gpu.sh                                     # Internal resource worker environment.
│  ├─ run_batch.sbatch
│  ├─ run_dashboard.sh
│  └─ run_webrtc.sh
├─ output/                                           # Generated results (run contents omitted)
│  └─ README.md
├─ .gitignore
├─ HOW_TO_USE.md
├─ README.md
├─ pyproject.toml
└─ requirements-dev.txt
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
| [environment/inspection_environment.py](#inspection-environment) | Reset, task history, delayed actions, step evaluation, Hover/Abort/Return state, coverage cycles and the common episode loop. | Coordinates definitions, mathematics, rules and NBV. It prepares controller inputs and a single telemetry snapshot; the injected engine adapter advances real physics. |
| [controllers/scripted_controller.py](#scripted-controller) | Scripted translation and attitude control for inspection and manual maneuvers. | Turns the observation and environment guidance into six normalized force/torque commands. It computes how to fly toward a goal, without maintaining another coverage or task history. |
| [controllers/ppo_controller.py](#ppo-controller) | Compatible saved PPO model loading and action inference. | Uses the same observation/action contract. Explicit Hover/Abort/Return maneuvers reuse Scripted control; normal inspection uses the PPO actor. PPO training is not implemented here; BC has its own core controller. |
| [evaluation/metrics.py](#metrics) | Cumulative episode measurements and success summaries. | Consumes step telemetry through one accumulator used both online and for CSV recomputation. It calculates results; it does not write the run's output files. |
| [evaluation/recorder.py](#recorder) | Step/episode CSV writing, live telemetry, status and provenance. | Receives actual step records, delegates numerical summaries to metrics.py and saves them. It does not implement a second set of metric formulas. |

`scenes/simple_scene.usd` supplies the basic development scene. The same task and policy code can run against Group 1's published scene through the scene adapter.

**How one control step connects these files**

1. The common loop in `inspection_environment.py` honors control requests and obtains the current observation and guidance. Task data follows the contract in `definitions.py`.
2. The selected controller computes the six action values. Scripted uses navigation/pointing guidance and flight math; PPO normally uses its loaded actor. A planner goal and a controller action are different outputs.
3. The environment applies action limits and delay. The Isaac adapter applies the resulting force/torque, advances physics and supplies the new real state.
4. The environment uses flight math and task rules to evaluate the new state, update maneuver/coverage history and update eligible NBV goals. It then builds the step's telemetry snapshot once.
5. The recorder saves that real step and feeds the metrics accumulator. `telemetry.csv` keeps the flight history; `episodes.csv` keeps one cumulative summary per episode. The loop continues to the requested end even when task success becomes true.

For further policy development, first use or extend the environment's existing state and observation contract, then implement the model/control behavior in `controllers/`. Changing a policy does not require copying the environment, metrics or interface runtime. A new policy still needs a small registry/form/construction connection; a changed observation, action or model-file contract needs matching adapter updates.

`environment/parameter_settings.py` owns shared flight parameters;
`behavior_cloning/automl_settings.py` owns BC training choices and TPE sampling. `behavior_cloning/` owns the four numbered stages,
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

**Source:** [autonomous/environment/definitions.py](../autonomous/environment/definitions.py) · 478 lines · 14 functions

**Responsibility:** Define the shared state, task parameters, units, 18-D policy observation, 6-D action and telemetry contracts.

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
| `RewardWeights.__post_init__` | Method | 127 | Keep signed maneuver settings valid for both direct Python use and Dashboard runs. |
| `FreeFlyerConfig.__post_init__` | Method | 204 | Check configuration constraints before the task uses these values. |
| `FreeFlyerConfig.abort_orbit_radius_m@get` | Property getter | 262 | Place the holding circle beyond clearance with room remaining inside the outer safety boundary. |
| `FreeFlyerConfig.angular_braking_angle_rad@get` | Property getter | 268 | Conservative scalar stop angle plus two degrees and configured physical-actuator delay. |
| `FreeFlyerConfig.braking_reserve@get` | Property getter | 281 | Retain 20 percent braking headroom for pulsing/control tracking on physical valves. |
| `FreeFlyerConfig.settled_speed_tolerance_mps@get` | Property getter | 286 | Require near-zero motion relative to the physical vehicle's smaller speed envelope. |
| `FreeFlyerConfig.braking_delay_s@get` | Property getter | 291 | Inspector planning includes transport/control delay, plus valve delay when valves are selected. |
| `TargetRelativeState.to_policy_observation` | Method | 339 | Build (N, 18) observations, broadcasting scalar coverage/abort inputs. |
| `as_float_array` | Function | 384 | Convert numeric or boolean arrays to floats using their existing backend. |
| `_concatenate` | Function | 390 | Join observation components using their existing array backend. |
| `_as_column` | Function | 400 | Turn one (N,) signal into an (N, 1) observation column. |
| `_broadcast_signal` | Function | 406 | Expand one scalar mission signal to the kinematic batch size. |
| `build_observation` | Function | 420 | Assemble (N, 18) policy observations in the OBS_* field order. |
| `build_telemetry` | Function | 466 | Pack required telemetry fields and the observation version for recording. |

<a id="flight-math"></a>

### 3.2. `autonomous/environment/flight_math.py`

**Source:** [autonomous/environment/flight_math.py](../autonomous/environment/flight_math.py) · 351 lines · 17 functions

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
| `rotation_matrix_to_quaternion_xyzw.assign_quaternion_components` | Nested function | 134 | Write XYZW components only for samples belonging to this branch. |
| `direction_to_target` | Function | 170 | Return the unit direction from Inspector position to the visual target. |
| `relative_motion_geometry` | Function | 182 | Return distance (m), speed (m/s), outward radial direction, corridor angle (degrees) and outward-positive radial speed from batched position/velocity. |
| `fibonacci_sphere` | Function | 208 | Return count approximately uniform unit directions on a sphere. |
| `sample_directions_in_cone` | Function | 226 | Sample unit directions uniformly in solid angle inside a cone (Torch). |
| `camera_world_transform` | Function | 259 | Compose the body world pose and camera-to-body mount into a NumPy 4×4 camera-to-world matrix using column vectors and XYZW orientation. |
| `compute_camera_pointing` | Function | 283 | Compute actual camera direction, pointing error and alignment (Torch). |
| `angular_braking_angle` | Function | 307 | Return ideal full-torque stopping angle plus a fixed allowance, in radians. |
| `compute_torque_and_braking` | Function | 316 | Derive linked actuator torque and braking regions from scalar parameters. |
| `applied_action_effort` | Function | 340 | Integrate the sum of absolute applied force components and torque components over one step, returning translation_effort_ns and attitude_effort_nms; neither is a fuel/energy estimate. |

<a id="task-rules"></a>

### 3.3. `autonomous/environment/task_rules.py`

**Source:** [autonomous/environment/task_rules.py](../autonomous/environment/task_rules.py) · 296 lines · 13 functions

**Responsibility:** Own phase, coverage, safety, reward, termination and maneuver-eligibility rules; return results without maintaining a second task history.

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
| `allowed_flight_commands` | Function | 102 | Expose legal user maneuvers; the environment rechecks these rules at the execution boundary. |
| `episode_success` | Function | 110 | Apply one cumulative success formula: unique coverage above the configured threshold (default 95%), no episode-wide safety violations and every accepted abort completed; do not end the episode. |
| `update_mission_progress` | Function | 115 | Calculate this step's phase, abort, hold counter and coverage results. |
| `evaluate_safety_and_outcome` | Function | 173 | Return per-environment safety flags, success flags and termination state. |
| `orbit_cruise_complete` | Function | 210 | Share radius, radial-speed and measured tangential-speed checks across both inspection resumes and outer-orbit entry. |
| `cycle_completion_mask` | Function | 224 | Identify a full continuous-inspection coverage cycle without ending the episode; defer rollover during Hover so its locked NBV goal survives. |
| `compute_termination_codes` | Function | 238 | Return numeric per-environment termination codes, prioritizing outside-range over keep-out and then timeout; successful inspection or retreat is not a termination reason. |
| `compute_maneuver_reward` | Function | 255 | Apply independent success/failure amounts to the four one-time request outcome arrays. |
| `compute_reward` | Function | 264 | Enable ordinary scoring only after inspection starts, add one-time maneuver outcomes, and apply safety penalties in every phase; measurements remain recorded. |

<a id="nbv-planner"></a>

### 3.4. `autonomous/environment/nbv_planner.py`

**Source:** [autonomous/environment/nbv_planner.py](../autonomous/environment/nbv_planner.py) · 190 lines · 8 functions

**Responsibility:** Score next-best-view candidates, lock a goal and reselect when its benefit is exhausted or it is reached.

**Policy use:** `Shared`.

**Reading order:** Array helpers → candidate scoring/selection → planner initialization → goal locking → per-step goal update.

**Classes / data structures:** `NBVPlanner`.

**Functional flow**

1. `NBVPlanner.__init__()` creates fixed candidate directions using `fibonacci_sphere()`. `select_and_lock_goal()` calls `select_next_view()`, which scores new proxy coverage against angular travel and stores the selected direction.
2. `update_locked_goal()` reselects only eligible INSPECT environments whose goal has been reached or exhausted. Initial states and new coverage cycles explicitly request a goal through the environment.
3. The planner reads the environment's coverage history and reuses `visible_patch_mask()`. It returns navigation directions; it does not calculate thrust, torque or camera attitude.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_clip` | Function | 24 | Limit values using their existing NumPy or Torch backend. |
| `_arccos` | Function | 31 | Return angles in radians using the input's array backend. |
| `_any` | Function | 40 | Reduce a boolean array along one axis. |
| `_argmax` | Function | 47 | Return the first maximum's index along one axis. |
| `select_next_view` | Function | 57 | Score candidate directions by new proxy coverage minus weighted angular travel, excluding zero-gain choices when positive gain exists; return deterministic indices and unit goal directions without modifying history. |
| `NBVPlanner.__init__` | Method | 126 | Create fixed candidates and empty goals on the requested device. |
| `NBVPlanner.select_and_lock_goal` | Method | 143 | Select and store goals for the requested environments using their current radial directions and coverage; preserve the previous goal's arrival event until it is recorded. |
| `NBVPlanner.update_locked_goal` | Method | 162 | Check existing goals and reselect only where INSPECT requires it. |

<a id="inspection-environment"></a>

### 3.5. `autonomous/environment/inspection_environment.py`

**Source:** [autonomous/environment/inspection_environment.py](../autonomous/environment/inspection_environment.py) · 779 lines · 22 functions

**Responsibility:** Maintain authoritative task state, reset/step evaluation, actuator delay, repeatable maneuvers and telemetry, and provide the shared episode loop.

**Policy use:** `Shared`.

**Reading order:** Initialize/reset → observation and controller inputs → manual commands/phase snapshot → delayed actions → step evaluation and maneuvers → coverage cycles → recording access → run_inspection().

**Classes / data structures:** `InspectionEnvironment`.

**Functional flow**

1. `request_flight_command()` checks the current phase at a real control boundary. Hover saves that position as a fixed target; Abort preserves the prior tangent direction. Invalid or stale commands are rejected instead of waiting for a later phase.
2. `step()` first checks its step cache, then advances task state. It enables ordinary scoring on the first INSPECT step; this per-environment flag stays on until reset, while safety penalties always apply. `_calculate_step_metrics()` measures effort/pointing, settles pending maneuver outcomes and computes reward. The environment then updates cumulative coverage and safety/success and builds telemetry. `_build_step_telemetry()` is the single complete snapshot builder; events and cycle coverage are recorded before their per-step clearing or rollover.
3. Arrival first fixes the outer-circle plane or resumes inspection control. `_settle_maneuver()` then confirms real cruise motion, or the fixed Hover point and speed, before emitting a one-time outcome. Safety is checked before success. Hover, outer orbit and return keep the episode clock and history; success does not stop the flight.
4. `run_inspection()` resets the episode, honors pause/stop, consumes a maneuver, calls the pre-action callback, obtains controller inputs, calls `act()`, advances the native environment, converts telemetry, calls the post-action callback and appends the record. It ends the episode through the recorder and validates public episode IDs across engine automatic resets.
5. Capture and platform updates are injected callbacks. This module does not import Isaac, Group 2 or the Dashboard to implement those services.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `InspectionEnvironment.__init__` | Method | 44 | Allocate task arrays; reset() selects the initial state and navigation goal. |
| `InspectionEnvironment.reset` | Method | 126 | Reset selected task histories and return initial kinematics for the caller to write into physics. |
| `InspectionEnvironment.build_policy_observation` | Method | 194 | Build the shared (N, 18) policy observation from kinematics and current task history. |
| `InspectionEnvironment.compute_target_direction` | Method | 211 | Return desired camera pointing directions (N, 3) toward the visual target, in world axes. |
| `InspectionEnvironment.compute_camera_pointing` | Method | 215 | Return actual camera boresight (N, 3), pointing error in degrees (N,), and aligned flags (N,). |
| `InspectionEnvironment.get_controller_inputs` | Method | 224 | Attach current maneuver, navigation and pointing inputs without changing the supplied observation. |
| `InspectionEnvironment.request_flight_command` | Method | 241 | Apply an eligible maneuver at the physical control boundary and return its acceptance status. |
| `InspectionEnvironment.flight_state` | Method | 278 | Describe the current phase and legal controls, including the pre-action state used by capture. |
| `InspectionEnvironment._begin_abort` | Method | 286 | Start retreats for a boolean (N,) selection and preserve their original tangential motion. |
| `InspectionEnvironment.prepare_action` | Method | 309 | Clamp and delay normalized actions (N, 6), then return world-frame force in N and torque in N*m. |
| `InspectionEnvironment.physical_wrench` | Method | 342 | Rotate the valve wrench each physics substep; record its actual mean world-axis action. |
| `InspectionEnvironment.step` | Method | 360 | Evaluate supplied kinematics once per control step; return reward, terminated and time-out (N,). |
| `InspectionEnvironment._advance_task_state` | Method | 427 | Update task history and return shared geometry, progress and safety results. |
| `InspectionEnvironment._advance_maneuver` | Method | 469 | Enter orbit/inspection control after arrival, without settling the request reward yet. |
| `InspectionEnvironment._settle_maneuver` | Method | 496 | Settle each pending request once from physical outcomes, and return the measured hover error. |
| `InspectionEnvironment._calculate_step_metrics` | Method | 539 | Measure effort/pointing, settle request outcomes, then calculate reward and termination codes. |
| `InspectionEnvironment._build_step_telemetry` | Method | 582 | Build the complete step snapshot without changing history or evaluating more rules. |
| `InspectionEnvironment._update_coverage_cycles` | Method | 641 | Start new coverage cycles only after the completed-cycle snapshot has been assembled. |
| `InspectionEnvironment.set_abort_trigger_step` | Method | 659 | Set the episode-local abort trigger for all environments; a negative step disables the trigger. |
| `InspectionEnvironment.set_episode_step_limit` | Method | 663 | Set a bounded episode-local deadline; reset restores the configured ordinary flight limit. |
| `InspectionEnvironment.get_last_telemetry` | Method | 671 | Return a copied terminal snapshot once, otherwise a copy of the latest evaluated control step. |
| `run_inspection` | Function | 682 | Drive an engine-backed environment through episodes with optional platform callbacks. |

<a id="scripted-controller"></a>

### 3.6. `autonomous/controllers/scripted_controller.py`

**Source:** [autonomous/controllers/scripted_controller.py](../autonomous/controllers/scripted_controller.py) · 422 lines · 16 functions

**Responsibility:** Turn shared observations and environment guidance into normalized force/torque actions for inspection, hover, retreat, outer-circle flight and return.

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
| `ScriptedFlightController.__init__` | Method | 31 | Keep task limits separate from policy gains and initialize camera-roll memory. |
| `ScriptedFlightController.reset` | Method | 45 | Clear camera-roll memory for all environments, or zero selected rows of the existing batch. |
| `ScriptedFlightController.act` | Method | 57 | Combine translation feedback and camera-attitude control into normalized (N, 6) world-frame force XYZ / torque XYZ actions, using the environment's phase and guidance inputs. |
| `ScriptedFlightController._compute_target_velocity` | Method | 105 | Choose inspection, radial maneuver, fixed-circle or fixed-position Hover velocity, apply emergency escape priority and cap the final speed; return (N, 3) m/s. |
| `ScriptedFlightController._maneuver_radial_speed` | Method | 194 | Brake outward/inward maneuvers before arrival using available acceleration and radial error. |
| `ScriptedFlightController._inspection_tangent` | Method | 208 | Project the supplied goal onto the sphere's tangent plane; use a fallback at parallel directions. |
| `ScriptedFlightController._prepare_navigation_goal` | Method | 221 | Normalize and batch the planner's goal, using the caller's fallback for missing or zero goals. |
| `ScriptedFlightController._fallback_goal` | Static method | 214 | Choose world Z or Y as a nonparallel fallback goal direction; this does not select an NBV. |
| `ScriptedFlightController._compute_torque_command` | Method | 243 | Return (N, 3) normalized world-frame torque; track the sightline or hold identity attitude. |
| `ScriptedFlightController._compute_target_angular_velocity` | Method | 301 | Derive a world-frame turn-rate request, cap it and taper it through the braking region; limit the requested rate without overwriting physical angular velocity. |
| `ScriptedFlightController._compute_target_body_quaternion` | Method | 323 | Build target body-to-world XYZW quaternions (N, 4) while keeping camera roll continuous. |
| `ScriptedFlightController._prepare_pointing_direction` | Method | 354 | Normalize each target sightline; a zero vector falls back to the current camera boresight. |
| `ScriptedFlightController._previous_camera_up` | Method | 367 | Read transported up; initialize missing/reset rows from the current body attitude. |
| `ScriptedFlightController._fallback_camera_up` | Static method | 367 | Project a nonparallel world axis into the image plane when transported up becomes singular. |
| `ScriptedFlightController._inspection_mask` | Static method | 381 | Normalize the environment-owned inspection flag to (N,); None means no inspection motion. |
| `ScriptedFlightController._batched_vector` | Static method | 395 | Accept (3,) or (N, 3), matching the reference batch size, dtype and device. |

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

**Source:** [autonomous/evaluation/metrics.py](../autonomous/evaluation/metrics.py) · 359 lines · 12 functions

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
| `_read_flag` | Function | 37 | Read a telemetry flag through the scalar reader; missing fields default to false. |
| `_read_position` | Function | 42 | Read position_m with shape (3,), or fall back to the three flattened position fields in metres. |
| `compute_episode_metrics` | Function | 61 | Rebuild a summary with the same accumulator used during flight; current CSV rows need no config file. |
| `recompute_episode_metrics` | Function | 81 | Read complete telemetry.csv episodes in order and return derived summaries without writing files. |
| `OnlineEpisodeMetrics.__init__` | Method | 98 | Initialize episode totals and the small amount of state needed between consecutive steps. |
| `OnlineEpisodeMetrics.append` | Method | 127 | Accumulate one post-action step, including coverage, safety, effort and phase-based maneuver counts; return an eligible pointing-error sample or None. |
| `OnlineEpisodeMetrics._record_abort_events` | Method | 209 | Pair each retreat start with one completion; repeated success flags cannot count twice. |
| `OnlineEpisodeMetrics.set_outcome` | Method | 230 | Update lifecycle metadata without inventing a physics step or altering accumulated measurements. |
| `OnlineEpisodeMetrics.summary` | Method | 235 | Return the current episode's cumulative metrics and shared success result; keep objective success independent of completed/interrupted lifecycle status. |
| `compute_gate_summary` | Function | 256 | Aggregate episode summaries and evaluate the existing mission acceptance checks. |
| `compare_actions` | Function | 343 | Compare already-supplied RT, PT and truth action batches with shape (N, 6); return per-axis differences without running a model or claiming trajectory-level policy performance. |

<a id="recorder"></a>

### 3.9. `autonomous/evaluation/recorder.py`

**Source:** [autonomous/evaluation/recorder.py](../autonomous/evaluation/recorder.py) · 571 lines · 18 functions

**Responsibility:** Record each flight step, episode summary and run manifest without retaining full trajectories in memory.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `build_telemetry_row` | Function | 142 | Flatten one environment's telemetry into Python values using the recorded field names. |
| `_extract_env_value` | Function | 167 | Select one environment's value and convert NumPy scalars to ordinary Python values. |
| `_extract_env_vector` | Function | 180 | Select one environment's vector and convert its components to ordinary Python floats. |
| `_as_numpy` | Function | 189 | Move a tensor to CPU NumPy while leaving other values unchanged. |
| `json_safe` | Function | 200 | Replace non-finite floats in dictionaries and lists so the result is strict JSON. |
| `merge_episode_recordings` | Function | 212 | Merge isolated sequential episode records without changing CSV columns, units or metric formulas. |
| `read_json` | Function | 291 | Read JSON, using the default only for a missing file; malformed records remain errors. |
| `atomic_json` | Function | 299 | Write and sync a temporary JSON file, then replace the destination for concurrent readers. |
| `FlightRunRecorder.__init__` | Method | 321 | Open run files and pointing-sample storage in args.out_dir, then publish provenance and initial status. |
| `FlightRunRecorder.update_runtime` | Method | 366 | Persist runtime metadata, including renderer readiness before a browser attempts to connect. |
| `FlightRunRecorder.begin_episode` | Method | 372 | Start online statistics and mark the episode's starting offset in the JSONL stream. |
| `FlightRunRecorder.append` | Method | 381 | Record one step and return its enriched row; sync files at most once per second here. |
| `FlightRunRecorder.end_episode` | Method | 421 | Save a completed or interrupted episode; an empty episode produces no summary. |
| `FlightRunRecorder.flush` | Method | 443 | Sync numerical records, then publish a status snapshot for readers such as the Dashboard. |
| `FlightRunRecorder.finish` | Method | 476 | Save any unfinished episode, write the applicable gate and close recording resources. |
| `FlightRunRecorder._build_manifest` | Method | 514 | Describe the configuration, output locations and source files used by this run. |
| `FlightRunRecorder._write_episode_metrics` | Method | 545 | Replace the summary CSV only after the complete updated table is written and synced. |
| `FlightRunRecorder._compute_pointing_p95` | Method | 561 | Interpolate the 95th percentile from the episode's sorted SQLite samples, matching NumPy's default. |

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
| `PolicyIntegration.available@get` | Property getter | 26 | Report implementation availability, independent of model quality or workstation capacity. |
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

**Source:** [interface/isaac/isaac_scene_loader.py](../interface/isaac/isaac_scene_loader.py) · 180 lines · 4 functions

**Responsibility:** Assemble Simple or Group 1 scenes and return common object paths, task configuration and reference centers.

**Policy use:** `Shared`.

**Reading order:** Path/prim constants → LoadedScene → load_scene → path validation and Simple target replacement.

**Classes / data structures:** `LoadedScene`.

**Functional flow**

1. `load_scene()` checks only the selected input. Simple references its own scene and optionally replaces its target; Group 1 delegates its independent composition and zone-to-config conversion to its adapter. Both return `LoadedScene`.
2. `as_metadata()` exposes the contract to recording. The safety/task origin and visual target center remain separate. This module does not run a policy or advance physics.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `LoadedScene.as_metadata` | Method | 61 | Expose source paths, reference points and scene distances for logs and recorded artifacts. |
| `load_scene` | Function | 87 | Validate the selection, mount its assets and return the common load result. |
| `_resolve_usd_file` | Function | 148 | Expand and resolve a local USD path, then require an existing file; USD content is loaded separately. |
| `_replace_simple_target` | Function | 157 | Replace only Simple's target reference, preserving the Inspector and camera prims. |

<a id="isaac-physx-bridge"></a>

### 3.14. `interface/isaac/isaac_physx_bridge.py`

**Source:** [interface/isaac/isaac_physx_bridge.py](../interface/isaac/isaac_physx_bridge.py) · 330 lines · 21 functions

**Responsibility:** Connect the shared task to Isaac Lab: load the rigid body, read real state, apply world-frame force/torque and expose native callbacks.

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
| `IsaacInspectionEnv.__init__` | Method | 80 | Initialize the native engine, then bind the core task, world-frame wrench buffers and flight display. |
| `IsaacInspectionEnv._setup_scene` | Method | 115 | Load the selected USD and register its Inspector rigid body. |
| `IsaacInspectionEnv.reset` | Method | 149 | Mark an explicit episode reset so the core can distinguish it from the engine's automatic reset. |
| `IsaacInspectionEnv._reset_idx` | Method | 160 | Reset selected task histories and write their initial world poses/velocities into PhysX. |
| `IsaacInspectionEnv._pre_physics_step` | Method | 187 | Let the core apply actuator limits/delay, then broadcast its commands to the Inspector body buffers. |
| `IsaacInspectionEnv._apply_action` | Method | 195 | Apply the prepared world-frame wrench to the Inspector rigid body. |
| `IsaacInspectionEnv._get_dones` | Method | 209 | Return (N,) termination and time-out flags from the core's shared per-step evaluation. |
| `IsaacInspectionEnv._get_rewards` | Method | 215 | Return (N,) rewards from the same cached core evaluation used by the termination callback. |
| `IsaacInspectionEnv._get_observations` | Method | 221 | Use the same current state for display and the core's policy observation builder. |
| `IsaacInspectionEnv.get_controller_inputs` | Method | 231 | Forward the policy observation and current state to the core's controller-input adapter. |
| `IsaacInspectionEnv.get_last_telemetry` | Method | 236 | Return the core's recorded step, including a terminal step retained across automatic reset. |
| `IsaacInspectionEnv.request_flight_command` | Method | 241 | Forward a user maneuver and fresh physical state to the core's authoritative state check. |
| `IsaacInspectionEnv.flight_state` | Method | 245 | Expose the current core phase for user controls and pre-action image metadata. |
| `IsaacInspectionEnv.get_true_state` | Method | 249 | Return GT kinematics in the same target-relative contract as Group 2. |
| `IsaacInspectionEnv.get_capture_snapshot` | Method | 260 | Read uncached PhysX buffers so capture cannot hide an extra step. |
| `IsaacInspectionEnv.get_scene_metadata` | Method | 273 | Return the selected scene contract for benchmark provenance. |
| `IsaacInspectionEnv.set_abort_trigger_step` | Method | 280 | Forward the configured abort schedule to the core task. |
| `IsaacInspectionEnv.set_episode_step_limit` | Method | 285 | Forward an experiment's bounded deadline; core termination still owns native auto-reset. |
| `IsaacInspectionEnv._read_inspector_state` | Method | 292 | Read batched Torch kinematics relative to the mission origin. |
| `IsaacInspectionEnv._evaluate_task_step` | Method | 310 | Delegate to the core's step cache; reward/done callbacks must not advance task history twice. |
| `IsaacInspectionEnv._update_visualization` | Method | 315 | Forward environment 0's world pose and core-computed camera pointing to the display adapter. |

<a id="isaac-camera-display"></a>

### 3.15. `interface/isaac/isaac_camera_display.py`

**Source:** [interface/isaac/isaac_camera_display.py](../interface/isaac/isaac_camera_display.py) · 678 lines · 27 functions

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
| `build_usd_camera_world_matrix` | Function | 399 | Compose the camera world transform through core math and return a Gf.Matrix4d. |
| `hide_flight_guides` | Context manager | 416 | Temporarily hide the Group 3 flight guides while capture runs inside the context. |
| `PausedRenderState.__init__` | Method | 455 | Save camera/product/resolution and renderer values before capture, warm-up or a user pause. |
| `PausedRenderState.restore_display` | Method | 464 | Restore changed display values only; safe to recheck during unconditional guard cleanup. |
| `PausedRenderState.refresh_overview_steps` | Method | 485 | Restore all display settings, then yield until overview frames arrive with physics still paused. |
| `pause_physics_for_rendering` | Context manager | 507 | Pause physics for capture, warm-up or user pause, yielding the saved PausedRenderState. |
| `live_pause` | Context manager | 576 | Keep the application responsive during a user pause while guarding physics and time. |
| `_assert_physics_unchanged` | Function | 595 | Compare physical snapshots exactly and reject changed fields, values or counters. |
| `_refresh_fabric_after_resume` | Function | 609 | Refresh Fabric's render transforms after resume using the viewport's cached USD stage. |
| `wait_for_viewport_frames_steps` | Function | 634 | Yield app-update requests until delivered frames satisfy the viewport wait. |
| `drive_updates` | Function | 661 | Drive a shared work generator with synchronous application updates and return its result. |

<a id="isaac-simulation-adapter"></a>

### 3.16. `interface/isaac/isaac_simulation_adapter.py`

**Source:** [interface/isaac/isaac_simulation_adapter.py](../interface/isaac/isaac_simulation_adapter.py) · 397 lines · 11 functions

**Responsibility:** Shared native flight/capture callbacks and stage-specific admission integration.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `prepare_run_arguments` | Function | 28 | Resolve shared CLI/JSON settings and validate the selected policy once before acquiring Isaac. |
| `run_isaac_simulation` | Function | 70 | Assemble components, bind synchronous callbacks to the core loop and return the recorded result. |
| `run_isaac_simulation.on_episode_start` | Nested function | 150 | Reset background time, warm up the first overview and start capture; return False on warm-up stop. |
| `run_isaac_simulation.on_step_start` | Nested function | 168 | Capture a pre-action truth-state image at the configured cadence and retain its returned frame. |
| `run_isaac_simulation.on_step_end` | Nested function | 178 | Assess completed physics, commit its demonstration and link any pre-action image to telemetry. |
| `run_isaac_simulation.on_episode_end` | Nested function | 194 | Assess the episode, qualify its demonstration and finalize its optional image archive. |
| `_configure_output_paths` | Function | 260 | Set run identity and default metrics/image paths in args; preserve explicit manager/storage paths. |
| `_create_solar_scene` | Function | 278 | Attach orbital presentation only when the selected Group 1 composition declares its data file. |
| `_build_environment_config` | Function | 294 | Build one Isaac environment configuration from resolved options without creating the environment. |
| `_create_group2_capture` | Function | 332 | Create optional truth-state RT/PT capture and describe it in args.runtime_metadata; otherwise return None. |
| `_warmup_overview` | Function | 376 | Drive overview frame waits with Kit updates; record readiness/error and return False on stop. |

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

**Source:** [interface/group1/group1_adapter.py](../interface/group1/group1_adapter.py) · 221 lines · 7 functions

**Responsibility:** Mount the Group 1 composition and translate its validated zone contract into core task configuration.

**Policy use:** `Shared`.

**Reading order:** Asset/version/zone constants → Group1SceneSpec → mounting → zone reading → core configuration → USD helpers.

**Classes / data structures:** `Group1SceneSpec`.

**Functional flow**

1. `mount_group1_scene()` validates metre/Z-up coordinates, references `group1_scene/group1_scene.usda`, checks its Inspector and cameras, then reads the scene specification. Group 1 does not read Simple.

Scene selection: Dashboard offers **Simple / JWST / Solar**. Its Group 1 choices save `scene=group1` and
`group1_scene_mode=jwst|solar`; configuration validation and `apply_to_args()` pass that choice through
`_build_environment_config()` and `load_scene()` to `mount_group1_scene()`. The adapter selects
`jwst_scene.usda` (original JWST background plus the shared Inspector) or `group1_scene.usda` (current solar assembly). Both shell
launchers pass `GROUP1_SCENE_MODE`; an empty USD override lets the selected mode choose its own file.
`_create_solar_scene()` constructs orbital playback only for Solar. JWST uses the standard camera lifecycle.
Both compositions reference `inspector.usda` for the same published model and consumer-owned physics/camera.
The manifest records both the selected mode and resolved USD path. Physics, policy and CSV columns are shared.

JWST's local composition also applies six static soft fill lights (5000), reduces the existing Sun (66050),
and displays the star dome (2000) without using it for diffuse/specular lighting. Inspector lamps, physical
state and camera geometry stay shared. This visual preset does not change the Solar composition.


2. `read_group1_scene_spec()` reuses one mount transform while reading five zone spheres. The dataclass validates their radii and shared center; `mission_config_from_group1()` delegates distance rules to the core.
3. The visual target center and safety origin are distinct. The USDA composition adds `published Inspector USD` and the `solar_system.usda` background to the published JWST. Scene assembly stays here; flight behavior stays in the core.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `Group1SceneSpec.__post_init__` | Method | 63 | Require ordered safety radii and component-survey spheres outside keep-out. |
| `Group1SceneSpec.as_metadata` | Method | 72 | Return scene provenance and distances as a JSON-serializable dictionary with the existing field names. |
| `mount_group1_scene` | Function | 80 | Validate scene units, reference the complete composition, check the Inspector/cameras and return its zone contract. |
| `read_group1_scene_spec` | Function | 126 | Read five authored zone spheres from an already-mounted world and validate their shared origin. |
| `mission_config_from_group1` | Function | 164 | Return core task configuration derived from Group 1's keep-out, standoff and outer radii. |
| `_resolve_usd_file` | Function | 181 | Resolve a local file to an absolute path or raise a labelled error; USD composition happens later. |
| `_read_zone_radius_and_center` | Function | 189 | Return (authored radius, mount-local center) in metres after checking sphere type and radius provenance. |

<a id="group1-solar-system"></a>

### 3.18a. `interface/group1/group1_inspector.py`

**Source:** [interface/group1/group1_inspector.py](../interface/group1/group1_inspector.py) · 175 lines · 3 functions

**Responsibility:** Load the pinned published profile; preserve its mass/COM/inertia basis, map source axes,
scale ideal default authority or select the explicit valve reference, then author the native USD body/camera.

**Reading order:** Profile constants -> mission adaptation -> metadata -> native stage configuration.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `inspector_mission` | Function | 33 | Apply the pinned body once; scale ideal authority or explicitly opt into published cold-gas valves. |
| `inspector_metadata` | Function | 78 | Describe the explicit physics override and coordinate conversion for receiving consumers. |
| `configure_inspector` | Function | 98 | Verify the source version, then author physical properties, collision bounds and the actual camera. |

### 3.19. `interface/group1/group1_solar_system.py`

**Source:** [interface/group1/group1_solar_system.py](../interface/group1/group1_solar_system.py) · 221 lines · 7 functions

**Responsibility:** Sample Group 1 orbital positions and guides around a fixed local JWST; write background display prims only.

**Policy use:** `Shared`.

**Reading order:** Paths/constants → initialize data and guides → update time/positions → view-dependent guide sizing → metadata → guide/material helpers.

**Functional flow**

1. `SolarSystemScene` opens solar_system_data.usdc as a separate data stage and copies only current guide samples to the live stage. Isaac time codes cannot directly drive this data.
2. `update(seconds)` converts seconds to source time codes, computes the JWST-centred translation with fixed inertial axes, and updates bodies, lights, curves and markers. JWST attitude and the Inspector are never written.
3. `update_guides()` hides guides near JWST, sizes lines and unresolved-body markers for the overview, and leaves actual planet radii unchanged. The shared FlightVisuals parent lets capture hide all these guides.
4. `metadata()` records the epoch, 1:1 clock, bodies and local-flight approximation; the runtime resets time on episode entry and advances it after each physical step.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `SolarSystemScene.__init__` | Method | 25 | Bind the authored background and build one display curve per source path/chunk. |
| `SolarSystemScene.update` | Method | 66 | Advance background time at 1:1 simulation speed; keep local axes and the physical target fixed. |
| `SolarSystemScene.update_guides` | Method | 114 | Size orbit lines and unresolved-body markers for the current overview; return visible marker names. |
| `SolarSystemScene.metadata` | Method | 142 | Describe the display clock and local-frame approximation in the run manifest. |
| `SolarSystemScene._make_guides` | Method | 151 | Build display-only copies of the authored paths, grid and markers; never copy animation onto Isaac's clock. |
| `SolarSystemScene._bind_guide_material` | Method | 188 | Use each source guide's colour with a shared emissive material for clear overview lines. |
| `SolarSystemScene._matrix_attribute` | Method | 214 | Use one double-precision transform opinion on a background prim. |

<a id="group2-reader"></a>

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
| `PerceptionModel.predict` | Protocol method | 37 | Declare the external model's complete, versioned state-prediction interface; this Protocol method does not implement perception inference. |
| `PerceptionStateEstimate.from_mapping` | Class method | 60 | Validate schema, identity and complete target-frame kinematics; never fill missing state fields. |
| `PerceptionStateEstimate.to_policy_observation` | Method | 94 | Build a (1, 18) core observation using caller-supplied coverage and abort status. |
| `PerceptionStateEstimate.position_target_m@get` | Property getter | 106 | Return the single predicted position as a tuple, in metres relative to the task origin. |
| `PerceptionStateEstimate.quaternion_target_xyzw@get` | Property getter | 111 | Return the single predicted body orientation as an XYZW quaternion tuple. |
| `PerceptionStateEstimate.linear_velocity_target_mps@get` | Property getter | 116 | Return the predicted linear velocity tuple in the shared target-frame axes, in m/s. |
| `PerceptionStateEstimate.angular_velocity_target_radps@get` | Property getter | 121 | Return the predicted angular velocity tuple in the shared target-frame axes, in rad/s. |
| `prediction_to_policy_observation` | Function | 129 | Validate one external prediction and delegate its observation construction to the core. |
| `predict_frame_states` | Function | 140 | Run the same model on RT then PT, require matching identities and return estimates in that order. |
| `copy_inspector_state` | Function | 163 | Validate a single NumPy-compatible Inspector state and return independent float32 arrays. |
| `serialize_inspector_state` | Function | 180 | Validate/copy one state and return its four component lists in the existing capture-record order. |
| `_prediction_to_target_state` | Function | 189 | Convert declared target-frame kinematics to a one-Inspector float64 core state without inventing values. |
| `_read_prediction_vector` | Function | 210 | Read one required finite prediction vector and return a tuple of the declared length. |

<a id="group2-capture"></a>

### 3.22. `interface/group2/group2_capture.py`

**Source:** [interface/group2/group2_capture.py](../interface/group2/group2_capture.py) · 420 lines · 20 functions

**Responsibility:** Capture and publish a matched RT/PT pair at the Inspector's frozen physical pose through Group 2's verified Factory.

**Policy use:** `Shared`.

**Reading order:** Public capture lifecycle → sensor/Factory/guard setup → paired-capture generator → Factory subclass → PNG completion wait.

**Classes / data structures:** `Group2Capture`, `build_viewport_factory_class.ViewportFactory`.

**Functional flow**

1. Construction verifies the Factory, creates an independent hidden sensor camera/render product and initializes storage. Failed initialization releases resources already acquired.
2. `capture()` drives one `_capture_frame_steps()` sequence: freeze physics, synchronize the camera from truth, hide guides, capture RT/PT, verify the actual view, restore guides, refresh the overview through PausedRenderState, exit the guard and validate unchanged physics, then publish the pair.
3. The Factory subclass selects only the two capture modes; it does not restore the overview itself. `_write_viewport_png_steps()` waits for completed readback and a decodable PNG. Publication follows validation, and ordinary capture failures are recorded.
4. `record_transition()` links the pre-action frame to the commanded action and resulting telemetry. It reuses the recorder's JSON conversion for unavailable telemetry values and does not change the controller input.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `Group2Capture.__init__` | Method | 48 | Create a hidden sensor, reviewed Factory renderer and storage; release acquired resources on failure. |
| `Group2Capture.begin_episode` | Method | 93 | Open storage for one episode while retaining stream-wide frame numbering. |
| `Group2Capture.capture` | Method | 97 | Synchronously drive one paired capture and return its published frame record. |
| `Group2Capture.record_transition` | Method | 104 | Link the captured frame, action and next-step telemetry; write unavailable measurements as JSON null. |
| `Group2Capture.end_episode` | Method | 114 | Finalize the current storage episode, preserving whether it completed or stopped early. |
| `Group2Capture.close` | Method | 118 | Release the sensor widget, camera and storage; attempt later releases even if an earlier one fails. |
| `Group2Capture._initialize_sensor_viewport` | Method | 136 | Create/synchronize the sensor camera and bind a hidden, independent render product while frozen. |
| `Group2Capture._initialize_factory` | Method | 153 | Configure the reviewed renderer to capture only paired RGB from the independent sensor viewport. |
| `Group2Capture._freeze_physics` | Method | 166 | Return the shared Isaac physics/display guard and its synchronous restoration update. |
| `Group2Capture._capture_frame_steps` | Method | 174 | Yield rendering updates, publish only after freeze validation, and record ordinary capture failures. |
| `Group2Capture._build_frame_record` | Method | 213 | Build the pre-render record with unchanged fields/order and an isolated single-Inspector truth snapshot. |
| `Group2Capture._prepare_sensor_frame` | Method | 228 | Check truth/snapshot agreement, synchronize the camera and prepare staging/calibration while frozen. |
| `Group2Capture._group2_alignment` | Method | 254 | Build actual camera/pair schema fields after freeze validation. |
| `load_verified_factory_class.capture_import` | Nested function | 315 | Isolate the verified helper import. |
| `load_verified_factory_class` | Function | 300 | Verify the external replicator.py hash before executing its bytes and returning ReplicatorManager. |
| `build_viewport_factory_class` | Function | 331 | Create a Factory subclass bound to the sensor viewport, replacing the timeline-stopping movie backend. |
| `build_viewport_factory_class.ViewportFactory.initialize` | Method | 337 | Bind the reviewed Factory interface to the sensor dimensions/product without creating another. |
| `build_viewport_factory_class.ViewportFactory.capture_pair_steps` | Method | 346 | Capture RT then PT for one frame ID; the outer Isaac guard owns display restoration. |
| `build_viewport_factory_class.ViewportFactory._capture_renderer_steps` | Method | 354 | Apply one renderer's parameters, wait for its actual camera view and save a complete PNG. |
| `_write_viewport_png_steps` | Function | 385 | Request one new PNG, yield until readback/file completion and return its path after full decoding. |

<a id="group2-storage"></a>

### 3.23. `interface/group2/group2_storage.py`

**Source:** [interface/group2/group2_storage.py](../interface/group2/group2_storage.py) · 549 lines · 22 functions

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
| `Group2Storage.begin_episode` | Method | 108 | Apply retention within the matching capture-cadence group, then publish a new episode identity and initialize its flight_data.csv. |
| `Group2Storage.prepare_frame` | Method | 137 | Return an empty incoming directory for the next Factory RT/PT capture. |
| `Group2Storage.commit_pair` | Method | 145 | Validate and publish a complete pair, append its archive row, then recycle live files. |
| `Group2Storage.end_episode` | Method | 199 | Persist completed/interrupted status without deleting the episode's saved images. |
| `Group2Storage.close` | Method | 208 | Mark an unfinished episode interrupted, clear live files and release writer locks. |
| `Group2Storage._initialize_live_cache` | Method | 225 | Validate ownership before replacing the latest pointer and abandoned staging. |
| `Group2Storage._prepare_episode_retention` | Method | 243 | Validate matching archives, advance their sequence and evict before admitting an episode. |
| `Group2Storage._publish_pair_files` | Method | 282 | Stage both PNGs with metadata, publish any archive first, then publish the live directory. |
| `Group2Storage._remove_storage_path` | Method | 301 | Validate the full owned subtree before removal, rejecting links and Windows junctions. |
| `read_latest` | Function | 318 | Return one record and both PNG byte strings, or None during cache turnover. |
| `run_archives` | Function | 338 | List registered per-run archives by sequence; leave legacy and unrelated folders untouched. |
| `flight_data_row` | Function | 362 | Flatten one verified image-pair record into CSV fields, preserving target-relative body units, XYZW attitude, episode ID and phase. |
| `initialize_flight_csv` | Function | 398 | Create and flush the header inside a new episode's staging directory. |
| `append_flight_row` | Function | 406 | Append one committed pair under the writer lock; roll back a failed CSV append. |
| `export_episode` | Function | 421 | Atomically rebuild a stopped episode's CSV, including after a writer crash. |
| `validate_storage_path` | Function | 470 | Return a child path inside the resolved root, rejecting links, junctions and escapes. |
| `_is_link_or_junction` | Function | 490 | Recognize symbolic links and Windows reparse points before filesystem operations. |
| `_write_json_atomic` | Function | 496 | Write finite JSON to a checked temporary file, then atomically replace its destination. |
| `_acquire_writer_lock` | Function | 505 | Acquire a nonblocking OS file lock and close its handle if another writer holds it. |
| `_is_finite_number` | Function | 529 | Accept finite Python integers/floats while excluding booleans. |
| `main` | Function | 536 | Export one stopped archive and report a concise CLI error without replacing a valid table. |

<a id="dashboard-scripted"></a>

### 3.24. `interface/dashboard/dashboard_policy/dashboard_scripted.py`

**Source:** [interface/dashboard/dashboard_policy/dashboard_scripted.py](../interface/dashboard/dashboard_policy/dashboard_scripted.py) · 130 lines · 2 functions

**Responsibility:** Expose Scripted control descriptors from shared settings.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `default_config` | Function | 112 | Select supported editable/derived fields from the core dataclass without duplicating defaults. |
| `describe_controls` | Function | 118 | Return a fresh JSON descriptor, adding limits/defaults from the same tables used by validation. |

### 3.25. `interface/dashboard/dashboard_policy/dashboard_ppo.py`

**Source:** [interface/dashboard/dashboard_policy/dashboard_ppo.py](../interface/dashboard/dashboard_policy/dashboard_ppo.py) · 12 lines · 0 functions

**Responsibility:** Describe PPO checkpoint input, inference guidance and unavailable controls as data for the shared form.

**Policy use:** `PPO`.

**Reading order:** Module explanation → DESCRIPTOR configuration.

**Functional flow**

1. `dashboard_config.describe_policies()` copies `DESCRIPTOR`, adds registry availability and exposes it through the common /api/config route. The same frontend renders the result.
2. This is a data-only module: it defines no functions and does not copy the page or implement PPO inference.

**Function reference**

No handwritten functions. `DESCRIPTOR` is the module's public configuration object.

<a id="dashboard-config"></a>

### 3.26. `interface/dashboard/dashboard_config.py`

**Source:** [interface/dashboard/dashboard_config.py](../interface/dashboard/dashboard_config.py) · 504 lines · 16 functions

**Responsibility:** Validate run configuration against the shared parameter registry.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `defaults` | Function | 68 | Return an independent JSON-ready configuration, with motion fields linked by core formulas. |
| `motion_profiles` | Function | 76 | Expose scene-specific physical inputs to the UI; all limits derive from the same core configuration. |
| `validate_config` | Function | 103 | Resolve defaults/legacy fields and validate the complete contract without mutating caller input. |
| `describe_policies` | Function | 132 | Describe all policy buttons and implemented forms without importing native engines or models. |
| `load_config` | Function | 146 | Read one UTF-8 JSON file and validate its contents without checking workstation asset existence. |
| `mission_config` | Function | 151 | Build a core configuration from validated UI fields while preserving unspecified base parameters. |
| `apply_to_args` | Function | 172 | Resolve CLI-only and JSON runs through the same defaults, ranges and linked motion formulas. |
| `_build_default_config` | Function | 284 | Build an owned base configuration; callers link motion fields only after their inputs are final. |
| `_normalize_config_input` | Function | 320 | Copy the input once, remove retired scheduling fields and upgrade minutes to exact control steps. |
| `_merge_config_fields` | Function | 387 | Merge the already-owned input copy into defaults and reject unknown fields with their full path. |
| `_validate_run_settings` | Function | 403 | Check scene/policy selection, integer run limits and top-level boolean switches. |
| `_validate_parameter_sections` | Function | 417 | Validate shared and policy-owned ranges, retaining inactive fields and legacy overrides. |
| `_apply_linked_motion_settings` | Function | 439 | Write torque/braking outputs using flight_math; do not duplicate physical formulas here. |
| `_validate_capture_settings` | Function | 456 | Validate capture switches, cadence, retention and image settings; disable capture when streaming is off. |
| `_validate_asset_paths` | Function | 477 | Check path text, delegate model requirements and optionally require the external Factory directory. |
| `_validate_number` | Function | 492 | Reject booleans/non-finite values and enforce bounds before returning the required numeric type. |

### 3.27. `interface/dashboard/dashboard_web.py`

**Source:** [interface/dashboard/dashboard_web.py](../interface/dashboard/dashboard_web.py) · 293 lines · 18 functions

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
| `make_server` | Function | 44 | Create an unstarted server with its own request token, handler and bounded image-pair cache. |
| `make_server.DashboardRequestHandler.do_GET` | Method | 59 | Read configuration, flight results, images, downloads or a static page. |
| `make_server.DashboardRequestHandler.do_POST` | Method | 63 | Create a flight or send a control command after owner/origin/token checks. |
| `make_server.DashboardRequestHandler._handle_request` | Method | 67 | Validate once, dispatch by method and preserve the existing HTTP error responses. |
| `make_server.DashboardRequestHandler._dispatch_get` | Method | 90 | Select a read endpoint and delegate image/file transfer to the response helpers. |
| `make_server.DashboardRequestHandler._dispatch_post` | Method | 137 | Read a bounded JSON body and delegate flight creation/control to FlightTasks. |
| `make_server.DashboardRequestHandler._send_pair_manifest` | Method | 160 | Pin both image byte strings before returning URLs for the same episode/control step. |
| `make_server.DashboardRequestHandler._send_pinned_image` | Method | 178 | Serve cached RT or PT bytes; an expired or different-run key requires a fresh manifest. |
| `make_server.DashboardRequestHandler._send_artifact_download` | Method | 187 | Stream an approved artifact in bounded chunks using the opened file's initial size. |
| `make_server.DashboardRequestHandler._send_static_file` | Method | 202 | Resolve a page beneath dashboard_static and reject missing or escaping paths. |
| `make_server.DashboardRequestHandler._validate_request` | Method | 212 | Check connection ownership and loopback Host; writes also require matching origin/token. |
| `make_server.DashboardRequestHandler._send_headers` | Method | 226 | Write shared HTTP status and security/cache headers, leaving the header block open. |
| `make_server.DashboardRequestHandler._send_bytes` | Method | 236 | Finish response headers and send bytes with an exact Content-Length. |
| `make_server.DashboardRequestHandler._send_json` | Method | 242 | Serialize recorder-normalized JSON without non-finite JSON numbers. |
| `make_server.DashboardRequestHandler.log_message` | Method | 247 | Suppress BaseHTTPRequestHandler access logging for dashboard polling requests. |
| `run_server` | Function | 256 | Serve requests, poll flight status and release HTTP resources on exit or failed startup. |
| `run_server.poll_flight_status` | Nested function | 263 | Refresh scheduler state periodically until shutdown; report polling errors and continue. |
| `run_server.request_server_shutdown` | Nested function | 271 | Request shutdown from another thread so the serving thread cannot deadlock on itself. |

<a id="dashboard-flights"></a>

### 3.28. `interface/dashboard/dashboard_flights.py`

**Source:** [interface/dashboard/dashboard_flights.py](../interface/dashboard/dashboard_flights.py) · 519 lines · 25 functions

**Responsibility:** Manage flight records, read results and apply cooperative pause/resume/stop commands.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `FlightTasks.__init__` | Method | 52 | Create the record root and backend; allow an isolated scheduler transport. |
| `FlightTasks.execute` | Method | 63 | Return the backend command transport used by scheduler operations. |
| `FlightTasks.execute` | Method | 68 | Replace the command transport without replacing task state. |
| `FlightTasks.capabilities` | Method | 72 | Describe available backends, browser streaming and implemented policy choices. |
| `FlightTasks.start` | Method | 92 | Validate settings, persist a task and submit its GPU Slurm worker exactly once. |
| `FlightTasks.control` | Method | 135 | Publish a worker command; only cancel jobs that have not started executing. |
| `FlightTasks.poll` | Method | 166 | Periodically reconcile owned Slurm workers and retain historical result records. |
| `FlightTasks.get` | Method | 183 | Combine a task record with worker status, manifest and validated stream ports. |
| `FlightTasks.list` | Method | 228 | Return at most 100 task views, newest by creation time rather than file modification. |
| `FlightTasks.telemetry` | Method | 232 | Read complete JSONL records from a byte cursor, optionally stopping at an episode boundary. |
| `FlightTasks.artifact_path` | Method | 266 | Resolve an allowed download under its managed metrics or log directory. |
| `FlightTasks.latest_pair` | Method | 288 | Return this run's latest managed RGB pair, falling back to its retained archives. |
| `FlightTasks.archives` | Method | 311 | List current and historical image episodes, marking which belong to this run. |
| `FlightTasks._run_directory` | Method | 347 | Resolve current and historical flight paths through the shared storage contract. |
| `FlightTasks._recent_run_ids` | Method | 351 | Select the newest durable IDs without reading display-only worker artifacts. |
| `FlightTasks._poll_slurm_worker` | Method | 359 | Reconcile scheduler state with durable worker completion, preserving partial results. |
| `FlightTasks._capture_run_id` | Method | 392 | Read the capture run basename from its manifest, accepting Windows and POSIX paths. |
| `FlightTasks._read_retained_pair` | Method | 398 | Choose the newest archived episode/step for this run and read both validated RGB files. |
| `FlightControl.__init__` | Method | 433 | Bind the command file and install cooperative stop handlers on the main thread. |
| `FlightControl.request` | Method | 448 | Publish lifecycle state or a one-shot maneuver bound to the current episode and retreat. |
| `FlightControl.consume_flight_request` | Method | 472 | Read a maneuver once; rejected or superseded requests are never retried after phase changes. |
| `FlightControl.command` | Method | 480 | Read the latest command; a process signal overrides it with an irreversible stop. |
| `FlightControl.checkpoint` | Method | 491 | Block at a paused step, service display updates and return whether flight may continue. |
| `FlightControl.close` | Method | 512 | Restore every process signal handler replaced by this control instance. |
| `FlightControl._request_stop_from_signal` | Method | 517 | Latch a stop request; saving and shutdown occur later at the worker's control boundary. |

<a id="dashboard-workstation"></a>

### 3.29. `interface/dashboard/dashboard_workstation.py`

**Source:** [interface/dashboard/dashboard_workstation.py](../interface/dashboard/dashboard_workstation.py) · 612 lines · 26 functions

**Responsibility:** Start owned Dashboard APIs and dispatch headless or WebRTC Slurm flight workers.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `ensure_session` | Function | 41 | Reuse this checkout's API or submit one CPU job, then verify its live identity and port. |
| `open_api_session` | Function | 78 | Validate the recorded CPU allocation and hold its lock while yielding HTTP server settings. |
| `stop_session` | Function | 109 | Stop this checkout's verified CPU API; leave flight workers and saved results intact. |
| `WorkstationBackend.submission_guard` | Method | 170 | Serialize Dashboard and CLI submissions sharing one result root across Linux processes. |
| `WorkstationBackend.submit_flight` | Method | 176 | Save settings and submit one headless or streamed GPU job, retaining uncertain submission state. |
| `WorkstationBackend.submit_flight.persist_running` | Nested function | 207 | Save this child's Slurm submission state without replacing the other comparison children. |
| `WorkstationBackend.output_folder` | Method | 242 | Resolve current metrics or historical results; external paths are restricted to the retired archive root. |
| `WorkstationBackend.image_paths` | Method | 253 | Return retention/cache roots from managed layouts, never worker status paths. |
| `WorkstationBackend._worker_config` | Method | 266 | Copy settings for one scene; disable Simple capture without changing the original configuration. |
| `StreamLease.__init__` | Method | 281 | Keep the ownership socket open for the lifetime of the streaming worker. |
| `StreamLease.acquire` | Method | 286 | Reserve one cross-user slot whose actual TCP and UDP ports are both free. |
| `StreamLease.close` | Method | 307 | Release the abstract-socket reservation when its streaming worker has exited. |
| `resolve_stream_host` | Function | 312 | Resolve the worker's Tailscale IPv4 address or validate an explicit connection address. |
| `stream_worker` | Function | 328 | Own a GPU job's stream ports, run Isaac, and save startup failures without losing flight results. |
| `stream_worker.request_worker_stop` | Nested function | 360 | Request save-and-stop at the next control boundary, including during startup. |
| `_submit_api_job` | Function | 388 | Persist submission intent before sbatch; distinguish rejected and ambiguous outcomes. |
| `_wait_for_api_ready` | Function | 425 | Wait for a verified health response, reporting state changes without resubmitting. |
| `_read_api_job_state` | Function | 450 | Read the API job from queue/accounting and reject another member's record. |
| `_verified_api_port` | Function | 470 | Accept a ready port only when its live health response matches the saved service identity. |
| `write_json` | Function | 497 | Atomically write service JSON into an existing directory using exclusive temporary creation. |
| `exclusive_file` | Function | 513 | Hold a nonblocking POSIX lock for the complete launch or API service lifetime. |
| `private_service_directory` | Function | 528 | Validate member-owned, unlinked directories and enforce private service permissions. |
| `default_output_root` | Function | 546 | Use one personal scratch root on the workstation; keep local previews inside the package. |
| `connection_uid` | Function | 555 | Read the connecting SSH user's Linux TCP socket UID for loopback HTTP ownership checks. |
| `connection_uid.proc_socket_address` | Nested function | 558 | Encode IPv4 host/port in the byte order used by Linux /proc/net/tcp. |
| `main` | Function | 577 | Dispatch existing shell flags; reserve stdout for the startup port or streamed worker output. |

### 3.30. `launchers/run_autonomous.py`

**Source:** [launchers/run_autonomous.py](../launchers/run_autonomous.py) · 384 lines · 7 functions

**Responsibility:** Start Isaac and execute one autonomous inspection run.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `run_headless_episodes` | Function | 42 | Execute a managed headless batch with real bounded concurrency and unchanged per-episode physics. |
| `run_headless_episodes.execute_episode` | Nested function | 69 | Start the existing native launcher with this episode's seed and its own Kit cache. |
| `main` | Function | 140 | Control an existing flight, or launch Isaac and run episodes before closing the application. |
| `_prepare_isaac_runtime` | Function | 188 | Record the selected Isaac versions and configure one versioned Kit cache before app startup. |
| `build_parser` | Function | 217 | Build shared project arguments; main adds Isaac options after importing AppLauncher. |
| `_positive_int` | Function | 367 | Parse a strictly positive integer for counts and capture/display intervals. |
| `_nonnegative_int` | Function | 375 | Parse a nonnegative integer, retaining zero as the disabled-abort value. |

<a id="run-dashboard"></a>

### 3.31. `launchers/run_dashboard.py`

**Source:** [launchers/run_dashboard.py](../launchers/run_dashboard.py) · 40 lines · 1 functions

**Responsibility:** Start the Dashboard HTTP API directly or within a verified workstation CPU API session.

**Policy use:** `Shared`.

**Reading order:** Import-root setup → main → `__main__`.

**Functional flow**

1. Direct mode parses output/port options and calls `dashboard_web.run_server()`. Internal --serve mode holds `open_api_session()` around the same server and releases its lock on exit.
2. This entry starts HTTP, not a flight or CPU job submission. The shell launcher manages CPU submission/reuse; Start run requests a flight, and the common Slurm backend remain in use.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `main` | Function | 18 | Start HTTP with local options or keep the workstation session lock for the entire server lifetime. |

### 3.32. `autonomous/behavior_cloning/flight_cases.py`

**Source:** [autonomous/behavior_cloning/flight_cases.py](../autonomous/behavior_cloning/flight_cases.py) · 316 lines · 11 functions

**Responsibility:** Shared experiment contract, deterministic cases and legal maneuver command scheduling.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `validate_experiment` | Function | 32 | Return an owned, strict experiment; reject unknown parameters, impossible commands and invalid seeds. |
| `load_experiment` | Function | 110 | Load a UTF-8 plan without starting an engine or creating output. |
| `scenario_suite` | Function | 115 | Build fractional-base-step assessment cases or historical varied-delay cases. |
| `selected_scenarios` | Function | 166 | Balance requested families in suite order, sharing exactly the worker's case allocation. |
| `ScenarioScheduler.__init__` | Method | 182 | Own a validated plan and episode-local schedule state. |
| `ScenarioScheduler.begin_episode` | Method | 189 | Reset dwell and event history for the requested one-based episode. |
| `ScenarioScheduler.before_step` | Method | 204 | Schedule commands on the base clock and extend the physical deadline only for an active cycle. |
| `ScenarioScheduler._issue_command` | Method | 220 | Issue one legal command; leave unsupported or unexecuted requests visible in the receipt. |
| `ScenarioScheduler.after_step` | Method | 264 | Credit actual cycle steps, enforce timeouts, and retain events needed by the next command. |
| `ScenarioScheduler.budget_status` | Method | 294 | Expose both clocks without changing CSV steps or time-based assessment metrics. |
| `ScenarioScheduler.end_episode` | Method | 304 | Record schedule completion separately from physical maneuver success and normal episode termination. |

### 3.33. `autonomous/behavior_cloning/flight_evaluation.py`

**Source:** [autonomous/behavior_cloning/flight_evaluation.py](../autonomous/behavior_cloning/flight_evaluation.py) · 314 lines · 9 functions

**Responsibility:** Shared physical flight indicators, fixed conditions and result aggregation.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `AcceptanceLimits.for_mission` | Method | 33 | Freeze a physical-vehicle starting bar before search, retaining all geometric/safety requirements. |
| `AcceptanceLimits.__post_init__` | Method | 51 | Reject invalid limits before any flight is launched. |
| `FlightAssessment.__init__` | Method | 67 | Start an independent assessment for one episode. |
| `FlightAssessment.append` | Method | 94 | Observe one completed physical step; detect gaps and measure continuous in-tolerance hover time. |
| `FlightAssessment._measure_reference_coverage` | Method | 149 | Measure visited patches at one frozen angle, reusing core visibility geometry without editing telemetry. |
| `FlightAssessment.finish` | Method | 164 | Return objective and explicit signed constraints (<=0 feasible), preserving failed-flight evidence. |
| `aggregate_assessments` | Function | 226 | Summarize diagnostic Policy rewards and worst constraints; compare_flight_times owns candidate ranking. |
| `compare_flight_times` | Function | 239 | Rank matched measured cases by 50% worst-family and 50% mean-family time ratios. |
| `candidate_rank` | Function | 309 | Prefer lower evaluation values, then lower errors/effort; retain historical reward ranking for reads. |

### 3.34. `autonomous/behavior_cloning/p1_automl_search.py`

**Source:** [autonomous/behavior_cloning/p1_automl_search.py](../autonomous/behavior_cloning/p1_automl_search.py) · 379 lines · 11 functions

**Responsibility:** Stage 1 teacher configuration, constrained TPE, measured baseline comparison and qualification.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `example_settings` | Function | 40 | Build an ideal-wrench study with scene-specific mass/inertia-scaled actuator ranges. |
| `validate_settings` | Function | 59 | Freeze objective/scenario definitions and restrict search to registered control/planning/actuator bounds. |
| `optimization_settings` | Function | 111 | Resolve UI search choices into a frozen study while preserving physical and acceptance requirements. |
| `run_study` | Function | 131 | Search and qualify a teacher using the caller's runner; retain resumable measured artifacts. |
| `create_sampler` | Function | 232 | Create constrained TPE; objective and feasibility come from measured flight results. |
| `ParameterSearch.__init__` | Method | 248 | Open an identical study or create a fresh one with the current controller as its first trial. |
| `ParameterSearch.ask` | Method | 297 | Return a persisted pending proposal or sample the next bounded parameter combination. |
| `ParameterSearch.record_attempt` | Method | 324 | Retain a native attempt separately from scientific results. |
| `ParameterSearch.tell` | Method | 336 | Record a measured objective and all signed constraint margins, then update the sampler. |
| `ParameterSearch.best` | Method | 363 | Select an actually feasible measurement; predicted performance never qualifies a teacher. |
| `ParameterSearch._save` | Method | 375 | Publish a complete JSON progress receipt atomically. |

### 3.35. `autonomous/behavior_cloning/bc_model.py`

**Source:** [autonomous/behavior_cloning/bc_model.py](../autonomous/behavior_cloning/bc_model.py) · 193 lines · 12 functions

**Responsibility:** One causal feature/history contract, small MLP and validated checkpoint loader.

**Functional flow**

Freeze physics and normalization units. HistoryEncoder joins the 18-D observation, phase, public guidance and previous command into 44-value frames, zero-padding on reset. BCNetwork standardizes these inputs and returns six Tanh commands. Load tensor-only checkpoints with matching feature and physical fingerprints.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `mission_contract` | Function | 32 | Freeze physics, action scaling and observation units; omit reward weights and episode duration. |
| `contract_hash` | Function | 38 | Hash a JSON-compatible contract deterministically, including nested inertia and axis definitions. |
| `HistoryEncoder.__init__` | Method | 48 | Keep physical scaling and a bounded causal window; all state is reset between episodes. |
| `HistoryEncoder.input_size` | Method | 57 | Return the flattened feature size recorded in every dataset and checkpoint. |
| `HistoryEncoder.reset` | Method | 61 | Clear all episode history or only selected vector-environment rows. |
| `HistoryEncoder.encode` | Method | 70 | Append current pre-action state/context; include only the preceding command, never the label. |
| `HistoryEncoder.record_action` | Method | 116 | Retain an owned copy of the current command for the following feature frame. |
| `BCNetwork.__init__` | Method | 130 | Construct the MLP and checkpointed training-only normalization buffers. |
| `BCNetwork.forward` | Method | 146 | Normalize using training statistics and return six bounded commands per sample. |
| `read_checkpoint` | Function | 151 | Read and validate one tensor-only checkpoint on CPU before configuring the flight environment. |
| `model_from_checkpoint` | Function | 177 | Construct one inference network from a validated payload and strictly check all tensor shapes. |
| `load_checkpoint` | Function | 189 | Load a checkpoint for standalone inference/test callers that do not need mission setup first. |


### 3.36. `autonomous/behavior_cloning/p2_dataset.py`

**Source:** [autonomous/behavior_cloning/p2_dataset.py](../autonomous/behavior_cloning/p2_dataset.py) · 225 lines · 11 functions

**Responsibility:** Save dense, pre-action expert examples separately from flight CSVs and load verified episode shards.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `merge_demonstration_batches` | Function | 22 | Join isolated native case recordings in requested order, preserving admission and shard hashes. |
| `write_json` | Function | 51 | Publish complete experiment metadata atomically; reject nonfinite JSON numbers. |
| `DemonstrationWriter.__init__` | Method | 61 | Create a fresh dataset; existing files are never appended or overwritten accidentally. |
| `DemonstrationWriter.begin_episode` | Method | 84 | Start a new contiguous shard and clear all previous state/action history. |
| `DemonstrationWriter.before_action` | Method | 91 | Copy the teacher input and command before physics; commit only after that physical step succeeds. |
| `DemonstrationWriter.after_step` | Method | 107 | Commit the pre-action pair after the corresponding physical step completes. |
| `DemonstrationWriter.end_episode` | Method | 115 | Publish an episode shard and its qualification; incomplete/unsafe examples remain excluded by default. |
| `DemonstrationWriter.close` | Method | 143 | Preserve a partial shard after interruption and finalize the dataset status without deleting evidence. |
| `DemonstrationWriter._publish` | Method | 150 | Replace the manifest only after referenced episode files have been written. |
| `load_demonstrations` | Function | 155 | Load only completed qualified shards; verify hashes, shapes, finite values and contiguous control steps. |
| `reframe_demonstrations` | Function | 210 | Rebuild causal windows from each shard's current frame; reset padding at every episode boundary. |

### 3.37. `autonomous/behavior_cloning/p3_train.py`

**Source:** [autonomous/behavior_cloning/p3_train.py](../autonomous/behavior_cloning/p3_train.py) · 231 lines · 7 functions

**Responsibility:** One-model training, shared prepared data and reserved action evaluation.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `split_episodes` | Function | 23 | Keep every episode sharing an initial-state seed in one split; never split neighboring control rows. |
| `PreparedTrainingData.__init__` | Method | 38 | Validate shards once, retain immutable current frames, and freeze seed-disjoint partitions. |
| `PreparedTrainingData.tensors` | Method | 63 | Prepare windows lazily; changing history drops the previous cache without changing the split. |
| `train_candidate` | Function | 79 | Train one MLP configuration; select its best validation epoch and optionally measure reserved test error. |
| `evaluate_actions` | Function | 176 | Measure unweighted per-component and per-phase errors on an entire held-out split. |
| `evaluate_final_test` | Function | 190 | Evaluate the selected checkpoint once using its frozen seed split; never use this to rank candidates. |
| `main` | Function | 207 | Parse offline training options; use a fresh output directory for each reproducible training run. |

### 3.38. `autonomous/controllers/bc_controller.py`

**Source:** [autonomous/controllers/bc_controller.py](../autonomous/controllers/bc_controller.py) · 46 lines · 3 functions

**Responsibility:** Learned BC inference for every mission phase using the shared feature encoder.

**Functional flow**

Validate checkpoint physics against the fully assembled mission. Reset history with the episode, encode current state/guidance and evaluate the MLP. Retain its command for the next causal frame and return the same six bounded action components used by the common runtime; no Scripted maneuver substitution.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `BCFlightController.__init__` | Method | 18 | Check dynamics/units before any inference and prepare the same encoder used for demonstrations. |
| `BCFlightController.reset` | Method | 32 | Clear per-episode history, including previous actions and any optional vector reset mask. |
| `BCFlightController.act` | Method | 37 | Predict six normalized world-axis commands using explicit public mission guidance. |


### 3.39. `interface/isaac/isaac_policy/isaac_bc.py`

**Source:** [interface/isaac/isaac_policy/isaac_bc.py](../interface/isaac/isaac_policy/isaac_bc.py) · 56 lines · 3 functions

**Responsibility:** BC checkpoint/configuration connection to the common native runtime.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `resolve_checkpoint` | Function | 10 | Require a single local model file; model deserialization is deferred to the flight worker. |
| `configure_mission` | Function | 22 | Restore trained force, torque, speed, cruise and planner settings before scene-contract validation. |
| `create_controller` | Function | 45 | Attach the learned policy to shared PhysX execution with no automatic Scripted maneuver substitution. |

### 3.40. `interface/dashboard/dashboard_policy/dashboard_bc.py`

**Source:** [interface/dashboard/dashboard_policy/dashboard_bc.py](../interface/dashboard/dashboard_policy/dashboard_bc.py) · 13 lines · 0 functions

**Responsibility:** BC policy registration and playback capabilities. The BC workbench owns learning forms; shared flight controls remain common.

**Functional flow**

DESCRIPTOR enables checkpoint input, explains learned maneuver actions and disables ja-thrust because the trained actuator budget is restored by the worker. It adds no separate page, physics or trainer.

This module contains the policy-neutral form descriptor, with no functions.


### 3.41. `launchers/run_cli.py`

**Source:** [launchers/run_cli.py](../launchers/run_cli.py) · 87 lines · 2 functions

**Responsibility:** Standard-library local/SSH transport. User values travel as JSON data; no physics or ML logic.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `main` | Function | 17 | Forward Windows requests to the workstation, or execute the shared server-side command handler. |
| `forward_request` | Function | 59 | Send JSON on SSH stdin; quote only the remote directory and installed interpreter in shell syntax. |

### 3.42. `interface/cli_runtime.py`

**Source:** [interface/cli_runtime.py](../interface/cli_runtime.py) · 409 lines · 11 functions

**Responsibility:** Resolve CLI commands through shared Dashboard configuration and task managers; no physics or ML algorithms.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `build_parser` | Function | 31 | Reuse native flight options and add workflow/resource operations; omitted values stay omitted. |
| `execute_cli` | Function | 95 | Validate on the execution host, then submit through the same managers used by the browser. |
| `default_cli_output_root` | Function | 199 | Keep CLI results in personal scratch, independently of the Dashboard's root override. |
| `flight_config` | Function | 206 | Apply explicit CLI values to a saved/default flight, then reuse the native validation/formulas. |
| `learning_body` | Function | 273 | Map stage options to the browser's request contract; reject flight options instead of ignoring them. |
| `_learning_flight_config` | Function | 316 | Show inherited mission settings without loading datasets or deserializing a model. |
| `_authored_study` | Function | 342 | Load frozen settings and plan resources for an authored or resumed stage-1 study. |
| `_learning_history` | Function | 363 | Read bounded durable timing records without creating a manager/output directory for dry-run. |
| `_watch` | Function | 371 | Print changed measured progress only; never invent percentages or stop a job on Ctrl+C. |
| `_print` | Function | 400 | Emit inspectable JSON for people and AI CLI clients. |
| `_boolean` | Function | 405 | Accept human-friendly numeric/JSON boolean spellings without Python's bool('0') trap. |

## Published integration contract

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


### 3.43. `interface/dashboard/dashboard_learning.py`

**Source:** [interface/dashboard/dashboard_learning.py](../interface/dashboard/dashboard_learning.py) · 689 lines · 21 functions

**Responsibility:** Validate learning requests, own job lifecycle and present recorded progress; no flight or model logic.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `validate_learning_settings` | Function | 45 | Bound user-editable workflow options before creating a job or invoking native code. |
| `learning_base_config` | Function | 81 | Resolve the same scene defaults used by the worker without loading Torch, Optuna or Isaac. |
| `estimate_learning_time` | Function | 88 | Plan one allocation from bounded work, input metadata and completed same-resource stage timings. |
| `prepare_learning_request` | Function | 173 | Resolve a browser or CLI request once, including artifact identity and automatic time budgeting. |
| `optimization_summary` | Function | 193 | Present frozen search receipts or a verified teacher's executable parameters, never live form edits. |
| `training_summary` | Function | 234 | Present recorded model choices and search ranges, distinguishing action-error and flight selection. |
| `assessment_allocations` | Function | 288 | Expose per-policy case counts from the same suite prefix used by actual worker flights. |
| `model_assessment_plan` | Function | 302 | Read the model's verified teacher lineage; missing legacy lineage cannot supply a saved plan. |
| `comparison_maneuver_outcomes` | Function | 314 | Enrich in-memory display episodes from recorded cases without rewriting comparison artifacts. |
| `LearningTasks.__init__` | Method | 329 | Share the API's ownership lock, root and scheduler rather than creating a second service. |
| `LearningTasks.overview` | Method | 336 | Return actual job history and registered results; no synthetic progress or metrics. |
| `LearningTasks.has_active_job` | Method | 378 | Check durable learning job state before either learning or live flight claims resources. |
| `LearningTasks.register` | Method | 382 | Register an existing teacher/dataset/model without copying data or loading a model in the API. |
| `LearningTasks.start` | Method | 391 | Freeze inputs and submit one managed task; prepare each GPU workload before execution. |
| `LearningTasks.get` | Method | 453 | Read worker receipts and reconcile vanished/failed jobs without inventing stage completion. |
| `LearningTasks.cancel` | Method | 571 | Cancel this owned allocation; already completed artifacts remain reusable. |
| `LearningTasks.log_tail` | Method | 587 | Include the current stage's actual error, with a bounded coordinator/worker log tail. |
| `LearningTasks.playback` | Method | 600 | Start the chosen BC model in the existing live flight lifecycle, separate from paired assessment. |
| `LearningTasks._folder` | Method | 610 | Resolve current and historical learning paths through the shared storage contract. |
| `flight_batch_progress` | Function | 615 | Read case-level native receipts without loading telemetry or treating a partial flight as complete. |
| `learning_flight_activity` | Function | 646 | Locate the current known workflow batch and expose serial/parallel progress using existing receipts. |

### 3.44. `launchers/run_bc_workflow.py`

**Source:** [launchers/run_bc_workflow.py](../launchers/run_bc_workflow.py) · 40 lines · 1 functions

**Responsibility:** Run requested BC stages inside the current GPU Slurm allocation.

| Function | Line | Purpose |
| --- | --- | --- |
| `main` | 21 | Require a Slurm allocation before invoking any GPU workflow stage. |

### 3.45. `autonomous/environment/parameter_settings.py`

**Source:** [autonomous/environment/parameter_settings.py](../autonomous/environment/parameter_settings.py) · 162 lines · 4 functions

**Responsibility:** Shared flight-control labels, grids, ranges and mission/controller application.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `snap_control_value` | Function | 63 | Align native-unit values to their command grid; angular grids use degree increments. |
| `control_space` | Function | 78 | Resolve a bounded search for every registered controller parameter in this scene. |
| `experiment_mission` | Function | 132 | Apply control limits and cruise context without relaxing the study's baseline safety ceilings. |
| `build_scripted_config` | Function | 148 | Build Scripted parameters from mission limits and optional overrides, recalculating braking distance. |

### 3.46. `autonomous/behavior_cloning/p3_automl_search.py`

**Source:** [autonomous/behavior_cloning/p3_automl_search.py](../autonomous/behavior_cloning/p3_automl_search.py) · 244 lines · 7 functions

**Responsibility:** Search BC training configurations against one frozen dataset split and publish reusable candidates.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `run_training_search` | Function | 24 | Run stage 3 on the allocated GPU and bind its model artifact to the verified dataset lineage. |
| `tune_bc` | Function | 40 | Run or resume mixed-parameter TPE search; retain candidates and reserve the test split untouched. |
| `publish_candidate` | Function | 171 | Copy one completed candidate into the standard model artifact layout and fix its playback path. |
| `candidate_hashes` | Function | 187 | Bind candidate weights and playback metadata to the search receipt before flight selection. |
| `train_search_candidate` | Function | 198 | Train one proposed candidate in an isolated process and report pruning against the same frozen split. |
| `train_search_candidate.report_epoch` | Nested function | 215 | Keep genuine epoch feedback while preventing resumed attempts from overwriting earlier reports. |
| `finish_search_candidate` | Function | 237 | Let the study owner commit one finished candidate before updating its JSON receipt. |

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
`CONTROL_GRIDS` and `snap_control_value()` own resolution/unit conversion; `control_space()` exposes native
steps, validates aligned user ranges and snaps starting values. `suggest_parameters()` samples quantized
Optuna distributions and returns native flight units. `ParameterSearch` uses this same sampler, transforms
its queued baseline, records resolution in study identity and preserves recovery of pending attempts.
The frontend only formats/displays values and commits edits; it does not choose flight parameters.
See HOW_TO_USE.md for the single total-budget control, 12,000-step default and exact search ranges.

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

### 3.47. `autonomous/behavior_cloning/p2_collect_demonstrations.py`

**Source:** [autonomous/behavior_cloning/p2_collect_demonstrations.py](../autonomous/behavior_cloning/p2_collect_demonstrations.py) · 201 lines · 3 functions

**Responsibility:** Plan and collect balanced teacher demonstrations with actual maneuver compensation, replacing only unsafe or incomplete flights.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `collect_demonstrations` | Function | 23 | Balance validated families using actual maneuver compensation; replace only unsafe or incomplete examples. |
| `demonstration_scenarios` | Function | 128 | Freeze varied cycle counts/order and base-clock trigger points; actual flights supply extra steps. |
| `assess_demonstration` | Function | 161 | Admit safe, complete demonstrations without requiring high coverage. |

### 3.48. `autonomous/behavior_cloning/p4_validate_flight.py`

**Source:** [autonomous/behavior_cloning/p4_validate_flight.py](../autonomous/behavior_cloning/p4_validate_flight.py) · 211 lines · 4 functions

**Responsibility:** Stage 4 development-flight selection, final paired assessment and display outcome readouts.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `validate_model` | Function | 24 | Select AutoML candidates on development flights, then assess the winner on untouched final seeds. |
| `assess_model` | Function | 88 | Compare one BC policy and its teacher on identical initial states and maneuver schedules. |
| `maneuver_outcomes` | Function | 151 | Summarize complete requested cycles without changing recorded constraints or flight qualification. |
| `comparison_curve` | Function | 201 | Keep a bounded first-episode display trace; CSV remains the source for full-resolution results. |

### 3.49. `autonomous/behavior_cloning/workflow.py`

**Source:** [autonomous/behavior_cloning/workflow.py](../autonomous/behavior_cloning/workflow.py) · 352 lines · 10 functions

**Responsibility:** Dispatch BC stages and retain verified teacher, dataset and model references.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `artifact_reference` | Function | 42 | Read a user's selected published result and pin its small metadata files by hash. |
| `verify_reference` | Function | 77 | Reject edited metadata after submission; dataset shards and weights are checked by their own loaders. |
| `describe_learning_workload` | Function | 85 | Describe stage work and its independent lanes without moving scheduling into the learning core. |
| `NativeFlightRunner.__init__` | Method | 136 | Keep the native interpreter/arguments separate from the CPU optimizer environment. |
| `NativeFlightRunner.run` | Method | 146 | Run independent cases with measured concurrency, isolated processes and stable output order. |
| `NativeFlightRunner.run.run_case` | Nested function | 167 | Give each native case a separate output and optional demonstration destination. |
| `NativeFlightRunner._run_serial` | Method | 200 | Run real PhysX through run_autonomous; a crash/missing receipt is an infrastructure failure. |
| `NativeFlightRunner._execute_native` | Method | 239 | Track native children so interruption cannot wait indefinitely for an executor's running flights. |
| `NativeFlightRunner._stop_native_workers` | Method | 264 | Prevent later cases from starting and close this runner's active native processes only. |
| `run_workflow` | Function | 289 | Execute requested stages in order; advance only after a reusable result passes its own checks. |

### 3.50. `autonomous/behavior_cloning/automl_settings.py`

**Source:** [autonomous/behavior_cloning/automl_settings.py](../autonomous/behavior_cloning/automl_settings.py) · 103 lines · 4 functions

**Responsibility:** Define BC training choices and the shared TPE sampling helpers for the two AutoML stages.

| Function | Line | Purpose |
| --- | --- | --- |
| `initial_exploration_sets` | 30 | Allocate initial exploration from the total budget; users only choose the total set count. |
| `training_space` | 37 | Validate quantized/categorical BC choices; data splits and evaluation gates stay fixed. |
| `suggest_parameters` | 75 | Sample continuous, quantized or categorical choices and return values in native control units. |
| `require_optuna` | 94 | Load the optional search dependency only in an experiment worker, never during API startup. |

### 3.44. `interface/task_storage.py`

**Source:** [interface/task_storage.py](../interface/task_storage.py) · 101 lines · 7 functions

**Responsibility:** Shared minute task IDs, classified CLI output folders and safe historical lookup.

**Reading order:** Naming contracts → root/layout → task creation and lookup → record discovery → path checks.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `TaskStorage.__init__` | Method | 20 | Resolve a root without creating it, so CLI previews and history reads remain read-only. |
| `TaskStorage.learning_root@get` | Property getter | 28 | Return the destination for new learning tasks and their artifact registry. |
| `TaskStorage.create` | Method | 32 | Reserve a minute-stamped directory atomically; retry numeric suffixes on collisions. |
| `TaskStorage.directory` | Method | 47 | Resolve new or legacy IDs, rejecting ambiguous copies, links and paths outside the root. |
| `TaskStorage.records` | Method | 72 | Find only managed records at known depths; never scan datasets or checkpoint subtrees. |
| `TaskStorage.artifact_registries` | Method | 87 | Include existing Dashboard and CLI learning registries without relocating artifact paths. |
| `TaskStorage._checked` | Method | 92 | Reject symlink/junction traversal in every managed path component beneath this root. |
### 3.51. `gpu/gpu_limits.py`

**Source:** [gpu/gpu_limits.py](../gpu/gpu_limits.py) · 76 lines · 4 functions

**Responsibility:** Read effective account resource limits and validate the same requests for CLI and Dashboard.

**Reading order:** The table follows source definition order; the entry functions delegate to the stated owners.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `account_limits` | Function | 13 | Return the published effective user policy; never substitute a different user's entitlement. |
| `validate_resources` | Function | 31 | Validate requests before submission; the scheduler remains authoritative for availability. |
| `site_plan_rules` | Function | 52 | Read site-published plan knobs without weakening them through process environment overrides. |
| `site_plan_rules.number` | Nested function | 61 | Reject malformed or nonpositive numeric platform settings. |

### 3.52. `gpu/gpu_plan.py`

**Source:** [gpu/gpu_plan.py](../gpu/gpu_plan.py) · 439 lines · 12 functions

**Responsibility:** Measure bounded real workloads, reuse fresh evidence, and validate plans with the site's checker.

| Function | Line | Purpose |
| --- | --- | --- |
| `source_fingerprint` | 31 | Hash the complete application for API reuse, including page assets. |
| `workload_source_fingerprint` | 48 | Hash execution code/assets for the current workload; omit page assets and unrelated learning stages. |
| `workload_identity` | 81 | Bind reusable measurements to code, runtime, account policy and a complete workload description. |
| `official_plan_comment` | 103 | Validate workload agreement and delegate authoritative acceptance to jwst-gpu-plan. |
| `select_plan` | 132 | Select actual measured concurrency under the requested budget; never inflate slices or measurements. |
| `prepare_plan` | 189 | Reuse matching fresh evidence or schedule a bounded interactive profile, then check the derived plan. |
| `load_fresh_profile` | 235 | Reject missing, expired, mismatched or altered evidence without refreshing its measurement time. |
| `measure_workload` | 252 | Measure process VRAM and device utilization while executing real, isolated production-code samples. |
| `_process_children` | 293 | Find descendants of this measurement worker without treating other users' GPU processes as ours. |
| `_gpu_sample` | 310 | Read only the allocated GPU; keep device utilization separate from per-process memory. |
| `_resident_memory_mib` | 332 | Conservatively sum this worker's process RSS, retaining shared pages in each process's footprint. |
| `measure_point` | 345 | Run one real sample per worker concurrently, retaining raw samples and normalized unit durations. |

### 3.53. `gpu/slurm_jobs.py`

**Source:** [gpu/slurm_jobs.py](../gpu/slurm_jobs.py) · 317 lines · 21 functions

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
| `SlurmJobs._run_allocated` | Method | 165 | Keep the allocated CLI in the foreground, print durable progress and retain the complete worker log. |
| `SlurmJobs.capabilities` | Method | 191 | Report scheduler availability without starting a worker. |
| `SlurmJobs.limits` | Method | 195 | Read this account's effective policy on each new request rather than cache stale grants. |
| `SlurmJobs.validate_request` | Method | 199 | Apply account and borrowed-allocation checks shared by every user-facing entry. |
| `SlurmJobs.needs_plan` | Method | 205 | Detect the site's checker or an explicit measured-plan request without invoking a workload. |
| `SlurmJobs.job_command` | Method | 209 | Build one validated argument vector for CPU preparation, measurements or production workers. |
| `SlurmJobs.submit_recorded` | Method | 231 | Persist intent before submission and retain ambiguous outcomes instead of silently retrying. |
| `SlurmJobs.cancel_job` | Method | 254 | Signal or cancel an owned child allocation after checking the scheduler's current owner. |
| `SlurmJobs.request_preparation_stop` | Method | 267 | Ask the coordinator to stop owned children; borrowed allocations never enter this path. |
| `SlurmJobs.partition_time_limit` | Method | 278 | Read MaxTime in minutes; zero is unlimited and None means the limit could not be checked. |
| `SlurmJobs.query_job` | Method | 298 | Read a flight's accounting state, treating an absent record as still pending. |
| `SlurmJobs.cancel_pending` | Method | 309 | Cancel only a still-pending flight job; running workers receive file-based stop requests. |
| `SlurmJobs._execute_command` | Method | 314 | Apply the common timeout/check/output contract through this backend's transport. |

### 3.54. `launchers/run_gpu_task.py`

**Source:** [launchers/run_gpu_task.py](../launchers/run_gpu_task.py) · 295 lines · 10 functions

**Responsibility:** Internal resource coordinator and measured worker entry shared by Dashboard and CLI.

| Function | Line | Purpose |
| --- | --- | --- |
| `describe_workload` | 23 | Translate existing task metadata into real independent units and a bounded resource sample. |
| `run_measurement_unit` | 40 | Exercise the existing numerical trainer or native flight path; never publish samples as accepted results. |
| `coordinate` | 90 | Prepare and submit stages sequentially, retaining one user-facing task and separate child receipts. |
| `coordinate.on_stop` | 100 | Turn coordinator signals into a durable stop, then close only its owned children. |
| `coordinate.update` | 110 | Publish preparation progress independently of flight metrics and BC algorithm progress. |
| `coordinate.cancelled` | 116 | Respect both user cancellation and the coordinator allocation's stopping signal. |
| `coordinate.wait_job` | 120 | Observe one recorded child; allow cooperative flight stop before cancelling a stuck worker. |
| `execute_worker` | 226 | Execute only inside a verified GPU allocation and publish a separate completion receipt. |
| `execute_worker.stop_worker` | 240 | Preserve normal flight stop semantics; interrupted learning retains its stage artifacts. |
| `main` | 267 | Dispatch internal coordination/measurement/worker modes; public options remain in run_cli. |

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
comparisons. Reading history does not launch flights. No DAgger loop has been added.
