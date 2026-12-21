# JWST Code Structure and Function Guide

**Source snapshot:** 16 September 2026 · **31 implementation modules** · **396 handwritten function definitions**

An English companion to the existing Chinese function reference, checked against the current local source. Each Python file's responsibility appears beside it on one line in the tree. Section 2 explains the Group 3 core and the supporting folders; Section 3 provides the detailed reading flows and function tables.

[1. Folder and file structure](#structure) · [2. Folder responsibilities and Group 3 focus](#group3-focus) · [3. Per-module reading flow and function reference](#function-reference)

<a id="structure"></a>

## 1. Folder and file structure

The tree lists authored source, supporting documentation, scripts and resources. Package markers, tests, reference-guide documents, caches and generated run contents are omitted. `output/` is the local result area; workstation launchers can select a different result root.

```text
jwst_code/
├─ autonomous/                                       # Group 3 task, policy and evaluation core
│  ├─ environment/                                   # Primary focus for Group 3 task development; shared across policies
│  │  ├─ definitions.py                              # Define the shared state, task parameters, units, 18-D policy observation, 6-D action and telemetry contracts.
│  │  ├─ flight_math.py                              # Provide shared vector, quaternion, camera, circle-following, braking and applied-action effort calculations without retaining task history.
│  │  ├─ inspection_environment.py                   # Maintain authoritative task state, reset/step evaluation, actuator delay, repeatable maneuvers and telemetry, and provide the shared episode loop.
│  │  ├─ nbv_planner.py                              # Score next-best-view candidates, lock a goal and reselect when its benefit is exhausted or it is reached.
│  │  └─ task_rules.py                               # Own phase, coverage, safety, reward, termination and maneuver-eligibility rules; return results without maintaining a second task history.
│  ├─ controllers/                                   # Policy implementations
│  │  ├─ ppo_controller.py                           # Load a compatible saved PPO actor and perform inference; reuse Scripted for explicit user maneuvers.
│  │  └─ scripted_controller.py                      # Turn shared observations and environment guidance into normalized force/torque actions for inspection, hover, retreat, outer-circle flight and return.
│  ├─ evaluation/                                    # Shared metrics and recording
│  │  ├─ metrics.py                                  # Compute episode statistics through one accumulator shared by live recording and offline telemetry recomputation.
│  │  └─ recorder.py                                 # Write grouped step/episode CSVs, live telemetry and run metadata while delegating numerical summaries to metrics.py.
│  ├─ scenes/
│  │  ├─ README.md
│  │  └─ simple_scene.usd
│  └─ README.md
├─ interface/                                        # Engine, team-data, UI and workstation adapters
│  ├─ isaac/
│  │  ├─ isaac_policy/
│  │  │  ├─ isaac_ppo.py                             # Declare PPO model files and adapt the native environment for core PPO inference.
│  │  │  └─ isaac_scripted.py                        # Validate Scripted-specific inputs and construct the core Scripted controller for the common Isaac runtime.
│  │  ├─ isaac_camera_display.py                     # Manage overview/capture cameras, flight guides, display restoration and physics-safe rendering updates.
│  │  ├─ isaac_physx_bridge.py                       # Connect the shared task to Isaac Lab: load the rigid body, read real state, apply world-frame force/torque and expose native callbacks.
│  │  ├─ isaac_scene_loader.py                       # Assemble Simple or Group 1 scenes and return common object paths, task configuration and reference centers.
│  │  └─ isaac_simulation_adapter.py                 # Assemble environment, selected policy, recording, display and optional capture around the shared core loop.
│  ├─ group1/
│  │  ├─ README.md
│  │  └─ group1_adapter.py                           # Reference Group 1's published scene and translate its validated zone contract into core task configuration.
│  ├─ group2/
│  │  ├─ README.md
│  │  ├─ group2_adapter.py                           # Validate supplied perception predictions against the core state contract and serialize independent truth snapshots for capture.
│  │  ├─ group2_capture.py                           # Capture and publish a matched RT/PT pair at the Inspector's frozen physical pose through Group 2's verified Factory.
│  │  ├─ group2_reader.py                            # Read existing flat Factory datasets and validate paired image, camera and experiment metadata.
│  │  └─ group2_storage.py                           # Own live/archived image storage, retention, safe pair publication and flight_data.csv export.
│  ├─ dashboard/
│  │  ├─ dashboard_policy/
│  │  │  ├─ dashboard_ppo.py                         # Describe PPO checkpoint input, inference guidance and unavailable controls as data for the shared form.
│  │  │  └─ dashboard_scripted.py                    # Describe Scripted form controls, allowed ranges and defaults taken from core configuration.
│  │  ├─ dashboard_static/                           # One shared frontend for all policies
│  │  │  ├─ vendor/
│  │  │  │  ├─ LICENSE.txt
│  │  │  │  ├─ README.md
│  │  │  │  ├─ package.json
│  │  │  │  └─ stream.js
│  │  │  ├─ app.js
│  │  │  ├─ brand.png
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
│  │  ├─ dashboard_flights.py                        # Manage flight records, saved-result access and the shared pause/resume/stop and one-shot maneuver protocol.
│  │  ├─ dashboard_web.py                            # Serve the shared page and HTTP routes for configuration, flight controls, telemetry, images and downloads.
│  │  └─ dashboard_workstation.py                    # Manage CPU API sessions and dispatch flight workers through Slurm or resident seats, including model-file preparation and ownership checks.
│  ├─ seat/
│  │  ├─ seat_client.py                              # Request the current account's team seat, prepare its runtime workspace and communicate with the resident application.
│  │  └─ seat_task.py                                # Schedule and execute the shared simulation inside an already-running Isaac seat without shutting down Kit.
│  └─ policy_registry.py                             # Register policy names, availability, trusted integration modules and the data contract for required model files.
├─ launchers/                                        # Direct Python entry points
│  ├─ run_autonomous.py                              # Provide the simulation CLI: validate options, start/close Isaac or send a control command to an existing flight.
│  └─ run_dashboard.py                               # Start the Dashboard HTTP API directly or within a verified workstation CPU API session.
├─ sbatch/                                           # Workstation submission and startup scripts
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

The tree includes all 31 implementation modules. Full function details follow in Section 3.

<a id="group3-focus"></a>

## 2. Folder responsibilities and Group 3 focus

### 2.1. autonomous/ — Group 3's task, policy and evaluation core

**Start with `autonomous/environment/` to understand or change the inspection task.** It defines what the spacecraft observes, the task rules, navigation goals, maneuver history and how a flight progresses. Develop the policy itself in `controllers/`, and change numerical evaluation or recording in `evaluation/`. These are the main working areas for Group 3; routine algorithm work does not require understanding the Dashboard or seat internals.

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
| [controllers/ppo_controller.py](#ppo-controller) | Compatible saved PPO model loading and action inference. | Uses the same observation/action contract. Explicit Hover/Abort/Return maneuvers reuse Scripted control; normal inspection uses the PPO actor. Training and BC are not implemented here. |
| [evaluation/metrics.py](#metrics) | Cumulative episode measurements and success summaries. | Consumes step telemetry through one accumulator used both online and for CSV recomputation. It calculates results; it does not write the run's output files. |
| [evaluation/recorder.py](#recorder) | Step/episode CSV writing, live telemetry, status and provenance. | Receives actual step records, delegates numerical summaries to metrics.py and saves them. It does not implement a second set of metric formulas. |

`scenes/simple_scene.usd` supplies the basic development scene. The same task and policy code can run against Group 1's published scene through the scene adapter.

**How one control step connects these files**

1. The common loop in `inspection_environment.py` honors control requests and obtains the current observation and guidance. Task data follows the contract in `definitions.py`.
2. The selected controller computes the six action values. Scripted uses navigation/pointing guidance and flight math; PPO normally uses its loaded actor. A planner goal and a controller action are different outputs.
3. The environment applies action limits and delay. The Isaac adapter applies the resulting force/torque, advances physics and supplies the new real state.
4. The environment uses flight math and task rules to evaluate the new state, update maneuver/coverage history and update eligible NBV goals. It then builds the step's telemetry snapshot once.
5. The recorder saves that real step and feeds the metrics accumulator. `telemetry.csv` keeps the flight history; `episodes.csv` keeps one cumulative summary per episode. The loop continues to the requested end even when task success becomes true.

For future PPO/BC development, first use or extend the environment's existing state and observation contract, then implement the model/control behavior in `controllers/`. Changing a policy does not require copying the environment, metrics or interface runtime. A new policy still needs a small registry/form/construction connection; a changed observation, action or model-file contract needs matching adapter updates.

### 2.2. Other folders — engine, team data, interface and launch support

These folders connect the autonomous core to external systems. They handle access, presentation and execution rather than owning a second set of Group 3 flight rules.

| Folder | Responsibility |
| --- | --- |
| `interface/isaac/` | Connect the core to Isaac Lab/PhysX: load scenes, read real body state, apply forces/torques, display cameras and execute the shared flow. Only `isaac_policy/` contains policy-specific construction adapters. |
| `interface/group1/` | Load Group 1's published world/assets and validate zone geometry, then pass those scene values to core rules. Shared across policies. |
| `interface/group2/` | Read external datasets/predictions, capture paired RT/PT images, retain archives and export image-associated records. Shared across policies; it owns no flight policy or NBV history. |
| `interface/dashboard/` | Provide one page/API, settings validation, controls and flight/job management. Only `dashboard_policy/` describes policy-specific controls; the rest is common. |
| `interface/seat/` | Acquire the account's team seat and dispatch the common simulation inside its resident Isaac application. Shared across policies. |
| `launchers/` | Start the common simulation or Dashboard API from Python; pass the selected policy to its registered adapter. |
| `sbatch/` | Start/reuse/stop the CPU API or launch a Slurm WebRTC/headless flight. These scripts handle workstation execution, not flight decisions. |
| `output/` | Store generated run results when the local output root is used. Workstation launchers may select a writable scratch/seat location instead. |

Routine changes to task rules or policy algorithms do not require rewriting these services. If the core's data contract or native-engine requirements change, adjust the affected adapter. See `HOW_TO_USE.md` for startup commands.

<a id="function-reference"></a>

## 3. Per-module reading flow and function reference

Functions follow their definition order in each source file. Qualified names retain their class or enclosing function, and `@get` / `@set` distinguish property accessors. Line numbers refer to this snapshot; use the function name after later edits. Private helpers, constructors, nested functions and protocol methods are included; dataclass-generated methods are not counted as handwritten definitions.

**Reading order** describes how the file is organized. **Functional flow** describes its actual responsibilities and lifecycle, including callbacks, branches and cleanup; it is not an instruction to execute every function in table order. Each source link opens the implementation for complete signatures, defaults and types.

<a id="definitions"></a>

### 3.1. `autonomous/environment/definitions.py`

**Source:** [autonomous/environment/definitions.py](../autonomous/environment/definitions.py) · 393 lines · 10 functions

**Responsibility:** Define the shared state, task parameters, units, 18-D policy observation, 6-D action and telemetry contracts.

**Policy use:** `Shared`.

**Reading order:** Observation/action constants and enums → configuration dataclasses → state/result dataclasses → array helpers → observation and telemetry builders.

**Classes / data structures:** `MissionPhase`, `TerminationCode`, `RewardWeights`, `FreeFlyerConfig`, `ScriptedControllerConfig`, `TargetRelativeState`, `MissionProgress`, `MissionEvaluation`.

**Functional flow**

1. Dataclass construction invokes `FreeFlyerConfig.__post_init__()` to reject invalid parameters. The orbit-radius and angular-braking properties calculate derived values when read.
2. `TargetRelativeState.to_policy_observation()` broadcasts scalar mission signals, then delegates to `build_observation()` and its array helpers. Position, orientation and velocity remain one shared contract for every policy.
3. `build_telemetry()` packages values already calculated by the environment; it does not evaluate the task again. Dataclasses such as `MissionProgress` and `MissionEvaluation` carry results even though their generated constructors are not listed below.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `FreeFlyerConfig.__post_init__` | Method | 158 | Validate physical parameters, step counts and range constraints before a task uses the configuration. |
| `FreeFlyerConfig.abort_orbit_radius_m@get` | Property getter | 196 | Place the holding circle beyond clearance with room remaining inside the outer safety boundary. |
| `FreeFlyerConfig.angular_braking_angle_rad@get` | Property getter | 202 | Return the ideal angular stopping angle plus a fixed 2° allowance, in radians; this is a slowdown region, not a guaranteed hard stop. |
| `TargetRelativeState.to_policy_observation` | Method | 254 | Build (N, 18) observations, broadcasting scalar coverage/abort inputs. |
| `as_float_array` | Function | 299 | Convert numeric or boolean arrays to floats using their existing backend. |
| `_concatenate` | Function | 305 | Join observation components using their existing array backend. |
| `_as_column` | Function | 315 | Turn one (N,) signal into an (N, 1) observation column. |
| `_broadcast_signal` | Function | 321 | Expand one scalar mission signal to the kinematic batch size. |
| `build_observation` | Function | 335 | Assemble (N, 18) policy observations in the OBS_* field order. |
| `build_telemetry` | Function | 381 | Check required fields and package already-computed values in TELEMETRY_FIELDS order, including the observation version; do not recompute task metrics. |

<a id="flight-math"></a>

### 3.2. `autonomous/environment/flight_math.py`

**Source:** [autonomous/environment/flight_math.py](../autonomous/environment/flight_math.py) · 347 lines · 17 functions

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
| `applied_action_effort` | Function | 336 | Integrate the sum of absolute applied force components and torque components over one step, returning translation_effort_ns and attitude_effort_nms; neither is a fuel/energy estimate. |

<a id="task-rules"></a>

### 3.3. `autonomous/environment/task_rules.py`

**Source:** [autonomous/environment/task_rules.py](../autonomous/environment/task_rules.py) · 267 lines · 11 functions

**Responsibility:** Own phase, coverage, safety, reward, termination and maneuver-eligibility rules; return results without maintaining a second task history.

**Policy use:** `Shared`.

**Reading order:** Array helpers → scene-radius configuration → coverage and command/success rules → progress → safety/outcome → cycle completion → termination codes → reward.

**Functional flow**

1. `update_mission_progress()` calculates phase and directional coverage results. The environment separately calls `evaluate_safety_and_outcome()`, then uses the reward, termination and cycle helpers; they are not one automatically chained function.
2. `FLIGHT_COMMAND_PHASES` supplies the same eligibility rules to controls and execution. `episode_success()` requires cumulative unique coverage above the configured threshold (95% by default), no episode-wide safety violations and completion of every accepted abort. Success is independent of ending the episode.
3. Coverage is a sampled-direction proxy, not measured image visibility or mesh occlusion. Scene loading remains in Group 1; this module only receives zone radii. A completed coverage cycle resets cycle history later in the environment, not inside these rules.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_copy_array` | Function | 40 | Copy a NumPy array or Torch tensor before changing its entries. |
| `_constant_bool_mask` | Function | 45 | Return all-true or all-false values with the reference boolean array's shape. |
| `derive_config_from_scene_zones` | Function | 57 | Derive a new task configuration from supplied scene radii in metres. |
| `visible_patch_mask` | Function | 88 | Return a boolean (V, P) mask for V views and P proxy surface directions. |
| `allowed_flight_commands` | Function | 101 | Expose legal user maneuvers; the environment rechecks these rules at the execution boundary. |
| `episode_success` | Function | 109 | Apply one cumulative success formula: unique coverage above the configured threshold (default 95%), no episode-wide safety violations and every accepted abort completed; do not end the episode. |
| `update_mission_progress` | Function | 114 | Calculate this step's phase, abort, hold counter and coverage results. |
| `evaluate_safety_and_outcome` | Function | 172 | Return per-environment safety flags, success flags and termination state. |
| `cycle_completion_mask` | Function | 209 | Identify a full continuous-inspection coverage cycle without ending the episode; defer rollover during Hover so its locked NBV goal survives. |
| `compute_termination_codes` | Function | 223 | Return numeric per-environment termination codes, prioritizing outside-range over keep-out and then timeout; successful inspection or retreat is not a termination reason. |
| `compute_reward` | Function | 240 | Apply shared weights to new proxy patches, standoff error, integrated translation/attitude effort and safety/speed penalties, returning one score per step. |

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

**Source:** [autonomous/environment/inspection_environment.py](../autonomous/environment/inspection_environment.py) · 627 lines · 19 functions

**Responsibility:** Maintain authoritative task state, reset/step evaluation, actuator delay, repeatable maneuvers and telemetry, and provide the shared episode loop.

**Policy use:** `Shared`.

**Reading order:** Initialize/reset → observation and controller inputs → manual commands/phase snapshot → delayed actions → step evaluation and maneuvers → coverage cycles → recording access → run_inspection().

**Classes / data structures:** `InspectionEnvironment`.

**Functional flow**

1. `request_flight_command()` checks the current phase at a real control boundary. Hover saves that position as a fixed target; Abort preserves the prior tangent direction. Invalid or stale commands are rejected instead of waiting for a later phase.
2. `step()` first checks its step cache, then advances task state, calculates effort/pointing/reward, updates cumulative coverage and safety/abort history, and builds telemetry. `_build_step_telemetry()` is the single complete snapshot builder. Events and the old coverage cycle are copied before `_update_coverage_cycles()` clears or replaces them.
3. Safety is checked before retreat/return completion. A safe, stable arrival fixes the outer-circle plane or resumes inspection. Hover, outer orbit and return keep the episode clock and history; success does not stop the flight.
4. `run_inspection()` resets the episode, honors pause/stop, consumes a maneuver, calls the pre-action callback, obtains controller inputs, calls `act()`, advances the native environment, converts telemetry, calls the post-action callback and appends the record. It ends the episode through the recorder and validates public episode IDs across engine automatic resets.
5. Capture and platform updates are injected callbacks. This module does not import Isaac, Group 2 or the Dashboard to implement those services.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `InspectionEnvironment.__init__` | Method | 43 | Allocate task arrays; reset() selects the initial state and navigation goal. |
| `InspectionEnvironment.reset` | Method | 112 | Reset selected task histories and return initial kinematics for the caller to write into physics. |
| `InspectionEnvironment.build_policy_observation` | Method | 172 | Build the shared (N, 18) policy observation from kinematics and current task history. |
| `InspectionEnvironment.compute_target_direction` | Method | 189 | Return desired camera pointing directions (N, 3) toward the visual target, in world axes. |
| `InspectionEnvironment.compute_camera_pointing` | Method | 193 | Return actual camera boresight (N, 3), pointing error in degrees (N,), and aligned flags (N,). |
| `InspectionEnvironment.get_controller_inputs` | Method | 202 | Attach current maneuver, navigation and pointing inputs without changing the supplied observation. |
| `InspectionEnvironment.request_flight_command` | Method | 219 | Accept an eligible Abort, Return, Hover or Continue at a real control boundary; bind Hover to the request-time position and reject stale episode/retreat identities without queuing. |
| `InspectionEnvironment.flight_state` | Method | 253 | Describe the current phase and legal controls, including the pre-action state used by capture. |
| `InspectionEnvironment._begin_abort` | Method | 261 | Start retreats for a boolean (N,) selection and preserve their original tangential motion. |
| `InspectionEnvironment.prepare_action` | Method | 283 | Clamp and delay normalized actions (N, 6), then return world-frame force in N and torque in N*m. |
| `InspectionEnvironment.step` | Method | 301 | Evaluate supplied kinematics once per control-step ID and return reward, termination and timeout; reuse cached results for repeated native callbacks without advancing history twice. |
| `InspectionEnvironment._advance_task_state` | Method | 355 | Update task history and return shared geometry, progress and safety results. |
| `InspectionEnvironment._advance_maneuver` | Method | 395 | Complete safe retreats or stable returns without resetting the episode. |
| `InspectionEnvironment._calculate_step_metrics` | Method | 426 | Calculate applied-action effort, pointing, reward and termination codes before recording. |
| `InspectionEnvironment._build_step_telemetry` | Method | 457 | Assemble the complete snapshot from computed values and persistent maneuver state, copying events and cycle fields before reset; do not run rules again. |
| `InspectionEnvironment._update_coverage_cycles` | Method | 509 | Reset completed cycle coverage and select new goals only after the telemetry snapshot is built; retain cumulative coverage, motion, action delay and episode clocks. |
| `InspectionEnvironment.set_abort_trigger_step` | Method | 527 | Set the episode-local abort trigger for all environments; a negative step disables the trigger. |
| `InspectionEnvironment.get_last_telemetry` | Method | 531 | Return a copied terminal snapshot once, otherwise a copy of the latest evaluated control step. |
| `run_inspection` | Function | 542 | Drive shared episode/step execution: reset, honor control, consume maneuvers, service pre-action callbacks, select/apply actions, collect telemetry, finish callbacks and record/finalize the episode. |

<a id="scripted-controller"></a>

### 3.6. `autonomous/controllers/scripted_controller.py`

**Source:** [autonomous/controllers/scripted_controller.py](../autonomous/controllers/scripted_controller.py) · 385 lines · 16 functions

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
| `ScriptedFlightController._maneuver_radial_speed` | Method | 178 | Brake outward/inward maneuvers before arrival using available acceleration and radial error. |
| `ScriptedFlightController._inspection_tangent` | Method | 190 | Project the supplied goal onto the sphere's tangent plane; use a fallback at parallel directions. |
| `ScriptedFlightController._prepare_navigation_goal` | Method | 203 | Normalize and batch the planner's goal, using the caller's fallback for missing or zero goals. |
| `ScriptedFlightController._fallback_goal` | Static method | 214 | Choose world Z or Y as a nonparallel fallback goal direction; this does not select an NBV. |
| `ScriptedFlightController._compute_torque_command` | Method | 225 | Return (N, 3) normalized world-frame torque; track the sightline or hold identity attitude. |
| `ScriptedFlightController._compute_target_angular_velocity` | Method | 267 | Derive a world-frame turn-rate request, cap it and taper it through the braking region; limit the requested rate without overwriting physical angular velocity. |
| `ScriptedFlightController._compute_target_body_quaternion` | Method | 289 | Build target body-to-world XYZW quaternions (N, 4) while keeping camera roll continuous. |
| `ScriptedFlightController._prepare_pointing_direction` | Method | 317 | Normalize each target sightline; a zero vector falls back to the current camera boresight. |
| `ScriptedFlightController._previous_camera_up` | Method | 330 | Read transported up; initialize missing/reset rows from the current body attitude. |
| `ScriptedFlightController._fallback_camera_up` | Static method | 348 | Project a nonparallel world axis into the image plane when transported up becomes singular. |
| `ScriptedFlightController._inspection_mask` | Static method | 362 | Normalize the environment-owned inspection flag to (N,); None means no inspection motion. |
| `ScriptedFlightController._batched_vector` | Static method | 376 | Accept (3,) or (N, 3), matching the reference batch size, dtype and device. |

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

**Source:** [autonomous/evaluation/metrics.py](../autonomous/evaluation/metrics.py) · 346 lines · 12 functions

**Responsibility:** Compute episode statistics through one accumulator shared by live recording and offline telemetry recomputation.

**Policy use:** `Shared`.

**Reading order:** Telemetry value readers → offline episode/CSV entry points → online accumulator → benchmark gates → action comparison.

**Classes / data structures:** `OnlineEpisodeMetrics`.

**Functional flow**

1. Online recording calls `OnlineEpisodeMetrics.append()` once per real step. Abort events are paired by identity; hover count tracks continuous hover segments. Hover/abort step totals count their own phases, not outer orbit or return.
2. `recompute_episode_metrics()` groups CSV rows by episode ID and `compute_episode_metrics()` feeds the same accumulator. `summary()` reports cumulative measurements separately from lifecycle completion and uses the shared success rule.
3. Camera P95 uses equivalent interpolation: recorder-managed SQLite samples online and NumPy samples offline. `compute_gate_summary()` keeps the existing benchmark acceptance rules; `compare_actions()` only compares supplied actions. This module does not write output files.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_read_scalar` | Function | 24 | Read a float from a scalar or one-element container, using the supplied default for a missing field. |
| `_read_flag` | Function | 37 | Read a telemetry flag through the scalar reader; missing fields default to false. |
| `_read_position` | Function | 42 | Read position_m with shape (3,), or fall back to the three flattened position fields in metres. |
| `compute_episode_metrics` | Function | 61 | Rebuild a summary with the same accumulator used during flight; current CSV rows need no config file. |
| `recompute_episode_metrics` | Function | 81 | Read complete telemetry.csv episodes in order and return derived summaries without writing files. |
| `OnlineEpisodeMetrics.__init__` | Method | 98 | Initialize episode totals and the small amount of state needed between consecutive steps. |
| `OnlineEpisodeMetrics.append` | Method | 124 | Accumulate one post-action step, including coverage, safety, effort and phase-based maneuver counts; return an eligible pointing-error sample or None. |
| `OnlineEpisodeMetrics._record_abort_events` | Method | 200 | Pair each retreat start with one completion; repeated success flags cannot count twice. |
| `OnlineEpisodeMetrics.set_outcome` | Method | 221 | Update lifecycle metadata without inventing a physics step or altering accumulated measurements. |
| `OnlineEpisodeMetrics.summary` | Method | 226 | Return the current episode's cumulative metrics and shared success result; keep objective success independent of completed/interrupted lifecycle status. |
| `compute_gate_summary` | Function | 247 | Aggregate episode summaries and evaluate the existing mission acceptance checks. |
| `compare_actions` | Function | 330 | Compare already-supplied RT, PT and truth action batches with shape (N, 6); return per-axis differences without running a model or claiming trajectory-level policy performance. |

<a id="recorder"></a>

### 3.9. `autonomous/evaluation/recorder.py`

**Source:** [autonomous/evaluation/recorder.py](../autonomous/evaluation/recorder.py) · 466 lines · 16 functions

**Responsibility:** Write grouped step/episode CSVs, live telemetry and run metadata while delegating numerical summaries to metrics.py.

**Policy use:** `Shared`.

**Reading order:** Schema and column groups → single-environment row conversion → JSON helpers → recorder initialization → episode/step lifecycle → flush/finish → manifest, summary and P95 helpers.

**Classes / data structures:** `FlightRunRecorder`.

**Functional flow**

1. `build_telemetry_row()` flattens a step. `append()` writes telemetry.csv and the live JSONL stream, updates the common accumulator once, stores pointing samples and periodically flushes.
2. `flush()` publishes completed summaries plus one current row for the active episode. `end_episode()` updates the final real CSV row's lifecycle fields and fixes the summary; it does not invent another physics step. Empty episodes produce no numerical summary.
3. `finish()` preserves unfinished work, writes the applicable gate and closes resources. CSV headers come from the grouped column definitions. JSON/JSONL and SQLite support live status, provenance and exact online statistics; they are not additional flight algorithms.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `build_telemetry_row` | Function | 134 | Flatten one environment's telemetry into Python values using the recorded field names. |
| `_extract_env_value` | Function | 159 | Select one environment's value and convert NumPy scalars to ordinary Python values. |
| `_extract_env_vector` | Function | 172 | Select one environment's vector and convert its components to ordinary Python floats. |
| `_as_numpy` | Function | 181 | Move a tensor to CPU NumPy while leaving other values unchanged. |
| `json_safe` | Function | 192 | Replace non-finite floats in dictionaries and lists so the result is strict JSON. |
| `atomic_json` | Function | 204 | Write and sync a temporary JSON file, then replace the destination for concurrent readers. |
| `FlightRunRecorder.__init__` | Method | 226 | Open run files and pointing-sample storage in args.out_dir, then publish provenance and initial status. |
| `FlightRunRecorder.update_runtime` | Method | 270 | Persist runtime metadata, including renderer readiness before a browser attempts to connect. |
| `FlightRunRecorder.begin_episode` | Method | 276 | Start online statistics and mark the episode's starting offset in the JSONL stream. |
| `FlightRunRecorder.append` | Method | 285 | Record one step and return its enriched row; sync files at most once per second here. |
| `FlightRunRecorder.end_episode` | Method | 318 | Finalize a completed/interrupted episode and its last real CSV row's lifecycle fields; preserve append-only JSONL and do not create a synthetic physics step or an empty summary. |
| `FlightRunRecorder.flush` | Method | 340 | Sync step records, replace episodes.csv with completed rows plus the current live row, and publish the status snapshot for readers. |
| `FlightRunRecorder.finish` | Method | 372 | Save any unfinished episode, write the applicable gate and close recording resources. |
| `FlightRunRecorder._build_manifest` | Method | 410 | Describe the configuration, output locations and source files used by this run. |
| `FlightRunRecorder._write_episode_metrics` | Method | 440 | Replace the summary CSV only after the complete updated table is written and synced. |
| `FlightRunRecorder._compute_pointing_p95` | Method | 456 | Interpolate the 95th percentile from the episode's sorted SQLite samples, matching NumPy's default. |

<a id="policy-registry"></a>

### 3.10. `interface/policy_registry.py`

**Source:** [interface/policy_registry.py](../interface/policy_registry.py) · 81 lines · 4 functions

**Responsibility:** Register policy names, availability, trusted integration modules and the data contract for required model files.

**Policy use:** `Shared`.

**Reading order:** Integration/artifact dataclasses → explicit registry → availability, lookup and lazy module loading.

**Classes / data structures:** `PolicyIntegration`, `PolicyArtifact`.

**Functional flow**

1. `available_policy_names()` exposes implemented choices. `load_policy_module()` resolves an entry through `get_policy()` and imports only its registered integration path.
2. `PolicyArtifact` describes a source file, relative destination and configuration field to rewrite; shared workstation code performs the copying. BC has an unavailable reason, not a placeholder implementation.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `PolicyIntegration.available@get` | Property getter | 27 | Report implementation availability, independent of model quality or workstation capacity. |
| `get_policy` | Function | 61 | Resolve an implemented policy or report its specific unavailable/unknown reason. |
| `available_policy_names` | Function | 71 | Return the implemented controller names shared by CLI choices and other integration callers. |
| `load_policy_module` | Function | 76 | Load one trusted integration on demand; native Isaac imports remain inside its constructor. |

<a id="isaac-scripted"></a>

### 3.11. `interface/isaac/isaac_policy/isaac_scripted.py`

**Source:** [interface/isaac/isaac_policy/isaac_scripted.py](../interface/isaac/isaac_policy/isaac_scripted.py) · 33 lines · 3 functions

**Responsibility:** Validate Scripted-specific inputs and construct the core Scripted controller for the common Isaac runtime.

**Policy use:** `Scripted`.

**Reading order:** No-checkpoint contract → empty artifact plan → controller construction.

**Functional flow**

1. `resolve_checkpoint()` rejects a model path and `required_artifacts()` returns no model files. `create_controller()` uses resolved core settings to construct Scripted and return controller metadata.
2. There is no copied action, NBV, capture or physics loop here; the common adapter and core implementations provide them.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `resolve_checkpoint` | Function | 7 | Reject a model path because Scripted uses explicit core parameters, not a saved model. |
| `required_artifacts` | Function | 14 | Return no model files for the Scripted runtime workspace. |
| `create_controller` | Function | 21 | Create Scripted from resolved core parameters and return its runtime description. |

<a id="isaac-ppo"></a>

### 3.12. `interface/isaac/isaac_policy/isaac_ppo.py`

**Source:** [interface/isaac/isaac_policy/isaac_ppo.py](../interface/isaac/isaac_policy/isaac_ppo.py) · 41 lines · 3 functions

**Responsibility:** Declare PPO model files and adapt the native environment for core PPO inference.

**Policy use:** `PPO`.

**Reading order:** Checkpoint resolution → required artifact plan → wrapper and controller construction.

**Functional flow**

1. Checkpoint and artifact entry points delegate file-layout checks to the core `checkpoint_files()`. The artifact plan includes the checkpoint and agent.yaml, not an entire training directory.
2. `create_controller()` lazily imports the RSL-RL wrapper, wraps the existing environment and constructs `PPOFlightController`. Model loading/inference stay in autonomous; copying and permissions stay in the shared workstation backend.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `resolve_checkpoint` | Function | 16 | Require a PPO model path and optionally resolve the core's checkpoint/config file contract. |
| `required_artifacts` | Function | 23 | Describe the two files inference needs; do not copy unrelated training logs or checkpoints. |
| `create_controller` | Function | 34 | Wrap the existing environment for RSL-RL, construct the core actor and return its metadata. |

<a id="isaac-scene-loader"></a>

### 3.13. `interface/isaac/isaac_scene_loader.py`

**Source:** [interface/isaac/isaac_scene_loader.py](../interface/isaac/isaac_scene_loader.py) · 173 lines · 4 functions

**Responsibility:** Assemble Simple or Group 1 scenes and return common object paths, task configuration and reference centers.

**Policy use:** `Shared`.

**Reading order:** Path/prim constants → LoadedScene → load_scene → path validation and Simple target replacement.

**Classes / data structures:** `LoadedScene`.

**Functional flow**

1. `load_scene()` checks the selected input. Simple references the local template and optionally replaces its target; Group 1 delegates mounting and zone-to-config conversion to its adapter. Both return `LoadedScene`.
2. `as_metadata()` exposes the contract to recording. The safety/task origin and visual target center remain separate. This module does not run a policy or advance physics.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `LoadedScene.as_metadata` | Method | 59 | Expose source paths, reference points and scene distances for logs and recorded artifacts. |
| `load_scene` | Function | 83 | Validate the selection, mount its assets and return the common load result. |
| `_resolve_usd_file` | Function | 141 | Expand and resolve a local USD path, then require an existing file; USD content is loaded separately. |
| `_replace_simple_target` | Function | 150 | Replace only Simple's target reference, preserving the Inspector and camera prims. |

<a id="isaac-physx-bridge"></a>

### 3.14. `interface/isaac/isaac_physx_bridge.py`

**Source:** [interface/isaac/isaac_physx_bridge.py](../interface/isaac/isaac_physx_bridge.py) · 317 lines · 20 functions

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
| `IsaacInspectionEnv.__init__` | Method | 78 | Initialize the native engine, then bind the core task, world-frame wrench buffers and flight display. |
| `IsaacInspectionEnv._setup_scene` | Method | 113 | Load the selected USD and register its Inspector rigid body. |
| `IsaacInspectionEnv.reset` | Method | 146 | Mark an explicit episode reset so the core can distinguish it from the engine's automatic reset. |
| `IsaacInspectionEnv._reset_idx` | Method | 157 | Reset selected task histories and write their initial world poses/velocities into PhysX. |
| `IsaacInspectionEnv._pre_physics_step` | Method | 184 | Let the core apply actuator limits/delay, then broadcast its commands to the Inspector body buffers. |
| `IsaacInspectionEnv._apply_action` | Method | 191 | Apply the prepared world-frame wrench to the Inspector rigid body. |
| `IsaacInspectionEnv._get_dones` | Method | 201 | Return (N,) termination and time-out flags from the core's shared per-step evaluation. |
| `IsaacInspectionEnv._get_rewards` | Method | 207 | Return (N,) rewards from the same cached core evaluation used by the termination callback. |
| `IsaacInspectionEnv._get_observations` | Method | 213 | Use the same current state for display and the core's policy observation builder. |
| `IsaacInspectionEnv.get_controller_inputs` | Method | 223 | Forward the policy observation and current state to the core's controller-input adapter. |
| `IsaacInspectionEnv.get_last_telemetry` | Method | 228 | Return the core's recorded step, including a terminal step retained across automatic reset. |
| `IsaacInspectionEnv.request_flight_command` | Method | 233 | Forward a user maneuver and fresh physical state to the core's authoritative state check. |
| `IsaacInspectionEnv.flight_state` | Method | 237 | Expose the current core phase for user controls and pre-action image metadata. |
| `IsaacInspectionEnv.get_true_state` | Method | 241 | Return GT kinematics in the same target-relative contract as Group 2. |
| `IsaacInspectionEnv.get_capture_snapshot` | Method | 252 | Read uncached PhysX buffers so capture cannot hide an extra step. |
| `IsaacInspectionEnv.get_scene_metadata` | Method | 265 | Return the selected scene contract for benchmark provenance. |
| `IsaacInspectionEnv.set_abort_trigger_step` | Method | 272 | Forward the configured abort schedule to the core task. |
| `IsaacInspectionEnv._read_inspector_state` | Method | 280 | Read batched Torch kinematics relative to the mission origin. |
| `IsaacInspectionEnv._evaluate_task_step` | Method | 297 | Delegate to the core's step cache; reward/done callbacks must not advance task history twice. |
| `IsaacInspectionEnv._update_visualization` | Method | 302 | Forward environment 0's world pose and core-computed camera pointing to the display adapter. |

<a id="isaac-camera-display"></a>

### 3.15. `interface/isaac/isaac_camera_display.py`

**Source:** [interface/isaac/isaac_camera_display.py](../interface/isaac/isaac_camera_display.py) · 732 lines · 29 functions

**Responsibility:** Manage overview/capture cameras, flight guides, display restoration and physics-safe rendering updates.

**Policy use:** `Shared`.

**Reading order:** Vector checks → overview/warm-up → flight visualization → capture camera/transforms → guide visibility → saved display state → physics guards → frame waits and sync/async drivers.

**Classes / data structures:** `IsaacFlightVisualization`, `CaptureCamera`, `PausedRenderState`.

**Functional flow**

1. Overview selection computes and applies a view. `IsaacFlightVisualization` creates curves once and updates trail/boresight geometry. `CaptureCamera` delegates body-to-camera math to the core and verifies the viewport's actual camera view.
2. `PausedRenderState.restore_display()` is the single restoration implementation for camera, render product, resolution and saved renderer settings. It only writes changed values. `refresh_overview_steps()` restores them, temporarily permits display updates and waits for real frames while physics is paused.
3. `pause_physics_for_rendering()` saves physics/time/display state, pauses execution and yields the saved object. Its finally path reuses the same display restoration, checks physical state and clocks, and resumes with Fabric synchronization only after successful validation.
4. `drive_updates()` and `drive_updates_async()` consume the same yielding work sequence and propagate errors back into it. These guards preserve capture order and physics state; they do not establish that native WebRTC flicker has been eliminated.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `_validate_vector3` | Function | 45 | Validate a finite 3D position or direction and return a tuple of three floats. |
| `select_overview_camera` | Function | 61 | Frame and select the scene's overview camera, returning the active viewport or None. |
| `configure_overview_camera` | Function | 89 | Move a USD camera to the shared overview and return its (eye, target) positions. |
| `overview_camera_view` | Function | 110 | Compute an oblique (eye, target) pair that frames the scene's outer range. |
| `warmup_overview_steps` | Function | 131 | Yield app-update requests until overview frames arrive while physics remains paused. |
| `capture_viewport_frame` | Function | 149 | Request a diagnostic viewport PNG; this helper alone does not provide the paired-capture completion and validation contract. |
| `IsaacFlightVisualization.__init__` | Method | 175 | Create the Inspector trail and camera-ray curves in the supplied USD stage. |
| `IsaacFlightVisualization.reset` | Method | 207 | Clear the previous episode's trail and write its initial world-space position. |
| `IsaacFlightVisualization.update` | Method | 218 | Update the visible trail and actual camera-boresight ray for one frame. |
| `IsaacFlightVisualization._append_trail` | Method | 248 | Append a world-space point when spacing permits and refresh the USD trail. |
| `IsaacFlightVisualization._write_trail` | Method | 260 | Write stored trail points and vertex counts into the USD curve attributes. |
| `IsaacFlightVisualization._define_curve` | Static method | 282 | Create a linear USD curve and return its count, position and color attributes. |
| `CaptureCamera.__init__` | Method | 313 | Create an independent capture camera from the Inspector's authored calibration. |
| `CaptureCamera.sync_from_body_pose` | Method | 354 | Write and verify the capture camera's world transform from the current body pose. |
| `CaptureCamera.validate_rendered_view` | Method | 372 | Check the viewport's reported camera path and transform against the capture camera. |
| `CaptureCamera.close` | Method | 388 | Remove this temporary camera from the session layer if it still exists. |
| `build_usd_camera_world_matrix` | Function | 399 | Compose the camera world transform through core math and return a Gf.Matrix4d. |
| `hide_flight_guides` | Context manager | 416 | Temporarily hide the Group 3 flight guides while capture runs inside the context. |
| `PausedRenderState.__init__` | Method | 455 | Save camera/product/resolution and renderer values before capture, warm-up or a user pause. |
| `PausedRenderState.restore_display` | Method | 464 | Restore only changed camera, render-product, resolution and renderer settings; the same method serves normal overview refresh and unconditional cleanup. |
| `PausedRenderState.refresh_overview_steps` | Method | 485 | Restore all display settings, then yield until overview frames arrive with physics still paused. |
| `pause_physics_for_rendering` | Context manager | 507 | Save display/physics/time state, pause and yield PausedRenderState; restore display in cleanup, verify unchanged physical state and clocks, and resume only after successful checks. |
| `render_only_update` | Context manager | 576 | Allow application rendering inside the context without an additional physics step. |
| `live_pause` | Context manager | 609 | Keep the application responsive during a user pause while guarding physics and time. |
| `_assert_physics_unchanged` | Function | 629 | Compare physical snapshots exactly and reject changed fields, values or counters. |
| `_refresh_fabric_after_resume` | Function | 643 | Refresh Fabric's render transforms after resume using the viewport's cached USD stage. |
| `wait_for_viewport_frames_steps` | Function | 668 | Yield application updates until the first delivered-frame notification and the requested subsequent frames arrive; enforce the configured wait limit. |
| `drive_updates` | Function | 695 | Drive a shared work generator with synchronous application updates and return its result. |
| `drive_updates_async` | Async function | 715 | Drive the same work generator with awaited application updates and return its result. |

<a id="isaac-simulation-adapter"></a>

### 3.16. `interface/isaac/isaac_simulation_adapter.py`

**Source:** [interface/isaac/isaac_simulation_adapter.py](../interface/isaac/isaac_simulation_adapter.py) · 349 lines · 13 functions

**Responsibility:** Assemble environment, selected policy, recording, display and optional capture around the shared core loop.

**Policy use:** `Shared`.

**Reading order:** Argument preparation/output paths → environment and capture setup → overview warm-up → common generator with callbacks → synchronous and resident-seat entry points.

**Functional flow**

1. `prepare_run_arguments()` processes configuration before execution. The standalone launcher passes that resolved result; direct sync and seat async entry points prepare it once when needed. The common generator does not reload the JSON.
2. `_run_simulation_steps()` creates the native environment, output paths, FlightControl, registered controller, display/capture and recorder, then enters core `run_inspection()`.
3. Its four nested callbacks are invoked by the core: start an episode/archive, request a pre-action image at cadence in every phase, attach action and next-state metadata after the step, and finalize the archive. Images do not replace policy observations.
4. Both outer drivers service the same work/capture requests using their appropriate app-update mode. Failure saves partial results; cleanup attempts control, capture and environment closure. The launcher owns a standalone app's shutdown; the resident seat keeps Kit alive.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `prepare_run_arguments` | Function | 30 | Apply JSON overrides and validate the selected policy once; return the resolved config or None. |
| `_configure_output_paths` | Function | 45 | Set run identity and default metrics/image paths in args; preserve explicit manager/storage paths. |
| `_build_environment_config` | Function | 63 | Build one Isaac environment configuration from resolved options without creating the environment. |
| `_create_group2_capture` | Function | 90 | Create optional truth-state RT/PT capture and describe it in args.runtime_metadata; otherwise return None. |
| `_warmup_overview_steps` | Function | 134 | Yield display updates until the overview is ready; record readiness/error and return False on stop. |
| `_warmup_overview` | Function | 154 | Drive overview warm-up synchronously using Kit updates, returning the shared readiness result. |
| `_run_simulation_steps` | Function | 166 | Bind platform callbacks to the core loop and return the recorder's final result through the generator. |
| `_run_simulation_steps.on_episode_start` | Nested function | 218 | Warm up the first episode's overview, then start its image archive; return False on warm-up stop. |
| `_run_simulation_steps.on_step_start` | Nested function | 232 | At cadence in any flight phase, request a pre-action truth-state RT/PT pair and retain the returned frame for transition recording. |
| `_run_simulation_steps.on_step_end` | Nested function | 243 | Optionally request one overview PNG and link the pre-action image to its action and resulting step. |
| `_run_simulation_steps.on_episode_end` | Nested function | 253 | Finalize the current image archive, marking whether the episode completed or was stopped. |
| `run_isaac_simulation` | Function | 285 | Run the shared flow synchronously in an initialized app; return its recorded result. |
| `run_isaac_simulation_async` | Async function | 318 | Run the same flow inside a resident Kit seat, awaiting app updates and capture requests. |

<a id="group1-adapter"></a>

### 3.17. `interface/group1/group1_adapter.py`

**Source:** [interface/group1/group1_adapter.py](../interface/group1/group1_adapter.py) · 212 lines · 8 functions

**Responsibility:** Reference Group 1's published scene and translate its validated zone contract into core task configuration.

**Policy use:** `Shared`.

**Reading order:** Asset/version/zone constants → Group1SceneSpec → mounting → zone reading → core configuration → USD helpers.

**Classes / data structures:** `Group1SceneSpec`.

**Functional flow**

1. `mount_group1_scene()` validates files, references the complete published world, adds Group 3 Inspector/camera references and reads the scene specification.
2. `read_group1_scene_spec()` reuses one mount transform while reading five zone spheres. The dataclass validates their radii and shared center; `mission_config_from_group1()` delegates distance rules to the core.
3. The visual target center and safety origin are distinct. Materials, lights and background come through the published asset references; this adapter does not generate replacements or own flight behavior.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `Group1SceneSpec.__post_init__` | Method | 56 | Require ordered safety radii and component-survey spheres outside keep-out. |
| `Group1SceneSpec.as_metadata` | Method | 65 | Return scene provenance and distances as a JSON-serializable dictionary with the existing field names. |
| `mount_group1_scene` | Function | 73 | Reference the complete Group 1 world, add Group 3's Inspector/camera and return its scene contract. |
| `read_group1_scene_spec` | Function | 108 | Read five authored zone spheres from an already-mounted world and validate their shared origin. |
| `mission_config_from_group1` | Function | 146 | Return core task configuration derived from Group 1's keep-out, standoff and outer radii. |
| `_resolve_usd_file` | Function | 162 | Resolve a local file to an absolute path or raise a labelled error; USD composition happens later. |
| `_add_template_reference` | Function | 170 | Define the destination prim and reference the specified Inspector or camera prim from its template. |
| `_read_zone_radius_and_center` | Function | 180 | Return (authored radius, mount-local center) in metres after checking sphere type and radius provenance. |

<a id="group2-reader"></a>

### 3.18. `interface/group2/group2_reader.py`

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

### 3.19. `interface/group2/group2_adapter.py`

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

### 3.20. `interface/group2/group2_capture.py`

**Source:** [interface/group2/group2_capture.py](../interface/group2/group2_capture.py) · 357 lines · 19 functions

**Responsibility:** Capture and publish a matched RT/PT pair at the Inspector's frozen physical pose through Group 2's verified Factory.

**Policy use:** `Shared`.

**Reading order:** Public capture lifecycle → sensor/Factory/guard setup → paired-capture generator → Factory subclass → PNG completion wait.

**Classes / data structures:** `Group2Capture`, `build_viewport_factory_class.ViewportFactory`.

**Functional flow**

1. Construction verifies the Factory, creates an independent hidden sensor camera/render product and initializes storage. Failed initialization releases resources already acquired.
2. Sync `capture()` and async `capture_async()` drive one `_capture_frame_steps()` sequence: freeze physics, synchronize the camera from truth, hide guides, capture RT/PT, verify the actual view, restore guides, refresh the overview through PausedRenderState, exit the guard and validate unchanged physics, then publish the pair.
3. The Factory subclass selects only the two capture modes; it does not restore the overview itself. `_write_viewport_png_steps()` waits for completed readback and a decodable PNG. Publication follows validation, and ordinary capture failures are recorded.
4. `record_transition()` links the pre-action frame to the commanded action and resulting telemetry. It does not feed image data back into the controller.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `Group2Capture.__init__` | Method | 43 | Create a hidden sensor, reviewed Factory renderer and storage; release acquired resources on failure. |
| `Group2Capture.begin_episode` | Method | 89 | Open storage for one episode while retaining stream-wide frame numbering. |
| `Group2Capture.capture` | Method | 93 | Synchronously drive one paired capture and return its published frame record. |
| `Group2Capture.capture_async` | Async function | 100 | Drive the same paired capture through the resident Kit event loop, without nested app.update calls. |
| `Group2Capture.record_transition` | Method | 104 | Append the captured s_k identity, commanded a_k and recorded next-step telemetry in their original order. |
| `Group2Capture.end_episode` | Method | 113 | Finalize the current storage episode, preserving whether it completed or stopped early. |
| `Group2Capture.close` | Method | 117 | Release the sensor widget, camera and storage; attempt later releases even if an earlier one fails. |
| `Group2Capture._initialize_sensor_viewport` | Method | 135 | Create/synchronize the sensor camera and bind a hidden, independent render product while frozen. |
| `Group2Capture._initialize_factory` | Method | 152 | Configure the reviewed renderer to capture only paired RGB from the independent sensor viewport. |
| `Group2Capture._freeze_physics` | Method | 165 | Return the existing Isaac physics/display guard with the appropriate standalone or seat update mode. |
| `Group2Capture._capture_frame_steps` | Method | 173 | Drive one frozen RT/PT capture, restore guides/display through the Isaac guard, validate unchanged physics, then publish; record ordinary failures and withhold invalid pairs. |
| `Group2Capture._build_frame_record` | Method | 215 | Build the pre-render record with unchanged fields/order and an isolated single-Inspector truth snapshot. |
| `Group2Capture._prepare_sensor_frame` | Method | 230 | Check truth/snapshot agreement, synchronize the camera and prepare staging/calibration while frozen. |
| `load_verified_factory_class` | Function | 259 | Verify the external replicator.py source hash before executing those verified bytes and obtaining ReplicatorManager. |
| `build_viewport_factory_class` | Function | 273 | Create a Factory subclass bound to the sensor viewport, replacing the timeline-stopping movie backend. |
| `build_viewport_factory_class.ViewportFactory.initialize` | Method | 279 | Bind the reviewed Factory interface to the sensor dimensions/product without creating another. |
| `build_viewport_factory_class.ViewportFactory.capture_pair_steps` | Method | 286 | Capture RT then PT for one frame ID; the outer Isaac guard owns display restoration. |
| `build_viewport_factory_class.ViewportFactory._capture_renderer_steps` | Method | 294 | Apply one renderer's parameters, wait for its actual camera view and save a complete PNG. |
| `_write_viewport_png_steps` | Function | 322 | Request one new PNG, yield until readback/file completion and return its path after full decoding. |

<a id="group2-storage"></a>

### 3.21. `interface/group2/group2_storage.py`

**Source:** [interface/group2/group2_storage.py](../interface/group2/group2_storage.py) · 537 lines · 22 functions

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
| `Group2Storage.__init__` | Method | 56 | Validate the layout, acquire writer locks and clear abandoned live staging. |
| `Group2Storage.begin_episode` | Method | 102 | Apply retention within the matching capture-cadence group, then publish a new episode identity and initialize its flight_data.csv. |
| `Group2Storage.prepare_frame` | Method | 131 | Return an empty incoming directory for the next Factory RT/PT capture. |
| `Group2Storage.commit_pair` | Method | 139 | Validate and publish a complete pair, append its archive row, then recycle live files. |
| `Group2Storage.end_episode` | Method | 193 | Persist completed/interrupted status without deleting the episode's saved images. |
| `Group2Storage.close` | Method | 202 | Mark an unfinished episode interrupted, clear live files and release writer locks. |
| `Group2Storage._initialize_live_cache` | Method | 219 | Validate ownership before replacing the latest pointer and abandoned staging. |
| `Group2Storage._prepare_episode_retention` | Method | 237 | Validate matching archives, advance their sequence and evict before admitting an episode. |
| `Group2Storage._publish_pair_files` | Method | 276 | Stage both PNGs with metadata, publish any archive first, then publish the live directory. |
| `Group2Storage._remove_storage_path` | Method | 295 | Validate the full owned subtree before removal, rejecting links and Windows junctions. |
| `read_latest` | Function | 312 | Return one record and both PNG byte strings, or None during cache turnover. |
| `run_archives` | Function | 332 | List registered per-run archives by sequence; leave legacy and unrelated folders untouched. |
| `flight_data_row` | Function | 356 | Flatten one verified image-pair record into CSV fields, preserving target-relative body units, XYZW attitude, episode ID and phase. |
| `initialize_flight_csv` | Function | 386 | Create and flush the header inside a new episode's staging directory. |
| `append_flight_row` | Function | 394 | Append one committed pair under the writer lock; roll back a failed CSV append. |
| `export_episode` | Function | 409 | Atomically rebuild a stopped episode's CSV, including after a writer crash. |
| `validate_storage_path` | Function | 458 | Return a child path inside the resolved root, rejecting links, junctions and escapes. |
| `_is_link_or_junction` | Function | 478 | Recognize symbolic links and Windows reparse points before filesystem operations. |
| `_write_json_atomic` | Function | 484 | Write finite JSON to a checked temporary file, then atomically replace its destination. |
| `_acquire_writer_lock` | Function | 493 | Acquire a nonblocking OS file lock and close its handle if another writer holds it. |
| `_is_finite_number` | Function | 517 | Accept finite Python integers/floats while excluding booleans. |
| `main` | Function | 524 | Export one stopped archive and report a concise CLI error without replacing a valid table. |

<a id="dashboard-scripted"></a>

### 3.22. `interface/dashboard/dashboard_policy/dashboard_scripted.py`

**Source:** [interface/dashboard/dashboard_policy/dashboard_scripted.py](../interface/dashboard/dashboard_policy/dashboard_scripted.py) · 129 lines · 2 functions

**Responsibility:** Describe Scripted form controls, allowed ranges and defaults taken from core configuration.

**Policy use:** `Scripted`.

**Reading order:** Current/legacy ranges → derived-field mapping → grouped control descriptors → core defaults → independent descriptor construction.

**Functional flow**

1. `default_config()` reads the core dataclasses. `describe_controls()` copies the descriptor and supplies ranges/defaults from the same tables used by validation.
2. Shared Dashboard configuration validates values and calls core formulas; shared parameters.js renders the controls. Descriptor examples are formatting data, not another executable policy.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `default_config` | Function | 113 | Select supported editable/derived fields from the core dataclass without duplicating defaults. |
| `describe_controls` | Function | 119 | Return a fresh JSON descriptor, adding limits/defaults from the same tables used by validation. |

<a id="dashboard-ppo"></a>

### 3.23. `interface/dashboard/dashboard_policy/dashboard_ppo.py`

**Source:** [interface/dashboard/dashboard_policy/dashboard_ppo.py](../interface/dashboard/dashboard_policy/dashboard_ppo.py) · 13 lines · 0 functions

**Responsibility:** Describe PPO checkpoint input, inference guidance and unavailable controls as data for the shared form.

**Policy use:** `PPO`.

**Reading order:** Module explanation → DESCRIPTOR configuration.

**Functional flow**

1. `dashboard_config.describe_policies()` copies `DESCRIPTOR`, adds registry availability and exposes it through the common /api/config route. The same frontend renders the result.
2. This is a data-only module: it defines no functions and does not copy the page or implement PPO inference.

**Function reference**

No handwritten functions. `DESCRIPTOR` is the module's public configuration object.

<a id="dashboard-config"></a>

### 3.24. `interface/dashboard/dashboard_config.py`

**Source:** [interface/dashboard/dashboard_config.py](../interface/dashboard/dashboard_config.py) · 293 lines · 15 functions

**Responsibility:** Assemble, validate and upgrade Dashboard settings, then convert them into core configuration and launch arguments.

**Policy use:** `Shared`.

**Reading order:** Ranges/contracts → defaults, validation and conversion entry points → normalization/merge → grouped validators → numeric helper.

**Functional flow**

1. `validate_config()` copies/normalizes input, builds defaults, merges recognized fields, validates run and parameter groups, applies linked motion formulas once, then validates capture and asset settings.
2. `load_config()` reads and validates JSON. `apply_to_args()` applies file settings over overlapping CLI options; `mission_config()` builds the core dataclasses. `defaults()` also links derived values once after base assembly.
3. Policy ranges/descriptors come from dashboard_policy; checkpoint checks delegate through the registry. Shared legacy-format compatibility belongs here, while torque/braking formulas remain in flight_math.py.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `defaults` | Function | 53 | Return an independent JSON-ready configuration, with v3 motion fields linked by core formulas. |
| `validate_config` | Function | 61 | Resolve defaults/legacy fields and validate the complete contract without mutating caller input. |
| `describe_policies` | Function | 82 | Describe all policy buttons and implemented forms without importing native engines or models. |
| `load_config` | Function | 96 | Read one UTF-8 JSON file and validate its contents without checking workstation asset existence. |
| `mission_config` | Function | 101 | Build a core configuration from validated UI fields while preserving unspecified base parameters. |
| `apply_to_args` | Function | 111 | Apply a run-config over overlapping CLI options; leave arguments untouched when no file is supplied. |
| `_build_default_config` | Function | 143 | Build an owned base configuration; callers link motion fields only after their inputs are final. |
| `_normalize_config_input` | Function | 172 | Copy the input once, remove retired scheduling fields and upgrade minutes to exact control steps. |
| `_merge_config_fields` | Function | 194 | Merge the already-owned input copy into defaults and reject unknown fields with their full path. |
| `_validate_run_settings` | Function | 210 | Check scene/policy selection, integer run limits and top-level boolean switches. |
| `_validate_parameter_sections` | Function | 222 | Validate shared and policy-owned ranges, retaining inactive fields and legacy overrides. |
| `_apply_linked_motion_settings` | Function | 236 | Derive linked torque/braking fields through flight_math once after settings are final; do not duplicate physical formulas in the Dashboard. |
| `_validate_capture_settings` | Function | 251 | Validate capture switches, cadence, retention and image settings; disable capture when streaming is off. |
| `_validate_asset_paths` | Function | 272 | Check path text, delegate model requirements and optionally require the external Factory directory. |
| `_validate_number` | Function | 287 | Reject booleans/non-finite values and enforce bounds before returning the required numeric type. |

<a id="dashboard-web"></a>

### 3.25. `interface/dashboard/dashboard_web.py`

**Source:** [interface/dashboard/dashboard_web.py](../interface/dashboard/dashboard_web.py) · 279 lines · 18 functions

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
| `make_server` | Function | 43 | Create an unstarted server with its own request token, handler and bounded image-pair cache. |
| `make_server.DashboardRequestHandler.do_GET` | Method | 57 | Read configuration, flight results, images, downloads or a static page. |
| `make_server.DashboardRequestHandler.do_POST` | Method | 61 | Create a flight or send a control command after owner/origin/token checks. |
| `make_server.DashboardRequestHandler._handle_request` | Method | 65 | Validate once, dispatch by method and preserve the existing HTTP error responses. |
| `make_server.DashboardRequestHandler._dispatch_get` | Method | 88 | Select a read endpoint and delegate image/file transfer to the response helpers. |
| `make_server.DashboardRequestHandler._dispatch_post` | Method | 131 | Read a bounded JSON body and delegate flight creation/control to FlightTasks. |
| `make_server.DashboardRequestHandler._send_pair_manifest` | Method | 146 | Pin both image byte strings before returning URLs for the same episode/control step. |
| `make_server.DashboardRequestHandler._send_pinned_image` | Method | 164 | Serve cached RT or PT bytes; an expired or different-run key requires a fresh manifest. |
| `make_server.DashboardRequestHandler._send_artifact_download` | Method | 173 | Stream an approved artifact in bounded chunks using the opened file's initial size. |
| `make_server.DashboardRequestHandler._send_static_file` | Method | 188 | Resolve a page beneath dashboard_static and reject missing or escaping paths. |
| `make_server.DashboardRequestHandler._validate_request` | Method | 198 | Check connection ownership and loopback Host; writes also require matching origin/token. |
| `make_server.DashboardRequestHandler._send_headers` | Method | 212 | Write shared HTTP status and security/cache headers, leaving the header block open. |
| `make_server.DashboardRequestHandler._send_bytes` | Method | 222 | Finish response headers and send bytes with an exact Content-Length. |
| `make_server.DashboardRequestHandler._send_json` | Method | 228 | Serialize recorder-normalized JSON without non-finite JSON numbers. |
| `make_server.DashboardRequestHandler.log_message` | Method | 233 | Suppress BaseHTTPRequestHandler access logging for dashboard polling requests. |
| `run_server` | Function | 242 | Serve requests, poll flight status and release HTTP resources on exit or failed startup. |
| `run_server.poll_flight_status` | Nested function | 249 | Refresh scheduler state periodically until shutdown; report polling errors and continue. |
| `run_server.request_server_shutdown` | Nested function | 257 | Request shutdown from another thread so the serving thread cannot deadlock on itself. |

<a id="dashboard-flights"></a>

### 3.26. `interface/dashboard/dashboard_flights.py`

**Source:** [interface/dashboard/dashboard_flights.py](../interface/dashboard/dashboard_flights.py) · 551 lines · 27 functions

**Responsibility:** Manage flight records, saved-result access and the shared pause/resume/stop and one-shot maneuver protocol.

**Policy use:** `Shared`.

**Reading order:** Control/download contracts → FlightTasks initialization/capabilities → start/control/poll → result readers → backend reconciliation → FlightControl lifecycle.

**Classes / data structures:** `FlightTasks`, `FlightControl`.

**Functional flow**

1. `FlightTasks.start()` validates settings and current activity, persists the task and dispatches one seat worker for live streaming or one Slurm worker otherwise. Submission failures retain state instead of blindly submitting a duplicate.
2. `poll()` reconciles backend and durable worker status; get/list/telemetry/artifact/image methods expose results. `control()` writes cooperative commands, canceling scheduler jobs only while they are still pending.
3. `FlightControl` separates persistent pause/resume/stop from a one-shot maneuver bound to episode/abort identity. The worker consumes it once, and the core rechecks the phase before changing flight state. Signals latch stop; `close()` restores handlers. The execute getter/setter are two property accessors, not duplicated flight logic.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `FlightTasks.__init__` | Method | 52 | Create the record root and backend; allow isolated command and seat transports. |
| `FlightTasks.execute@get` | Property getter | 62 | Return the backend command transport used by scheduler operations. |
| `FlightTasks.execute@set` | Property setter | 67 | Replace the command transport without replacing task state. |
| `FlightTasks.capabilities` | Method | 71 | Describe available backends, browser streaming and implemented policy choices. |
| `FlightTasks.start` | Method | 90 | Validate settings, persist a task and start its seat or Slurm worker exactly once. |
| `FlightTasks.control` | Method | 141 | Publish a worker command; only cancel jobs that have not started executing. |
| `FlightTasks.poll` | Method | 173 | Periodically reconcile worker/backend states and retry pending seat releases. |
| `FlightTasks.get` | Method | 197 | Combine a task record with worker status, manifest and validated stream ports. |
| `FlightTasks.list` | Method | 230 | Return at most 100 task views, newest by creation time rather than file modification. |
| `FlightTasks.telemetry` | Method | 234 | Read complete JSONL records from a byte cursor, optionally stopping at an episode boundary. |
| `FlightTasks.artifact_path` | Method | 268 | Resolve an allowed download under its managed metrics or log directory. |
| `FlightTasks.latest_pair` | Method | 290 | Return this run's latest managed RGB pair, falling back to its retained archives. |
| `FlightTasks.archives` | Method | 313 | List current and historical image episodes, marking which belong to this run. |
| `FlightTasks._run_directory` | Method | 349 | Validate a hexadecimal run ID and keep its directory directly under the task root. |
| `FlightTasks._recent_run_ids` | Method | 358 | Select the newest durable IDs without reading display-only worker artifacts. |
| `FlightTasks._poll_seat_worker` | Method | 365 | Acquire a queued seat or reconcile its status; release only after runtime termination. |
| `FlightTasks._poll_slurm_worker` | Method | 391 | Reconcile scheduler state with durable worker completion, preserving partial results. |
| `FlightTasks._capture_run_id` | Static method | 411 | Read the capture run basename from its manifest, accepting Windows and POSIX paths. |
| `FlightTasks._read_retained_pair` | Method | 417 | Choose the newest archived episode/step for this run and read both validated RGB files. |
| `FlightControl.__init__` | Method | 452 | Bind the command file and install cooperative stop handlers on the main thread. |
| `FlightControl.request` | Static method | 467 | Publish lifecycle state or a one-shot maneuver bound to the current episode and retreat. |
| `FlightControl.consume_flight_request` | Method | 491 | Read a maneuver once; rejected or superseded requests are never retried after phase changes. |
| `FlightControl.command` | Method | 499 | Read the latest command; a process signal overrides it with an irreversible stop. |
| `FlightControl.checkpoint` | Method | 510 | Block at a paused step, service display updates and return whether flight may continue. |
| `FlightControl.checkpoint_steps` | Method | 528 | Yield paused steps to the resident Kit loop without recursively updating the application. |
| `FlightControl.close` | Method | 544 | Restore every process signal handler replaced by this control instance. |
| `FlightControl._request_stop_from_signal` | Method | 549 | Latch a stop request; saving and shutdown occur later at the worker's control boundary. |

<a id="dashboard-workstation"></a>

### 3.27. `interface/dashboard/dashboard_workstation.py`

**Source:** [interface/dashboard/dashboard_workstation.py](../interface/dashboard/dashboard_workstation.py) · 746 lines · 37 functions

**Responsibility:** Manage CPU API sessions and dispatch flight workers through Slurm or resident seats, including model-file preparation and ownership checks.

**Policy use:** `Shared`.

**Reading order:** Platform contracts/command wrapper → API ensure/open/stop → WorkstationBackend → standalone stream lease/worker → API readiness helpers → JSON/locks/paths/identity → CLI.

**Classes / data structures:** `WorkstationBackend`, `StreamLease`.

**Functional flow**

1. The API path is ensure_session → verified existing session or one CPU submission → live identity/readiness check. The CPU launcher uses `open_api_session()` to hold the validated lock while dashboard_web serves HTTP. `stop_session()` stops that API, not its flight workers.
2. The flight backend separately submits a headless batch or requests a seat, prepares the workspace/config/model files and dispatches seat_task. FlightTasks later queries completion and returns leases. Team assignment is handled by the workstation broker.
3. Standalone `stream_worker()` reserves ports with StreamLease and runs the WebRTC shell launcher. Dashboard live flights use the resident-seat route, not this standalone worker route.
4. Source fingerprints prevent reusing a service from different source bytes; socket UID checks validate HTTP ownership. This module does not import dashboard_web. New batch worker.log files live at the run root; legacy log paths remain readable.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `run_command` | Function | 45 | Run a checked command with captured text and a timeout; allow a backend transport override. |
| `ensure_session` | Function | 54 | Reuse this checkout's API or submit one CPU job, then verify its live identity and port. |
| `open_api_session` | Context manager | 91 | Validate the recorded CPU allocation and hold its lock while yielding HTTP server settings. |
| `stop_session` | Function | 122 | Stop this checkout's verified CPU API; leave flight workers and saved results intact. |
| `WorkstationBackend.__init__` | Method | 182 | Bind project/output roots and injectable command or seat transports. |
| `WorkstationBackend.capabilities` | Method | 189 | Report scheduler and resident-seat availability without starting a worker. |
| `WorkstationBackend.submit_batch` | Method | 193 | Save scene settings and submit one GPU batch job, retaining uncertain submission state. |
| `WorkstationBackend.start_seat` | Method | 246 | Acquire a seat, prepare its files and dispatch; return the lease if startup fails. |
| `WorkstationBackend.query_job` | Method | 283 | Read a flight's accounting state, treating an absent record as still pending. |
| `WorkstationBackend.cancel_pending` | Method | 293 | Cancel only a still-pending flight job; running workers receive file-based stop requests. |
| `WorkstationBackend.release_seat` | Method | 297 | Return the caller's completed resident seat through its broker. |
| `WorkstationBackend.share_control` | Method | 301 | Make a published control file readable by the resident seat runtime. |
| `WorkstationBackend.output_folder` | Method | 307 | Resolve metrics or legacy scene output, enforcing the managed boundary for seat paths. |
| `WorkstationBackend.image_paths` | Method | 318 | Return retention/cache roots from managed layouts, never worker status paths. |
| `WorkstationBackend._worker_config` | Static method | 331 | Copy settings for one scene; disable Simple capture without changing the original configuration. |
| `WorkstationBackend._prepare_seat_files` | Method | 339 | Prepare shared results, configuration and startup metadata; return the runtime specification. |
| `WorkstationBackend._stage_policy_artifacts` | Method | 372 | Copy the selected policy's declared model files and rewrite only its worker-local paths. |
| `WorkstationBackend._execute_command` | Method | 392 | Apply the common timeout/check/output contract through this backend's transport. |
| `StreamLease.__init__` | Method | 403 | Keep the ownership socket open for the lifetime of the streaming worker. |
| `StreamLease.acquire` | Class method | 408 | Reserve one cross-user slot whose actual TCP and UDP ports are both free. |
| `StreamLease.close` | Method | 429 | Release the abstract-socket reservation when its streaming worker has exited. |
| `stream_worker` | Function | 434 | Run the existing WebRTC launcher in a GPU allocation while retaining its port lease. |
| `stream_worker.request_worker_stop` | Nested function | 461 | Translate process signals into the existing cooperative save-and-stop protocol. |
| `_submit_api_job` | Function | 481 | Persist submission intent before sbatch; distinguish rejected and ambiguous outcomes. |
| `_wait_for_api_ready` | Function | 518 | Wait for a verified health response, reporting state changes without resubmitting. |
| `_read_api_job_state` | Function | 543 | Read the API job from queue/accounting and reject another member's record. |
| `_verified_api_port` | Function | 563 | Accept a ready port only when its live health response matches the saved service identity. |
| `read_json` | Function | 590 | Read JSON, using the default only for a missing file; malformed records remain errors. |
| `write_json` | Function | 598 | Atomically write service JSON into an existing directory using exclusive temporary creation. |
| `exclusive_file` | Context manager | 614 | Hold a nonblocking POSIX lock for the complete launch or API service lifetime. |
| `private_service_directory` | Function | 631 | Validate member-owned, unlinked directories and enforce private service permissions. |
| `current_user` | Function | 649 | Resolve the OS account name used for API ownership and scheduler checks. |
| `source_fingerprint` | Function | 658 | Hash runtime source and selected assets in stable order so API reuse can reject a service launched from different source content. |
| `clean_job_environment` | Function | 670 | Drop inherited Slurm allocation/resource overrides and GPU visibility/budget values. |
| `connection_uid` | Function | 689 | Read the connecting SSH user's Linux TCP socket UID for loopback HTTP ownership checks. |
| `connection_uid.proc_socket_address` | Nested function | 692 | Encode IPv4 host/port in the byte order used by Linux /proc/net/tcp. |
| `main` | Function | 711 | Dispatch existing shell flags; reserve stdout for the startup port or streamed worker output. |

<a id="seat-client"></a>

### 3.28. `interface/seat/seat_client.py`

**Source:** [interface/seat/seat_client.py](../interface/seat/seat_client.py) · 213 lines · 11 functions

**Responsibility:** Request the current account's team seat, prepare its runtime workspace and communicate with the resident application.

**Policy use:** `Shared`.

**Reading order:** Injectable transports → availability/checkout → workspace/source preparation → runtime dispatch → release → permissions, client IP, broker and socket helpers.

**Classes / data structures:** `SeatError`, `SeatClient`.

**Functional flow**

1. `checkout()` sends the client IP to the broker, which determines the team and returns a lease or waiting response. `prepare_workspace()` copies runtime source and applies the required shared access.
2. `start_runtime()` uses `call()` to stop the idle timeline, stage the specification and load/reload seat_task.py. Failure clears the pending specification; the upper backend owns lease release.
3. `call()` assembles socket response chunks and reports nested/outer errors. These methods transport commands across processes; they do not implement another flight controller.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `SeatClient.__init__` | Method | 30 | Keep the command/socket transports injectable; let the broker resolve the caller's team. |
| `SeatClient.available` | Method | 36 | Check local broker availability without acquiring a seat or opening a connection. |
| `SeatClient.checkout` | Method | 40 | Request the caller's team seat; preserve waiting responses and validate assigned endpoints. |
| `SeatClient.prepare_workspace` | Method | 72 | Create a per-flight workspace and source snapshot; leave existing parent permissions unchanged. |
| `SeatClient.start_runtime` | Method | 95 | Stop the idle timeline, stage the flight specification and load the prepared runtime file. |
| `SeatClient.release` | Method | 120 | Return the named or caller-owned seat, preserving the broker's reason if release fails. |
| `SeatClient._copy_runtime_source` | Method | 129 | Copy runtime packages and optional package metadata, excluding Python and pytest caches. |
| `SeatClient.make_shared` | Method | 146 | Make a new shared-seat path writable by all seat service accounts. |
| `SeatClient.client_ip` | Static method | 158 | Use the explicit client IP first, followed by SSH_CONNECTION and SSH_CLIENT. |
| `SeatClient._call_broker` | Method | 169 | Run one broker request and decode JSON, allowing nonzero exits with structured wait/refusal data. |
| `SeatClient.call` | Method | 183 | Send one local control command, assemble its JSON response and surface outer or nested errors. |

<a id="seat-task"></a>

### 3.29. `interface/seat/seat_task.py`

**Source:** [interface/seat/seat_task.py](../interface/seat/seat_task.py) · 253 lines · 12 functions

**Responsibility:** Schedule and execute the shared simulation inside an already-running Isaac seat without shutting down Kit.

**Policy use:** `Shared`.

**Reading order:** Public scheduling → async flight/failure handling → specification, arguments and paths → GPU setup and temporary compatibility contexts → JSON writer → MCP load-time entry.

**Functional flow**

1. When loaded by MCP, the module consumes the staged specification and calls `schedule()`. It validates paths, publishes scheduled status and starts `_run_flight()` as an asynchronous task, rather than using a normal `__main__` entry.
2. `_run_flight()` waits for Kit, prepares shared CLI arguments and GPU physics, then runs the common async adapter inside temporary dome/Warp compatibility contexts. Failures preserve recorded results and publish runtime status.
3. The Warp wrapper unwraps proxy arrays and restores the original function on exit. Cleanup restores the working directory and local task flag; it neither closes resident Kit nor directly returns the broker lease, which the API backend coordinates.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `schedule` | Function | 26 | Validate and schedule one flight; reject an active task and return the scheduled identity. |
| `_run_flight` | Async function | 39 | Run the shared simulator in the resident app, record its outcome and release local task ownership. |
| `_record_runtime_failure` | Function | 67 | Record the runtime error while preserving saved rows and any already-terminal flight status. |
| `_validate_specification` | Function | 87 | Normalize the task specification and enforce prepared source, configuration, output and image paths. |
| `_build_runtime_arguments` | Function | 127 | Use the shared launcher parser and existing output defaults, then select the resident GPU backend. |
| `_add_runtime_paths` | Function | 148 | Load the prepared source first and add the workstation Isaac Lab site packages in sorted order. |
| `_prepare_gpu_physics` | Function | 158 | Replace the MCP-created CPU tensor view with the seat GPU and connect Lab settings to live Kit. |
| `_suspend_preloaded_domes` | Context manager | 175 | Temporarily disable preloaded domes through session opinions; restore them without altering new scene lights. |
| `_adapt_warp_launch` | Context manager | 205 | Unwrap Lab ProxyArray arguments for the resident Warp launch function, restoring it on exit. |
| `_adapt_warp_launch.unwrap_proxy_arrays` | Nested function | 216 | Replace proxy entries with their Warp arrays, retaining ordinary entries and None. |
| `_adapt_warp_launch.launch_with_unwrapped_arrays` | Nested function | 222 | Adapt the four array argument groups and forward all other launch arguments unchanged. |
| `_write_runtime_json` | Function | 241 | Atomically replace a runtime/status JSON file using the existing temporary-file and serialization format. |

<a id="run-autonomous"></a>

### 3.30. `launchers/run_autonomous.py`

**Source:** [launchers/run_autonomous.py](../launchers/run_autonomous.py) · 204 lines · 4 functions

**Responsibility:** Provide the simulation CLI: validate options, start/close Isaac or send a control command to an existing flight.

**Policy use:** `Shared`.

**Reading order:** Import-root setup → main → grouped argument parser → integer validators → `__main__`.

**Functional flow**

1. Normal launch builds the shared parser, adds Isaac options, parses/prepares configuration, creates AppLauncher, calls the shared simulation adapter and closes the application in finally. Required gate failure can set a nonzero exit status.
2. With --command and --control-dir, main instead sends a FlightControl request before importing/starting Isaac. Seat execution reuses `build_parser()` without calling main or starting a second application.
3. Argument type helpers are invoked by argparse when parsing values. Project help can be displayed without Isaac Lab; actual simulation still needs its compatible native environment.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `main` | Function | 32 | Send a command to an existing flight without starting Isaac, or prepare configuration, launch Isaac, run the shared simulation and close the application in finally. |
| `build_parser` | Function | 79 | Build shared project arguments; main adds Isaac options after importing AppLauncher. |
| `_positive_int` | Function | 187 | Parse a strictly positive integer for counts and capture/display intervals. |
| `_nonnegative_int` | Function | 195 | Parse a nonnegative integer, retaining zero as the disabled-abort value. |

<a id="run-dashboard"></a>

### 3.31. `launchers/run_dashboard.py`

**Source:** [launchers/run_dashboard.py](../launchers/run_dashboard.py) · 40 lines · 1 function

**Responsibility:** Start the Dashboard HTTP API directly or within a verified workstation CPU API session.

**Policy use:** `Shared`.

**Reading order:** Import-root setup → main → `__main__`.

**Functional flow**

1. Direct mode parses output/port options and calls `dashboard_web.run_server()`. Internal --serve mode holds `open_api_session()` around the same server and releases its lock on exit.
2. This entry starts HTTP, not a flight or CPU job submission. The shell launcher manages CPU submission/reuse; Start run requests a flight, and the common seat/Slurm backends remain in use.

**Function reference**

| Function / method | Kind | Line | Purpose and key contract |
| --- | --- | ---: | --- |
| `main` | Function | 18 | Start HTTP with local options or keep the workstation session lock for the entire server lifetime. |
