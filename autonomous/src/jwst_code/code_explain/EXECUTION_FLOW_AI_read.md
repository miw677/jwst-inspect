# JWST Autonomous — Execution Flow and Output Reference

This guide follows the current implementation from Dashboard startup to physical flight and saved results. It is intended for AI-assisted code navigation: each section identifies the owner of a calculation, its main entry points, and the next consumer. Paths are relative to `jwst_code/`; tests are omitted.

**Read in order:** [1. Dashboard and dispatch](#1-dashboard-and-flight-dispatch) → [2. Group 3 core](#2-group-3-core-execution) → [3. Supporting interfaces](#3-supporting-interface-flows) → [4. Outputs](#4-output-locations-and-csv-reference).

The current flight path uses true PhysX state. Scripted, compatible saved PPO and BC inference are implemented. Parameter search, demonstration collection and offline BC training use this shared flight path as described in Section 5. PPO training and image-based closed-loop control are not implemented here. Coverage and NBV use a directional proxy, not measured image visibility or mesh-surface coverage.

## 1. Dashboard and flight dispatch

### 1.1 Start the page/API, then request a flight

| Stage | Module and main entry | Result / next consumer |
| --- | --- | --- |
| Start a managed workstation API | `sbatch/run_dashboard.sh` → [dashboard_workstation.py](../interface/dashboard/dashboard_workstation.py): `main()` / `ensure_session()` | Find or submit the user's CPU API session, then start `run_dashboard.py` with its session settings. |
| Start HTTP | [run_dashboard.py](../launchers/run_dashboard.py): `main()` → [dashboard_web.py](../interface/dashboard/dashboard_web.py): `run_server()` | Serve `dashboard_static/` and HTTP endpoints. Opening the page does not start physics. |
| Submit flight settings | `dashboard_static/app.js` → `dashboard_web.py`: `do_POST()` → [dashboard_flights.py](../interface/dashboard/dashboard_flights.py): `FlightTasks.start()` | Validate settings, create a managed run record, and request a worker. |
| Normalize configuration | [dashboard_config.py](../interface/dashboard/dashboard_config.py): `validate_config()`, `mission_config()`, `apply_to_args()` | Check submitted values, build core configuration, and translate it into worker arguments at the relevant startup stages. |
| Select the worker route | `dashboard_workstation.py`: `WorkstationBackend.submit_flight()` | Both modes use an owned GPU Slurm job; the selected launcher differs. |
| Read results | `FlightTasks.poll()` / `telemetry()` / `latest_pair()` → HTTP responses | Present worker status, numerical records, and captured images without recalculating flight dynamics in the browser. |

Policy-specific form options come from `dashboard_policy/` through [policy_registry.py](../interface/policy_registry.py). The shared API, scheduling, result reading, and page remain common.

`app.js:request()` handles one stale-token recovery for both flight and BC controls. Only a POST rejected
with status 403 and `Missing dashboard request token` refreshes GET `/api/config` and retries once.
The server performs that check before dispatch. Form settings stay intact; other permissions, validation,
server and network errors retain their original failure path to avoid duplicate submissions.

**Chart display path:** `app.js` passes the selected run's data to `charts.js`: `TelemetryChart.render()`.
`telemetry.js`: `Series.ingest()` keeps bounded display history. `chartSeries()` preserves plotted step IDs
and extrema; `scoreRange()` fixes Detail range at -20 to +20 from the first step, while Full range includes
all retained extrema. `TelemetryChart` owns axes, clipping, boundary triangles and mouse/keyboard readouts. A tooltip
reports an actual retained point, without interpolating a new score. No display option enters flight
configuration, reward calculation, CSV recording or cumulative-return calculation.

**Dashboard controls:** See [DASHBOARD_INTRO_V2.md, Section 3](DASHBOARD_INTRO_V2.md#3-settings-and-controls--in-page-order) for Pause, Stop, Hover, Abort, their availability and when requests take effect. The flight algorithms themselves are explained in Section 2.6 below.

### 1.2a Standalone CLI dispatch

`launchers/run_cli.py` → SSH JSON stdin on Windows (or direct execution on Linux) →
`interface/cli_runtime.py`. Flight flags resolve through `dashboard_config.apply_to_args(raw_config=...)`;
learning flags resolve through `dashboard_learning.prepare_learning_request()`. Both use the existing
`FlightTasks` / `LearningTasks` and inherited `gpu.slurm_jobs.SlurmJobs.submit_gpu()`. A shared filesystem submission lock
serializes CLI/API starts that use the same output root. Verified running GPU allocations are reused; otherwise the existing Shell
workers are submitted with Slurm. `run_bc_workflow.py` dispatches the same four stage implementations.

CLI dry-run creates neither jobs nor output folders. Management commands reuse task records and
`FlightControl`, with no model loading or new physics process. Native worker entry points remain separate.

### 1.2b Shared GPU preparation

`gpu/gpu_limits.py` reads the current account's published policy. `gpu/slurm_jobs.py` validates requests,
builds Slurm arguments, verifies borrowed allocations and owns submission/query/cancel behavior.
Dashboard keeps its API/stream ports and task presentation; it no longer implements a second scheduler.

For a new gated batch, `submit_gpu()` persists `gpu/request.json` and starts a CPU coordinator through
`sbatch/run_gpu.sh` / `launchers/run_gpu_task.py`. The coordinator calls `gpu/gpu_plan.py` for fresh
matching evidence or a bounded interactive measurement. Official probe samples supply utilization;
owned process trees supply peak VRAM/RSS. Full-task times are scaled estimates from actual bounded work.
The official checker must accept the generated plan before a production batch is submitted.

Each native measurement passes an explicit `--run-id` and writes to `sample_NNN/metrics/`.
The completion check reads that exact `status.json`; it requires completed execution and all requested
control steps. Without a managed ID, the standalone launcher adds another run directory to `--out-dir`.

BC's `workflow.describe_learning_workload()` defines stage work. Each stage consumes verified predecessor
artifacts, then receives its own measured plan/allocation. Native cases can run concurrently through
`NativeFlightRunner`; candidate models use spawned processes with one Optuna dispatcher and a verified
dataset cache per process. The model split, scenario pairing and flight scoring rules stay unchanged.
`recorder.merge_episode_recordings()` preserves CSV schemas and telemetry offsets;
`p2_dataset.merge_demonstration_batches()` preserves teacher contracts and checks every copied shard hash.

Submission intent and uncertain outcomes are durable. Cancellation prevents later work, signals owned
children and retains completed artifacts. Automatic planning cannot override account limits, missing
native runtime capabilities or insufficient measured resources. Live WebRTC keeps its direct interactive
route; a verified existing GPU allocation is reused without a new batch-plan check.

### 1.2 Compact module call tree

This is an execution/dispatch map, not an import tree. The API and GPU worker are separate processes; both launch modes enter the same assembly block below.

```text
Dashboard API: run_dashboard.sh → launchers/run_dashboard.py
└─ interface/dashboard/dashboard_web.py
   └─ dashboard_flights.py: FlightTasks.start()
      ├─ dashboard_config.py + dashboard_policy/       validate policy/settings
      └─ dashboard_workstation.py: submit_flight()      one GPU Slurm job
         ├─ Live: run_dashboard.sh --stream-worker → stream_worker() → run_webrtc.sh
         └─ Headless: gpu/slurm_jobs.py → CPU coordinator → measured plan → batch worker
            ↓ both modes
launchers/run_autonomous.py: prepare_run_arguments() → _prepare_isaac_runtime() → AppLauncher
└─ interface/isaac/isaac_simulation_adapter.py: run_isaac_simulation()
   ├─ isaac_physx_bridge.py → isaac_scene_loader.py     native physics/scene
   ├─ policy_registry.py → isaac_policy/               controller construction
   ├─ isaac_camera_display.py + group2_capture.py      display/frozen RT/PT capture
   ├─ group1_solar_system.py + isaac_solar_overview.py  orbital background and near/far navigation
   ├─ autonomous/evaluation/recorder.py                result writer
   └─ autonomous/environment/inspection_environment.py: run_inspection()
      ├─ autonomous/controllers/*_controller.py        select action
      ├─ isaac_physx_bridge.py                         apply action/advance PhysX
      │  └─ inspection_environment.py                  update task state once
      │     ├─ flight_math.py + definitions.py          state and measurements
      │     └─ task_rules.py + nbv_planner.py            rules/history/next goal
      └─ recorder.py → metrics.py                      record step/update summary
```

`flight_math.py` also supplies controller geometry and attitude calculations. Capture callbacks are invoked by the shared loop; they are not a second flight loop. The short tree shows ownership and convergence, not every helper call.

### 1.3 Where both worker routes converge

Fresh Scripted settings now resolve identically for Dashboard JSON and CLI-only flights: JWST,
8,000 steps, one episode, render stride 4, and shared control/scoring defaults. Terminal flags expose
the 14 registered controls and all reward weights; typed `--set` edits cover remaining saved fields.
`apply_to_args()` validates before mutating args and recomputes linked braking through core formulas.
Both shell launchers append terminal arguments as arrays. `run_batch.sbatch` explicitly disables
livestream/visualizers; unavailable viewport capture is disabled without changing telemetry.
WebRTC resource flags are consumed before `salloc`; headless resources are outer `sbatch` flags.
When the workstation checker is present, shared `gpu_plan.prepare_plan()` obtains matching measured
evidence and `official_plan_comment()` delegates acceptance to `jwst-gpu-plan`. The selected worker
count is actually used by the production runtime. Rejections and uncertain submissions remain in task history.

[isaac_simulation_adapter.py](../interface/isaac/isaac_simulation_adapter.py) uses
`run_isaac_simulation(args, run_config=...)` for both modes. The launcher calls `prepare_run_arguments()` once,
then `_prepare_isaac_runtime()` to read the selected Python's Sim/Lab versions and select a cache keyed by the
actual Sim version and scene. The current workstation uses Sim 6.0.1.0; there is no Sim 6.1-only startup gate.
Only then does it create AppLauncher. The adapter receives the prepared configuration explicitly, assembles
the environment, controller, callbacks and recorder, and calls core `run_inspection()` directly.
It never reloads configuration or chooses another runtime. Dashboard and Shell forward environment overrides;
they do not construct another Kit cache path.
The pre-action callback captures the image synchronously; the post-action callback links it to the resulting
telemetry. Renderer frame waits still use the display module's guarded update sequence.

The adapter owns setup, warm-up, capture and cleanup. It does not own NBV, maneuver history,
rewards or success rules. The launcher closes its Isaac app on completion or failure.

## 2. Group 3 core execution

Most task changes belong in `autonomous/environment/`. Policy algorithms belong in `autonomous/controllers/`; numerical aggregation and export belong in `autonomous/evaluation/`. Interface modules supply physical state and platform services to that core.

### 2.1 One episode and one real control step

**Episode entry:** [inspection_environment.py](../autonomous/environment/inspection_environment.py): `run_inspection()` resets the environment with the episode seed, invokes the episode-start callback, resets the controller, and starts the recorder's episode accumulator. Core `InspectionEnvironment.reset()` initializes phase, coverage, planner state, action delay, and maneuver history.

The repeated sequence is:

| Order | Call / owner | Data passed onward |
| --- | --- | --- |
| 1 | `run_inspection()` handles the control boundary | Continue only when the runtime permits the next step. Button behavior and request timing are described in [DASHBOARD_INTRO_V2.md](DASHBOARD_INTRO_V2.md#3-settings-and-controls--in-page-order). |
| 2 | Adapter callback `on_step_start()` | If capture is due, capture the current **pre-action** state without advancing flight physics. |
| 3 | Environment `get_controller_inputs()` → controller `act()` | Supply observation, the locked navigation goal, pointing direction, phase, and applicable maneuver targets; receive a normalized six-component action. |
| 4 | Native `IsaacInspectionEnv.step(action)` and framework callbacks | Prepare the delayed action, apply force/torque, and advance PhysX. This native `step` is distinct from the core evaluation method below. |
| 5 | Bridge `_evaluate_task_step()` → core `InspectionEnvironment.step()` | Read the resulting true state; update phase, coverage, maneuver completion, safety, reward, and telemetry once for this physical step. |
| 6 | Adapter `on_step_end()` → recorder `append()` | Link any pre-action image to the action/result, write one real-step row, and update the episode accumulator. |
| 7 | `run_inspection()` checks termination/timeout | Continue with the new state and current goal, or finalize this episode. |

Core evaluation is cached by physical step ID: framework reward and termination callbacks reuse it rather than advancing history twice. A control iteration may include several lower-level physics substeps; it still produces one telemetry row.

**Episode exit:** `FlightRunRecorder.end_episode()` fixes the final CSV-row outcome and stores the episode summary. `finish()` saves the applicable run assessment and closes recording resources. The adapter handles capture/control/environment cleanup, including failure paths.

### 2.2 State, geometry, and camera measurements

| Responsibility | File / main functions | Meaning and consumer |
| --- | --- | --- |
| Shared state and observation | [definitions.py](../autonomous/environment/definitions.py): `TargetRelativeState`, `to_policy_observation()`, `build_observation()` | Task-relative position, body orientation, linear/angular velocity, and task signals form the shared 18-D policy input. |
| Range, radial motion, and corridor angle | [flight_math.py](../autonomous/environment/flight_math.py): `relative_motion_geometry()` | Measurements used by core progression, safety, and telemetry. |
| Navigation and pointing inputs | `inspection_environment.py`: `get_controller_inputs()`, `compute_target_direction()`, `compute_camera_pointing()` | Keep the desired inspection location separate from the camera sightline toward the visual target. |
| Camera mounting and orientation math | `flight_math.py`: `camera_world_transform()`, `compute_camera_pointing()` | Apply fixed camera extrinsics to the Inspector pose; compute pointing error and alignment. The Isaac camera module uses this shared math for native camera placement. |

Position is measured from the task origin in **world-aligned axes**. Quaternion order is **XYZW**, describing body orientation in those axes; both velocities use the same axes. The visual center used for camera aiming may differ from the origin used for safety distances.

Camera aiming does not itself render an image. Core math determines the desired/measured direction; Isaac connects the native camera; Group 2 performs paired capture.

### 2.3 Coverage tells the planner what remains

1. After PhysX advances, `InspectionEnvironment._advance_task_state()` calls [task_rules.py](../autonomous/environment/task_rules.py): `update_mission_progress()`.
2. `visible_patch_mask()` compares the Inspector's radial viewing direction with proxy surface directions. Coverage is eligible in `hold`, `inspect`, or `hover` within the configured distance band. It does not use RGB pixels, occlusion, or the camera-alignment flag as a visibility test.
3. The environment maintains both the **current-cycle covered set** and the **episode-wide unique covered set**. Revisiting a previously counted direction does not add unique coverage.
4. `cycle_completion_mask()` identifies full continuous-inspection cycles; `_update_coverage_cycles()` resets only cycle coverage after the completed-cycle snapshot has been built. Episode history and unique coverage survive. Hover defers cycle rollover.
5. [nbv_planner.py](../autonomous/environment/nbv_planner.py): `NBVPlanner.update_locked_goal()` checks the current goal. Reaching it or exhausting its expected new coverage permits reselection during inspection.
6. `select_next_view()` scores candidates by new proxy coverage minus angular travel cost; `select_and_lock_goal()` stores the chosen goal for subsequent controller inputs.

NBV chooses **where to inspect next**. It does not compute force or torque. The goal stays locked between reselection events; the implementation does not pick an unrelated target on every step. Updated post-step coverage guides a later action.

### 2.4 Scripted control decides how to move and point

[scripted_controller.py](../autonomous/controllers/scripted_controller.py): `ScriptedFlightController.act()` consumes the observation and environment-provided guidance.

| Calculation | Main function | Output / next operation |
| --- | --- | --- |
| Select translational behavior | `_compute_target_velocity()` | Desired world-frame velocity for approach, inspection, hover, retreat, outer orbit, or return. |
| Move toward an inspection view | `_inspection_tangent()` | Tangential direction toward the locked NBV goal, combined with radial correction toward standoff distance. |
| Slow down before maneuver arrival | `_maneuver_radial_speed()` | Speed bounded by distance, available acceleration, and maneuver speed limits. |
| Convert velocity error into thrust | `act()` | Velocity feedback → acceleration → mass-scaled force → normalized per-axis force command. |
| Orient the Inspector/camera | `_compute_target_body_quaternion()` → `_compute_target_angular_velocity()` → `_compute_torque_command()` | Desired orientation/angular velocity and torque, with shared quaternion and angular-braking math from `flight_math.py`. These helpers are coordinated by the torque path. |
| Respect actuator bounds | `act()` | Six normalized outputs: force XYZ, then torque XYZ. |

`flight_math.py` owns reusable vector/quaternion operations. Its `angular_braking_angle()` supplies the core configuration's braking-angle property used by the controller. Its `compute_torque_and_braking()` is called during Dashboard configuration conversion to derive linked actuator/braking parameters; it is not the controller's per-step torque command. `task_rules.py` independently evaluates observed safety limits; a desired safe command is not proof that the delayed physical state stayed within every limit.

For PPO, [ppo_controller.py](../autonomous/controllers/ppo_controller.py) performs compatible checkpoint inference during normal operation. Explicit manual maneuvers reuse Scripted control, after which normal policy execution resumes. Do not describe those maneuvers as learned PPO behavior or assume that every PPO action is generated from the Scripted NBV velocity law.

### 2.5 Apply the command, then evaluate the result

[isaac_physx_bridge.py](../interface/isaac/isaac_physx_bridge.py) connects framework callbacks to core computation:

```text
_pre_physics_step(actions)
  → InspectionEnvironment.prepare_action()        clamp and delay commands; Group 1 allocates and pulse-averages its physical valves
_apply_action()
  → native Inspector rigid body                  apply the prepared world-frame wrench
PhysX integration
  → _evaluate_task_step()
     → InspectionEnvironment.step(state, ...)
        → _advance_task_state()                  phase/coverage/safety/arrival/planner updates
        → _calculate_step_metrics()
           → _settle_maneuver()                  one-time outcome from measured state
           → task_rules.compute_maneuver_reward()  signed outcome score
           → task_rules.compute_reward()        total score for this step
        → task_rules.episode_success()           cumulative coverage, safety and abort history
        → _build_step_telemetry()                 assemble one authoritative snapshot
        → _update_coverage_cycles()              prepare the next cycle after snapshot creation
```

The commanded action and delayed applied action are both recorded. Core step evaluation accumulates whole-episode violations and calls `task_rules.episode_success()`:

```text
task_success = (unique coverage > coverage target)
               AND (no recorded violation in any of the five safety categories)
               AND (accepted abort count == completed abort count)
```

The default coverage target is `0.95`. Success is an assessment, not an end-of-flight trigger. A later violation or a newly accepted, unfinished abort can make it false again. Keep-out and outer-range breaches terminate the environment; the configured step limit produces timeout. Other safety flags still affect success even when they do not independently terminate flight.

### 2.6 Hover, retreat, outer orbit, and return

The core owns these physical behaviors regardless of which UI requests them. `task_rules.allowed_flight_commands()` defines eligibility; `InspectionEnvironment.request_flight_command()` rechecks it against the current state and identities. Unavailable requests are rejected, not queued for a later phase.

| Maneuver | Core state / transition owner | Controller / geometry behavior |
| --- | --- | --- |
| Hover | `request_flight_command("hover", ...)` accepts `inspect` and saves the actual position at acceptance; phase becomes `hover`. | Scripted `_compute_target_velocity()` brakes and corrects displacement back to that saved point while attitude control keeps aiming at JWST. The target does not drift with the current body position. |
| Continue inspection | `request_flight_command("continue_inspection", ...)` accepts `hover`, clears the hover target, and restores `inspect`. | Resume the selected policy's normal inspection behavior. |
| Abort / retreat | `request_flight_command("abort", ...)` accepts `inspect` or `hover`; `_begin_abort()` increments the maneuver ID and remembers the departure tangent. | Radial outward motion toward the configured outer holding radius, with braking before arrival. |
| Enter outer orbit | `_advance_maneuver()` requires safe, settled arrival near the holding radius; it fixes the orbit plane and enables outer-orbit control. Completion is counted only after actual cruising is confirmed. | `flight_math.orbit_plane_normal()` uses arrival direction and saved tangent, with a deterministic fallback. `circular_orbit_velocity()` follows that fixed plane around the task origin, correcting radial/plane error. NBV does not guide this orbit. |
| Return to inspection | `request_flight_command("return_to_inspect", ...)` accepts `outer_orbit` and enters `return`. | Fly inward from the current position toward standoff, then brake and settle. There is no requirement to revisit the departure point. |
| Finish return | `_advance_maneuver()` confirms stable return, selects a new locked inspection goal and restores `inspect`. `_settle_maneuver()` emits the return-completed event after actual cruising is confirmed. | Normal policy control continues; another abort or hover can subsequently be accepted. |

These maneuvers preserve episode time, reward history, cumulative coverage, and previous violations. Physical steps and scheduled captures continue during hover, retreat, outer orbit, and return. They do not reset the episode. Abort/return can repeat within one episode.

### 2.7 One-time maneuver outcomes and scoring

`Maneuver` identifies the pending request separately from `MissionPhase`, which controls physical motion.
There are four requests: Hover, Hover → Inspection, Abort and Abort → Inspection. A newly accepted command
replaces any unfinished request without a failure penalty. Invalid commands do not change the pending request.

`InspectionEnvironment._advance_maneuver()` first enables outer-orbit or inspection control after arrival.
`_settle_maneuver()` then checks actual state and emits exactly one completed or failed event:

| Request | Successful outcome |
| --- | --- |
| Hover | Distance from the saved request position **< 0.2 m**, total relative speed **< the scene settling-speed tolerance**. No added dwell or camera-angle gate. |
| Hover → Inspection | Inspection phase, radius within the existing standoff tolerance, absolute radial speed **< the scene settling-speed tolerance**, and tangential speed at least **50%** of the effective cruise target. |
| Abort | Outer-orbit phase and the same cruise test around `abort_orbit_radius_m`. Arrival alone does not complete the request. |
| Abort → Inspection | The same inspection cruise test as Hover → Inspection; no need to revisit the original departure position. |

`task_rules.orbit_cruise_complete()` owns the common cruise test. `mission_config()` resolves the effective
cruise target from the selected controller and its speed cap; PPO manual overrides use default Scripted settings.
The existing Return arrival hold (`hold_min_steps`, default 50 steps) remains; reward confirmation adds no timer.
All successful outcomes require the current step to pass the existing safety checks, including angular speed.

The four Dashboard rows each contain a failure slider **-50..0** and a success slider **0..50**, initially
**-10 / +10**. `compute_maneuver_reward()` reads the one-step events; `compute_reward()` remains the sole total-score
entry. An unresolved request fails once at safety termination or the episode step limit. Success on the final safe
step takes precedence over timeout. Pause creates no steps; Stop/replacement cancels rather than inventing a failure.

The environment latches `_inspection_started` on the first INSPECT step and clears it on episode reset.
Initial APPROACH/HOLD steps have no ordinary coverage/distance/effort score; safety penalties still apply.
Coverage and telemetry continue normally, so pre-inspection coverage is not awarded again at entry. Later
drift into APPROACH/HOLD does not turn scoring off. Each parallel environment has its own start flag.

During Hover, retreat, outer orbit and pending inspection resumes, normal coverage/distance/effort reward terms
are suppressed; the measurements and captures continue. Safety and overspeed deductions remain active in all phases.
Angular overspeed shares the safety penalty. A terminal safety failure can therefore incur both the safety penalty
and the request's one-time failure amount. Completed Hover/outer orbit earns no repeated bonus; later drift does not
re-award the same request. The controller continues position/orbit control after reward settlement.

Events are copied into telemetry before clearing, and existing step caching prevents duplicate engine callbacks
from settling again. Online and offline episode summaries use the same accumulator. `manifest.json` records
`reward_schema=jwst-phase-maneuver-reward-v2` and the actual weights. Changing weights does not retrain a loaded PPO
actor or change Scripted actions. Totals from different scoring versions or manual-command sequences are not directly comparable.

## 3. Supporting interface flows

### 3.1 Group 1: published scene into a common environment

[isaac_scene_loader.py](../interface/isaac/isaac_scene_loader.py): `load_scene()` chooses an independent Simple or Group 1 scene. For Group 1, [group1_adapter.py](../interface/group1/group1_adapter.py): `mount_group1_scene()` loads the selected JWST or Solar composition, validates metre/Z-up coordinates and checks its Inspector/cameras. `read_group1_scene_spec()` reads the zones; `mission_config_from_group1()` delegates distance rules to `task_rules.derive_config_from_scene_zones()`.

Scene selection: Dashboard offers **Simple / JWST / Solar**. Its Group 1 choices save `scene=group1` and
`group1_scene_mode=jwst|solar`; configuration validation and `apply_to_args()` pass that choice through
`_build_environment_config()` and `load_scene()` to `mount_group1_scene()`. The adapter selects
`jwst_scene.usda` (original JWST background plus the shared Inspector) or `group1_scene.usda` (current solar assembly). Both shell
launchers pass `GROUP1_SCENE_MODE`; an empty USD override lets the selected mode choose its own file.
`_create_solar_scene()` constructs orbital playback only for Solar. JWST uses the standard camera lifecycle.
Both compositions reference `inspector.usda` for the same published Inspector visual and consumer-owned physics/camera.
The manifest records both the selected mode and resolved USD path. Physics, policy and CSV columns are shared.

JWST's local composition also applies six static soft fill lights (5000), reduces the existing Sun (66050),
and displays the star dome (2000) without using it for diffuse/specular lighting. Inspector lamps, physical
state and camera geometry stay shared. This visual preset does not change the Solar composition.



The composition references the published JWST, `the published Inspector USD` and `solar_system.usda`. It supplies its own Inspector rigid body and cameras, so Group 1 does not need Simple. The Inspector uses the v6 initial-wet mass/COM/inertia and a consumer-owned collision box.

[group1_solar_system.py](../interface/group1/group1_solar_system.py): `SolarSystemScene` opens `solar_system_data.usdc` separately from Isaac's stage. `update(t)` samples `epoch_code + t / 21600`, keeping local axes and JWST attitude fixed while translating the orbital background. Only background bodies/lights and display guides are changed; the policy and PhysX stay in the local inspection frame. This approximation omits differential orbital gravity and target rotation.

The adapter resets background time before episode warm-up/capture. After each completed physical step, `on_step_end()` updates it to `step * dt`; pre-action capture on the next iteration sees that same time. Rendering and Pause do not advance it. `manifest.json` records the epoch, 1:1 clock and approximation under runtime `solar_system`.

[isaac_solar_overview.py](../interface/isaac/isaac_solar_overview.py): `SolarOverview` owns JWST nearby / Solar system presets, a bottom-right zoom panel and projected labels. Orbit lines, the source grid and markers live under `/World/FlightVisuals/SolarSystem`, appear beyond 100 km and are hidden by the existing capture guard. The full supplied orbital extent determines the far view. Overview exposure is +1 while inspection exposure stays -1. A native camera-facing fill at `/World/FlightVisuals/OverviewLighting/Fill` reveals dark model faces without hiding the star dome. Native Property controls adjust brightness; capture hides the fill through the existing FlightVisuals guard, including failure cleanup. The star dome has zero diffuse/specular contribution. Native image quality and navigation still require workstation verification.

The result is scene metadata, native prims, and a core configuration used by the same PhysX bridge. Group 1 does not maintain a separate controller, coverage history, or maneuver algorithm. Group 3's own Simple scene is under `autonomous/scenes/`.

### 3.2 Isaac: native physics and camera/display services

| Module | Connection it provides |
| --- | --- |
| `isaac_physx_bridge.py` | Binds the Inspector as an Isaac Lab rigid object, reads true state, applies prepared actions, and delegates task evaluation to the core. `get_true_state()` and `get_capture_snapshot()` serve different consumers. |
| [isaac_camera_display.py](../interface/isaac/isaac_camera_display.py) | Connects camera transforms, overview selection, trajectory/guide display, render-only updates, and frozen capture. It does not choose inspection goals. |
| [isaac_solar_overview.py](../interface/isaac/isaac_solar_overview.py) | Owns overview presets, bottom-right zoom controls, native display fill, clipping and labels. Its display callback does not advance the simulation clock. |
| `isaac_simulation_adapter.py` | Assembles components, samples background time at episode/step boundaries, and closes capture/overview before the environment. |
| [isaac_scripted.py](../interface/isaac/isaac_policy/isaac_scripted.py) / [isaac_ppo.py](../interface/isaac/isaac_policy/isaac_ppo.py) | Translate real policy-specific configuration into controller construction through `create_controller()`. Shared scene, capture, and recorder code is not copied. |

`PausedRenderState.restore_display()` in the camera module is the common owner for restoring saved display settings. Normal overview refresh and exceptional cleanup use that implementation. `drive_updates()` synchronously services the rendering sequences, including native frame/readback futures; these waits do not create a second flight loop. This ownership boundary does not establish that native WebRTC black flashes have been eliminated.

### 3.3 Group 2: paired capture and data exchange

[group2_capture.py](../interface/group2/group2_capture.py) connects the external Factory to a frozen Inspector state. The main path is:

```text
adapter on_step_start() at a capture cadence
  → Group2 capture() → _capture_frame_steps()
     → pause_physics_for_rendering() and synchronize the camera
     → capture RT and PT from the same state; validate the rendered view
     → restore guides and refresh the overview through the display guard
     → verify physics/time stayed fixed; publish the validated pair
  → core chooses action and advances PhysX
  → adapter on_step_end() → record_transition() links image/state/action/next state
```

The capture callback uses the **pre-action control index** `k`; the corresponding recorded physical result is step `k + 1`. For cadence 100, requests occur at `k = 0, 100, 200, ...`. A 6,000-step episode with capture enabled and no early exit therefore requests 60 pairs. Capture is phase-independent, but still requires an enabled/configured capture path; the current Dashboard worker configuration disables it for Simple.

`record_transition()` uses the recorder's shared `json_safe()` conversion for telemetry. A measurement that does not apply, such as hover position error during normal flight, is saved as JSON `null`; the original telemetry row, CSV values and scores stay unchanged.

[group2_storage.py](../interface/group2/group2_storage.py): `Group2Storage.begin_episode()` establishes the archive and retention scope; `commit_pair()` publishes complete image pairs and appends `flight_data.csv`; `end_episode()` records completion/interruption. `export_episode()` can reconstruct the image table from a stopped archive.

[group2_reader.py](../interface/group2/group2_reader.py) reads paired artifacts. [group2_adapter.py](../interface/group2/group2_adapter.py): `predict_frame_states()` / `prediction_to_policy_observation()` define prediction-to-core conversion. That conversion is an integration boundary, not evidence of an active image-to-policy feedback loop. Predictions must not overwrite the true PhysX body state.

### 3.4 GPU worker ownership

`dashboard_workstation.py` submits each GPU job. Live jobs reserve stream ports with `StreamLease`,
publish `stream.json`, and launch the same inspection entry point as headless jobs.
`STREAM_WIDTH` / `STREAM_HEIGHT` default to 1920 / 1080. The worker publishes these dimensions;
`FlightTasks.get()` passes them to `stream_state.js`, which puts them in the viewer URL. `viewer.js`
uses the same dimensions for the WebRTC connection. Dynamic resize is disabled; the browser scales
the fixed video. A stream missing its dimensions must be restarted with the current worker.
`FlightTasks` reconciles Slurm state with saved worker status. Only historical result-path readers
remain for old seat runs; no broker or resident runtime is started.

`policy_registry.load_policy_module()` resolves the corresponding Dashboard or Isaac integration module. Dashboard policy modules describe their options; Isaac policy modules construct the core controller. Add a new policy's actual algorithm under `autonomous/controllers/`, and add interface-specific configuration/loading only where it differs. Group 1/2, native physics, capture, recording, and common UI plumbing remain shared.

## 4. Output locations and CSV reference

### 4.1 Locate the actual worker output

These are current launcher defaults, not a fresh audit of a running server. Explicit output options/environment overrides take precedence. Changing the source checkout from a personal directory to the shared code directory does not by itself change every user's result destination.

| Route | Default run root |
| --- | --- |
| Dashboard with Live WebRTC | `/data/scratch/<user>/jwst_dashboard/<run-id>/` |
| Managed Dashboard, headless flight | `/data/scratch/<user>/jwst_dashboard/<run-id>/` |
| Standalone WebRTC script | `/data/scratch/<user>/jwst_dashboard/<run-id>/` |
| Standalone batch script | `/data/scratch/<user>/jwst_dashboard/<run-id>/` |
| API started directly with `run_dashboard.py` | `<--out-dir>/<run-id>/`; default Linux scratch as above, or `<jwst_code>/output` for Windows preview. |

For each managed run, `comparison.json` identifies the scene, mode and job.
Unified CLI launches use `/data/scratch/<user>/cli/<mode>/<policy>/<task-id>/`; BC learning is under
`cli/headless/bc/<task-id>/`. `interface/task_storage.py` reserves minute-stamped task folders atomically
and locates both classified and historical flat records. All modes/policies within the same root share
the existing submission lock and active-task checks. `--output` changes the CLI root, preserving its layout.
Dashboard and CLI IDs use `YYYYMMDD_HHMM_policy_operation_NNNN` in America/New_York time;
multi-stage BC uses `bc_pipeline`. Old IDs/paths remain readable, and scheduler job numbers are unchanged.
`metrics/manifest.json` records exact CSV paths. Metrics and images live under that same run directory.
`JWST_DASHBOARD_ROOT` changes the default root; shell `RUN_OUTPUT_ROOT` or explicit `OUT_DIR` can override it.

The usual current worker layout is:

```text
<run-root>/
├─ metrics/
│  ├─ telemetry.csv              complete step-by-step flight record
│  ├─ episodes.csv               one cumulative/final row per episode
│  ├─ manifest.json              provenance, configuration and output paths
│  ├─ status.json                current runtime/summary snapshot
│  ├─ telemetry.jsonl            append-only stream for live readers
│  ├─ quantiles.sqlite           disk-backed samples for exact pointing P95
│  └─ gate.json                  separate run-level gate result/applicability
├─ group2_capture/               when capture is enabled; see Section 4.5
└─ worker.log                    Dashboard Slurm worker diagnostics, when applicable
```

Route-dependent control/configuration/stream files may also appear. New runs do not need a separate `logs/` folder for numerical flight history: that history is `metrics/telemetry.csv`. The managed API's own service files live under its `.service/` directory; standalone Slurm logs may be outside the run root.

### 4.2 How the two numerical CSVs relate

[recorder.py](../autonomous/evaluation/recorder.py) defines column order and writes the files. [metrics.py](../autonomous/evaluation/metrics.py): `OnlineEpisodeMetrics.append()` / `summary()` supply the common online and offline aggregation rules. `recompute_episode_metrics()` groups a saved telemetry CSV by episode and applies the same implementation.

- **`telemetry.csv` — 72 columns, schema `jwst-telemetry-v6`:** one post-action row per real control step, with `episode_id`. Finalization amends the last real CSV row's outcome; it does not add a fictitious physics step.
- **`episodes.csv` — 45 columns, schema `jwst-episode-metrics-v7`:** completed episode rows plus one current cumulative row while an episode runs. Recorder flushes replace that current summary periodically; completion fixes the row.
- Ten uninterrupted 6,000-step episodes produce **60,000 telemetry rows and 10 episode rows**, excluding headers. Early termination or manual stopping produces fewer real-step rows.
- The tables below follow the exact header order. Fractions use `0..1`, not percentages. Normalized actions are dimensionless, bounded per axis by `-1..1`.
- Maneuver events are one-step facts in telemetry; episode summaries count them and total `maneuver_reward`. That amount is already part of `reward` / `episode_return`, so it must not be added to the total again. The separate `hover_count` and `abort_count` describe maneuver use, not successful outcomes.

### 4.3 `telemetry.csv`: complete field reference

Each vector component is a separate CSV column. Pose/motion use the task-relative, world-aligned convention described in Section 2.2.

| Group | Column | Meaning |
| --- | --- | --- |
| Episode and phase | `episode_id` | One-based episode identifier within this run. |
| Episode and phase | `seed` | Reset/randomization seed for this episode. |
| Episode and phase | `step` | Completed control-step number in this episode. |
| Episode and phase | `dt_s` | Simulated duration of this control step, in seconds. |
| Episode and phase | `phase` | Resulting task phase, including `hover`, `abort`, `outer_orbit`, and `return`. |
| Episode and phase | `episode_status` | Recording lifecycle; normally `running`, with the final row amended at completion/interruption. |
| Episode and phase | `termination_reason` | Core termination/timeout or recorder finalization reason; not the task-success flag. |
| Episode and phase | `time_out` | Whether this step reaches the configured episode step limit. |
| Pose | `position_x_m` | Inspector X position relative to the task origin, m. |
| Pose | `position_y_m` | Inspector Y position relative to the task origin, m. |
| Pose | `position_z_m` | Inspector Z position relative to the task origin, m. |
| Pose | `quaternion_x` | Body-to-world orientation quaternion X component. |
| Pose | `quaternion_y` | Body-to-world orientation quaternion Y component. |
| Pose | `quaternion_z` | Body-to-world orientation quaternion Z component. |
| Pose | `quaternion_w` | Body-to-world orientation quaternion scalar W component; XYZW order. |
| Distance | `range_m` | Distance from task origin, m. |
| Distance | `standoff_error_m` | Absolute difference between range and target standoff, m. |
| Linear motion | `linear_velocity_x_mps` | World-aligned X velocity, m/s. |
| Linear motion | `linear_velocity_y_mps` | World-aligned Y velocity, m/s. |
| Linear motion | `linear_velocity_z_mps` | World-aligned Z velocity, m/s. |
| Linear motion | `speed_mps` | Euclidean norm of linear velocity, m/s. |
| Angular motion | `angular_velocity_x_radps` | World-aligned angular velocity X component, rad/s. |
| Angular motion | `angular_velocity_y_radps` | World-aligned angular velocity Y component, rad/s. |
| Angular motion | `angular_velocity_z_radps` | World-aligned angular velocity Z component, rad/s. |
| Angular motion | `angular_speed_radps` | Euclidean norm of angular velocity, rad/s. |
| Translation control | `commanded_force_x_normalized` | Clamped X force command before actuator delay. |
| Translation control | `commanded_force_y_normalized` | Clamped Y force command before actuator delay. |
| Translation control | `commanded_force_z_normalized` | Clamped Z force command before actuator delay. |
| Translation control | `applied_force_x_normalized` | Delayed X force command actually applied this step. |
| Translation control | `applied_force_y_normalized` | Delayed Y force command actually applied this step. |
| Translation control | `applied_force_z_normalized` | Delayed Z force command actually applied this step. |
| Attitude control | `commanded_torque_x_normalized` | Clamped X torque command before actuator delay. |
| Attitude control | `commanded_torque_y_normalized` | Clamped Y torque command before actuator delay. |
| Attitude control | `commanded_torque_z_normalized` | Clamped Z torque command before actuator delay. |
| Attitude control | `applied_torque_x_normalized` | Delayed X torque command actually applied this step. |
| Attitude control | `applied_torque_y_normalized` | Delayed Y torque command actually applied this step. |
| Attitude control | `applied_torque_z_normalized` | Delayed Z torque command actually applied this step. |
| Control effort | `translation_effort_ns` | This step's sum of absolute applied force components × `dt_s`, N·s. |
| Control effort | `attitude_effort_nms` | This step's sum of absolute applied torque components × `dt_s`, N·m·s. |
| Navigation | `navigation_goal_index` | Planner's stored candidate index; it may persist while inspection navigation is inactive. |
| Navigation | `nbv_goal_reached_event` | One-step event that the locked inspection view was reached; not overall mission success. |
| Coverage | `cycle_id` | One-based coverage-cycle ID; not an episode ID. |
| Coverage | `coverage_fraction` | Covered fraction in the current cycle; it may reset for a new cycle. |
| Coverage | `new_coverage` | Newly covered patches in this cycle on this step, divided by total proxy patches. |
| Coverage | `cycle_completed` | One-step event for a completed full continuous-inspection coverage cycle. |
| Coverage | `unique_coverage_fraction` | Cumulative deduplicated fraction across this episode's cycles. |
| Coverage | `coverage_target` | Configured success threshold, default `0.95`; success uses a strict greater-than comparison. |
| Camera | `camera_pointing_error_deg` | Angular error between the camera viewing direction and target sightline, degrees. |
| Camera | `camera_aligned` | Whether pointing error is within the configured alignment tolerance. |
| Task result | `reward` | Reward computed for this step by core task rules. |
| Task result | `maneuver_reward` | Signed one-time request score on this step; included in reward. Zero while pending or after settlement. |
| Task result | `task_success` | Current cumulative assessment: coverage above target, no whole-episode violations, all accepted aborts completed. |
| Hover and resume | `hover_position_error_m` | Three-dimensional distance from the saved Hover point, m; NaN outside Hover. |
| Hover and resume | `hover_completed_event` | One-step event for reaching the saved point within the fixed position/speed tolerances. |
| Hover and resume | `hover_failed_event` | Unfinished Hover failed at safety termination or the step limit. |
| Hover and resume | `hover_inspect_completed_event` | One-step event for actual inspection cruising after Continue inspection. |
| Hover and resume | `hover_inspect_failed_event` | Unfinished Hover → Inspection failed at safety termination or the step limit. |
| Abort and return | `abort_id` | Count/identity of accepted aborts so far in this episode; zero before the first abort. |
| Abort and return | `abort_requested` | Active abort-mode latch; stays true in outer orbit and clears when return is accepted. |
| Abort and return | `abort_trigger_event` | One-step event when an abort starts. |
| Abort and return | `abort_success` | Latest abort's completed-retreat latch; false before completion, reset by a new abort. |
| Abort and return | `abort_completed_event` | One-step event when safe outer-orbit cruising has actually started after retreat. |
| Abort and return | `abort_failed_event` | Unfinished Abort failed at safety termination or the step limit. |
| Abort and return | `return_trigger_event` | One-step event when return to inspection is accepted. |
| Abort and return | `return_completed_event` | One-step event when safe inspection cruising has actually resumed after an outer-orbit return. |
| Abort and return | `return_failed_event` | Unfinished Abort → Inspection failed at safety termination or the step limit. |
| Safety | `corridor_angle_deg` | Angle between current radial direction and configured approach axis, degrees. |
| Safety | `keepout_violation` | This step is inside the keep-out radius. |
| Safety | `corridor_violation` | During approach, this step exceeds the permitted corridor angle. |
| Safety | `velocity_violation` | This step exceeds the linear-speed limit. |
| Safety | `angular_velocity_violation` | This step exceeds the angular-speed limit. |
| Safety | `outside_range` | This step is beyond the maximum activity radius. |

Hover is identified by `phase=hover`; there are no separate telemetry `hover_count` or `hover_steps` columns. `metrics.py` derives them from phase transitions and rows. Likewise, per-episode effort totals are sums of the two per-step effort columns; extra cumulative-effort columns are not emitted.

### 4.4 `episodes.csv`: complete field reference

Unless stated otherwise, aggregation covers all recorded steps in the episode so far. **Nominal-control window** means phase in `hold`, `inspect`, `hover`, or `complete`, with `abort_requested=False`. Standoff and camera-quality summaries use this window so deliberate retreats do not count as ordinary inspection tracking error. Camera statistics additionally require a finite pointing-error value.

| Group | Column | Meaning / calculation |
| --- | --- | --- |
| Episode and status | `episode_id` | Episode identifier, matching telemetry. |
| Episode and status | `seed` | Episode reset seed. |
| Episode and status | `steps` | Number of recorded real control-step rows. |
| Episode and status | `duration_s` | Sum of `dt_s`; simulated flight time, not rendering/waiting wall-clock time. |
| Episode and status | `episode_status` | Current recording outcome, e.g. running/completed/stopped/failed. |
| Episode and status | `termination_reason` | Latest/final recorded lifecycle reason. |
| Episode and status | `partial` | Whether this is an interrupted/incomplete episode outcome; independent of success. |
| Task result | `task_success` | Recomputed from latest unique coverage, all five violation counts, and accepted/completed abort counts. |
| Task result | `episode_return` | Sum of step rewards. |
| Task result | `maneuver_reward` | Sum of signed per-step maneuver_reward; already included in episode_return. |
| Coverage | `final_coverage` | Latest current-cycle `coverage_fraction`; not the maximum across cycles. |
| Coverage | `unique_coverage_fraction` | Latest cumulative unique coverage for the whole episode. |
| Coverage | `completed_cycles` | Count of `cycle_completed` events. |
| Coverage | `time_to_coverage_target_s` | Cumulative simulated time at the first unique-coverage value strictly above the target; NaN if never reached. |
| Navigation | `nbv_goals_reached` | Count of `nbv_goal_reached_event` events. |
| Distance control | `min_range_m` | Minimum range across all phases, m. |
| Distance control | `standoff_mae_m` | Mean absolute standoff error within the nominal-control window, m. |
| Distance control | `standoff_max_error_m` | Maximum absolute standoff error within the nominal-control window, m. |
| Camera control | `p95_pointing_error_deg` | Exact 95th percentile of eligible pointing errors, degrees. |
| Camera control | `camera_aligned_fraction` | Aligned eligible camera samples divided by all eligible camera samples. |
| Motion | `max_speed_mps` | Maximum linear speed across all phases, m/s. |
| Motion | `max_angular_speed_radps` | Maximum angular speed across all phases, rad/s. |
| Motion | `path_length_m` | Sum of distances between consecutive recorded positions, m; excludes the unrecorded reset-to-first-row segment. |
| Control effort | `translation_effort_ns` | Sum of per-step translational effort across all phases, N·s. |
| Control effort | `attitude_effort_nms` | Sum of per-step attitude effort across all phases, N·m·s. |
| Hover and resume | `hover_count` | Count of observed transitions into `phase=hover`. |
| Hover and resume | `hover_steps` | Count of rows whose resulting phase is `hover`. |
| Hover and resume | `hover_completed_count` | Count of hover_completed_event rows; one per successful Hover request. |
| Hover and resume | `hover_failed_count` | Count of hover_failed_event rows; cancellations are excluded. |
| Hover and resume | `hover_inspect_completed_count` | Count of successful inspection resumes from Hover. |
| Hover and resume | `hover_inspect_failed_count` | Count of failed inspection resumes from Hover. |
| Abort and return | `abort_injected` | Whether any abort was accepted; includes manual aborts despite the historical field name. |
| Abort and return | `abort_count` | Count of accepted abort-trigger events. |
| Abort and return | `abort_steps` | Count of rows with `phase=abort`; excludes `outer_orbit` and `return`. |
| Abort and return | `abort_completed_count` | Count of actual outer-orbit cruise completions, deduplicated by abort identity. |
| Abort and return | `abort_failed_count` | Count of abort_failed_event rows. |
| Abort and return | `abort_success` | True if at least one abort occurred and every accepted abort completed; false when there were no aborts. |
| Abort and return | `abort_response_time_s` | Maximum trigger-to-completion time among completed retreats, using cumulative recorded `dt_s`; NaN if none completed. |
| Abort and return | `return_to_inspect_count` | Count of actual inspection cruise completions after returning from the outer orbit; Hover resumes are separate. |
| Abort and return | `return_failed_count` | Count of failed inspection resumes from the outer orbit. |
| Safety violations | `keepout_violation_count` | Number of steps with a keep-out violation. |
| Safety violations | `corridor_violation_count` | Number of steps with an approach-corridor violation. |
| Safety violations | `velocity_violation_count` | Number of steps exceeding the linear-speed limit. |
| Safety violations | `angular_velocity_violation_count` | Number of steps exceeding the angular-speed limit. |
| Safety violations | `outside_range_count` | Number of steps beyond the maximum activity radius. |

Safety counts are **violating steps**, not counts of separate incidents. A summary with no eligible nominal-control samples has NaN for the corresponding standoff/camera statistics. Hover/abort step counts use the phase recorded after evaluation; an arrival row can already be `outer_orbit` or `inspect`.

Effort is a component-wise absolute wrench integral calculated by `flight_math.applied_action_effort()`. It is not signed net impulse, joules, propellant mass, or total thruster energy. Converting it to fuel/energy requires a propulsion model. The two effort units must not be added together.

`gate.json` is a separate run-level assessment. When applicable, it checks all five safety counts across every episode, including `outside_range_count` through `zero_outside_range_violations`. A completed retreat cannot hide a later range violation. In continuous inspection or incomplete runs, the current recorder marks that gate not applicable; this is different from the per-episode `task_success` condition above.

### 4.5 Images and operational records

When archival capture is enabled, the usual `group2_capture/` layout contains `episode_<identity>/flight_data.csv`, `episode.json`, and `step_<index>/` directories with `rgb_rt.png`, `rgb_pt.png`, and `frame.json`. A standalone storage configuration without a shared retention root adds a cadence/mode directory above each episode archive. Retention keeps the configured number of episodes independently for each cadence; the active episode counts toward that limit.

`flight_data.csv` is a **capture-indexed truth-state table**, not another full-step telemetry table. Its columns are:

- Capture identity/time/images: `step`, `time_s`, `rt_path`, `pt_path`.
- Inspector position and orientation: `x`, `y`, `z`, `qx`, `qy`, `qz`, `qw`.
- Inspector linear/angular velocity: `vx`, `vy`, `vz`, `wx`, `wy`, `wz`.
- Episode and phase: `episode_id`, `phase`.

The truth-state convention is metres/radians/seconds and XYZW quaternion order. `frame.json` adds capture provenance, camera/render validation, and transition information. Archive-disabled capture maintains a live pair rather than promising a retained episode CSV/image dataset. Live cache paths can turn over and should not be treated as permanent archive paths.

Operational JSON, JSONL, SQLite, and worker logs serve configuration, status, live reading, percentile storage, provenance, and diagnostics. The complete numerical flight history and per-episode comparison remain the two CSVs described above.

## Published Inspector / Factory path (2026-09-23)

`dashboard_config.motion_profiles()` -> v7 config -> `inspector_mission()` -> scene load -> `configure_inspector()` -> one PhysX rigid body. Initial-wet mass/COM/inertia are applied together. The bridge reads actor-origin linear velocity and writes actor-origin reset velocity using Isaac Lab's `root_link_lin_vel_w` / `write_root_link_velocity_to_sim_index`; this avoids mixing COM velocity with actor-origin position. Controller torque uses world-to-body conversion, I alpha + omega cross I omega, and conversion back to world axes. Gyroscopic forces are enabled in the published body.

Capture -> verify frozen state -> `_group2_alignment()` -> `Group2Storage.commit_pair()` -> `flight_data_row()` appends schema fields. This has no controller-observation side effect.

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

## 5. Parameter search, teacher demonstrations and BC

The four numbered implementations live in `autonomous/behavior_cloning/`. The CLI checks allocation
and invokes `workflow.run_workflow()`, supplying settings validation. `WorkflowServices` provides pinned
artifact checks and native execution; stage modules do not import CLI modules or the Dashboard API.
All trials/playback still use the existing scene, PhysX bridge, environment and recorder.

```text
launchers/run_bc_workflow.py → behavior_cloning/workflow.py
├─ p1_automl_search.py: teacher parameter search → measured qualification → teacher files
├─ p2_collect_demonstrations.py: plans + cycle budgets + collection/replacement
│  └─ p2_dataset.py: paired pre-action NPZs and manifest
├─ p3_automl_search.py → p3_train.py: configuration search → train models → shortlist
└─ p4_validate_flight.py: paired candidate flights → frozen winner → untouched final tests

Shared: bc_model.py (features/network/loading), flight_cases.py (cases/scheduling),
        flight_evaluation.py (metrics/qualification/ranking), automl_settings.py (BC search choices).
Shared flight parameters: environment/parameter_settings.py.
NativeFlightRunner: workflow.py → launchers.run_autonomous → shared native PhysX runtime.
```

### 5.1 Fixed experiment versus variable parameters

`environment/parameter_settings.py` owns the 14 shared flight parameters and applies gains, speed limits,
planning and actuator budgets. It recalculates braking/cruise while preserving physical properties and
the study safety ceilings. `behavior_cloning/automl_settings.py` owns the six training search choices
and TPE helpers. The API validates descriptors before sending choices to the worker. `flight_cases.py`
owns scenario validation and command scheduling. Qualification thresholds and reward coefficients stay fixed. Optuna TPE
receives negative measured time-ratio evaluation and signed constraints (<=0 is feasible). JSON progress and SQLite study state both preserve the study identity.
`FlightAssessment` reuses `OnlineEpisodeMetrics` and adds contiguous Hover stability checks, command
completion checks and fixed quality thresholds. `aggregate_assessments()` uses the worst constraint across
scenarios, so a good average cannot hide a tested safety violation. Search settings and source hashes are
frozen for resume. No feasible/validated teacher means no teacher export.

### 5.2 One causal collection path

At episode start, the plan supplies a reproducible seed and the recorder, controller, scheduler and encoder
reset their own state. At each control boundary:

1. Honor Pause/Stop. When a plan is active, reject competing manual maneuvers.
2. `ScenarioScheduler.before_step()` checks absolute trigger steps or seeded dwell, phase, previous
   completion events and optional sustained Hover stability, then calls the
   existing `request_flight_command()` API. It does not implement phase transitions itself.
3. Complete any optional image capture. Read controller inputs and evaluate the Scripted teacher.
4. `DemonstrationWriter.before_action()` copies **that pre-action input** and **that teacher command**.
   The encoder includes prior commands only; it never adds its target action to its own input.
5. Advance native physics. Assess the resulting telemetry, remember completion events and commit the pending
   sample with `after_step()`. Append the original telemetry through the existing recorder.
6. On episode end, qualify only completed flights that meet all fixed requirements; preserve stopped/failed
   shards as unqualified. Finalize the assessment and original CSVs, then close the dataset and all resources.

There is no reconstruction of dense actions from sparse Group 2 image CSVs. Capture remains optional and
keeps its own cadence. A physics exception does not commit the pending sample; previous completed steps
remain inspectable in an unqualified shard.

### 5.3 Learned policy interface

`bc_model.HistoryEncoder` is used unchanged during recording and inference. Each frame contains the existing
18-D observation, 8 phase indicators, 12 public guidance values and 6 previous commanded actions. Default
four-frame history gives 176 inputs. Guidance comprises the navigation direction, pointing direction,
outer-orbit normal and relative Hover anchor (masked outside Hover). It comes from the core planner/task
state, not a second planner inside BC. The MLP returns six bounded normalized world-frame wrench commands.
Scripted's private roll memory is not leaked into the data; finite history is an approximation whose effect
must be assessed in closed loop.

Training groups complete episodes by seed, fits normalization on training samples and selects weights
using validation error. Phase balancing affects training sampling, while reported holdout errors use all
samples. `policy.pt` freezes normalization, feature schema, dynamics/action scaling and dataset identity.
The generated BC run-config selects the correct policy; run-config overrides take precedence over ordinary
CLI controller flags, so do not try to select BC by combining a Scripted run-config with `--controller bc`.

`isaac_bc.configure_mission()` restores trained force/torque, linear/angular speed limits and maneuver cruise before body construction.
`BCFlightController` checks the complete recorded contract after native scene geometry is known. BC drives
all phases; it does not automatically substitute Scripted for Hover/Abort/Return. This differs from the
existing PPO manual-maneuver path. No flight competence is inferred from loading a checkpoint.

### 5.4 New artifacts and unchanged interfaces

| Location | Content |
| --- | --- |
| Study `search.json`, `settings.json`, trial folders | Search identity, proposals, actual results, command arguments and worker logs; every flight keeps existing metrics files. |
| Study `validation.json`, `result.json` | Held-out candidate/baseline results and whether teacher export was permitted. |
| Study teacher/evaluation experiment JSONs | Frozen overrides, fresh seeds and planned command timing for collection/evaluation. |
| Flight `metrics/flight_assessment.json` | Per-episode measurements, sustained Hover evidence, actual mission, schedule status and worst-case constraints. |
| Dataset `manifest.json`, `episode_*.npz` | Source hashes, teacher/physics/feature contract, synchronized dense arrays and episode qualification. |
| Training `policy.pt`, `training_report.json`, optional `bc_run_config.json` | Selected weights/normalization, seed splits/phase counts/action errors and playback settings. |

`telemetry.csv` remains 72 columns, `episodes.csv` 45, and Group 2's aligned capture CSV is unchanged.
The model checkpoint starts with `closed_loop_validation=not_run`; physical evaluation receipts remain
separate evidence. Current runtime input remains truth. Future Group 2 estimated-state input needs an
explicit estimator/time/validity boundary and new validation, even if the BC feature shape is preserved.

Complete commands and provisional search/acceptance defaults:
[HOW_TO_USE.md](../HOW_TO_USE.md#parameter-optimization-and-bc).


### 5.7. Dashboard learning jobs

The top GPU resource row has an optional manual time checkbox for both Scripted and BC. Scripted's
unchecked time is 60 minutes; `dashboard_learning.estimate_learning_time()` computes BC's automatic
allocation from stage work units and metadata without loading training arrays or models in the CPU API.
`LearningTasks.start()` records `time_budget`, checks batch MaxTime through `WorkstationBackend.partition_time_limit()`
and submits selected `--time` / `--gres`. `workflow.run_workflow()` forwards that recorded time to native
stage runners and records successful stage elapsed seconds for later calibration. Manual values override
allocation time, while the automatic estimate remains recorded. No new physical/policy loop or Bash launcher is needed.

`bc_workbench.js` presents independent Optimize / Collect / Train / Validate panels and reuses
`charts.js` for measured results. `dashboard_web.py` routes `/api/learning` through the existing
loopback/owner/origin/token checks. `dashboard_learning.py` validates settings and pins selected
artifact metadata/weights, then submits one GPU Slurm allocation via the shared command transport
and `run_batch.sbatch`. `launchers/run_bc_workflow.py` runs the requested stage(s) in that allocation.
The workflow supplies `NativeFlightRunner` to stage 1 `run_study`; the search never constructs its own runtime.
Stage 3 calls `p3_automl_search.run_training_search()` → `tune_bc()` → `p3_train.train_candidate()`.
The search module owns GPU availability, AutoML and dataset lineage; the trainer owns one numerical model.
Neither search nor single-model training imports the workflow or calls back into its orchestration.

Search uses fixed scenarios and qualification limits. Collection inherits the teacher's tested mission
types and physical configuration. Training requires CUDA and atomically writes `training_progress.json`
after each epoch; validation/test losses remain distinct from flight performance. Paired assessment
checks teacher gains/actuator limits and scene/mission/reward compatibility, excludes development seeds,
then runs teacher and BC on the same new scenario schedule. Its comparison JSON retains complete reports
and bounded first-episode traces; existing CSV schemas are unchanged. A failed stage stops the pipeline
while previously qualified result references remain available.

The API persists requests separately from worker progress. Slurm terminal states without a final receipt
are shown as interrupted/cancelled, not completed. Inputs remain locked while a job is active. The existing
flight manager and learning manager share one ownership lock and reject concurrent launches. Live BC
playback uses `FlightTasks.start()` and the existing stream worker/viewer; it is a separate exploratory
flight and does not replace the paired assessment.

`stageMonitor()` in `bc_workbench.js` supplies the same real state to stage cards and the monitor below
each Start/Cancel pair. Global and per-stage Cancel target the active job, independently of history
selection. A local Submitting state prevents duplicate clicks; `LearningTasks.cancel()` records a
`cancellation.json` receipt and repeated requests do not resubmit cancellation. Terminal worker or Slurm
receipts confirm the final state. The API uses the GPU preparation stage even before optimization starts,
and checks whether its child is queued or running. It preserves the worker's actual error message.

`flight_batch_progress()` reads experiment, configuration and small status receipts for serial batches
or their isolated workers. `learning_flight_activity()` locates the current search attempt, collection
batch or validation batch. Neither reads telemetry CSVs or changes qualification. Paired progress uses
the intersection of Teacher/BC completed case indices. Demonstrations count completed qualified shards,
including parallel shards before the final merge. Epoch progress comes from existing candidate receipts.
The monitor collapses parallel details, freezes elapsed time on terminal receipts, and exposes both
coordinator and current-stage worker logs through the bounded log endpoint.

### 5.8 AutoML stage boundaries

Collection allocates safe demonstration quotas across validated families and retries deficits within
three rounds. Each case credits its actual maneuver steps; all cases share one base-budget batch.
Low coverage alone is admitted separately from strict task qualification. Every attempt remains in its
batch folder. Combined shards retain hashes, seeds, plans, budgets and admission evidence. Teacher,
dynamics, planning and history contracts must match.

`p3_automl_search.py` uses TPE and epoch pruning. `p3_train.py` separates split seed from model seed, reconstructs
requested causal windows, reports actual epochs and reserves the action test split. Completed candidate
files are hashed into the shortlist receipt. `publish_candidate()` copies a selected model to a new artifact;
it never changes the imported source model. The API does not import or deserialize Torch models.

`validate_model()` sends each shortlisted candidate through `assess_model()` with the same development
seeds. Both policies use the same teacher base budget and independently credit their actual maneuver steps.
Thus their recorded lengths may differ without reducing either policy's ordinary inspection allowance.
The winner must pass fixed qualification. Stage 1 and stage 4 share matched-scenario time ratios:
50% worst-family + 50% mean-family, lower is better. Within the 0.001 comparison resolution,
lower pointing/standoff error and lower effort break ties; stage 4 uses validation MSE last.
Policy reward is retained for display and never ranks new candidates. Only after selection is frozen does `evaluate_final_test()` read the reserved action test;
another `assess_model()` call flies untouched final seeds. No qualified candidate means no final test.
Original model receipts and test data are not used as feedback during that search. Successful final model
references feed the existing shared BC WebRTC route. GPU trials remain sequential in this first version.

Default Group 1 actuator path: policy world command -> transport queue -> ideal independent
world-axis force/torque scaling -> PhysX -> measured state. Scripted, BC and PPO share it.
Only explicitly enabled published-thruster missions add world-to-body conversion, bounded
28-valve allocation, valve delay/minimum pulses/fuel and substep body-to-world wrench rotation.
The current default Hover, Abort arrival and Return arrival tolerance is 0.1 m/s.
Qualification timing is fixed before teacher search, then reused for demonstrations and paired BC tests.

BC AutoML learning rate starts at 0.0003, searches 0.0001-0.001 in 0.0001 increments, and keeps the test split reserved.

### Shared Scripted and BC controls (2026-09-30)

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

Step 3 now reads frozen search/model receipts into `training_summary()` and a shared frontend
parameter table. Step 4 records candidate parameters, the selected trial and the original search
space in the final report; final qualification is recorded after the untouched final flights.
These additions do not change candidate flight scoring, physics, action interfaces or CSV schemas.

Validation display: shared `selected_scenarios()` now lives in `flight_cases.py` and serves both
worker runs and Dashboard allocation catalogs without changing scenario seeds or timing. Models
use pinned teacher lineage for allocation. Native `FlightAssessment` separately integrates the
applied resultant force into `translation_impulse_ns`, leaving existing effort/constraints intact.
The API derives paired outcomes from matched recorded scenarios; the frontend aggregates Pass /
Fail / N/A, retains unknown history and sums impulse over episodes. Three timing rows move into
a collapsed disclosure; seven main rows, curves and the live entry remain visible.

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


## BC dependency preparation

The CPU resource coordinator checks all requested BC stages before submitting resource measurements.
`runtime_dependencies.py` appends the optional personal add-on directory after the platform site-packages,
imports NumPy/Torch, and verifies the Optuna 4.5.0 pin and installed metadata's compatible transitive requirements when optimization/training is
requested. Failure produces the normal task error and submits no measurement. `run_bc_workflow.py`
rechecks the actual worker, including direct or reused-allocation starts. Successful checks write
`runtime_dependencies.json`; no entry point installs packages at runtime.

GPU cache matching uses `workload_source_fingerprint()` plus the current stage's inputs, execution settings,
runtime versions, slices and effective account limits. The shared policy revision, page assets and
unrelated-stage settings are excluded. Every derived plan still passes the current official checker. The complete application
fingerprint remains in use for API reuse. Valid measurements retain their original timestamp; expiry follows
the live site rule (12 hours when inspected). Preparation reports whether it measures or reuses evidence.

New CLI flight and learning submissions reconcile saved flight records with Slurm first. A finished CLI flight
therefore stops blocking the next task even when no browser/API polling loop was running.

Native BC flight startup is bounded separately from its simulation budget: no status receipt within 180 seconds
fails the batch and retains all outputs. The launcher writes a Python traceback every 60 seconds during Isaac
initialization; this diagnostic stops once initialization returns. Normal flight time still uses the job budget.

Resource samples retain normal early safety terminations as measured execution, without accepting the policy.
They scale from actual saved control steps and repeat short episodes through the measurement window.
Missing, stopped, partial or zero-row samples remain errors; the flight qualification gates are unchanged.


## 2026-10-01 BC recovery and independent history

`p2_collect_demonstrations.py` now assigns clean/perturbed collection quotas and owns `RecoveryPerturbation`.
`run_inspection()` applies its optional action transform between teacher inference and physics. The Isaac
adapter resets and commits the recovery state; `DemonstrationWriter.before_action()` separates the clean
label from executed action history. Saved metadata contains actual perturbation counts and durations.
`LearningTasks` reads registered, account-owned Dashboard/CLI history roots with distinct root/task keys;
`bc_workbench.js` selects and restores a separate record for each stage, including failed development
comparisons. Reading history does not launch flights. No DAgger loop has been added.
