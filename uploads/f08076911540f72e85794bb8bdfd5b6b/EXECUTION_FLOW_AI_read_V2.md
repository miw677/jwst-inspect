# JWST Autonomous — Execution Flow and Output Reference

This guide follows the current implementation from Dashboard startup to physical flight and saved results. It is intended for AI-assisted code navigation: each section identifies the owner of a calculation, its main entry points, and the next consumer. Paths are relative to `jwst_code/`; tests are omitted.

**Read in order:** [1. Dashboard and dispatch](#1-dashboard-and-flight-dispatch) → [2. Group 3 core](#2-group-3-core-execution) → [3. Supporting interfaces](#3-supporting-interface-flows) → [4. Outputs](#4-output-locations-and-csv-reference).

The current flight path uses true PhysX state. Scripted control and compatible saved PPO inference are implemented; BC, PPO training, and image-based closed-loop control are not provided by this path. Coverage and NBV use a directional proxy, not measured image visibility or mesh-surface coverage.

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

**Chart display path:** `app.js` passes the selected run's data to `charts.js`: `TelemetryChart.render()`.
`telemetry.js`: `Series.ingest()` keeps bounded display history and a separate window of the latest 1,000
original scores. `chartSeries()` preserves plotted step IDs and extrema; `scoreRange()` uses the central
95% of the recent original scores for Detail range (after 40 samples), while Full range includes all retained
extrema. `TelemetryChart` owns axes, clipping, boundary triangles and mouse/keyboard readouts. A tooltip
reports an actual retained point, without interpolating a new score. No display option enters flight
configuration, reward calculation, CSV recording or cumulative-return calculation.

**Dashboard controls:** See [DASHBOARD_INTRO.md, Section 3](DASHBOARD_INTRO.md#3-settings-and-controls--in-page-order) for Pause, Stop, Hover, Abort, their availability and when requests take effect. The flight algorithms themselves are explained in Section 2.6 below.

### 1.2 Compact module call tree

This is an execution/dispatch map, not an import tree. The API and GPU worker are separate processes; both launch modes enter the same assembly block below.

```text
Dashboard API: run_dashboard.sh → launchers/run_dashboard.py
└─ interface/dashboard/dashboard_web.py
   └─ dashboard_flights.py: FlightTasks.start()
      ├─ dashboard_config.py + dashboard_policy/       validate policy/settings
      └─ dashboard_workstation.py: submit_flight()      one GPU Slurm job
         ├─ Live: run_dashboard.sh --stream-worker → stream_worker() → run_webrtc.sh
         └─ Headless: run_batch.sbatch
            ↓ both modes
launchers/run_autonomous.py: prepare_run_arguments() → _prepare_isaac_runtime() → AppLauncher
└─ interface/isaac/isaac_simulation_adapter.py: run_isaac_simulation()
   ├─ isaac_physx_bridge.py → isaac_scene_loader.py     native physics/scene
   ├─ policy_registry.py → isaac_policy/               controller construction
   ├─ isaac_camera_display.py + group2_capture.py      display/frozen RT/PT capture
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
| 1 | `run_inspection()` handles the control boundary | Continue only when the runtime permits the next step. Button behavior and request timing are described in [DASHBOARD_INTRO.md](DASHBOARD_INTRO.md#3-settings-and-controls--in-page-order). |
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
  → InspectionEnvironment.prepare_action()        clamp, queue actuator delay, scale force/torque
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
| Hover | Distance from the saved request position **< 0.2 m**, total relative speed **< 0.1 m/s**. No added dwell or camera-angle gate. |
| Hover → Inspection | Inspection phase, radius within the existing standoff tolerance, absolute radial speed **< 0.1 m/s**, and tangential speed at least **50%** of the effective cruise target. |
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

During Hover, retreat, outer orbit and pending inspection resumes, normal coverage/distance/effort reward terms
are suppressed; the measurements and captures continue. Safety and overspeed deductions remain active in all phases.
Angular overspeed shares the safety penalty. A terminal safety failure can therefore incur both the safety penalty
and the request's one-time failure amount. Completed Hover/outer orbit earns no repeated bonus; later drift does not
re-award the same request. The controller continues position/orbit control after reward settlement.

Events are copied into telemetry before clearing, and existing step caching prevents duplicate engine callbacks
from settling again. Online and offline episode summaries use the same accumulator. `manifest.json` records
`reward_schema=jwst-phase-maneuver-reward-v1` and the actual weights. Changing weights does not retrain a loaded PPO
actor or change Scripted actions. Totals from different scoring versions or manual-command sequences are not directly comparable.

## 3. Supporting interface flows

### 3.1 Group 1: published scene into a common environment

[isaac_scene_loader.py](../interface/isaac/isaac_scene_loader.py): `load_scene()` chooses Simple or Group 1 and assembles the Inspector/cameras. For Group 1, [group1_adapter.py](../interface/group1/group1_adapter.py): `read_group1_scene_spec()` / `mount_group1_scene()` read and mount assets and zones; `mission_config_from_group1()` delegates distance rules to `task_rules.derive_config_from_scene_zones()`.

The result is scene metadata, native prims, and a core configuration used by the same PhysX bridge. Group 1 does not maintain a separate controller, coverage history, or maneuver algorithm. Group 3's own Simple scene is under `autonomous/scenes/`.

### 3.2 Isaac: native physics and camera/display services

| Module | Connection it provides |
| --- | --- |
| `isaac_physx_bridge.py` | Binds the Inspector as an Isaac Lab rigid object, reads true state, applies prepared actions, and delegates task evaluation to the core. `get_true_state()` and `get_capture_snapshot()` serve different consumers. |
| [isaac_camera_display.py](../interface/isaac/isaac_camera_display.py) | Connects camera transforms, overview selection, trajectory/guide display, render-only updates, and frozen capture. It does not choose inspection goals. |
| `isaac_simulation_adapter.py` | Assembles components and callbacks, services native updates, and handles cleanup around the shared core loop. |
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

[group2_storage.py](../interface/group2/group2_storage.py): `Group2Storage.begin_episode()` establishes the archive and retention scope; `commit_pair()` publishes complete image pairs and appends `flight_data.csv`; `end_episode()` records completion/interruption. `export_episode()` can reconstruct the image table from a stopped archive.

[group2_reader.py](../interface/group2/group2_reader.py) reads paired artifacts. [group2_adapter.py](../interface/group2/group2_adapter.py): `predict_frame_states()` / `prediction_to_policy_observation()` define prediction-to-core conversion. That conversion is an integration boundary, not evidence of an active image-to-policy feedback loop. Predictions must not overwrite the true PhysX body state.

### 3.4 GPU worker ownership

`dashboard_workstation.py` submits each GPU job. Live jobs reserve stream ports with `StreamLease`,
publish `stream.json`, and launch the same inspection entry point as headless jobs.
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
