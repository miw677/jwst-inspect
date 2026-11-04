# JWST Autonomous — Execution Flow and Output Reference

## Test output flow

Pytest -> `tests/conftest.py` -> `interface/test_output.py` -> `jwst_output/test/<UTC time>_<purpose>_<id>/`.
Qualification uses the same layout: reports for status/summary/JUnit/plans; runs for flights/CLI; logs for
output; tmp for wrappers/fixtures. Publication keeps the existing flat team format. Ad-hoc checks use
`launchers/run_test.py`; the child sees runs as `JWST_OUTPUT_ROOT` and tmp as its temporary directory.
Explicit producer paths still win. Normal Dashboard/CLI task storage and history lookup do not change.
`old_output/` archives confirmed obsolete artifacts only.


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

This guide follows the current implementation from Dashboard startup to physical flight and saved results. It is intended for AI-assisted code navigation: each section identifies the owner of a calculation, its main entry points, and the next consumer. Paths are relative to `jwst_code/`; tests are omitted.

**Read in order:** [1. Dashboard and dispatch](#1-dashboard-and-flight-dispatch) → [2. Group 3 core](#2-group-3-core-execution) → [3. Supporting interfaces](#3-supporting-interface-flows) → [4. Outputs](#4-output-locations-and-csv-reference).

The current flight path uses true PhysX state. Scripted, compatible saved PPO and BC inference are implemented. Parameter search, demonstration collection and offline BC training use this shared flight path as described in Section 5. PPO training and explicit checkpoint continuation passed a small native GPU check through their separate CLI adapter; controlled interruption and flight quality remain separate checks. The October 3 minimal BC run reached final flight evaluation but failed policy qualification. Image-based closed-loop control remains unimplemented. Whole-target coverage is directional; regional geometric visibility is a separate metric, not proof of image quality.

## 1. Dashboard and flight dispatch

### Native Flight controls (local implementation, 2026-10-02)

Standalone Scripted flights expose a native Isaac `Flight controls` window and matching Dashboard sidebar
groups. CLI and both interfaces share `interface/flight_control.py`; session Start/Close goes through
`interface/flight_session.py`. The window is present in Scripted WebRTC/GUI runs; headless
uses live CLI commands. BC collection and assessments reject manual takeover.

The native window waits for the Property docking area and joins it as a separate tab. Dashboard keeps
Controller at the top and capture controls below the RT/PT previews. Browser reconnect releases only
the local streaming client; session closure remains an explicit worker command. Closed session state
takes precedence over stale running-flight data when deciding whether to display a stream iframe.

The panel provides target-relative translation, camera-relative pitch/yaw/roll, Brake, Look at target, Resume automatic,
speed controls, mounted Inspector lights and scene fill brightness. Translation clicks latch until Brake;
rotation is held and stops on release. Lost focus or an expired heartbeat lease commands finite-force braking. The inspection camera is fixed to the vehicle: turning
the camera uses body torque. Up/Down move toward/away from the target; tangent directions keep their
takeover reference when the camera rotates. Resume automatic physically brakes to the outer orbit, then
returns to inspection. It preserves the episode, real state, coverage and output.

Manual rates default to 0.10 m/s and 2 deg/s, capped by each mission's limits. Active UI motion renews a
two-second lease; movement stops after lost focus, hidden controls or an expired heartbeat.
These are wall-clock input deadlines, independent of the 0.1-second simulation step. Lamps use 0–4 times
their startup photometric power (or intensity for non-photometric lights) and fills 0–2 times; 0 is off. Missing/zero-intensity lamps are unavailable.
The six JWST fills, Sun and star preset remain at startup; light edits are session-only and resettable.

Telemetry records `control_mode` and sticky `manual_assisted`; both numerical CSVs include cumulative
`manual_steps` and `automatic_steps`. Manual physics steps do not consume the automatic episode budget. An assisted episode cannot qualify the autonomous gate, even after returning to automatic.
`operator_status.json` shows actual worker state and `operator_events.jsonl` records discrete command outcomes
beside the CSVs. During manual ownership or its recovery, keep-out/contact flags remain recorded without
native automatic reset. Recovery starts only on explicit Resume automatic, with a bounded deadline. Outside
maximum range and invalid physics still terminate. Pure automatic/BC runs retain strict safety termination.
Recovery counts as automatic steps. Contact sensing reports null when unavailable; it never infers contact
from a radius flag. An assisted flight with a safety failure has a false gate, even after successful recovery.
`InspectorContactMonitor.start()` first sets `/physics/disableContactProcessing=false` through Isaac Lab's
settings manager and reads it back before subscribing. CPU startup otherwise disables those reports.
Setting, readback or subscription failure leaves the monitor unavailable and contact unknown.
After an invalid native step, runtime failure annotates the last valid CSV row and episode outcome; it does
not append an invented kinematic sample. Terminal UI and CSV use the same pre-reset snapshot.
Local CPU/protocol tests do not establish native button rendering, RT/PT brightness or WebRTC responsiveness.


### 1.1 Start the page/API, then request a flight

| Stage | Module and main entry | Result / next consumer |
| --- | --- | --- |
| Start a managed workstation API | `sbatch/run_dashboard.sh` → [dashboard_workstation.py](../interface/dashboard/dashboard_workstation.py): `main()` / `ensure_session()` | Find or submit the user's CPU API session, then start `run_dashboard.py` with its session settings. |
| Start HTTP | [run_dashboard.py](../launchers/run_dashboard.py): `main()` → [dashboard_web.py](../interface/dashboard/dashboard_web.py): `run_server()` | Serve `dashboard_static/` and HTTP endpoints. Opening the page does not start physics. |
| Submit flight settings | `dashboard_static/app.js` → `dashboard_web.py`: `do_POST()` → [flight_tasks.py](../interface/flight_tasks.py): `FlightTasks.start()` | Validate settings, create a managed run record, and request a worker. |
| Normalize configuration | [run_config.py](../interface/run_config.py): `validate_config()`, `mission_config()`, `apply_to_args()` | Check submitted values, build core configuration, and translate it into worker arguments at the relevant startup stages. |
| Select the worker route | `interface/workstation_backend.py`: `WorkstationBackend.submit_flight()` | Both modes use an owned GPU Slurm job; the selected launcher differs. |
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

**Dashboard controls:** See [DASHBOARD_INTRO.md, Section 3](DASHBOARD_INTRO.md#3-settings-and-controls--in-page-order) for Pause, Stop, Hover, Abort, their availability and when requests take effect. The flight algorithms themselves are explained in Section 2.6 below.

### 1.2a Standalone CLI dispatch

`launchers/run_cli.py` → SSH JSON stdin on Windows or with explicit `--host` (otherwise local execution) →
`interface/cli_runtime.py`. Flight flags resolve through `run_config.apply_to_args(raw_config=...)`;
learning flags resolve through `learning_requests.prepare_learning_request()` with the Dashboard's
`learning_tasks.learning_records()` timing history, read once; `cli_runtime._use_latest_inputs()` first fills
each omitted `--teacher` / `--dataset` / `--model` from those records with `learning_tasks.latest_artifact()`
(the Dashboard's **Use latest** order); a learning `--dry-run` also runs `learning_tasks.check_learning_resources()`.
Both use the existing
`FlightTasks` / `LearningTasks` and inherited `gpu.slurm_jobs.SlurmJobs.submit_gpu()`. A shared filesystem submission lock
serializes CLI/API starts that use the same output root. Verified running GPU allocations are reused; otherwise the existing Shell
workers are submitted with Slurm. `run_bc_workflow.py` dispatches the same five stage implementations.
`--cpu-compatibility`, `--region-check` and `--region-dynamic-check MODEL_DIRECTORY` request the validate-only
model checks of one published model (§5.9).

SSH requests default to `/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code`;
`--project` overrides `JWST_CLI_PROJECT`. These transport options do not change the source of a local
Linux invocation: personal development testing uses that package's `run_cli --local`.
Dashboard starts from the same shared root through `sbatch/run_dashboard.sh`, and its API and
submitted workers retain that selected code root. Outputs belong to the executing account.

`execute_cli()` validates that at most one management operation is selected. Existing status/control
commands reuse task records and `FlightControl`. Result operations dispatch through `_result_operation()`:

| CLI operation | Shared owner / result |
| --- | --- |
| `--list`, `--capabilities` | `FlightTasks.list()` / `capabilities()`; learning list uses `LearningTasks.overview()`. |
| `--telemetry` | `_result_scene()` → `FlightTasks.telemetry()`; the same numerical records used by Dashboard charts. |
| `--archives`, `--images` | `FlightTasks.archives()` / `latest_pair()`; retain matched RT/PT identity, with optional base64 bytes. |
| `--artifact` | `_result_scene()` → `FlightTasks.artifact_path()` → `_print_artifact()`; the Dashboard's result-file whitelist and path validation apply. |
| `--import-artifact`, `--learning-log` | `LearningTasks.register()` / `log_tail()`; import references or inspect logs without starting a flight. |
| `--playback` | `LearningTasks.playback()` → `learning_requests.live_flight_config()` → the existing flight submission path; `--playback-policy teacher`, `--seed`, `--max-steps`, `--u2-handoff`, `--region-history` (on by default in JWST/Solar; `--no-region-history`), `--inspection-mode` and `--segment-regions` match the Live flight view; with `--wait` the session closes unless `--keep-session`. |
| `--validation-traces` | `LearningTasks.validation_traces()` → `learning_results.validation_traces()`; the Dashboard's Stage 5 per-seed curves, v2 with the viewpoint arc, attitude error and events from `telemetry.jsonl` (`--validation-batch` selects a development candidate). |

`_result_scene()` infers a single recorded scene and requires an explicit selection for multi-scene
history. Inline image-pair exports are capped at 32 MiB total; `_print_artifact()` caps a single file
at 32 MiB and streams 48 KiB chunks inside one JSON response. Metadata-only responses return paths.
Result options cannot silently become new flight settings. Result-operation dry-run returns before creating a
manager, importing artifacts, reading task data or submitting work. Native worker entry points remain separate.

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
control steps, or a recorded non-partial safety termination with actual steps. Safety failure remains
a failed flight; only resource timing can use its genuine completed work. Without a managed ID, the
standalone launcher adds another run directory to `--out-dir`.

BC's `workflow.describe_learning_workload()` defines stage work. Each stage consumes verified predecessor
artifacts, then receives its own measured plan/allocation. Native cases can run concurrently through
`NativeFlightRunner`; candidate models use spawned processes with one Optuna dispatcher and a verified
dataset cache per process. The model split, scenario pairing and flight scoring rules stay unchanged.
Each single-stage request explicitly carries prior completed stages, artifacts and timings. The worker
retains these while publishing current progress, so an earlier completed step does not appear waiting.
An independent new request does not inherit unrelated progress from an existing file.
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
   └─ flight_tasks.py: FlightTasks.start()
      ├─ interface/run_config.py                     validate shared policy/settings
      └─ workstation_backend.py: submit_flight()      one GPU Slurm job
         ├─ Live: run_dashboard.sh --stream-worker → stream_worker() → run_webrtc.sh
         └─ Headless: gpu/slurm_jobs.py → CPU coordinator → measured plan → batch worker
            ↓ both modes
launchers/run_autonomous.py: prepare_run_arguments() → _resolve_flight_device() → _prepare_isaac_runtime() → AppLauncher
└─ interface/isaac/isaac_simulation_adapter.py: run_isaac_simulation()
   ├─ isaac_physx_bridge.py → isaac_scene_loader.py     create native physics/scene
   ├─ _IsaacFlightRun.prepare()                        assemble this flight's resources/callbacks
   │  ├─ policy_registry.py → isaac_policy/            controller construction
   │  ├─ isaac_camera_display.py + group2_capture.py   display/frozen RT/PT capture
   │  ├─ group1_solar_system.py + isaac_solar_overview.py  orbital background and near/far navigation
   │  └─ autonomous/evaluation/recorder.py             result writer
   ├─ autonomous/environment/flight_loop.py: run_inspection()
   │  ├─ autonomous/controllers/*_controller.py        select action
   │  ├─ isaac_physx_bridge.py                         apply action/advance PhysX
   │  │  └─ inspection_environment.py                  update task state once
   │  │     ├─ flight_math.py + definitions.py          state and measurements
   │  │     └─ task_rules.py + nbv_planner.py           rules/history/next goal
   │  └─ recorder.py → metrics.py                      record step/update summary
   └─ _IsaacFlightRun.close()                          finish writers/U2, then close native environment
```

`flight_math.py` also supplies controller geometry and attitude calculations. Capture callbacks are invoked by the shared loop; they are not a second flight loop. The short tree shows ownership and convergence, not every helper call.

### 1.3 Where both worker routes converge

Fresh Scripted settings now resolve identically for Dashboard JSON and CLI-only flights: JWST,
8,000 steps, one episode, render stride 4, and shared control/scoring defaults. Terminal flags expose
the 14 registered controls and all reward weights; typed `--set` edits cover remaining saved fields.
`apply_to_args()` validates before mutating args and recomputes linked braking through core formulas.
Native `build_parser()` also owns the continuous boolean options reused by managed CLI. Omitted
episodes, seed, maximum steps and continuous remain unset at parsing; shared configuration supplies
saved values or defaults. Explicit values override JSON, followed by `--set`. Loading JSON preserves
the native abort schedule and gate request. `prepare_run_arguments()` rejects a positive abort schedule
with an experiment plan, which owns episode selection and maneuver timing.
Both shell launchers accept `CONTINUOUS=0|1`, preserve saved values when episode/seed/step/continuous
environment overrides are omitted, and append terminal arguments last as arrays. `run_batch.sbatch` explicitly disables
livestream/visualizers; unavailable viewport capture is disabled without changing telemetry.
WebRTC resource flags are consumed before `salloc`; headless resources are outer `sbatch` flags.
When the workstation checker is present, shared `gpu_plan.prepare_plan()` obtains matching measured
evidence and `official_plan_comment()` delegates acceptance to `jwst-gpu-plan`. The selected worker
count is actually used by the production runtime. Rejections and uncertain submissions remain in task history.

[isaac_simulation_adapter.py](../interface/isaac/isaac_simulation_adapter.py) uses
`run_isaac_simulation(args, run_config=...)` for both modes. The launcher calls `prepare_run_arguments()` once,
then `_resolve_flight_device()` selects CPU for Scripted/BC flights unless a native device was explicit.
PPO playback retains CUDA, and the BC controller uses the environment's device. Rendering remains on GPU;
BC/PPO training has separate CUDA entry points. The adapter records the actual `simulation_device` and
`policy_device` in the manifest's `runtime` section.
Next, `_prepare_isaac_runtime()` reads the selected Python's Sim/Lab versions and selects a cache keyed by the
actual Sim version and scene. The current workstation uses Sim 6.0.1.0; there is no Sim 6.1-only startup gate.
Only then does it create AppLauncher. The adapter receives the prepared configuration explicitly, assembles
the environment, controller, callbacks and recorder through `_IsaacFlightRun.prepare()`, and calls core
`run_inspection()` directly. The per-flight object holds these resources and the named callbacks; task
state, flight commands and step order still belong to the existing core.
It never reloads configuration or chooses another runtime. Dashboard and Shell forward environment overrides;
they do not construct another Kit cache path.
The pre-action callback captures the image synchronously; the post-action callback links it to the resulting
telemetry. Renderer frame waits still use the display module's guarded update sequence.

The adapter owns setup, warm-up, capture and cleanup. It does not own NBV, maneuver history,
rewards or success rules. The launcher closes its Isaac app on completion or failure.
`record_failure()` preserves completed physical rows and partial results. `close()` finishes the
learning writer, panel/control, capture and Solar resources before attaching final U2 records and
closing the native environment. Remaining cleanup still runs if one resource raises an error.
For `--require-green`, both native display modes execute the finite episode batch directly, bypassing
the reusable-session loop. `_create_manual_controls()` supplies no manual controller for that run.
After recording, the launcher returns 0 for a green gate or 2 for a non-green/inapplicable gate and
closes Isaac. Gate applicability and thresholds still belong to the recorder and core metrics.

## 2. Group 3 core execution

Most task changes belong in `autonomous/environment/`. Policy algorithms belong in `autonomous/controllers/`; numerical aggregation and export belong in `autonomous/evaluation/`. Interface modules supply physical state and platform services to that core.

### 2.1 One episode and one real control step

**Episode entry:** [flight_loop.py](../autonomous/environment/flight_loop.py): `run_inspection()` resets the environment with the episode seed, invokes the episode-start callback, resets the controller, and starts the recorder's episode accumulator. Core `InspectionEnvironment.reset()` initializes phase, coverage, planner state, action delay, and maneuver history.

The repeated sequence is:

| Order | Call / owner | Data passed onward |
| --- | --- | --- |
| 1 | `run_inspection()` handles the control boundary | Continue only when the runtime permits the next step. Button behavior and request timing are described in [DASHBOARD_INTRO.md](DASHBOARD_INTRO.md#3-settings-and-controls--in-page-order). |
| 2 | Adapter callback `on_step_start()` | If capture is due, capture the current **pre-action** state without advancing flight physics. |
| 3 | Environment `get_controller_inputs()` → controller/manual/recovery action selection | Supply current observation and mission guidance; receive the normalized six-component action that will actually be submitted. Automated collection may label or perturb it at its existing callback boundary. |
| 4 | Passive adapter `on_transition_start()` | Copy that final input/action for the optional handoff, including actual BC inference context or the existing DAgger teacher label. Do not query another policy or change the action. |
| 5 | Native `IsaacInspectionEnv.step(action)` and framework callbacks | Prepare the delayed action, apply force/torque, and advance PhysX. This native `step` is distinct from the core evaluation method below. |
| 6 | Bridge `_evaluate_task_step()` → core `InspectionEnvironment.step()` | Read the resulting true state; update phase, coverage, maneuver completion, safety, reward, and telemetry once for this physical step. |
| 7 | Adapter `on_step_end()` → recorder `append()` | Join the handoff input/action to the real post-state, link any pre-action image, write one original real-step row, and update the episode accumulator. |
| 8 | `run_inspection()` checks termination/timeout | Continue with the new state and current goal, or finalize this episode. |

Core evaluation is cached by physical step ID: framework reward and termination callbacks reuse it rather than advancing history twice. A control iteration may include several lower-level physics substeps; it still produces one telemetry row.

**Episode exit:** `FlightRunRecorder.end_episode()` fixes the final CSV-row outcome and stores the episode summary. `finish()` saves the applicable run assessment and closes recording resources. The adapter handles capture/control/environment cleanup, including failure paths.

The passive callback is separate from learning's `on_action`: it can record manual/recovery flights without
enabling training collection or disabling takeover. Stop and runtime errors retain completed transitions;
an action with no real post-state is marked incomplete. The adapter closes the handoff after copying the
available original records; an optional export failure is reported without changing flight controls.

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

If continuous inspection is disabled and measured coverage reaches 100%, the planner uses a private revisit map
for subsequent goals. Only INSPECT advances that map; it can start another navigation pass without clearing
measured coverage or incrementing mission cycles. Episode reset clears it; Hover and retreat preserve it.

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

**Opt-in perception-gated dwell (G3-08/G3-09 pilot, off by default).** With `--perception-gate SPEC_JSON --perception-stream {realtime,pathtraced}` the adapter wraps the unchanged Scripted law in [perception_gated_controller.py](../interface/group2/perception_gated_controller.py) (`PerceptionGatedController`). While the gate's decision in force is `dwell` and the environment's own `inspection_enabled` row is set, the wrapper hands the law `inspection_enabled = False`, so `_compute_target_velocity()` drops the tangential NBV term and holds standoff through the braking branch while attitude keeps tracking the target; every other input passes through unchanged, and every call is ledgered in `metrics/policy_inputs.jsonl`. With `enforce` off (shadow) the law always sees its inputs unchanged. Navigation, pointing, phase and the hover point stay truth.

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
        → _coverage_target_stop()                stop_on_coverage_target only: MISSION_SUCCESS code on the success row
        → _build_step_telemetry()                 assemble one authoritative snapshot
        → _update_coverage_cycles()              prepare the next cycle after snapshot creation
        → stop rows join terminated              after survey, viewpoint goals and cycles saw the row running
```

The commanded action and delayed applied action are both recorded. Core step evaluation accumulates whole-episode violations and calls `task_rules.episode_success()`:

```text
task_success = (unique coverage > coverage target)
               AND (no recorded violation in any of the five safety categories)
               AND (accepted abort count == completed abort count)
```

The default coverage target is `0.95`. Success is an assessment, not an end-of-flight trigger, unless the optional `stop_on_coverage_target` is on (off by default; `--stop-on-coverage-target`, refused for Segment NBV, a non-whole target and a scheduled close-up): then the first row where it holds on station (INSPECT or HOLD) under automatic control, with no request, component task (`inspection_task`, whose row reports regional success), scheduled abort or close-up outstanding and no other ending on that step, ends the flight as `mission_success`. No retreat follows, and a success on the budget's last step stays `timeout`. A later violation or a newly accepted, unfinished abort can make it false again. Keep-out and outer-range breaches terminate the environment; the configured step limit produces timeout. Other safety flags still affect success even when they do not independently terminate flight.

### 2.6 Hover, retreat, outer orbit, and return

The core owns these physical behaviors regardless of which UI requests them. `task_rules.allowed_flight_commands()` defines eligibility; `InspectionEnvironment.request_flight_command()` rechecks it against the current state and identities. Unavailable requests are rejected, not queued for a later phase.

Close-up inspection uses the same Hover and Abort controller paths. The core validates the approach segment
and propellant reserve, counts settled hold steps, and then starts the existing retreat. Its markers are
recorded in telemetry.jsonl; the published CSV columns stay unchanged. Addressed batch commands return
the accepted rows, including partial close-up refusal. Completed batch rows keep their close-up timers and
events while other rows continue. GPU BC batching, checkpoint validation and ordinary flight entrypoints
retain their existing owners.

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

[isaac_scene_loader.py](../interface/isaac/isaac_scene_loader.py): `load_scene()` chooses an independent Simple or Group 1 scene. For Group 1, [group1_adapter.py](../interface/group1/group1_adapter.py): `mount_group1_scene()` loads the selected JWST, Roman or Solar composition, validates metre/Z-up coordinates and checks its Inspector/cameras. `read_group1_scene_spec()` reads the zones; `mission_config_from_group1()` delegates distance rules to `task_rules.derive_config_from_scene_zones()`.

Scene selection: Dashboard offers **Simple / JWST / Roman / Solar**. Its Group 1 choices save `scene=group1` and
`group1_scene_mode=jwst|roman|solar`; the CLI, the R2P harness and the in-flight Kit panel also take `jwst_eval`.
Configuration validation and `apply_to_args()` pass that choice through
`build_environment_config()` and `load_scene()` to `mount_group1_scene()`. The adapter selects
`jwst_scene.usda` (JWST), `jwst_eval_scene.usda` (JWST v3 read in place from its pinned version under Group 1's
evaluation lighting; `bind_scene_assets()` verifies the version before it binds and `load_scene()` records the pin
under `source_contract.published_assets`), `roman_scene.usda` (Roman v3) or `solar_scene.usda` (JWST with Solar). Both shell
launchers pass `GROUP1_SCENE_MODE`; an empty USD override lets the selected mode choose its own file.
`_create_solar_scene()` constructs orbital playback only for Solar. JWST and Roman use the standard camera lifecycle.
All three compositions reference `inspector.usda` for the same published Inspector visual and consumer-owned physics/camera.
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



The composition references the published JWST, `the published Inspector USD` and `solar_system.usda`. It supplies its own Inspector rigid body and cameras, so Group 1 does not need Simple. The Inspector uses the v6 initial-wet mass/COM/inertia and a consumer-owned collision box.

[group1_solar_system.py](../interface/group1/group1_solar_system.py): `SolarReferencePaths` validates Solar v3 data integrity, SSB ECLIPJ2000 coordinates and finite monotonic time samples. `SolarSystemScene.update(t)` interpolates epoch TDB + simulation seconds, subtracts JWST's position and applies fixed display axes. Only background bodies/lights and guides change; no second controller, orbital force or physical-target motion is imported.

The adapter resets background time before episode warm-up/capture. After each completed physical step, `on_step_end()` updates it to `step * dt`; pre-action capture on the next iteration sees that same time. Rendering and Pause do not advance it. `manifest.json` records the epoch, 1:1 clock and approximation under runtime `solar_system`.

[isaac_solar_overview.py](../interface/isaac/isaac_solar_overview.py): `SolarOverview` owns JWST nearby / Solar system presets, a bottom-right zoom panel and projected labels. Published orbit lines and markers live under `/World/FlightVisuals/SolarSystem`, appear beyond 100 km and are hidden by the existing capture guard. The full supplied orbital extent determines the far view. Overview exposure is +1 while inspection exposure stays -1. A native camera-facing fill at `/World/FlightVisuals/OverviewLighting/Fill` reveals dark model faces without hiding the star dome. Native Property controls adjust brightness; capture hides the fill through the existing FlightVisuals guard, including failure cleanup. The star dome has zero diffuse/specular contribution. Native image quality and navigation still require workstation verification.

The result is scene metadata, native prims, and a core configuration used by the same PhysX bridge. Group 1 does not maintain a separate controller, coverage history, or maneuver algorithm. Group 3's own Simple scene is under `autonomous/scenes/`.

### 3.2 Isaac: native physics and camera/display services

| Module | Connection it provides |
| --- | --- |
| `isaac_physx_bridge.py` | Binds the Inspector as an Isaac Lab rigid object, reads true state, applies prepared actions, and delegates task evaluation to the core. `get_true_state()` and `get_capture_snapshot()` serve different consumers. |
| [isaac_camera_display.py](../interface/isaac/isaac_camera_display.py) | Connects camera transforms, overview selection, trajectory/guide display, render-only updates, and frozen capture. It does not choose inspection goals. |
| [isaac_solar_overview.py](../interface/isaac/isaac_solar_overview.py) | Owns overview presets, bottom-right zoom controls, native display fill, clipping and labels. Its display callback does not advance the simulation clock. |
| `isaac_simulation_adapter.py` | `_IsaacFlightRun` assembles one flight, supplies named episode/step callbacks and closes writers/capture/overview before the environment. |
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

`record_transition()` uses the shared `artifact_io.json_safe()` conversion for telemetry. A measurement that does not apply, such as hover position error during normal flight, is saved as JSON `null`; the original telemetry row, CSV values and scores stay unchanged.

[group2_storage.py](../interface/group2/group2_storage.py): `Group2Storage.begin_episode()` establishes the archive and retention scope; `commit_pair()` publishes complete image pairs and appends `flight_data.csv`; `end_episode()` records completion/interruption. `export_episode()` can reconstruct the image table from a stopped archive.

[group2_reader.py](../interface/group2/group2_reader.py) reads paired artifacts. [group2_adapter.py](../interface/group2/group2_adapter.py): `predict_frame_states()` / `prediction_to_policy_observation()` define prediction-to-core conversion. That conversion is an integration boundary, not evidence of an active image-to-policy feedback loop. Predictions must not overwrite the true PhysX body state.

**Opt-in perception gate (G3-08/G3-09 pilot).** Only `--perception-gate SPEC_JSON --perception-stream {realtime,pathtraced}` (launcher-only, `argparse.SUPPRESS`, no run-config field) puts a Group 2 model into the flight loop; `require_gate_settings()` refuses before Kit a non-Scripted controller, no automatic capture, option B or semantic GT, an unarchived capture cadence, non-zero delays, the U2 handoff, a spec class table outside Group 2's taxonomy rules, a checkpoint whose sha256 differs from the spec and, once the run id fixes the folder, an output folder that already holds a ledger; `_start_perception_gate()` runs it again for every flight, because a streamed session keeps the two flags for its later flights. Only the device and the model's own load are refused after Kit starts. `_IsaacFlightRun._start_perception_gate()` builds [perception_gate.py](../interface/group2/perception_gate.py) (`PerceptionGate`, Group 2's frozen DeepLabV3-R50 loaded through `G2_benchmark` `score.ModelSpec` and `checkpoints.load_original` inside `torch.random.fork_rng`) before the recorder, so the manifest carries `runtime.perception_gate` and `runtime.group2_capture.model_inference` true. At a capture step the order is: `gate.begin_step(k)`, the frozen capture commits the pair, `gate.observe(episode, k, frame_id, acting PNG, other PNG)` scores the two image files (never the frame record and its truth) at batch 1 with G2's own decode, `prepare`, `to_tensor` and `logits_at`, decides with the pure rule [perception_gate_rule.py](../interface/group2/perception_gate_rule.py) (dwell when the target fraction is at or above theta, at most `max_dwell_captures` dwell decisions in a row; the streak counts decisions, not dwells that held, so a dwell decided outside INSPECT uses up the cap and can force the next rich INSPECT capture to proceed; a decision holds until the next capture whatever phase it was decided in, so an enforced dwell decided outside INSPECT changes nothing on rows the environment does not inspect and overrides the INSPECT rows that follow it before the next capture; the rule takes no phase input so that it reads no truth) and appends one row to `metrics/perception_gate.jsonl` with both masks under `metrics/perception_gate_masks/`; then the core chooses action `k`, whose command is telemetry row `k + 1`. Without the flags nothing of the gate is imported or created.

### 3.3.1 Native flight handoff and offline U2 fixtures

`interface/group2/u2_recording.py` adds a passive package to ordinary Scripted/BC flights, BC candidate
selection/validation flights and DAgger sampling when requested. Shared `u2_handoff` defaults off; CLI
supports `--u2-handoff` / `--no-u2-handoff`. Dashboard exposes **Export U2 handoff package** beside capture
and in the BC learning controls. The checkbox is independent of capture and uses the same backend setting.
Internal Scripted teacher runs and numerical training epochs do not create these packages.

The native sequence is:

```text
actual reset → U2FlightRecorder.begin_episode()
actual selected input/action → record_action() copies a pending transition
one real PhysX step → after_step() appends the actual post-state and events
episode completion/Stop → end_episode()
original recorder finalized → attach_artifacts() → close() hashes the package
```

For `N` completed steps, `truth_state.csv` contains `s0..sN`; `observations.csv`, `commands.csv` and
`controller_inputs.jsonl` cover the `N` actual pre-action boundaries. The package records requested action
and actual applied actuator wrench separately. It does not assume the physical wrench equals a delayed
command; Solar external forces remain in the original records. Native v2 valid rows use
`receipt_time_s = acquisition_time_s = available_at_sim_time_s`, and the manifest declares
`sensor_latency_modelled=false`. These are synchronous simulation times, not measured sensor/network
latency. Legacy native v1 retains its old blank-receipt rule when read. Manual/recovery rows keep their labels.

BC's `BCFlightController.act()` optionally copies the exact float32 feature frame it supplied to the
MLP (61 values for a v3 checkpoint, the 53-value prefix for a v2 one). The snapshot records the feature schema, frame size and feature groups; the checkpoint path and contract
hash stay in the controller metadata. It never re-encodes the frame or runs inference again. During DAgger, `FlightLearningHooks.record_action()` already queries the
teacher (`GuidedScriptedFlightController`) for a training label, memorylessly (reset before each query, the same static law as
`expert_relabel`; the GPU batch path does the same). Its optional copied label goes to a separate restricted
`teacher_labels.jsonl`; the learner's command still flies, and labels are not added to its online inputs.

Each native package contains its own manifest/contract, per-episode streams and validation tools.
`flight_records/` copies the available original CSV/JSON/JSONL/SQLite files, including telemetry, episode
summaries, gate and configuration; those originals remain in place, and JSON copies have workstation paths
reduced to basenames (the original's hash is kept as `source_sha256`). `photos_index.json` records photo
locations relative to each capture root and whether retained pairs exist. It does not duplicate image pixels: moving this package
alone does not move its photos. Headless exports can have complete numerical records and no images.

`u2_validation.validate_package()` routes actual native packages to `u2_native_validation`, checks
parallel collection members, or validates explicit synthetic fixtures. Native checks cover file integrity,
safe paths, contiguous state/action timing and complete lifecycle. Causal consumers keep restricted truth
and teacher labels out of model inputs. These packages remain provisional until the receiving team's test
accepts them; a local validation result is not that acceptance.

Synthetic `_validate_fixture()` follows one dependency order: metadata and truth state → observations
→ commands → events and fault timing. These checks use separate helpers in `u2_validation.py` and share
the same report. An invalid prerequisite stops dependent checks; report order and tolerances are unchanged.

`u2_handoff.py generate` is a separate offline fixture tool using a stand-in rigid-body integrator. Its
nominal and temporal-dropout cases are deliberately synthetic. Normal Dashboard/CLI flight export never
calls this generator or injects those faults into a real flight.

#### Finishing a streamed flight (2026-10-19)

The order at the end of a flight matters for Group 2's deliveries. `run_inspection` returns and the recorder publishes
`status.json` with `state: completed`; only then does `_IsaacFlightRun.close` close the capture storage (the episode's
`manifest.json` and tables are final), copy the flight's records into the U2 package and finalise it (`attach_artifacts`,
then `close`, which hashes every package file and every indexed image: minutes for a dense capture). A session close
requested while the worker is still in that window is latched and the flight stopped cooperatively; the worker exits by
itself at the end (`FlightTasks.control`). Cancelling the job there left the package unfinalised and the archive
`incomplete` (2026-10-19). The CLI's `--wait` therefore returns only when the session has left (`_await_session_close`).

### 3.4 GPU worker ownership

`interface/workstation_backend.py` submits each GPU job. Live jobs reserve stream ports with `StreamLease`,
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
| Dashboard Scripted, Headless or WebRTC | `/data/scratch/<user>/jwst_output/scripted/dashboard/<mode>/<run-id>/` |
| Managed CLI Scripted, Headless or WebRTC | `/data/scratch/<user>/jwst_output/scripted/cli/<mode>/<run-id>/` |
| Ordinary BC flight | `/data/scratch/<user>/jwst_output/bc/flights/<entrypoint>/<mode>/<run-id>/` |
| Managed BC learning | `/data/scratch/<user>/jwst_output/bc/learning/<learning-id>/` |
| Direct native `run_autonomous` on Linux | `/data/scratch/<user>/jwst_output/<run-id>/`, retaining native `metrics/` and sibling capture/handoff folders. |
| Standalone WebRTC/batch scripts | The same personal root, using `<policy>/cli/...` or `<policy>/flights/cli/...`; explicit `OUT_DIR` takes precedence. |
| Windows local defaults | `<jwst_code>/output`, with the corresponding classified result directories. |

For each managed run, `comparison.json` identifies the scene, mode and job.
`interface/task_storage.py` reserves minute-stamped task folders atomically
and locates both classified and historical flat records. All modes/policies within the same root share
the existing submission lock and active-task checks. `--output` changes the CLI root, preserving its layout.
Dashboard and CLI IDs use `YYYYMMDD_HHMM_policy_operation_NNNN` in America/New_York time;
multi-stage BC uses `bc_pipeline`. Old IDs/paths remain readable, and scheduler job numbers are unchanged.
`metrics/manifest.json` records exact original CSV paths. Managed photos and handoffs use separate
`group2/` trees below the common output root. `JWST_OUTPUT_ROOT` selects that root; legacy
`JWST_DASHBOARD_ROOT` / `JWST_CLI_ROOT`, shell `RUN_OUTPUT_ROOT` and explicit `OUT_DIR` remain supported.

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
└─ worker.log                    Dashboard Slurm worker diagnostics, when applicable
```

Managed cross-team outputs keep policy and recording purpose explicit:

```text
<output-root>/group2/
├─ auto_capture/<scripted-flight-id>/
├─ manual_capture/<scripted-flight-id>/
└─ u2_handoff/
   ├─ scripted/<flight-id>/
   └─ bc/
      ├─ <flight-id>/
      └─ <learning-id>/<stage>/<trial-or-round>/<case-path>/
```

`TaskStorage.handoff_root()` validates the managed ID and selects the policy branch. Session restart
allocates a fresh run/package. The BC workflow explicitly binds the output root and task directory into
`NativeFlightRunner`; each native child retains its relative stage/trial/round/case path and purpose.
It does not infer roots by searching unrelated directories. Original learning results stay under `bc/learning`.

Concurrent ordinary Headless workers each write a separate `episode_00001/` package beneath the handoff
run root. Its `group3-u2-collection-v1` manifest lists actual members, missing/failed packages and Stop/error
status; workers never share a CSV writer. A single worker writes one ordinary native package. Explicit
standalone native output falls back to `<run-directory>/u2_handoff/`, unless `--u2-handoff-root` is supplied.
Resource samples use their own `sample_000/u2_handoff/`, so no short-test package enters the production
handoff tree. Scripted/BC flight measurements include the enabled recording cost; internal teachers and
numerical training samples do not generate it.

Route-dependent control/configuration/stream files may also appear. New runs do not need a separate `logs/` folder for numerical flight history: that history is `metrics/telemetry.csv`. The managed API's own service files live under `service/api/` (legacy `.service/` is still readable); standalone Slurm logs may be outside the run root.

A qualification session (`launchers.run_qualify`) lands under `<output root>/test/<UTC time>_qualify_<head>[_<campaign>]_<id>/`
with `reports/` (`latest.json`, `summary.md`, plans), `runs/<flight>/` (each a flight's metrics directory; `smoke-capture/` holds the
capture smoke's own output root, exports and `capture.json`; `dataset/` the assembled trajectory dataset of an export run), `logs/`
and `tmp/`; the small files are copied to `/data/groups/autonomous/runs/qualify/<head>[_campaign-<name>|_u2-export-<scene>]/`.

### 4.2 How the two numerical CSVs relate

[recorder.py](../autonomous/evaluation/recorder.py) defines column order and writes the files. [metrics.py](../autonomous/evaluation/metrics.py): `OnlineEpisodeMetrics.append()` / `summary()` supply the common online and offline aggregation rules. `recompute_episode_metrics()` groups a saved telemetry CSV by episode and applies the same implementation.

- **`telemetry.csv` — schema `jwst-telemetry-v13`:** one post-action row per real control step, with `episode_id`. Finalization amends the last real CSV row's outcome; it does not add a fictitious physics step. `control_mode` and `manual_assisted` identify operator-assisted rows. Fresh regional visit fields are appended; see [the inspection contract](../SEGMENT_NBV.md#output-contract).
- **`episodes.csv` — schema `jwst-episode-metrics-v14`:** completed episode rows plus one current cumulative row while an episode runs. Recorder flushes replace that current summary periodically; completion fixes the row. `manual_assisted` and `manual_steps` identify assisted episodes. Task/visit counts retain earlier outcomes within the episode.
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
| Episode and phase | `termination_reason` | Core termination/timeout or recorder finalization reason; not the task-success flag. `mission_success` only on the row where `stop_on_coverage_target` ended the flight. |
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
| Control ownership | `control_mode` | Automatic or manual for this actual control step. |
| Control ownership | `manual_assisted` | True after any manual takeover in the episode. |
| Control ownership | `manual_steps` | Cumulative recorded manual physics steps. |
| Control ownership | `automatic_steps` | Cumulative automatic physics steps; manual time does not consume this budget. |
| Manual recovery | `recovery_state` | idle, retreat, return, completed or failed; recovery preserves existing history. |
| Manual recovery | `recovery_id` | Episode-local identity for each accepted recovery. |
| Manual recovery | `recovery_event` | start, return, completed or failed on the transition step; otherwise empty. |
| Manual recovery | `recovery_failure` | Reason for failed recovery, including timeout or exhausted automatic allowance. |
| Interactive safety | `collision_detected` | Native Inspector/target contact in this control step; blank if unavailable. |
| Interactive safety | `collision_monitor_available` | Whether actual native contact evidence was available for this step. |
| Interactive safety | `safety_failed` | Sticky safety failure; returning to a safe orbit does not clear it. |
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
| Episode and status | `termination_reason` | Latest/final recorded lifecycle reason; `mission_success` when `stop_on_coverage_target` ended the flight before its budget (`steps` then below the budget, the episode completed and not partial). |
| Episode and status | `partial` | Whether this is an interrupted/incomplete episode outcome; independent of success. |
| Task result | `task_success` | Recomputed from latest unique coverage, all five violation counts, and accepted/completed abort counts. |
| Task result | `episode_return` | Sum of step rewards. |
| Task result | `maneuver_reward` | Sum of signed per-step maneuver_reward; already included in episode_return. |
| Coverage | `final_coverage` | Latest current-cycle `coverage_fraction`; not the maximum across cycles. |
| Coverage | `unique_coverage_fraction` | Latest cumulative unique coverage for the whole episode. |
| Coverage | `completed_cycles` | Count of `cycle_completed` events. |
| Coverage | `time_to_coverage_target_s` | Cumulative simulated time at the first unique-coverage value strictly above the target; NaN if never reached. Under `stop_on_coverage_target` it equals `duration_s` when the flight stopped on the crossing step, and is smaller only when success came later (an abort still open at the crossing). |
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

When archival capture is enabled, the usual `auto_capture/` layout contains `episode_<identity>/flight_data.csv`, `episode.json`, and `step_<index>/` directories with `rgb_rt.png`, `rgb_pt.png`, and `frame.json`. A standalone storage configuration without a shared retention root adds a cadence/mode directory above each episode archive. Retention keeps the configured number of episodes independently for each cadence; the active episode counts toward that limit.

`flight_data.csv` is a **capture-indexed truth-state table**, not another full-step telemetry table. Its columns are:

- Capture identity/time/images: `step`, `time_s`, `rt_path`, `pt_path`.
- Inspector position and orientation: `x`, `y`, `z`, `qx`, `qy`, `qz`, `qw`.
- Inspector linear/angular velocity: `vx`, `vy`, `vz`, `wx`, `wy`, `wz`.
- Episode and phase: `episode_id`, `phase`.

The truth-state convention is metres/radians/seconds and XYZW quaternion order. `frame.json` adds capture provenance, camera/render validation, and transition information. Archive-disabled capture maintains a live pair rather than promising a retained episode CSV/image dataset. Live cache paths can turn over and should not be treated as permanent archive paths.

Operational JSON, JSONL, SQLite, and worker logs serve configuration, status, live reading, percentile storage, provenance, and diagnostics. The complete numerical flight history and per-episode comparison remain the two CSVs described above.

## Pinned runtime resolution (2026-10-03)

1. Dashboard and CLI use the same `run_config` defaults. Known historical Factory defaults migrate to
   the snapshot root; arbitrary custom paths are not rewritten.
2. `runtime_assets.py` reads `runtime_assets.json`, confines every path to the snapshot and verifies
   the requested component. Missing/altered files stop that operation without following upstream paths.
3. `asset_baseline.py` binds scene tokens to the copied Group 1 files. Its original `asset_lock.json`
   hash and model-facing vehicle provenance stay unchanged. `isaac_scene_loader.py` records the actual
   deployment separately in `source_contract.runtime_assets` (snapshot/root/manifest hash), so saved runs
   identify their copied inputs without treating a relocation as a new physical model.
4. Solar reads the retained reference-path/NPZ/physics-source inputs. Our existing adapter still owns
   integration with the flight loop; no upstream demo controller is started.
5. Group 2 capture verifies its three-file bundle, imports only the reviewed renderer/label helper,
   verifies the schema before creating sensor resources, and records fixed schema provenance per pair.
   These files support image capture, not a neural perception policy; Scripted/BC remain truth-driven.

## Published Inspector / Factory path


`run_config.motion_profiles()` -> v8 config -> `inspector_mission()` -> scene load -> `configure_inspector()` -> one PhysX rigid body. Initial-wet mass/COM/inertia are applied together. The bridge reads actor-origin linear velocity and writes actor-origin reset velocity using Isaac Lab's `root_link_lin_vel_w` / `write_root_link_velocity_to_sim_index`; this avoids mixing COM velocity with actor-origin position. Controller torque uses world-to-body conversion, I alpha + omega cross I omega, and conversion back to world axes. Gyroscopic forces are enabled in the published body.

Capture -> verify frozen state -> `_group2_alignment()` -> `Group2Storage.commit_pair()` -> `flight_data_row()` appends schema fields. This has no controller-observation side effect.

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
materials or learned pose estimates. Our `telemetry.csv` and `episodes.csv` retain flight metrics, control ownership
and optional regional coverage under their declared schemas. Perception PRs are not runtime dependencies for ground-truth BC.

## 5. Parameter search, teacher demonstrations and BC

The five numbered implementations live in `autonomous/behavior_cloning/`. The CLI checks allocation
and invokes `workflow.run_workflow()`, supplying settings validation. `WorkflowServices` provides pinned
artifact checks and native execution; stage modules do not import CLI modules or the Dashboard API.
All trials/playback still use the existing scene, PhysX bridge, environment and recorder.

```text
launchers/run_bc_workflow.py → behavior_cloning/workflow.py
├─ p1_automl_search.py: teacher parameter search → measured qualification → teacher files
├─ p2_collect_demonstrations.py: plans + cycle budgets + collection/replacement
│  └─ p2_dataset.py: paired pre-action NPZs and manifest
├─ p3_automl_search.py → p3_train.py: configuration search → train models → shortlist
├─ p4_dagger.py: BC rollout → teacher labels → aggregate train split → round model
├─ p5_validate_flight.py: paired flights → frozen winner → untouched final tests → capabilities
└─ p5_region_checks.py: published model → region_static / region_dynamic checks (model checks, §5.9)

Shared: bc_model.py (features/network/loading), flight_cases.py (cases/scheduling),
        flight_evaluation.py (metrics/qualification/ranking), automl_settings.py (BC search choices).
Shared flight parameters: environment/parameter_settings.py.
Teacher: controllers/guided_scripted_controller.py (Scripted plus per-row viewpoint guidance inputs).
Viewpoint goals: interface/group1/viewpoint_table.py (exported table) → flight_cases.BatchScenarioScheduler
                 → environment/viewpoint_goals.py (GPU batches only).
Process backend: native_flight_runner.py → isaac_bc_cases.py → shared native PhysX runtime;
                 run_live_flights() → ordinary Live flights (+ isaac/region_flow_driver.py) for region checks.
GPU batch backend: bc_search_runner.py → isaac_bc_search.py → batch_flight.py + batch_hooks.py.
Recovery: workflow_checkpoint.py (plans/cases/stages), training_checkpoint.py (complete epochs).
Training supply: p3_train.py → training_data.py → resident GPU tensors or bounded pinned transfers.
```

### 5.1 Fixed experiment versus variable parameters

`environment/parameter_settings.py` owns the 14 shared flight parameters and applies gains, speed limits,
planning and actuator budgets. It recalculates braking/cruise while preserving physical properties and
the study safety ceilings. New tuning-v10 studies search all 14 controls, including inspection speed
starting at 0.5 m/s. The sampler selects the safety ceiling first, then bounds all three speed commands
by it on the scene's grids. A 0.4 m/s ceiling is valid; Inspector inspection then has one legal value.
Historical teachers and model contracts keep their actual recorded values and remain reusable.
`behavior_cloning/automl_settings.py` owns the five training search choices and TPE helpers. The API validates descriptors before sending choices to the worker. `flight_cases.py`
owns scenario validation and command scheduling. Qualification thresholds and reward coefficients stay fixed. Stage 1 Optuna TPE
receives the negative measured time-and-impulse score (`compare_teacher_cost()`) and signed constraints (<=0 is feasible). JSON progress and SQLite study state both preserve the study identity.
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
   existing `request_flight_command()` API. It does not implement phase transitions itself. GPU batches use
   `BatchScenarioScheduler`: the same plan rules per row on device, plus exported viewpoint goals (§5.9).
3. Complete any optional image capture. Read controller inputs and evaluate the teacher (Scripted;
   `GuidedScriptedFlightController` in GPU batches).
4. `DemonstrationWriter.before_action()` copies **that pre-action input** and **that teacher command**.
   The stored inputs are the pre-action state, phase and planner guidance only; the teacher command is the
   label and never enters the input.
5. Advance native physics. Assess the resulting telemetry, remember completion events and commit the pending
   sample with `after_step()`. Append the original telemetry through the existing recorder.
6. On episode end, qualify only completed flights that meet all fixed requirements; preserve stopped/failed
   shards as unqualified. Finalize the assessment and original CSVs, then close the dataset and all resources.

There is no reconstruction of dense actions from sparse Group 2 image CSVs. Capture remains optional and
keeps its own cadence. A physics exception does not commit the pending sample; previous completed steps
remain inspectable in an unqualified shard.

### 5.3 Learned policy interface

`bc_model.FeatureEncoder` is shared by recording, training and inference and keeps no state between steps.
`pack()` stores the 44 policy inputs of a control step (`jwst-bc-policy-inputs-v2`): the 18-D observation, 8
phase indicators, 12 public guidance values (navigation direction, pointing direction, outer-orbit normal,
relative Hover anchor masked outside Hover) and the viewpoint guidance (region mode, target-attitude flag,
target body quaternion; §5.9). `frame()` derives the 61-value input (`jwst-bc-state-error-v3`) the MLP reads
from those inputs and the mission constants: phase and abort flags, the radial unit vector, standoff/abort/escape radius errors, the
phase-selected target displacement with its braking-envelope shape, the planner goal's cruise tangent,
velocity with its radial and along-track components, the boresight tilt error with remaining angle and rate
cap, angular velocity, the sightline rate, the inertia-weighted attitude error, angular velocity and sightline
rate, the gyroscopic torque, and on viewpoint rows the regional braking terms and the target-attitude flag (on
valid target-attitude rows the attitude block is the full error to that attitude, roll included). The teacher's
force and torque laws are linear in these blocks, so the network only has to fit gains; absolute position, the raw quaternion, coverage and the previous command are
not inputs, so there is nothing to memorize or copy. Guidance comes from the core planner/task state, not a
second planner inside BC: the planner decides where to fly and look, the policy only how to fly there. The MLP
returns six bounded normalized world-frame wrench commands from two heads, the force head reading only the
translation blocks and the torque head only the rotation blocks (phase one-hot in both), as the teacher's laws
do (force head 37 columns, torque head 32). On Total rows Scripted's roll memory is approximated by a zero
roll error (the tilt that takes the boresight to the pointing direction); the residual is second order in
the tilt and is measured by the stage 3 replay floor. A roll probe about the boresight checks that the model,
like the memoryless teacher, does not answer roll on Total rows and follows it on viewpoint rows. A v2
checkpoint reads the first 53 columns of the same frame and refuses viewpoint rows, so it flies Total only.

Training groups complete episodes by seed, appends expert-relabelled copies of a seeded 25 % sample of the train
and validation rows (perturbed off the teacher's trajectory and labelled by the memoryless teacher,
`expert_relabel.relabel_perturbed_rows`; validation copies never descend from the gate's probe rows), fits
normalization on the train tensor (recorded rows and their relabelled copies) and selects weights using validation error over recorded rows and copies
(the recorded-row figure is reported beside it). Phase × viewpoint-guided balancing affects training sampling, while reported holdout errors use all
samples. `policy.pt` freezes normalization, feature schema, dynamics/action scaling and dataset identity.

Step 3 plots `train_mse` and validation `scaled_mse`: the training objective `component_scaled_mse_v1`, the
mean squared error across the six normalized teacher action labels after dividing each component by its
training-split RMS (`p3_train.action_error_scale`, floor 0.005), so attitude torques weigh as much as forces. Early
stopping, `best_validation_mse`, Optuna pruning and the AutoML ranking all use that scaled value; the scale is
saved as `training_objective` in `policy.pt` and the training report. Validation reports also save the raw
`mse` and force, torque and phase breakdowns; the chart shows the two aggregate curves (older histories fall
back to raw `mse`). AutoML shows a running trial, then the candidate with the lowest validation loss. A later Step 5
flight-selected candidate does not automatically replace this training curve. Low action loss is separate
from safe closed-loop flight and coverage.

The generated BC run-config selects the correct policy; run-config overrides take precedence over ordinary
CLI controller flags, so do not try to select BC by combining a Scripted run-config with `--controller bc`.

`isaac_bc.configure_mission()` restores trained force/torque, linear/angular speed limits and maneuver cruise before body construction.
`BCFlightController` checks the complete recorded contract after native scene geometry is known. BC drives
all phases; it does not automatically substitute Scripted for Hover/Abort/Return. This differs from the
existing PPO manual-maneuver path. Every BC model receives the phase-legal commands except the timed close-up;
its capability records are verification status only (§5.9).
No flight competence is inferred from loading a checkpoint.

### 5.4 New artifacts and unchanged interfaces

| Location | Content |
| --- | --- |
| Study `search.json`, `settings.json`, trial folders | Search identity, proposals, actual results, command arguments and worker logs; every flight keeps existing metrics files. |
| Study `validation.json`, `result.json` | Held-out candidate/baseline results and whether teacher export was permitted. |
| Study `teacher_experiment.json` | Exported parameters and the held-out validation cases they were validated on. |
| Flight `metrics/flight_assessment.json` | Per-episode measurements, sustained Hover evidence, actual mission, schedule status and worst-case constraints. |
| Dataset `manifest.json`, `episode_*.npz` | Source hashes, teacher/physics/feature contract, synchronized dense arrays and episode qualification. |
| Training `policy.pt`, `training_report.json`, optional `bc_run_config.json` | Selected weights/normalization, seed splits/phase counts/action errors, Stage 5 `capabilities` and playback settings. |
| Training `checkpoints/index.json`, immutable `epoch_*.pt` | Latest/previous/best recovery generations, full optimizer, best model, early-stop state and random streams. |
| Stage/case `checkpoints/<name>/plan.json` and commit receipts | Frozen scientific inputs, source/runtime identity and hashes of completed artifacts. |
| Stable `case_<id>/attempt_NNNN` directories | Completed or interrupted physical-case evidence; unfinished cases get a new attempt. |
| Model check `validate/region_static_check.json`, `region_dynamic_check.json`; model `model_info.json` `validations` | Region check receipts (`jwst-bc-region-check-v1`: per-case teacher and BC results, `qualified`) and the model's post-publication check record. |

`telemetry.csv` has 118 columns and `episodes.csv` 97, including manual-assistance fields; viewpoint-goal and
superseded-Hover fields go to `telemetry.jsonl` only. Group 2's aligned capture CSV is unchanged.
The model checkpoint starts with `closed_loop_validation=not_run`; physical evaluation receipts remain
separate evidence. Current runtime input remains truth. Future Group 2 estimated-state input needs an
explicit estimator/time/validity boundary and new validation, even if the BC feature shape is preserved.

Complete commands and provisional search/acceptance defaults:
[HOW_TO_USE.md](../HOW_TO_USE.md#parameter-optimization-and-bc).

### 5.5 GPU batch and training data execution

New BC requests use `flight_backend=gpu_batch` for every flight stage, including teacher and final model
qualification. The model checks (`workflow.MODEL_CHECK_PURPOSES`: `cpu_compatibility`, `region_static`,
`region_dynamic`) are separate validate-only frozen-model tasks using `process`.
Historical tasks retain their stored backend; ordinary flights and PPO retain their existing route. Parameter
proposal count and `batch_environments` are separate: the first changes TPE feedback ordering, while
the second bounds simultaneous physical rows. A resource sample runs the selected scene, complete
maneuver plans and enabled data recording. Capacity, backend, data placement and checkpoint cadence
participate in resource identity. A successful CPU test is not a native throughput or qualification result.

`BatchSearchRunner` retains its filename and the injected `run(directory, parameters, scenarios)`
contract. It groups compatible pending cases by budget/family and fills bounded batches. Stable case
identity comes from the original plan position and scientific inputs, independent of a GPU slot or
completion order. One batch shares a scene/physics contract and, for BC, a matching model contract.
Completed rows become inactive and the shared physics bridge retires their bodies; the implementation does not replace them with new flights
inside the same running scene. Per-case native contact monitors remain attached to the shared bridge.

The batch loop calls the existing controller and shared environment/task interfaces. `batch_hooks.py`
handles packed policy inputs, teacher labels and seeded recovery perturbations. It reuses
`FeatureEncoder`, `GuidedScriptedFlightController` (the teacher), the existing recovery constants and
`DemonstrationWriter`; recovery never perturbs rows dwelling at a viewpoint goal, and each row's pole-cap
flag is stored with its inputs.
Actions and labels are captured before physics; only successful physical transitions enter the bounded
recording buffer. Existing writers, safety rules, contact interpretation, qualification and admission
functions remain authoritative. Lifecycle flags, native contacts and bounded recording blocks still
cross to the CPU; the implementation does not promise that every operation runs on CUDA.

`flight_cases.py` owns shared scalar/tensor maneuver readiness, stability, deadlines and budget formulas;
`definitions.MAX_EPISODE_STEPS` owns the hard cap. Scalar and tensor surface survey use the same optical
and goal thresholds from `surface_survey.py`. Batched deadlines go through the environment's public
`set_episode_step_limit` API. On completion, terminal records are captured before the native bridge holds
the retired body's pose and clears velocity/wrench between physics substeps. Isolation still needs native
collision evidence; holding a finished row alone does not prove cross-environment collision filtering.

The shared `FeatureEncoder` keeps one input validation contract. Ordinary calls raise Python
validation errors; native CUDA batches can check the same tensor invariants on their device stream.
A failed device assertion ends that worker; recovery retains earlier committed cases and starts a new
worker for unfinished cases. It does not continue using a failed CUDA context.

Capability checks reject unsupported combinations instead of silently changing them. GPU batches require
headless, ideal-actuation flights without capture, U2 handoff, Solar forces, CW dynamics, sensor noise,
ground-command delay or Segment NBV. The process backend retains its existing feature path and refuses
viewpoint cases. Its compatible cases reuse
the ordinary `run_autonomous` environment/reset lifecycle. With one worker and equal budgets, one environment
runs multiple episodes; variable budgets or multiple workers keep the original independent-process grouping.
`isaac_bc_cases.py` now publishes finalized per-episode snapshots/receipts from that lifecycle rather than
starting an alternative Kit loop. The marker is published after output files close. API preflight and native
startup call the same capability validator; neither silently disables an unsupported feature.

Stage 3 and each DAgger retraining round keep the existing CPU sampling generator; phase-balancing
probabilities are proportional to the inverse square root of each stratum's training row count (phase ×
viewpoint-guided, `p3_train.phase_sampling_weights`), so rare approach/hold and viewpoint rows are oversampled
without equalizing them with Total inspection. `PreparedTrainingData` owns verified shards, frozen splits, the
derived 61-value feature frames,
the expert-relabelled copies and one device tensor cache.
`DeviceTrainingData` uses `training_data_device=auto|cpu|cuda`: auto respects both available memory and
the worker's awarded share, retaining train/validation rows on the GPU when they fit. Otherwise, two
bounded pinned buffers transfer only sampled rows. Explicit CUDA placement fails if the requested
cache does not fit. Test rows remain reserved until final evaluation. Loss and per-phase validation
metrics accumulate on the GPU and cross to the CPU at epoch/report boundaries; model/checkpoint writes
are deliberately CPU persistence work. Per-batch finite guards remain in place.
Normalization always uses the same CPU population reduction, independent of tensor residency. Its statistics
are persisted and reused on exact resume. Launchers inject the allocation budget; the AutoML dispatcher
divides it once across numerical workers. `training_data.py` has no dependency on GPU scheduling modules.
Recorded numerical identity includes actual data placement, statistics hash, Torch flags/thread count and
CUDA device identity. An automatic resume retains its recorded placement or reports insufficient capacity.

### 5.6 Recovery, stop and final selection

Managed recovery is explicit. `LearningTasks.resume()` validates ownership, stopped scheduler state
and compatible source, then creates a new execution attempt in the same task directory. CLI and
Dashboard use the same request and stage owners. `workflow_checkpoint.py` holds an OS writer lock,
pins scientific options, artifact references, production source and discoverable Python/library
versions, and verifies artifact hashes before accepting a commit. Execution controls such as capacity,
time allowance, data placement and checkpoint cadence do not change scientific case identity; their
resource profile must still match. Changed data, model, scenario, backend or numerical recipe requires
a new experiment rather than silent reuse.

The three recovery boundaries are intentionally different:

| Boundary | Committed state | Resume behavior |
| --- | --- | --- |
| Training epoch | Current and best weights, Adam state, epoch/history/patience, CPU/CUDA and sampler RNG | Rebuild data/model, verify identity, restore state and RNG, then take the next epoch's samples. |
| Physical case | Frozen case identity plus complete status, assessment and recording artifacts | Reuse a verified complete case; rerun an unfinished case from its original seed in a new attempt. |
| Workflow stage or DAgger round | Verified artifact references and completed phase receipts | Skip committed work, reconstruct counters/seeds from committed inputs and continue the next missing phase. |

Torch generations are written and synced before the small index is published. Latest, predecessor and
best generations are retained; a damaged latest generation can fall back to a verified predecessor.
`policy.pt` stays the inference contract and is not used as incomplete optimizer recovery state.
`checkpoints/initialization.json` commits the recipe, parent identity and normalization before epoch zero.
With that record, orphaned epoch-zero files can be replaced by the same initialization after an interrupted
first index write. Later-epoch files or published progress with no index are rejected rather than restarted.
Malformed indexes also fail; recovery never promotes an arbitrary uncommitted tensor file.
Checkpoint cadence may redo epochs after the last committed boundary. Explicit `continue_from` starts
a new single-configuration experiment from compatible parent weights, records the parent and resets
optimizer/sampling state; later resume restores that new experiment's checkpoint.
Submission checks the parent's architecture/feature/mission contract and pins its path/hash. Before the first
commit, replay verifies that same parent; after a committed epoch, recovery uses the saved model/optimizer and
does not depend on the original parent files remaining available.

Optuna proposals keep their original identities. Training replay reconciles committed epoch metrics
with intermediate reports and persists each pruning decision before moving on. A saved decision is
not recalculated against later peer trials. The study owner commits `tell` before marking its JSON
entry completed; recovery reconciles a database commit whose JSON publication was interrupted.
Changed concurrency or a restarted TPE sampler can alter future, not-yet-created proposals; recovery
does not claim an identical future asynchronous search trajectory.

Collection freezes each round's plan and reconstructs quotas, admitted seeds and merged manifests from
committed batches. DAgger commits plan, cases, aggregate dataset and trained round model separately;
only new training seeds are added, while the original validation/test partitions remain frozen.
Stage 5 commits candidate development comparisons and the chosen winner before accessing final action
tests or final flight seeds. Resume keeps that winner. Teacher flights are reused only when the complete
teacher/configuration/parameter/limit/case/backend/source/runtime key matches. Development and final
test scopes have separate caches. `flight_directories` identifies the actual reused teacher directory
for result/progress readers; those readers keep legacy layouts readable and reject escaping paths.
Managed teacher qualification and final model assessment use the same GPU physics as search, collection,
DAgger and candidate comparisons. Purpose and backend are part of workload/receipt identity. A failed final
assessment cannot trigger reselection using final seeds. Optional CPU compatibility calls `assess_model()`
on one frozen model, writes its own report and cannot publish a new model or overwrite GPU qualification.
The region checks (§5.9) are recorded the same way, under their own purposes.

Signals request cooperative stop through a flag and task stop file. Spawned AutoML workers install their
own USR1/TERM/INT handlers and restore previous handlers when returning. Training commits at an epoch
boundary; flight execution retains finished cases and partial diagnostic output. Forced termination
may lose uncommitted work. No checkpoint reconstructs an interrupted PhysX scene, replaces scratch
storage backups or turns an unqualified flight into a qualified result.


### 5.7. Dashboard learning jobs

The top GPU resource row has an optional manual time checkbox for both Scripted and BC. Scripted's
unchecked time is 60 minutes; `learning_requests.estimate_learning_time()` computes BC's automatic
allocation from each stage's planned native launches, case steps (`planned_case_steps()`), training samples and
DAgger retraining at measured planning rates, without loading training arrays or models in the CPU API;
`_history_factors()` scales a stage by the median measured/planned ratio of up to ten matching completed tasks,
and the budget gives each stage its estimate × `TIME_SAFETY_FACTOR` (1.5); with automatic GPU preparation this
is only a pre-check estimate, and `launchers/run_gpu_task` sizes each stage job from its measured GPU plan.
`LearningTasks.start()` records `time_budget` (schema `workflow.TIME_BUDGET_SCHEMA`) after
`learning_tasks.check_learning_resources()` has checked the slices and each stage's estimated minutes (the
job's, without automatic preparation) against batch MaxTime through
`WorkstationBackend.partition_time_limit()` and the account policy, and submits selected `--time` / `--gres`.
`workflow.worker_wall_minutes()` reads that recorded time at worker start (v1 budgets stay accepted) and
`workflow.run_workflow()` forwards it to native stage runners and records successful stage
elapsed seconds, which later estimates compare with the recorded `planned_seconds`. Manual values override
allocation time, while the automatic estimate remains recorded. No new physical/policy loop or Bash launcher is needed.

`bc_workbench.js` presents independent Optimize / Collect / Train / DAgger / Validate panels and a Live flight
view, and reuses `charts.js` for measured results. `dashboard_web.py` routes `/api/learning` through the existing
loopback/owner/origin/token checks. Shared `interface/learning_requests.py` validates settings, resolves
artifact references and calculates a time budget. `interface.learning_tasks.LearningTasks` persists the request
and submits it through the shared resource backend. `launchers/run_bc_workflow.py` runs the requested stage(s)
in the allocated worker.
For result views, `LearningTasks.get()` checks the registered task and its lifecycle state, then calls
`learning_results.read_learning_results()`. That reader loads recorded progress, teacher parameters,
model selection and comparisons for both Dashboard and CLI. It never submits a job or rewrites artifacts.
`LearningTasks.recovery()` is the shared selection/CLI preflight; `resume()` verifies again while owning
the submission guard and workflow lock. `learning_results.recovery_summary()` delegates generation and
receipt verification to their existing owners. Routine polling reads only recovery metadata. Explicit
verification checks committed files and reports the actual latest/previous fallback generation. Scheduler
attempts are archived separately; scientific outputs and frozen settings stay in the original task.
The independent `/api/learning/compatibility` operation freezes `purpose=cpu_compatibility` and
`/api/learning/region-check` freezes `region_static` or `region_dynamic`; model validation
registration records purpose/backend separately and does not alter the main GPU qualification.
The BC launcher injects the selected process or GPU batch runner through `WorkflowServices`; the
workflow passes it to each flight stage. The core search never constructs a native runtime.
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
flight and does not replace the paired assessment. Step 6 also offers Regional inspection to capable models
(§5.9).

`stageMonitor()` in `bc_workbench.js` supplies the same real state to stage cards and the monitor below
each Start/Cancel pair. Global and per-stage Cancel target the active job, independently of history
selection. A local Submitting state prevents duplicate clicks; `LearningTasks.cancel()` records a
`cancellation.json` receipt and repeated requests do not resubmit cancellation. Terminal worker or Slurm
receipts confirm the final state. The API uses the GPU preparation stage even before optimization starts,
and checks whether its child is queued or running. It preserves the worker's actual error message.

`learning_results.flight_batch_progress()` reads experiment, configuration and small status receipts for serial batches
or their isolated workers. `learning_results.learning_flight_activity()` locates the current search attempt, collection
batch or validation batch. Neither reads telemetry CSVs or changes qualification. Paired progress uses
the intersection of Teacher/BC completed case indices. Demonstrations count completed qualified shards,
including parallel shards before the final merge. Epoch progress comes from existing candidate receipts.
The monitor collapses parallel details, freezes elapsed time on terminal receipts, and exposes both
coordinator and current-stage worker logs through the bounded log endpoint.

### 5.8 AutoML stage boundaries

Collection allocates weighted safe demonstration quotas across validated families (`collection_quotas`, §5.9)
and retries deficits within three rounds. Each case credits its actual maneuver steps; all cases share one base-budget batch.
Low coverage alone is admitted separately from strict task qualification. Every attempt remains in its
batch folder. Combined shards retain hashes, seeds, plans, budgets and admission evidence. Teacher,
dynamics, planning and feature contracts must match.

`p3_automl_search.py` uses TPE and epoch pruning. `p3_train.py` separates split seed from model seed, derives the
feature frames from the stored inputs, runs the feedback-sensitivity probes on the validation split, reports actual
epochs and reserves the action test split. A candidate whose probes fail is excluded from the shortlist. Completed candidate
files are hashed into the shortlist receipt. `publish_candidate()` copies a selected model to a new artifact;
it never changes the imported source model. The API does not import or deserialize Torch models.

`validate_model()` sends each shortlisted candidate through `assess_model()` with the same development
seeds. Both policies use the same teacher base budget and independently credit their actual maneuver steps.
Thus their recorded lengths may differ without reducing either policy's ordinary inspection allowance.
A candidate qualifies when its Total inspection capability (`nominal`) passed; the other capabilities never
block it. Among qualified candidates Stage 5 prefers more passed capabilities, then ranks matched-scenario time
ratios against the teacher: 50% worst-family + 50% mean-family, lower is better (stage 1 instead ranks teachers
by the mean of the per-family time-and-impulse scores). Within the 0.001 comparison resolution, lower
pointing/standoff error and lower effort break ties; stage 5 uses validation loss last.
Policy reward is retained for display and never ranks new candidates. Only after selection is frozen does `evaluate_final_test()` read the reserved action test;
another `assess_model()` call flies untouched final seeds. No qualified candidate means no final test.
Original model receipts and test data are not used as feedback during that search. Successful final model
references feed the existing shared BC WebRTC route. Numerical candidate concurrency follows the
measured worker allocation; compatible physical cases can use the optional GPU batch backend.

Default Group 1 actuator path: policy world command -> transport queue -> ideal independent
world-axis force/torque scaling -> PhysX -> measured state. Scripted, BC and PPO share it.
Only explicitly enabled published-thruster missions add world-to-body conversion, bounded
28-valve allocation, valve delay/minimum pulses/fuel and substep body-to-world wrench rotation.
The current default Hover, Abort arrival and Return arrival tolerance is 0.1 m/s.
Qualification timing is fixed before teacher search, then reused for demonstrations and paired BC tests.

BC AutoML learning rate starts at 0.0003, searches 0.0001-0.001 in 0.0001 increments, and keeps the test split reserved.

### 5.9 Families, viewpoint goals, capabilities and region checks

**Families.** `flight_cases.SCENARIO_FAMILIES` are `nominal` (Total inspection, no command), `maneuvers` (1–2 Hover
and 1–2 Abort / Return cycles with planned interrupts and outer-orbit stays) and `viewpoint` (exported viewpoint
goals). Case names are `<family>_<n>` (`scenario_family()`); `hover`, `abort_return` and `combined` remain display
labels of saved records, and `learning_requests` refuses them for new stages. Stage 1 searches one shape per
family (`scenario_suite(search=True)`) and ends search flights on task completion. In the other stages pure
viewpoint cases fly 3–6 goals and a quarter of the viewpoint cases are mixed: 1–2 near goals inside Total
inspection, which must still reach coverage (pure cases carry `coverage_required: false`). A Continue or Abort
issued in Hover may carry `interrupt: true` and is then ready at once while the Hover has not settled; an Abort
from Hover turns the Hover cycle into an Abort / Return cycle. `FlightAssessment` records per-kind `outcomes`
(`requested`, `completed`, `interrupted`, `failed`), and an interrupted request counts as handled, not failed.
`learning_requests.available_scenarios()` adds viewpoint to the default families only when the scene has an
exported table. Only `interface/group1/viewpoint_table_jwst.json` exists, so BC targets JWST; other scenes train
nominal and maneuvers only.

**Counts and defaults.** `episode_count_plan()` weights viewpoint twice in collection (`FAMILY_EPISODE_WEIGHTS`),
so totals move in steps of the weight sum; `allocations[total]` gives the per-family counts and
`variants[total].viewpoint_mixed` the mixed share. `learning_requests.SETTINGS` owns the defaults for all three
families: collection 192 (48 / 48 / 96, 24 mixed), DAgger 3 rounds of 96, validation 48 (16 per family, also
Stage 1's held-out teacher validation), 200 teacher trials in batches of 8, 24 training trials and 6 GPU slices.
`learning_episode_plan()` scales the counts to fewer families (96 / 64 / 32 for nominal and maneuvers). Counts go
up to 256.

**Viewpoint table and batched goals.** `python -m interface.group1.viewpoint_table --scene-mode jwst` builds the
table once from the pinned Group 1 geometry with the real `SegmentNBVPlanner` (pxr and the pinned runtime assets
on a workstation CPU; `--check` compares a rebuild) and writes `viewpoint_table_jwst.json`
(`jwst-viewpoint-table-v1`, 301 witness views, `table_sha256`). Stage 1 settings v10 record `{scene_mode, sha256}`,
every viewpoint case names the sha256 and `workflow_checkpoint.source_files()` pins the table files, so a
regenerated table needs a new teacher. In a GPU batch, `isaac_bc_search.batch_viewpoint_table()` loads the table,
the task verifies it (`verify_viewpoint_table`: camera mount, standoff, target triangles, runtime assets) and
builds `InspectionEnvironment(viewpoint_camera=...)`, and `run_batch_flights(viewpoint_table=)` hands it to
`BatchScenarioScheduler`. At issue time the scheduler resolves each goal on device from the flight's current
shell position: a `band` goal takes the draw-th entry whose shell arc lies in the band (near 2–12 m, far
15–40 m; the previous goal excluded), a `neighbour` goal rotates the radial by the planner's 10° or 25° cone at
one of six azimuths and borrows the nearest entry's aim point and optical up, and a `table` goal names an entry.
It then calls `request_viewpoint_goal()`, or `clear_viewpoint_goal()` for `resume_total`. `ViewpointGoals` steers
the row (radial hold, goal direction, optical-centre pointing, target attitude) and completes the goal after 2 s
within 1 m with the camera aligned on a measurement step; 120 s of Inspect without completion raises
`viewpoint_timeout_event`, which ends the case (`viewpoint_timeout`). The environment never starts a Hover: a
final goal's plan sends `hover` after `viewpoint_completed_event`, then `resume_total` after the stable hold
(Continue is refused there). Goals are batch-only: `ScenarioScheduler` and `NativeFlightRunner.run` refuse them,
and the CPU compatibility check skips the family (`families_skipped`). The real planner never flies in a batch;
it flies in Live and region-check flights.

**Teacher.** `GuidedScriptedFlightController` is the learning teacher: the default controller of GPU batch
flights, the batch and process DAgger label source and `expert_relabel.MemorylessTeacher`. On `region_mode` rows
it brakes by the remaining shell arc (`segment_scripted_controller.arc_braked_tangent`, shared with the live
Segment controller); on `target_attitude_valid` rows it tracks `target_attitude` and keeps its camera up as the
roll memory; without guidance it is exactly Scripted. Process and Live teacher flights keep the controller built
by `isaac_scripted` (Scripted, or Segment Scripted when the regional module is on).

**Inputs and frame.** Stored inputs v2 add `region_mode`, `target_attitude_valid` and `target_attitude` to the 38 v1
values (44); v1 datasets load as Total rows. Shards also keep each row's `polar_cap` (the environment's
`attitude_polar_cap`), which keeps pole-cap rows out of attitude relabelling and the guided probe strata. Frame v3
appends `region_inspect`, `goal_arc_tangent`, `goal_braking_tangent` and `target_attitude_valid` to the 53 v2
columns (61). Training balances phase × viewpoint-guided strata, relabelling adds goal-arc and target-attitude
perturbations, and the feedback probes are judged per stratum (`total_inspect`, `total_hover`, `guided_inspect`,
`guided_hover`). A v2 checkpoint flies Total rows only (§5.3).

**Capabilities.** After the final comparison, `p5_validate_flight.model_capabilities()` writes `nominal`, `hover`,
`abort_return` and `viewpoint` (true, false, or null when the family was not flown) to `comparison.json` and the
model's `training_report.json` before the model is pinned. A capability needs the BC/teacher time comparison of
its family's cases alone to be feasible and every BC case of that family to pass its outcome groups (`pass` or
`pass_interrupted`; not requested is allowed) with at least one passed request. Hover and Abort / Return share
the maneuvers comparison, and viewpoint also needs the final Hover. `p5_validate_flight.model_command_support()`
(cached per record state by `learning_results.maneuver_support()`) turns the record and the region checks in
`model_info.json` into verification states (`passed`, `failed`, `not_checked`) per capability and per command
family: `hover`, `abort_return`, `region_launch` (viewpoint and region_static) and `region_switch` (also
region_dynamic); a family is passed when all its capabilities passed and failed when one failed. An older model
without a record has only its `nominal` state (from `training_final_qualified`). `assess_model()` sets
`qualified` from `nominal` alone, so the other capabilities and the region checks are labels that lock no
command or launch. `flight_control.available_flight_commands()` removes only `BC_ALWAYS_UNSUPPORTED`
(`close_up`) from a BC flight; `flight_control.require_bc_flight_settings()` refuses at every BC launch
(Dashboard, CLI, native session) only a timed close-up or a component target other than the checked 95 %;
`isaac_physx_bridge` enables component commands and the eight-family geometry for Scripted and BC flights in
JWST/Solar.

**Region checks.** `region_static` and `region_dynamic` are model-check purposes (`workflow.MODEL_CHECK_PURPOSES`,
stage `validate`, process backend) of one published JWST model: Dashboard `POST /api/learning/region-check`, CLI
`--region-check` / `--region-dynamic-check MODEL_DIRECTORY`; `learning_requests._require_region_check_scene()`
accepts any model trained in JWST or Solar. `p5_validate_flight.REGION_CHECK_PREREQUISITES` names what each
check builds on (viewpoint for the static check; viewpoint, Hover, Abort / Return and the static check for the
dynamic one): `_assess_region_check()` commits the model's capability states once as `background` and the
receipt records them as `capabilities_at_check` with `prerequisites_not_passed`, without changing the
judgement. `p5_region_checks` flies 8 regions × 2 seeds or 4 command flows × 2 seeds as ordinary
Live flights of 16,000 steps (`NativeFlightRunner.run_live_flights` → `live_check_flight_config()` →
`live_flight_config()`: continuous Segment NBV at 95 %, or Total for `total_then_region`, with region history;
headless, without capture, U2 or a timed close-up, so a region-check request with `u2_handoff` is refused): the
teacher first, the model only where its teacher passed; `region_check_workload()` supplies the cases, flights
and steps of the time estimate. For a flow,
`isaac_simulation_adapter` attaches `region_flow_driver.RegionFlowDriver` (`JWST_REGION_FLOW`), which sends each
stage's command through `FlightControl.request` when the flight state calls for it, the same client gate as
every BC flight. The receipt `validate/region_static_check.json` or `region_dynamic_check.json` qualifies only
when every case passed, and `task_storage.record_model_validation()` writes it to `model_info.json`, where
`model_command_support()` reads it as a verification state.
`python -m interface.isaac.region_flow_driver --teacher TEACHER_DIRECTORY --output NEW_DIRECTORY` flies the
teacher alone through the flows (Stage S) with the same `check_flight()` cases and `judge_flight()` judgement
and writes no model records.

**Step 6.** `learning_requests.live_flight_config()` takes `inspection_mode` and `segment_regions` through
`live_inspection_fields()`: Segment NBV sets continuous flight, the 95 % target and region history, and a BC
flight never schedules a timed close-up. The Dashboard's Regional inspection start and the in-flight component
commands are offered to the teacher and the BC model alike when the model's scene allows Segment NBV
(`segment_available`); for a BC model the Step 6 note shows each family's verification state from
`maneuver_support` and the CLI prints it in the flight status. The CLI equivalent is
`--playback MODEL_DIRECTORY --inspection-mode segment_total_nbv --segment-regions REGION ...`. A BC flight in
JWST/Solar can take component tasks and record eight-family history, as a Scripted flight does. Stage 5 traces v2 add the
viewpoint arc, attitude error and event marks from `telemetry.jsonl`.

### Shared Scripted and BC controls (2026-10-02)

Scripted and BC use the same 14-control registry in `autonomous/environment/parameter_settings.py`.
Scripted exposes scene-specific ranges; BC searches all 14 controls. Inspection speed starts at
**0.5 m/s** and remains a search dimension, bounded by the selected safety speed ceiling.
The four primary Inspector controls agree across Dashboard, CLI and native Isaac:

| Parameter | Permitted range | Increment | Default |
| --- | --- | --- | --- |
| Available thrust | 3.00-12.00 N | 0.05 N | 8.00 N |
| Available torque | 1.50-8.00 N m | 0.05 N m | 6.00 N m |
| Speed limit | 0.40-0.80 m/s | 0.01 m/s | 0.80 m/s |
| Angular speed limit | 5.00-10.00 deg/s | 0.01 deg/s | 10.00 deg/s |

Thrust and torque are independent inputs. Braking distance uses the selected force and linear limit;
braking angle uses selected torque and angular limit, with the existing mass/inertia and delay formulas.
All four fields show two decimals. Scripted sliders and AutoML proposals obey the same grids; angular
flight configuration stays in rad/s. The Simple scene retains its own 0.50-1.00 N / 0.05-0.10 N m scale.

Inspector gain bounds are 0.10-0.70, 0.30-1.50, 0.30-2.50 and 0.60-2.40, using
0.01 / 0.05 / 0.05 / 0.05 increments. Approach and Abort use 0.10-0.80 m/s; Inspection uses
0.40-0.80 m/s, default 0.50. All three Inspector speed commands use 0.10 m/s increments and must fit
the selected Speed limit. The UI clamps to the greatest allowed grid value: a 0.55 m/s ceiling allows
at most 0.50 m/s. CLI/API reject explicitly contradictory settings; omitted defaults fit the selected ceiling.
Simple retains its 0.05-0.80 m/s command range, 0.01 increments and 1.50 camera-alignment upper bound.
Travel penalty uses 0-0.10 in 0.005 increments; Waypoint tolerance uses 2-8 degrees in 0.5 increments.

Speed request margin is absent from the search: current configurations fix `safety_speed_fraction=1`.
Coverage angle is searched in BC (default 40 degrees), using 20-60 degrees in 1-degree increments.
Mass/inertia, reward weights and acceptance thresholds remain fixed. BC first selects a safety speed
ceiling within 0.40-0.80 m/s and the frozen study ceiling, then samples Approach, Inspection and Abort
within that selected ceiling. Inspector inspection may vary from 0.40 m/s upward on its 0.10 grid; at a
0.40 ceiling it has only the one legal value. The selected inspection speed is recorded with each candidate.
Collection and model playback use the selected teacher's actual stored cruise context. Older 0.45 m/s
teachers remain readable and reusable under their original settings and physical compatibility checks;
new defaults do not rewrite historical artifacts or change their reported speed.

All five workbench stages show their settings directly. There is no Advanced settings section and the
training result table is read-only; both searches use automatic registered choices. Run scene defaults to **JWST · Group 1**. The single
**Parameter sets to test** control spans **1-500**, default **200**. A single set measures starting values and
independently validates them; it cannot establish an improvement over other combinations. Larger
budgets compare additional proposals. Initial exploration is derived within the total budget by
`min(total, max(2, min(16, ceil(total / 3))))`; there is no manual exploration editor.

**Stage 1 parameter batches:** `search_batch_size` (Dashboard: **Parameter batch size**;
CLI: `--search-batch-size`) defaults to **8** (**1** on the process backend). Values **2-8** propose that many
candidates before feeding their measured results back to TPE; **1** proposes one parameter set at a time.
New BC tasks use `flight_backend=gpu_batch`; proposal count does not change the physical backend.
The starting parameter set must qualify first. Each candidate/scenario has independent task state,
seed, maneuver scheduler, contact monitor and recordings. A single Isaac process batches the Scripted
controller, task/safety rules, NBV, regional visibility and PhysX on CUDA. Search proposals, native contact
callbacks and buffered recording/assessment remain on CPU. Managed teacher qualification and final model
assessment use GPU physics, with final seeds kept separate from candidate development.
Failures leave the proposals pending for explicit resume; no failure is turned into
an invented flight score. Search trajectories can differ from sequential TPE.

The same backend serves Stage 2 collection, Stage 4 DAgger flights and Stage 5 paired
development/final assessment under the capability boundary in Section 5.5. New per-case outputs live below stable
`case_<id>/attempt_NNNN` directories, with receipt paths defining the actual layout. The resource profiler
measures the real GPU batch and full maneuver plan, including enabled recording. Throughput depends on
the scene and batch size; resource requests use that measured unit. Small validation flights do not
qualify a teacher. Ordinary interactive flights keep their existing scalar execution route.

Every set flies each selected scenario as a separate episode; three selected scenarios and 500 sets
therefore mean 1,500 search episodes (600 at the default 200 sets), with additional qualification flights.
Inspection has no commands; Hover / Abort flies an early Continue, then an Abort from a settled Hover;
Viewpoints flies 3-4 goals and a final Hover (table in the next section). Commands wait for completion and
phase eligibility; every trial reuses the same frozen cases.

BC optimization defaults to 12,000 steps (20 simulation minutes), with 1,000-24,000 slider bounds (the server's
`INTEGER_RANGES`) in 1,000-step increments. New runs use `jwst-run-config-v11`; new authored teacher studies use
`jwst-scripted-tuning-v10`, with all 14 registered controls and scene-specific conditional speed ranges.
Changed studies require a fresh output directory; old study schemas cannot resume as v10. Saved v7 run settings retain their exact values,
including 0.45 m/s and historically independent commands; omitted v7 Inspector fields retain the old
0.45 / 1.5 / 0.8 speed/alignment/damping and 8 N / 6 N m defaults. Saved files and summaries are not rewritten.
Earlier physical-schema migrations keep their existing compatibility path. Browser settings use
`jwst-bc-workbench-v15`; drafts saved under earlier keys are discarded with their obsolete settings.
The shared 18-D observation, 6-D action, flight/capture CSV, GPU scheduling and native runtime remain.

### Teacher evaluation and fixed optimization cases (2026-09-30)

Step 1 searches all 14 registered controls, including Inspection speed with a 0.50 m/s starting value.
The read-only result table retains initial values, conditional bounds and the selected measured parameter
set. Inspection speed stays within the selected ceiling. The controller search editor remains removed.
Coverage angle uses automatic 1-degree search without a manual BC editor.
Training search controls in Step 3 remain available. The circled **?** beside Search performance explains
qualification, ratios and a worked example. The main Step 1 curve shows best qualified evaluation,
where lower is better; Policy reward remains auxiliary. Historical reward receipts are labelled explicitly.

For base step budget N, each parameter set flies one episode per selected family:

| Family | Planned commands (Stage 1 search case) | Timing metric (a case's ratio is the mean of its metric ratios) |
| --- | --- | --- |
| Inspection (`nominal`) | No command | First time unique coverage exceeds 95% |
| Hover / Abort (`maneuvers`) | Hover, then Continue 5–30 steps later (a planned interrupt unless the brake has settled); Hover, Abort after the stable hold, 100–300 steps in the outer orbit, Return | Coverage time; Hover start to confirmed stable hold; Abort start to completed Return without the outer-orbit stay |
| Viewpoints (`viewpoint`) | 3–4 exported viewpoint goals (near shell arcs or neighbour cones, at most one far), final Hover, then `resume_total`; no coverage requirement | Sum of completed goal durations (`viewpoint_seconds`) |

Stages 1, 2 and 4 share one actual-maneuver budget rule in `ScenarioScheduler`. N covers Approach and
ordinary inspection. The base clock pauses from an accepted Hover or Abort until its full Continue/Return
cycle resumes INSPECT. Every physical step in that cycle is added to the total, including braking and
recovery. With N = 6,000 and a 2,000-step Abort/Return, the episode runs 8,000 actual steps.
An Abort from Hover converts the open Hover cycle into an Abort / Return cycle, and a planned outer-orbit stay
extends its cycle limit. Viewpoint goals run on the base clock; a goal not completed within 120 s of Inspect
ends the case.

Trigger fractions use the base clock, so an earlier maneuver cannot consume the later inspection interval.
Commands still wait for legal phases and prior completion. Receipts retain planned base steps, actual
trigger steps, base steps used and credited maneuver steps. Hover retains its physical tolerances and
continuous 5 s hold; Abort/Return retain physical completion conditions. Whole-cycle timeouts and a total
cap of min(3*N, 864,000) prevent indefinite extensions. Unfinished budgets or maneuvers fail qualification.

First qualify safety, distance/pointing accuracy (standoff MAE <= 1 m, pointing p95 <= 2.5 deg), coverage
(where the case requires it) and all requested maneuvers and viewpoint goals in every case.
Teacher speeds stay below the sampled speed limit (inspection at most 80%, approach and abort at most
90%), and every teacher flight's measured peak speed and angular rate stay under 95% of their limits.
Coverage below target indicates an incomplete task within the budget and is shown separately from quality.
The first parameter set freezes the measured baseline. Missing or unqualified baseline timings stop the
study without exporting a teacher; increasing the budget alone does not waive safety or accuracy requirements.

For each identical scenario name/seed, T = candidate time / baseline time (the family's time metrics) and
I = candidate / baseline estimated impulse up to task completion, the later of reaching coverage and the last
scheduled maneuver completing. Impulse = translation impulse + attitude impulse / lever arm (Group 1: 0.89 m,
the mean arm of the 28 published valves; Simple: 0.1 m, its default torque/thrust ratio). It is a ranking
estimate, not metered propellant; Scripted control and physics never use this lever arm.
Repeated cases are averaged within their family. Each selected family has equal weight:

`S_k = 0.5 * T_k + 0.5 * I_k`, `score = mean(S_k)` (lower is better; the baseline is 1). Only the mean ranks sets.

Example: T 0.80 and I 0.90 in every family give 0.85. A set whose Hover family scores 1.40 can still rank first
when the other families gain more. Search flights end once the task is complete; held-out validation flies
the full budget.
Values rounded to 0.001 tie by tracking/pointing error, then impulse ratio.
Extra safe steps after first completion do not change the recorded completion times. The initial baseline and
up to five top search sets fly matching new seeds; the lowest validated qualifying score becomes the teacher,
and only a qualified winner can be used by Step 2.

New authored teacher studies use `jwst-scripted-tuning-v10` and require a fresh output directory.
Browser settings use `jwst-bc-workbench-v15`, discarding drafts saved under earlier keys.
The shared flight dynamics, reward calculation, CSV schemas and 18-D/6-D layout are unchanged.
Step 5's BC candidate selection remains separate from Step 1 teacher scoring.

### Coverage angle search and gain units (2026-09-30)

Coverage angle (`coverage_half_angle_deg`) remains a searched member of the 14-control registry. Scripted and BC
use 20-60 degrees, default 40, in 1-degree increments. BC has no manual Coverage angle editor;
AutoML searches its default range like the other controls. The removed Controller search space
editor stays removed. The selected angle appears in the parameter table and the Step 2 teacher
summary. Previously saved manual BC angle overrides are discarded; other workflow choices survive.
A one-set budget measures the default starting values.

The circled ? beside Mission scenarios explains the three families (table above for their Step 1 cases).
Continue requires a continuous stable hold (default 5 s); Return follows completed retreat. Requests wait for
legal phases and required prior completion.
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


## Adaptive demonstration collection - 2026-09-30

Step 2 exposes Teacher source and one collection setting: **Demonstration episodes**, in increments
of the family weight sum (Viewpoints count twice; default 192 with all three families, at most 256, at least
three seed episodes).
It inherits the selected teacher's actual parameters and baseline
step budget N. Only families present in both that teacher's search and held-out validation are used.
The validated families receive weighted quotas: 192 demonstrations are 48 Inspection, 48 Hover / Abort and
96 Viewpoints, 24 of them mixed.

| Collection family | Seeded episode plan |
| --- | --- |
| Inspection | No commands; retain the baseline N steps. |
| Hover / Abort | 1-2 Hover and 1-2 Abort cycles in shuffled order; each case carries one special in turn: an early Continue, an Abort during an unsettled Hover, an Abort after the stable hold, or a 100-300-step outer-orbit stay before Return. |
| Viewpoints | Mixed cases first (1-2 near goals inside Total inspection, coverage still required); the rest are pure: 3-6 goals with a random far goal, early switch and final Hover, then Total until the budget ends. |

Saved seeds choose the cycle counts, order and spaced trigger positions within the base budget.
Starts wait for INSPECT and the previous full-cycle completion. Continue requires the existing
positional/speed conditions and continuous stable hold (default five seconds); Return waits for retreat
completion. The shared environment still owns physical transitions. A planned interrupt is ready at once while the
Hover has not settled, otherwise after the stable hold; the request it replaces counts as interrupted, not
failed.

The collection uses **N + actual steps spent in complete maneuver cycles**, using the same scheduler
as stages 1, 4 and 5. No historical duration estimate, extra calibration flight, reserve multiplier or
1,000-step rounding is needed. For N = 12,000 and a 2,000-step Abort/Return, the actual length is 14,000.
Cases share one base-budget batch and may produce different shard lengths. All planned cycles and the
base budget must finish. Cycle timeouts or the total cap min(3*N, 864,000) reject the attempt instead of
silently accepting fewer cycles. Hover cycles are bounded by twice the settle limit plus hold time;
Abort/Return cycles by twice the Abort limit.

**Demonstration admission is separate from full task qualification.** Low coverage alone is retained,
including safe Inspection flights. Safety violations, distance/pointing failures, unstable Hover,
failed/incomplete cycles or base budgets, excessive Abort response time and interrupted runs are excluded.
Ordinary braking or low speed alone is not a rejection. The original coverage/flight assessment is
saved alongside this admission decision; Stages 1 and 5 still require their fixed coverage threshold.
More time helps preserve inspection opportunities but does not guarantee high coverage or BC success.

Only missing family quotas are retried, for at most three rounds internally. Earlier excluded shards
and reasons remain saved. Native/recording/hash/shape failures stop the job rather than triggering
random replacement flights. Collection stores the 44 policy inputs of each control step (state, phase,
planner and viewpoint guidance) and its pole-cap flag; Step 3 derives the model's 61-value feature frame from
them. Old manual collection-round
preferences are ignored.
The page shows saved counts, family quotas, current episode/phase, base steps, actual maneuver steps and exclusions.

New manifests use **jwst-bc-demonstrations-v3** (stored policy inputs), `admission_policy: safe_demonstrations`,
separate strict `assessment.feasible` and `assessment.demonstration`, per-episode plans/budgets and rejection
reasons. Earlier v1/v2 datasets remain readable: their stored frames are sliced to the policy inputs, and inputs-v1 rows load as Total rows. Physics/action contracts omit episode duration, so unequal
shard lengths are compatible. Pre-action recording, seed-separated splits, phase-balanced training,
shared 18-D state/6-D action, CSV schemas and camera/runtime lifecycle remain intact; the MLP reads the
61-value frame through a force head and a torque head; a v2 checkpoint reads its first 53 columns, and older checkpoints are refused.

Step 3 now reads frozen search/model receipts into `training_summary()` and a shared frontend
parameter table. Step 5 records candidate parameters, the selected trial and the original search
space in the final report; final qualification is recorded after the untouched final flights.
These additions do not change candidate flight scoring, physics, action interfaces or CSV schemas.

Validation display: shared `selected_scenarios()` now lives in `flight_cases.py` and serves both
worker runs and Dashboard allocation catalogs without changing scenario seeds or timing. Models
use pinned teacher lineage for allocation. Native `FlightAssessment` separately integrates the
applied resultant force into `translation_impulse_ns`, leaving existing effort/constraints intact.
The API derives paired outcomes from matched recorded scenarios; the frontend aggregates Pass /
Fail / N/A, retains unknown history and sums impulse over episodes. Three timing rows move into
a collapsed disclosure; five fixed rows plus the scheduled maneuver rows, curves and the live entry remain visible.

### BC execution and selection consistency (2026-09-30)

- Shared flight ranges and parameter application live in `autonomous/environment/parameter_settings.py`;
  training choices and TPE helpers live in `autonomous/behavior_cloning/automl_settings.py`.
  `thruster_actuation.py` remains separate: it implements optional valve allocation/actuation physics.
- Collection retains variable episode lengths. Assessment uses the teacher's study budget for both policies,
  records the original model budget in `comparison.json`, and still rejects scene/physics/planning mismatches.
- Stage 1 ranks teachers with `compare_teacher_cost()` (mean of the family time-and-impulse scores, no
  per-family bound); stage 5 compares BC with its teacher by `compare_flight_times()` (worst-family and mean-family time
  ratios). Both use `candidate_rank()` in `flight_evaluation.py`: stage 1 after the fixed safety/quality/maneuver
  gates, stage 5 among candidates whose Total inspection passed, after the count of passed capabilities.
  Lower error/effort break near ties. Policy reward remains display-only for new selection;
  historical reward receipts remain readable and are labelled separately. Final test seeds remain untouched until selection.
- BC worker setup reads one checkpoint payload on CPU, restores mission limits, then creates one network on
  the execution device. The temporary payload is released after controller construction; contract checks remain strict.
- One AutoML job loads/checks demonstration shards, derives the immutable 61-value feature frames from the
  stored policy inputs and fixes seed-disjoint splits once. Split tensors are materialized lazily (the test
  split only for the final evaluation). Each candidate has fresh weights, optimizer, normalization and
  sampling seed. Complete resume skips data preparation when no candidate needs training.
- Existing output roots, raw CSV schemas and shared Slurm/PhysX owners remain in use. New BC execution
  and recovery options are described in Sections 5.5-5.6; old studies retain their source identity guard.


## BC dependency preparation

The CPU resource coordinator checks all requested BC stages before submitting resource measurements.
`runtime_dependencies.py` appends the optional personal add-on directory after the platform site-packages,
imports NumPy/Torch, and verifies Optuna 4.5.0, scikit-learn 1.9.1 and installed metadata's compatible
transitive requirements when AutoML is requested. It imports the reporting dependencies as well, so
missing binary/runtime dependencies fail before GPU work. Fixed-parameter training does not require
the AutoML packages. Failure produces the normal task error and submits no measurement. `run_bc_workflow.py`
rechecks the actual worker, including direct or reused-allocation starts. Successful checks write
`runtime_dependencies.json`; no entry point installs packages at runtime.

GPU cache matching uses `workload_source_fingerprint()` plus the current stage's inputs, execution settings,
runtime versions, slices and effective account limits. The shared policy revision, page assets and
unrelated-stage settings are excluded. Every derived plan still passes the current official checker. The complete application
fingerprint remains in use for API reuse. `_runtime_asset_identity()` adds only the pinned components
used by numerical samples: Group 1's file hashes/entry mappings, plus Solar's inputs for Solar flights.
Training-only workloads and Simple scenes do not add this asset inventory. Group 2 capture/perception
records, snapshot names/locations and original-source provenance are excluded from this numerical
identity because the resource samples do not use them. Actual relevant copied bytes still change the
identity; this filter does not skip file verification at runtime. Valid measurements retain their
original timestamp; expiry follows the live site rule (12 hours when inspected). Preparation reports
whether it measures or reuses evidence.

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
adapter resets and commits the recovery state; `DemonstrationWriter.before_action()` stores the pre-action
policy inputs and the clean teacher label, while the executed command stays in telemetry. Saved metadata contains
actual perturbation counts and durations.
`LearningTasks` reads registered, account-owned Dashboard/CLI history roots with distinct root/task keys;
`bc_workbench.js` selects and restores a separate record for each stage, including failed development
comparisons. Reading history does not launch flights. The optional DAgger loop is described below.

### Regional visibility and guidance

`load_scene` -> `read_surface_survey` extracts current semantic meshes and configured camera extrinsics.
`LoadedScene.survey_geometry` -> `InspectionEnvironment` -> `SurfaceSurvey` owns episode-local observations.
After scoring a physical step, visibility adds cumulative region fractions to shared telemetry; the common
episode accumulator writes the same metrics offline and online. Then regional guidance for the next action
is selected, so scoring never uses the next aim point for the previous action. Capture cadence is independent.
Both Scripted and BC consume the existing navigation/pointing inputs. Maneuvers retain their normal guidance.
Old model/config modes remain directional; newly trained regional models record the mode in their contract.
`CONTINUOUS=0` keeps a private revisit map after full overall coverage, retaining measured 100% and cycle count.


### Roman target integration (2026-10-02)

Dashboard and `run_cli --scene roman` store `scene=group1`, `group1_scene_mode=roman`.
`GROUP1_SCENE_FILES` maps Roman to its independent `roman_scene.usda`. `load_scene()` forwards the
same mode to `read_surface_survey()`; `_read_region_contract()` selects and validates the target's own
published labels. Roman uses primary/secondary mirror and solar-array-sunshield classes. Solar still
uses JWST geometry/labels and is the only mode that starts the Solar display runtime.
`optimization_settings()` retains Roman in its frozen base config. Collection, model training and flight
validation retain artifact lineage; model physics/observation compatibility is checked before inference.
GPU scheduling, control, recording and capture stay in their existing common owners.

### Fresh regional inspection and runtime switching — 2026-10-15

Shared CLI/Dashboard/native config -> `run_config.validate_config()` -> Group 1 labelled geometry ->
`InspectionEnvironment` with `SegmentNBVPlanner` and `SurfaceSurvey` -> `SegmentScriptedFlightController` ->
the shared physical action/safety interface. Eligible single-Inspector Scripted JWST/Solar flights install
a lazy eight-family geometry provider; initial Total with history off does not invoke it. The original `NBVPlanner`
and Scripted guidance continue to own Total navigation; regional navigation is selected by active mode.
`SurfaceSurvey` owns optical measurement, not navigation. The obsolete two-region planner is removed.

At eligible measurement steps, `SurfaceSurvey.observe(requested=...)` returns current valid observations
for episode-unseen samples when history is enabled and current-visit samples requiring another observation.
Historical bits freeze when history is disabled; the active visit accepts valid travel observations after
its task/region selection boundary. `SegmentNBVPlanner` retains the active region at the coverage threshold
with status `finishing` until arrival within 1 m of its goal and a current observation of the goal's aim
sample. The aim sample remains explicitly requested even if already covered. The next region starts only
after that verified completion; the last completed visit enters physical Hover at its component view.
Abort/Return preserves completed history but requires a current reached/visible view before Hover resumes.

When useful untried goals run out, up to three repair passes append at most 24 valid oblique views each,
then allow at most four useful views one retry each. The candidate arrays grow by stable suffixes and
`candidate_revision` triggers recording; the fixed sample arrays never change. Finite search exhaustion
remains incomplete, and predictions never earn coverage. Incidental observations of a pending component
cannot pre-complete its fresh visit. Native all-region 95% qualification remains separate.

Each regional replan considers the current safe-shell direction and nearby 10/25-degree arcs,
aiming at still-unobserved samples. Normals remain visibility constraints rather than compulsory
destinations. Nearby and distributed-shell views compete by new gain against travel and pointing cost,
using the shared component-visible optical and ray validation.
Actual empty camera frames are distinguished from cadence gaps by `SurfaceSurvey.last_measured`.
At the existing timeout, a reached and genuinely measured zero-progress view is remembered within the
visit. Generation and selection reject nearby repetitions of that failed prediction; fresh commands
clear the failure memory, and different positions, directions or new predicted samples remain eligible.
Only actual camera measurements retire predicted gains; reaching a pose alone is insufficient to end
its dwell without a target observation or timeout. Nearby search is limited to 32 calls per visit and
12 appended views per call. Manual Hover completion also checks the fixed anchor and settled vehicle;
the regional gate can reuse an earlier settling event only within that same uninterrupted Hover/task.

The pre-action boundary consumes `inspection_task` with either `mode=segment_total_nbv` plus regions/target,
or `mode=total_nbv`. Commands can switch repeatedly in either direction during legal automatic Inspect/Hover.
Each new regional command creates zero-based visits, even for historically complete surfaces. Returning
to Total preserves original direction cycles and resumes from the actual position. Replacement/interruption
does not clear physical state, episode, time, fuel or safety history. A delayed request is not displayed as
applied until the worker confirms it; repeated delivery of one request does not create duplicate visits.

Original `coverage_fraction` / `unique_coverage_fraction`, historical eight-family `*_sample_coverage`, and
fresh `region_visit_coverage` are separate quantities. `inspection_task_semantics=fresh_region_visit_v1`
marks the new contract. `inspection_tasks.json` v2 retains per-task/per-visit outcomes; telemetry v13 and
episode metrics v14 append visit identity, lifecycle and counts. New task histories additionally declare
`completion_view_rule=reached_visible_target_v1` and preserve each visit's `completion_view` arrival facts,
`adaptive_passes`, `retried_views` and `nearby_searches`; the existing CSV schemas remain unchanged. The regional gate validates
that declared view rule while retaining older histories' contracts. Old global/aggregate results remain readable
but are rejected as new task settings. Graph selection is display-only, selecting Total or one recorded visit
with its own zero baseline and target; it never issues `inspection_task` or resets a ledger.

Opt-in GT runs within the existing RT/PT physics freeze: RT plus semantic annotator -> canonicalized fine
classes -> component IDs -> PT -> freeze validation -> atomic storage publication. Image metadata carries
the pre-action task/visit identity, fresh progress and eight historical coverages; it never feeds GT into
controller inputs or changes Group 2 label/mask meanings. Normal outputs stay under the executing account's
`/data/scratch/<account>/jwst_output/`. Native switching and 95% coverage qualification are separate checks;
implemented fresh visits do not establish that all sampled surfaces are reachable.
See [SEGMENT_NBV.md](../SEGMENT_NBV.md) for coverage formulas, schema versions and compatibility limits.

## Manual photo command path (2026-10-02)

Dashboard / native Isaac / CLI -> FlightControl.request_photo -> exclusive photo_request.json.
The existing runtime on_step_start callback consumes one request at the pre-action boundary. It lazily
creates the shared capture renderer if automatic capture is off, freezes physics and captures RT/PT.
ManualCaptureStorage verifies image-linked state, saves both images plus metadata.json, appends
manual_capture/flight_data.csv and publishes latest.json. FlightControl.finish_photo records the saved ID
and releases the request. Failures never publish a successful photo; physics guard failures stop the run.
The native panel and Dashboard poll capture_status.json. Dashboard image URLs include the photo ID,
so distinct photos at the same simulation step cannot share a pinned image URL.
Automatic cadence/storage remains separate, using auto_capture with historical group2_capture support.
No policy, force law, mission decision, numerical telemetry schema or BC dataset label is changed.

## Interactive restart and Solar force path (2026-10-02)

For a visualized ordinary flight, `run_autonomous` enters `isaac_simulation_adapter.run_interactive_session`. A flight uses the existing
shared run loop and recorder. Stop closes/finalizes that environment, publishes Idle and keeps the Isaac app
open. An exclusive, revision-bound Start request supplies shared validated settings. The worker creates a
fresh record, clears the stage and creates the next environment. Old CSV/status files remain per-flight;
`session.json` at the original run and each `metrics/session_link.json` identify the live session. A Close
request or process signal exits; the outer launcher closes Isaac. Dashboard cancels only owned allocations.
Before applying the next-flight draft, the worker clears first-launch episode, seed, maximum-step and
continuous overrides along with explicit control/reward edits, so the new draft owns those settings.
Headless, automated BC and native `--require-green` gates bypass the reusable-session loop. Ordinary
Live sessions remain reusable even when continuous inspection is disabled.

With `solar_dynamics=true`, scene assembly loads the pinned Group 1 scientific inputs and actual Inspector
body bounds. The mission's external-dynamics identity is attached before the controller/dataset is created.
At each physics substep, the provider uses the current real pose and cached control-interval ephemeris to
compute gravity plus SRP force/torque. The bridge adds it to commanded actuation. Relative safety, manual
commands and Scripted decisions stay in autonomous; Group 1's second Inspector integrator is not invoked.
Additional force samples go to `solar_dynamics.csv`; ordinary trajectory columns and semantics remain.

## Five-stage BC and central artifacts (2026-10-03)

`learning_requests.py` resolves the optional pipeline once for Dashboard and CLI. Training AutoML defaults
on, DAgger defaults on (three rounds of 96 flights). `workflow.py` dispatches five stage owners and records separate `stage_artifacts`;
the GPU coordinator merges those references across stage workers. `p3_automl_search.py` calls the shared
trainer directly for fixed training and uses Optuna only when search is enabled.

`flight_cases.episode_count_plan()` owns weighted new counts and ranges (`learning_requests.learning_episode_plan()`
adds the `SETTINGS` default); `validate_episode_count()`
checks them at request and execution boundaries. `learning_requests.plan_learning_episodes()` resolves the
artifact entering the selected pipeline and its generated successors. Collection uses families searched
and validated by the teacher; DAgger/assessment follow the model's pinned teacher. The shared preparer fills
omitted defaults; every count must lie within its `INTEGER_RANGES` bounds (1-256), and the step and family
rules are checked only for scheduled stages. Dashboard overview exports
the same plans for current scenario subsets and saved artifacts; the UI previews the remaining pipeline.
CLI prints actual allocations separately from JSON. Frozen authored/resume studies keep their original
case lists, including historical uneven totals. No saved result is rewritten to match a new control.

`dagger_epochs` is independent of Stage 3 `epochs`; `run_dagger()` passes it to each round's trainer.
DAgger rounds (1–10), per-round flight totals (multiples of the family count, at most 256), and maximum epochs
(1–500) have separate validation. Time estimation and the GPU workload identity include DAgger's own
epoch budget. Epoch caps may stop early through the existing validation-based patience rule.

`p4_dagger.run_dagger` executes the selected BC and queries the teacher (`GuidedScriptedFlightController`) on
each same pre-action state. The
runtime commits a sample only after the corresponding real physics transition. The dataset stores the
BC-visited policy inputs with memoryless teacher labels (teacher reset before each query). Valid failed-flight samples remain eligible; human takeover is
excluded. Each `round_XX` keeps flights, additions, aggregate training data and `round_model` separately.
The final round is published to `bc/model` without overwriting the original. Frozen held-out seed groups
remain unchanged. Stage 5 runs original BC, refined BC and teacher on the same fresh scenarios and records
before/after comparisons; the Dashboard displays the teacher and refined BC. The exported model remembers evaluated seeds to prevent later training reuse.

`TaskStorage.publish_model` copies a complete bundle, repairs the playback checkpoint path and records its
source. Mutable qualification status lives in `model_info.json`, outside hash-pinned training metadata.
Models listed as unvalidated remain selectable but are not reported as successful flights. Default history
reads the common root and former account roots without moving old artifacts.

## Independent validation and PPO training/recovery (2026-10-03)

`python -m autonomous.evaluation.coverage_validation` runs independent geometry oracles and known
trajectory cases against current core functions on CPU. It writes a new `scripted/validation` directory,
or an explicitly selected empty directory. Source hashes include the tested implementation, not just Git
HEAD. CSV/JSON are primary evidence; optional PNG/GIF illustrate the same check. This path never starts Isaac.

`run_ppo_training` resolves saved training/environment JSON and explicit flags, checks dependencies, reserves
a fresh `ppo/training` or `ppo/recovery_tests` directory and submits through `SlurmJobs.submit_gpu`.
New batch jobs use the existing measured-plan coordinator/cache. Profiling executes real bounded PPO
updates in separate sample directories; samples are not accepted training results. One vector learner has
one dependent update sequence, so it cannot be split into independent worker processes. Recovery resource
estimation uses the bounded first-phase horizon plus resume updates, conservatively including initialization.

Inside the GPU job, a separate native subprocess runs `isaac_ppo_training.run_training`, which starts the application before native imports,
uses the current scene builder/PhysX bridge, wraps it for RSL-RL and trains the actor/critic. Actual
environment transitions and completed update indices are recorded separately. Each checkpoint is written
atomically, then published in `progress.json`. The untouched agent recipe is saved before the trainer
consumes its configuration. Explicit continuation restores actor/critic, normalizers, optimizer and its
learning rate, then begins after the saved update index with fresh simulation episodes.
The parent worker verifies completed training updates and real transitions, or the recovery gate,
before writing its completion receipt. Kit may terminate its own interpreter during shutdown; isolating
that process prevents successful native training from losing the outer scheduling receipt.

Recovery supervision starts its own child trainer, waits for a complete stable checkpoint, freezes a
copy and signals that owned process group. A second child loads that exact snapshot. The final evidence
requires optimizer restoration, additional updates and observed transitions, changed actor parameters,
and unchanged source bytes. A timeout/error cleans up owned children and retains logs and failed checks.
This engineering check does not establish coverage, safety or policy quality. On October 3, native training
completed two updates/32 transitions, then a separate continuation restored that exact checkpoint and
completed two more updates/32 transitions. Optimizer/normalizer restoration and unchanged source checkpoint
checks passed. This was an explicit continuation check, not the controlled-interruption experiment described
above; existing PPO playback and flight qualification remain separate.


## Shared ownership after the local structure review (2026-10-03)

Dashboard HTTP and the managed CLI both call `interface/flight_tasks.py` and `learning_tasks.py`.
Those managers persist requests/results and call `workstation_backend.py` for GPU dispatch. The
Dashboard-specific workstation module now only owns the CPU API service. `run_config.py` owns the
Scripted ranges/defaults; a form describes controls without becoming a dependency of configuration.
Active-job checks read request/job/progress state only. Charts and complete artifact history are read
through `learning_results.py` when a result view actually needs them. Job ownership, allowed history roots
and scheduler state remain in `learning_tasks.py`.

The launcher starts Isaac before importing `isaac_physx_bridge.build_environment_config()`. Ordinary
flights and PPO training use that same builder. The common adapter's `_IsaacFlightRun` owns capture,
display, named callbacks and cleanup for one flight;
`isaac_learning.FlightLearningHooks` supplies BC/DAgger callbacks in the existing pre-action/post-step
order. `autonomous/environment/flight_loop.py` owns common execution and the environment class owns task state.

`artifact_io.py` provides atomic JSON publication. Training rejects non-finite metadata; telemetry
retains null for unavailable measurements. Single-flight and merged-flight records use the same run
gate builder. CSV columns, output folders and retained history do not change in this reorganization.

## BC integration with current main

Teacher search and its independent qualification use the same selected runner; their case plans and seeds
remain separate. There is no alternate validation-runner branch. Collection validates its finished dataset
once before publishing a stage receipt. Training calls the shared `training_provenance` owner for model
metadata and its sidecar: identical metadata is reused when final publication is resumed; a conflicting
sidecar is rejected before replacing the model.

Coasting, propellant-saving deadbands and reserve handling remain in the shared Scripted controller and
inspection environment. Batched inputs use the existing per-row parameter adapter; completed rows retain
their event histories. BC does not define another copy of these mission rules.

## Recorded coverage and gate flow

Measured steps update original directional coverage, eight cumulative sample ledgers and the active fresh
visit. A new regional command creates new task/visit identities without clearing historical coverage.
The recorder passes steps and authoritative command history into `OnlineEpisodeMetrics`; the same
accumulator replays exported telemetry offline. `compute_gate_summary()` emits Common/Total/Regional
sections, while `_build_run_gate()` records whether the run is eligible for formal qualification.

`FlightTasks.get()` verifies run identities and exposes saved results to CLI and Dashboard. Chart buttons
select Total, eight-region history or one fresh visit; they never send control commands. The gate view
renders backend verdicts. Qualification reads the same task ledger/geometry and copies them into its
report bundle. Missing or interrupted visits stay visible rather than inheriting historical coverage.

## Optional regional module (2026-10-15)

`RegionalInspection` owns lazy eight-family geometry, the optional history ledger and planner activation.
Default Total uses the original directional planner and two-family survey. `inspection_task` and
`region_history` use the same validated control-boundary protocol in CLI, Dashboard and Isaac.
`flight_control.available_flight_commands` carries worker permissions to CLI requests, `FlightTasks.get`
and the native panel; current worker lists take precedence over the conservative headless fallback.
`record_inspection_artifacts` saves geometry on first activation and candidate evidence when available.
`RegionalEpisodeMetrics` owns fresh-visit evidence and the conditional regional gate; common/Total
formulas stay in `metrics.py`. See [controls, outputs and limitations](../SEGMENT_NBV.md).

Optional regional geometry remains lazy; Isaac scene loading passes its configured standoff radius.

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

