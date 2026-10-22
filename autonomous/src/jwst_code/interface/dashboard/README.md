# JWST Autonomous dashboard

Choose Image delivery A, B or both before starting; CLI uses `--group2-option A|B|both`
and the shared setting is `capture.option=optionA|optionB|both`. A is the default. Automatic and manual
captures use the same selection and create only the selected `group2/optionA` / `group2/optionB` roots.
A saves `frames.csv` plus camera `labels.csv`; B saves `pairs.csv` plus semantic GT (JWST/Solar).
With both, one capture supplies both image directories. Enabled U2 records belong only to A.
Managed manual photos use `step_<step>_<capture-id>/`. Older `flight_data.csv` archives remain readable;
their wide CSV descriptions below are legacy contracts, not files created in the new option roots.
See [the Group 2 contract](../group2/README.md) for portable exports and test-input separation.

**Local workspace audit references:** plain paths to `outputs/` or `group2_interface_revision/`
refer to records outside this package. Those records are not included in a `jwst_code` checkout;
the package documentation and source links remain clickable.

> Local reorganization, 2026-09-14: this directory is now `interface/dashboard`.
> Start the standalone API through `launchers/run_dashboard.py`; workstation shell
> commands retain their filenames. Earlier deployment evidence below predates this move.

Fresh Scripted Dashboard and standalone runs now share JWST / Group 1, 8,000 steps, one episode and
the registered control/scoring defaults. `apply_to_args()` resolves CLI-only flights too; direct control,
reward and typed edits use the same validation and linked braking as UI submissions. Both Bash wrappers
forward extra flight options. Headless forces display off; the workstation's measured-plan gate is
handled automatically by shared `gpu/` modules and the official checker. `JWST_GPU_PLAN` remains an
optional expert override. Submission errors retain Slurm stderr.
See [terminal options](../../HOW_TO_USE.md#41-terminal-parameter-options).

Ordinary Scripted/BC playback simulation and inference default to CPU through the shared native launcher.
Rendering still uses the allocated GPU; PPO playback and BC/PPO training keep CUDA. Each flight's
`metrics/manifest.json` records `runtime.simulation_device` and `runtime.policy_device`.

## BC workbench

New BC learning tasks use GPU batch flights for search, teacher verification, collection, DAgger and
final held-out validation, with CUDA training and AutoML enabled by default. The normal form exposes
batch environment capacity; parameter-proposal batching stays in advanced controls. Unsupported GPU
combinations fail in shared request validation. Ordinary playback settings do not change BC training.

History offers a recoverable-task filter and saved-progress details. Selecting a task calls
`/api/learning/recovery` to verify its actual saved epoch/cases; **Resume saved run** reuses that task's
settings and study. Polling reads metadata, not tensor payloads. **Stop** requests a checkpoint boundary;
forced termination can lose the partial epoch/case. Initialization drafts remain separate from history:
AutoML disables single-model initialization but does not disable recovery of an existing AutoML task.

The advanced CPU compatibility action uses `/api/learning/compatibility` to compare a frozen model in
its own task. Its results do not overwrite GPU qualification or change the default latest model.
**Region checks on CPU physics** posts `/api/learning/region-check` with `{inputs: {model}, purpose:
region_static | region_dynamic, settings}`; its two buttons lock like the CPU compatibility action (no Slurm, a
running flight or no selected model), whatever the model's capability states, which the receipt records
(`capabilities_at_check`, `prerequisites_not_passed`). `regionCheckTable()` draws the receipt from
`model_summaries[path].model_checks[purpose].receipt` or the check task's `region_check`. The final batch of a
training task also shows the model's capability tags (`capabilityTags()`, named by the overview's
`capability_labels`).

Scripted and BC use a common top resource-row layout, with separate policy settings. GPU slices default
to 4 (BC 6) and use the account/partition maximum; Live and headless submit the requested count using `--gres=shard:N` and nested
workers inherit the awarded allocation. The optional **GPU time limit** checkbox enables a manual
minute value. Unchecked Live WebRTC uses 60 minutes. New workstation batches first reuse matching fresh
resource evidence or run a bounded real-workload measurement, then submit with a checked plan and
measurement-derived time plus reserve. More slices do not imply linear speedup.

`request.json/time_budget` records the initial estimate (`learning_requests.estimate_learning_time()`: each
stage's planned launches, case steps and samples at measured rates, scaled by the median measured/planned ratio
of matching completed tasks, times `TIME_SAFETY_FACTOR` 1.5); `gpu/<stage>/worker_request.json` records the
actual stage request. A CPU coordinator prepares and submits each BC stage after predecessor artifacts
exist. Cases and candidates use real measured concurrency; variable-budget demonstrations retain their
individual step limits. `progress.json/stage_timings` records completed stages. Effective account limits
are checked before each submission and Slurm remains authoritative: `learning_tasks.check_learning_resources()`,
shared with the CLI dry-run, refuses a stage (with a manual limit or an existing allocation, the whole job) whose
estimated minutes exceed the batch partition's MaxTime (each automatic stage job is then sized from its measured
GPU plan). Uncertain submissions are not retried.
Standalone/historical requests retain their fallback budgets. Physics, model architecture and CSV columns stay unchanged.

The BC policy opens five step panels: Optimize parameters, Collect demonstrations, Train model, optional
DAgger and Validate flight, plus a sixth Live flight view that is not a pipeline step. `dashboard_static/bc_workbench.js` owns these forms and requests; its CSS is scoped
to BC. Shared flight forms, telemetry charts and WebRTC remain common to all policies.

`../learning_requests.py` validates common BC settings, pins inputs and calculates time budgets for both
Dashboard and CLI. `../learning_tasks.py` imports existing result directories, records owned Slurm
jobs and exposes measured progress/history/logs; its `learning_records()`, `learning_artifacts()` and
`latest_artifact()` give the Dashboard and the CLI the same timing history and the same **Use latest** order.
The overview publishes `settings`, `integer_ranges` (applied once to the sliders and fields by `applyRanges()`)
and `stage_inputs` (`inputs(stage)` sends only those kinds), plus the read-only `acceptance_limits`,
`capability_labels` and `command_family_labels` that the Stage 5 criteria, capability tags and Step 6 note
show; the form never sends the server-fixed patience,
collection rounds or startup trials. `launchers/run_bc_workflow.py` validates the allocation and calls the core workflow; the five numbered
stage implementations handle teacher search, collection, CUDA training, optional DAgger and paired assessment.
The learning routes use the same HTTP owner/origin/token protection as flight routes. Learning and live
flights share a launch lock. Independent steps can reuse previous artifacts; sequential runs stop on
failed qualification and retain earlier results. The DAgger view reads DAgger's effect from the Stage 5 comparison
that validated the refined model (the same pipeline task, or a Stage 5 task whose input model matches the refined
model's path or `policy.pt` hash): `daggerEffect()` pairs `reports.original_bc` and `reports.bc` with the teacher
case by case (time gaps from `dagger_comparison.before/after.time_comparison`, impulse gaps from
`task_completion.translation_impulse_ns`), and `daggerEffectRows()` builds the before / after table; its `groups`
lay out the gap charts' x axis in family bands. Round flights
inside DAgger use new seeds each round and only feed the folded per-round summary. The Live flight view (`LearningTasks.playback`) flies a
saved BC model or its teacher on a chosen seed through the existing FlightTasks streamed path and does not
certify the model by itself. Its card sits in the sidebar above Abort and Hover (`.bc-live-sidebar`, moved there by
`buildLiveFields`; app.js still owns the sidebar's run form, so the card stops its input events and re-applies its own
lock after `refreshControls`). Its six charts read the shared telemetry poll (`BCWorkbench.renderLiveTelemetry`).
- `renderLiveCoverage`: total coverage, with a Total / 8 regions switch. Each flight opens on Total. The 8 regions
  view opens once the flight records `*_sample_coverage`, or from takeoff when its config has
  `region_history_enabled` (it then waits for the first measurement); the rows carry no recording flag.
- `renderLiveInspection`: the latest inspection task. Each selected region's fresh `region_visit_coverage` runs
  from 0 % on the task clock; completion is marked and the legend gives each region's state. After Total NBV, a
  timeout or a Stop, every unfinished region takes that end reason, as the planner's `deactivate()` records it.
- The other charts: cumulative translation effort comes from the row store's `cumulative_translation_effort_ns`
  (summed in `Series.ingest` before thinning), and relative speed draws the flight's
  `mission.velocity_limit_mps` as a dashed line.

`region_history` records eight-region coverage for either policy through the existing `region_history_enabled`
setting: the box starts on (`bc_workbench.liveDefaults`) where the model's scene has component regions, as the CLI
default does (`learning_requests.live_flight_config`), and in flight the same box sends the `region_history` command while the server lists it, as the Scripted page's box does. Step 6 owns its region controls (`data-live-region` boxes, never the sidebar's `data-segment-region`):
the playback body carries `inspection_mode` and `segment_regions` only for a regional start, which
`learning_requests.live_flight_config` turns into a continuous Segment NBV flight at 95 % with region history.
In flight, **Start regional inspection** / **Switch to Total NBV** post `inspection_task` to
`/api/runs/<id>/control` and `#bc-live-region-status` shows the acknowledgement. A BC flight receives every
command its phase and scene allow, as the teacher does: `flight_control.available_flight_commands` (Dashboard,
CLI, Isaac panel and `run_autonomous --command` alike) removes only `p5_validate_flight.BC_ALWAYS_UNSUPPORTED`
(the timed close-up), and at launch `flight_control.require_bc_flight_settings` refuses only a timed close-up or
a component target other than 95 %. The Step 6 note shows the verification status of each
`command_family_labels` family (`maneuver_support.families`: passed, failed or not_checked) from the model's
capability records (Stage 5 `capabilities` in `training_report.json`, region checks in `model_info.json`
`validations`) through `p5_validate_flight.model_command_support`, cached by `learning_results.maneuver_support`,
and the server's `reason` only when those records could not be used; the status never disables a control.
Teacher and BC regional controls appear when the model's scene allows Segment NBV (`segment_available`).
Stage 5 shows Teacher and BC only; its per-seed curves come from `GET /api/learning/<id>/validation-traces`
(v2 adds viewpoint-goal curves and event marks from `telemetry.jsonl`), read on request and cached in memory.
Above 24 paired seeds the seed buttons become one family-grouped `#bc-seed-select`; the thin coverage lines show
the selected seed's family only. `foldedTable()` shows 12 rows of a longer table (candidate rankings, Step 1
time and impulse comparisons) behind a Show all link (`data-action="rows"`); the active-flight list of the monitor
scrolls in a 220 px box. Local Windows previews disable GPU submission.

Step 3 uses a read-only selected configuration table and fixed automatic candidates.
`training_summary()` reads saved search/model/flight receipts, including imported models,
without loading weights or choosing a second winner. Early stopping is internal at 15 epochs.

See [workbench usage](../../HOW_TO_USE.md#bc-dashboard-workbench) for inputs, controls and outputs.

## HTTP module organization

`dashboard_web.py` owns HTTP translation and the HTTP server lifecycle. `make_server()`
creates an unstarted loopback server with its own request token and image cache;
`run_server()` handles status polling, readiness, signals and shutdown. Both public
signatures are unchanged.

GET and POST share request validation and error handling, then dispatch separately.
The shared browser request helper refreshes its token and retries once only after the exact token-denial
403 response, which occurs before action dispatch. Other errors, including ambiguous network failures,
are not retried. This applies to both Scripted and BC without resetting form settings.
Image-pair manifests, pinned PNG bytes, artifact downloads and static files have their
own response methods. Flight creation/control remains in `FlightTasks`; the Web layer
does not duplicate simulation or policy logic. Existing routes, status codes, security
headers, the eight-pair cache, 64 KiB request-body limit and 64 KiB download chunks remain unchanged.

Startup is covered by the same cleanup block as serving: failed readiness writes or
partial signal registration close the HTTP server, signal polling to stop and restore
installed handlers. Ready-file removal still requires the matching service nonce.
Local verification is recorded in the cleanup results (`../../../outputs/dashboard_web_cleanup_2026-09-14/RESULTS.md`).

## Configuration module organization

`../run_config.py` keeps shared schema versions, defaults and numeric ranges together,
followed by its public entries: `defaults`, `validate_config`,
`mission_config` and `apply_to_args`. Their signatures and JSON field names are unchanged.

Validation reads in one direction: isolate/normalize input, merge allowed fields into
defaults, preserve reward compatibility, validate run/parameter sections, update linked
motion values, validate capture settings, then check paths. Input is deep-copied once;
merging reuses that owned copy instead of copying each leaf again. The caller's input,
other default configurations and the base core configuration remain independent.

Torque/braking field updates share `_apply_linked_motion_settings`; the actual formulas
remain in core `flight_math.py`. Default and supplied configurations still receive their
own required calculations. Existing v1/v2 bounds, minute-to-step conversion, explicit
five-weight reward behavior and optional PPO/Factory file checks are preserved.
The run-config remains authoritative over legacy run/capture arguments; explicit control/reward flags,
capture switches and final `--set` edits can override it. CLI-only runs now receive a complete validated
snapshot too. Actual native visualization flags decide viewport availability.
See configuration cleanup results (`../../../outputs/dashboard_config_cleanup_2026-09-14/RESULTS.md`).

## Flight management module organization

`../flight_tasks.py` reads in lifecycle order: contracts, `FlightTasks` initialization
and capabilities, task creation/control/polling, status/result readers and private helpers.
`../flight_control.py` owns command input, synchronous control-step checkpoints and signal cleanup.

Polling reconciles the Slurm job with durable worker status; archived seat runs need no broker call. It selects recent
task IDs directly instead of first loading public views, so it does not reread status or
load display-only manifests/stream files. A malformed display manifest no longer prevents
recording terminal worker state. Public `get()` retains its display-file validation behavior.
The single-task Slurm comparison reads three JSON files instead of seven.

`latest_pair()` checks the managed live cache first, then `_read_retained_pair()` selects
the newest retained episode/step belonging to the capture run. Current and legacy archive
layouts, download boundaries, telemetry byte cursors, uncertain-submission handling and
cooperative stop/partial-save behavior are preserved. Synchronous pause still services the
display without advancing control steps or changing a saved Hover position.
See flight management cleanup results (`../../../outputs/dashboard_flights_cleanup_2026-09-14/RESULTS.md`).

## Workstation module organization

`dashboard_workstation.py` owns CPU API startup, readiness, ownership checks and shutdown.
`../workstation_backend.py` owns GPU worker dispatch and stream-port leases, shared with CLI.

`ensure_session()` verifies API ownership, submits the CPU API and waits for readiness.
The shared backend's `submit_flight()` prepares one worker config and submits a GPU job for either
launch mode. Its `stream_worker()` owns Live connection metadata, port leases and the WebRTC
process. `../task_storage.py` supplies `default_output_root()` for the API and launcher.
PPO workers load the selected checkpoint from the caller's readable filesystem.

Stream workers retain their leases until exit and use the same durable stop file as
headless workers. Startup failures preserve saved row counts; handlers and leases are
released on failure as well as normal exit.
See workstation cleanup results (`../../../outputs/dashboard_workstation_cleanup_2026-09-14/RESULTS.md`).

## Dashboard behavior

Local implementation of the approved English V5 interface. The browser reads real
worker records; it does not generate demonstration telemetry or run physics itself.
Each flight owns one GPU Slurm job and one environment. Both launch modes invoke the same `autonomous.environment.flight_loop.run_inspection` through `interface.isaac.isaac_simulation_adapter`.

Section 03, **NBV & COVERAGE**, exposes Coverage angle (a half-angle of
20–60°, default 40°), Travel penalty (0–0.10, default 0.05) and Waypoint
tolerance (2–8°, default 5°). Help buttons explain the coverage estimate and
NBV score; the coverage estimate counts visible patches, including previously
covered ones. Travel penalty and waypoint tolerance guide Scripted navigation
and are disabled for PPO. Coverage angle sets the shared direction-coverage
model for planning and evaluation; it does not change the optical camera FOV.
All three values are saved in the run configuration. Older saved configurations
that omit them use the original defaults.

Deployed camera repair (2026-09-10): RT/PT use a separate camera
driven by the true PhysX body pose. Flight trails and pointing rays appear only
in WebRTC; sensor captures, photo panels and archives exclude them. The overview
holds its last frame during paired rendering. A warm-up message remains until
real renderer frames arrive, and stream disconnects have bounded retries.
The current interface starts one Group 1 or Simple worker per run. Combined-scene
submission has been removed. Historical comparison files remain readable one
scene at a time. Pause keeps Kit/WebRTC responsive with physical state frozen.
See workstation validation (`../../../outputs/dashboard_validation_2026-09-10/RESULTS.md`).

## Start the interface

First run [Select the source once](../../HOW_TO_USE.md#select-the-source-once) in this PowerShell window.
That block sets the workstation account and `$project`, defaulting to the shared package at
`/data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code`. CLI and Dashboard reuse that selection.
See [How to use](../../HOW_TO_USE.md#shared-source-and-personal-outputs) for pinned resources and personal
outputs. The command below derives the script from the selected source; it does not reset `$project`:

```powershell
$dashboard = "$project/sbatch/run_dashboard.sh"
$apiPort = ssh $ws "bash $dashboard"
$apiExit = $LASTEXITCODE
$apiPort = "$apiPort".Trim()
if ($apiExit -ne 0 -or $apiPort -notmatch '^\d+$') {
    throw "Dashboard API is not ready. Check the startup message before opening the tunnel."
}
ssh -N -o ExitOnForwardFailure=yes -L "8089:127.0.0.1:$apiPort" $ws
```

Open <http://localhost:8089/> and keep that PowerShell window open. The API command must succeed and
return a port before opening the tunnel. No local `.cmd` or `.ps1` is needed. If laptop port 8089 is
occupied, change only the local port in the tunnel command and browser URL. SSH uses the member's existing
authentication; the launcher does not store keys.

`run_dashboard.sh` locates the code from its own location, loads the existing
Isaac Lab Python environment, and starts or reuses one personal **CPU Slurm** API
job (1 CPU, 2 GB, default 8 hours). It waits for an HTTP identity check before
printing only the numeric port to stdout; progress and errors go to stderr.
Slurm job state, user, code root, source fingerprint and session ID must agree.
An already queued job is reused on retry; an ambiguous submission blocks a blind
resubmit. Editing code while an API is active requires stopping that API job and
restarting. The API and numerical/image outputs use the member's private
`/data/scratch/<username>/jwst_output`, with service state/logs in `service/api/`.
An existing `.service/session.json` keeps that legacy service directory in use.
Each connection to the managed API must belong to the same Linux UID, checked
against the loopback socket opened by the member's SSH forwarding process. The
real SSH-to-UID check passed through the member's PowerShell SSH tunnel on
2026-09-10.

Closing the browser/tunnel does not cancel flights. Repeating the startup block
reconnects to the same API while its job remains active. A new PowerShell window first needs the source
selection block again. The web Stop control stops
the flight cooperatively. To end the API itself, use `scancel <API_JOB_ID>` for the
API job printed by the launcher; this does not stop separate flight jobs. If the
API expires, starting it again reads retained run records. API startup does not
submit a simulation or generate photos.

The API and submitted flight/learning workers use the package root selected by
`run_dashboard.sh`. Starting the script above selects `$project` for the whole
Dashboard task chain. Group members and other teams can use the shared code and the
pinned resources with read/traverse permission; each account keeps its own
output root and API session. To test personal or unmerged branch changes, stop your existing API,
then choose the corresponding existing development clone in the common selection block and rerun
startup. No package source paths need to be rewritten. Output roots and pinned resources retain their settings.

Optional workstation-side settings: `JWST_OUTPUT_ROOT` (private outputs; the older `JWST_DASHBOARD_ROOT` override is also accepted),
`JWST_DASHBOARD_TIME` (CPU wall time), `JWST_DASHBOARD_WAIT_SECONDS` (default 300;
a timeout leaves the same queued job available for retry), `ISAACLAB_ROOT`, and
`JWST_DASHBOARD_PYTHON` (an existing Python with NumPy). Defaults need no extra
input. The script installs no environment or software.

### Direct Python / existing manual launchers

Use Python 3.11+ with NumPy. The API does not import Isaac, Torch or a PPO model.
It binds only to loopback; closing the browser or API does not cancel submitted jobs.
This advanced example runs directly in a workstation shell already inside the chosen package
directory. It uses that checkout; PowerShell's `$project` is not a variable in a separate Bash shell.

```bash
python -m launchers.run_dashboard --port 8088 --out-dir /data/scratch/$USER/jwst_output
```

On the laptop, forward the HTTP port using the workstation's existing SSH access:

```bash
ssh -N -L 8088:127.0.0.1:8088 your_username@jwst-ws
```

Open <http://127.0.0.1:8088>. HTTP uses the tunnel; the WebRTC signaling/media
connection goes directly to the workstation's Tailscale address. The manager
uses `JWST_STREAM_PUBLIC_IP` if set, otherwise reads `tailscale0`, matching the
launcher. Dashboard WebRTC workers select from the current workstation pool:
TCP 49100–49109 paired with UDP 47998–48007. Selection happens inside each GPU
job, with a Linux abstract-socket reservation held for that job's lifetime, so
API shutdown does not drop a running worker's reservation. Queued workers select
only when they start. The API reads the selected pair from `stream.json`; the
browser needs no port input. Existing TCP/UDP listeners are skipped. If the pool
is full, the worker reports failure before starting Isaac; retry after a stream
ends or disable WebRTC. Reservations coordinate this dashboard's workers; external
manual launchers do not share the lock protocol and can still race during
simultaneous startup. The HTTP tunnel alone does not forward WebRTC media.
Run one dashboard service and one active comparison per private output root.

On 2026-09-10, the authorized personal checkout at
`/home/hzhang/jwst_inspect/autonomous/src/jwst_code` was synchronized on
`interface`, based on `dd2db8c`, with backups and file checksums. The user
explicitly renamed the earlier `codex/web-runtime-smoke` branch to `interface`;
no commit, push or merge was performed.
Workstation CPU regression passed 110 tests. Real HTTP requests submitted both
scene jobs, persisted pause/resume requests, cancelled pending jobs, and recovered
their records after manager restart. Scheduler clamp warnings are retained and
displayed; cancellation before worker startup is labeled `cancelled`.

Separate headless Isaac/PhysX jobs completed 603 Simple steps (job 4459) and
601 Group 1 steps (job 4463), then stopped cooperatively and saved partial
statistics. Both had zero recorded keep-out, corridor, speed and angular-speed
violations in these short runs. The Simple pause/resume probe held its recorded
state for three seconds before stepping resumed. CSV/JSONL counts, six chart
fields and cumulative rewards agree. These are partial smoke tests, not benchmark
passes: neither reached a full coverage cycle, and no real PPO weights were used.

The earlier photo test was cancelled while pending because the rendering
allocation was unavailable. A later authorized run received eight user slices:
Group 1 WebRTC was visibly live, six charts updated and Stop saved 2,960 rows.
The ten-step capture test then produced ten 1920x1080 RT/PT pairs, displayed in
the browser. All ten uncached PhysX/time freeze checks passed; the first ten
states, actions and rewards matched the no-capture run exactly. Three capture
integration issues were corrected in `group2_capture.py`: resolution getter,
native viewport render product reuse and waiting for the asynchronous PNG writer.
The updated workstation test suite passed 148 tests. Its evidence is under
`/data/scratch/hzhang/web_render_gwQyTtua`. All twenty PNGs (7,830,648 bytes) were
removed after validation; metadata and numerical logs remain. All test jobs and
the temporary API/tunnel were stopped. This validates a bounded Scripted/truth
run, not dual streaming, uninterrupted overview during capture, full mission
quality, achieved PT sample count or a perception model.
The no-image runs used one available shard and sampled 2768 MiB peak process
memory each; this does not establish the allocation required for rendering and
does not change launcher defaults. Evidence is under
`/data/scratch/hzhang/web_smoke_XlBmbHMJ`; all test jobs are terminal.

On Windows the form, help, saved-result reader and downloads work, while Start
is disabled because Slurm is unavailable. A static/Sites copy cannot launch jobs.
The synchronized runtime includes Arthur's portable-cache/readiness fix. Do not
replace the complete personal runtime with the older GitTemu skeleton.

## Controls and capabilities

- Choose Group 1 or Simple. Both Live and headless runs use an independent GPU
  Slurm job under the current user. Live uses the interactive partition and the
  WebRTC launcher; headless uses the batch partition and `run_batch.sbatch`.
  The CPU API stores both modes under the same personal result root. The Live
  worker reserves its own host/ports and publishes them before the viewer connects.
  See [resource controls](../../HOW_TO_USE.md#webrtc-and-resource-controls).
- Scene selection configures the next run. **View results** only filters recorded
  results. Curves share episode-relative simulation time. “Latest common episode”
  aligns scene episode numbers; choose a specific episode to inspect history.
- Scripted exposes four gains, three commanded speeds and six score weights.
  Help buttons show the existing equations. Reset defaults resets the form,
  including the dashboard angular speed default of 10 degrees/s. Values are
  frozen while a run is active. Public speed limits are not instantaneous physical
  velocity clamps; actuator limits and the original controller math still apply.
- **Propulsion & motion** exposes independent Inspector thrust (3–12 N, default 8), torque
  (1.5–8 N·m, default 6), Speed limit (0.4–0.8 m/s, default 0.8) and Angular speed limit
  (5–10°/s). Selected limits feed the shared braking formulas; they do not describe nozzle hardware.
- **Scripted only** keeps Distance recovery, Speed response, Camera alignment and Turn braking
  with formulas and units. Inspector speed commands use 0.1 m/s increments: Approach/Abort start
  at 0.1 and Inspection at 0.4, all bounded by the selected Speed limit. Inspection defaults to 0.5.
  **Reward & scoring** retains its existing controls. Reset restores current scene defaults.
- PPO uses the existing compatible checkpoint + sibling `params/agent.yaml`
  loader. Weights in the dashboard rescore evaluation; they do not train PPO.
  A checkpoint still needs compatible saved physics and configuration. BC uses the implemented
  five-stage workbench and its selected teacher/model artifacts. Perception and strict R2P remain
  unavailable; the reserved R2P section displays no invented measurements.
- **Steps per episode** is the input, default 8,000 for Scripted; at 0.1 s per control step
  this is 13 minutes 20 seconds. BC teacher search defaults to 12,000 base steps and accepts 1,000-24,000.
  Integer counts from 1 to 864,000 are
  accepted, including short smoke tests. Time is derived for display; a count
  such as 6,001 is preserved exactly, with no conversion to whole minutes.
  The step limit now uses the configured step count directly, without the previous
  `max_episode_length - 1` early timeout. Slurm wall time is separate and includes
  startup, rendering and pauses; choosing 24 hours of simulation does not reserve
  24 hours of GPU time. Pause stops at a control-step boundary, retaining state;
  its WebRTC view can freeze. Resume continues, Stop writes partial statistics.
  Safety termination still ends the episode. A new episode uses the usual reset.
- Continuous inspection is the dashboard default. At 100% directional coverage,
  the environment records the completion event/reward and clears only cycle
  coverage/NBV survey state. Pose, velocities, step, episode and return continue.
  The original CLI benchmark default still ends on success. Continuous runs are
  labeled gate-inapplicable instead of being counted as benchmark successes.

### Historical simplified execution controls — 2026-09-10

The Execution section is removed. **Live WebRTC** is beside scene selection.
Turning it off disables and clears RT/PT capture because the current capture
backend requires the viewport. Turning it on again enables the capture checkbox
without automatically restarting capture. Numerical records remain independent.

New dashboard runs use the backend render stride of 4 and a 60-minute requested
runtime; neither is an editable page control. Slurm wall time is separate from
simulation step count and may stop either mode before all requested steps finish.
The existing manual launchers remain available. Explicit legacy render stride
and wall time are retained when loading a manual config. The old `parallel`
field is ignored in single-worker configs; new requests must select `simple`
or `group1`. Historical comparison results do not start additional workers.

New configs use `jwst-run-config-v3` and `episode_length_steps`. The Python loader
upgrades old v1 `duration_minutes` configs to v2 and rejects conflicting time/step values.
The browser also reads old saved results with their original duration. It does
not rewrite them. Initialization now retains the integer step limit instead of
reconstructing it from seconds, which could lose one step through floating-point
truncation. See verification (`../../../outputs/dashboard_steps_2026-09-10/RESULTS.md`).

### Historical linked propulsion and braking — 2026-09-10

Section **03 / Propulsion & Motion** has independent speed sliders: 0.50–1.00 m/s
and a fixed 5–20°/s. Changing thrust never moves the angular slider or changes its
range. Torque remains linked to thrust by the selected 0.10 m lever arm.

Two read-only rows have circled question buttons and English formula help:

- **Braking distance:** `m × v_limit² / (2 × F) + 0.10 m`, measured before desired
  standoff. New v3 settings store it in `scripted.braking_distance_m`; the existing
  approach ramp uses it. Dashboard default: 7.78 m at 12 kg, 0.8 m/s and 0.50 N.
- **Braking angle:** `I × omega_limit² / (2 × torque) + radians(2)`.
  Compute in radians, display degrees. Dashboard default: 15.96° at 0.8 kg·m², 10°/s
  and 0.050 N·m. The fixed 2° allowance covers 0.1 s at 20°/s; it does not change
  with the selected speed or configured latency. This is a
  slowdown region before the target attitude, not a maximum total turn angle.

Both help panels show a short yellow note: `Fixed allowance: 0.10 m.` and
`Fixed allowance: 2°.` The angular help explains rotational inertia using a
uniform 12 kg, 0.6 m cube: `I = m L² / 6 = 0.72 kg·m²`. The configured
0.8 kg·m² per axis is a simplified model value near this body-only estimate,
not a mass-distribution calculation including panels and equipment.

The revised Scripted controller converts its original quaternion alignment term
into a rate request `(kp/kd) × e_R`. It caps the norm at the selected angular
limit and tapers the allowed rate inside the braking angle:
`omega_allowed = omega_limit × sqrt(min(remaining_angle / braking_angle, 1))`.
The square root describes the internal stopping envelope; it does **not** change
the slider range. Unlike a linear angular taper, it leaves the original small
error PD response available for tracking a moving sightline. Acceleration is
`kd × (target_rate - actual_rate)`, then the existing per-axis torque clipping is
applied. Where the rate limits do not bind, this is the original `kp × e_R - kd × omega`.
All four gains remain adjustable. Physical velocity is never overwritten.

New dashboard defaults are **0.8 m/s** and **10°/s**. Approach/Inspection/Abort
commands remain 0.6/0.5/0.8 m/s, so all fit within the selected cap. The Python
dashboard defaults, Reset, saved new configuration and launched worker agree.
Existing explicitly saved settings and the original no-config manual defaults are
not rewritten. Before the fixed-2° allowance change, a bounded analytic CPU
comparison at 0.5 N / 0.05 N·m found that these
settings reduced 90°-turn overshoot from about 8.0° to 2.8° versus 1 m/s and
0.25 rad/s; both settled into a 2° band at about 13.2 s. A straight approach entered
and remained in the 1 m band at 39.1 s versus 54.6 s because the overly long
12.1 m slowdown region became 7.78 m. These are starting defaults, not a globally
optimal or GPU-validated choice. See `default_comparison.json` in the evidence.

`FreeFlyerConfig.angular_braking_angle_rad` shares the angular calculation between
backend and controller, using runtime inertia, torque, speed limit and a fixed 2°.
The web mirrors the dashboard mass/inertia and fixed allowances. Both stopping estimates
are ideal single-axis full-effort calculations used by gradual feedback control;
they do not guarantee no overshoot for every gain, state or moving target.

New v3 Scripted configurations retain `safety_speed_fraction=1.0`. Saved v1/v2
numeric settings remain readable, including their previous translation defaults;
saved results are not rewritten. **Every run using the revised Scripted source,
including manual launchers, now uses the angular limiter.** Reproducing an older
trajectory requires its earlier source snapshot as well as its configuration.
PPO actions, PhysX, launchers and capture are unchanged by this update.
See local verification (`../../../outputs/dashboard_angular_control_2026-09-10/RESULTS.md`).
The subsequent fixed-allowance change has separate
verification (`../../../outputs/dashboard_fixed_allowance_2026-09-10/RESULTS.md`);
the earlier analytic flight numbers do not validate its changed braking region.

### Historical attitude effort scoring — 2026-09-10

Section 06 contains **Attitude effort penalty**, default **0.50**, range **0–2.00**
in steps of 0.05, with the same formula help and Reset defaults behavior as the
other sliders. It subtracts `attitude_effort × sum(abs(torque_xyz)) × dt` from
each step's reward. Torque is in N·m and dt is the control interval in seconds;
the existing `attitude_effort_nms` telemetry supplies this quantity. Step score,
cumulative score and saved episode return automatically include the new term.

The translation weight remains 0.05 (range 0–0.20). Default per-axis thrust and
torque limits are 0.5 N and 0.05 N·m, so the 10× weight gives equal penalties for
equal fractions of their respective actuator limits. This is an initial scoring
scale, not a fuel conversion or an optimized policy weight. Changing actuator
limits later does not automatically retune these weights. Set the new slider to
0 to disable this penalty. Scripted control commands and loaded PPO weights do
not change; the dashboard does not retrain a checkpoint.

New runs use six-term scoring, including runs through the existing manual
launchers. Loading an older saved run configuration whose `reward` object lacks
`attitude_effort` assigns 0, preserving its five-term scoring. Historical results
are not rewritten. Compare scores using the weights saved in each manifest.
This addition has only been validated locally; see
verification (`../../../outputs/attitude_effort_2026-09-10/RESULTS.md`).

## Images and numerical data

Live workers support optional RT/PT capture. Readiness depends on delivered
overview frames, and a pair is published only after both PNGs decode at the requested
resolution. Warm-up, Pause and capture service Kit while the render guard prevents
extra physical motion. A renderer failure remains an error, not an empty successful
capture. These rendering safeguards are retained from the existing capture path.
The Slurm Live path has since passed native streaming, flight controls and RT/PT capture checks.
See the October 3 workstation results (`../../../outputs/u2_workstation_validation_2026-10-03/RESULTS.md`)
for the tested scope and retained output paths.

Group 1 capture defaults to the pinned Factory directory
`/data/groups/autonomous/runs/g3_runtime_20261003/group2/src/generation`, selected by
`interface/runtime_assets.json`. Known historical defaults migrate to this copy; explicit custom
paths remain hash checked. The renderer, label helper and schema are pinned together, and no Group 2
neural perception model is enabled. Current capture requires the Kit viewport, so enable WebRTC.
The adapter reuses the reviewed Factory renderer
configuration and render-product validation; it supplies guarded viewport
capture instead of the Factory's movie-capture backend. The random dataset
generator is not copied or executed. PhysX advances the true
trajectory; truth currently supplies decision state every control step. Images
are sampled at pre-action steps 0, N, 2N, … with matching RT/PT capture IDs.

Capture cadences are **1 / 10 / 50 / 100 steps** (0.1 / 1 / 5 / 10 simulated seconds).
The selected cadence archives every captured pair if Save is on. Each cadence
independently retains 1–5 episodes; defaults are 1 / 3 / 3 / 5 respectively. The
active episode counts. Only that cadence's oldest image episode is removed before
creating an excess new one. No numerical logs are removed by image rotation.
Capture on, Save off uses a bounded latest-pair cache; a normal shutdown removes
that cache. After shutdown, the page can display the run's last retained archived
pair if one exists. Images remain explicitly labeled as the latest capture, even
when the charts show an older episode. API responses pin both image byte strings
together so RT and PT cannot be mixed when disk files rotate.

```text
<output root>/
  scripted/<dashboard or cli>/<headless or webrtc>/<run-id>/
    comparison.json
    metrics/                      # one selected scene per run
      config.json, manifest.json, status.json, control.json
      telemetry.csv, telemetry.jsonl, episodes.csv, gate.json
      quantiles.sqlite
      capture_<id>/               # small frame/transition sidecars when a camera is used
    worker.log                    # Slurm worker output
  group2/                         # only selected option roots are created; A is default
    optionA/auto_capture/<run-id>/
      .live/                      # bounded current pair; cleared on shutdown
      episode_<key>/
        episode.json, frames.csv, labels.csv, calibration.json, manifest.json
        step_<number>/rgb_rt.png, rgb_pt.png, frame.json
    optionA/manual_capture/<run-id>/
      frames.csv, labels.csv, calibration.json, manifest.json, latest.json
      step_<step>_<capture-id>/rgb_rt.png, rgb_pt.png, metadata.json
    optionA/u2_handoff/{scripted,bc}/<run-id>/  # when enabled
    optionB/auto_capture/<run-id>/
      .live/
      episode_<key>/
        episode.json, pairs.csv, calibration.json, manifest.json
        step_<number>/rgb_rt.png, rgb_pt.png, frame.json, four GT files
    optionB/manual_capture/<run-id>/
      pairs.csv, calibration.json, manifest.json, latest.json
      step_<step>_<capture-id>/rgb_rt.png, rgb_pt.png, metadata.json, four GT files
```

Live, headless and managed CLI runs share `/data/scratch/<user>/jwst_output/` by default.
Flight records are grouped by policy, entry point and mode; BC learning and models use
`bc/learning/` and `bc/model/`. `JWST_OUTPUT_ROOT` changes the shared root; the older
`JWST_DASHBOARD_ROOT` and `JWST_CLI_ROOT` overrides remain accepted. Explicit manual-launcher
`RUN_OUTPUT_ROOT` or `OUT_DIR` values still choose that launcher's output location. Windows local
previews use the package's `output/` directory when no root is supplied. Off the workstation (no
`/data/scratch`), Linux uses the same `output/` directory unless `JWST_OUTPUT_ROOT` is set. Older result
directories remain readable in place.

The unified CLI uses these same task/history readers for telemetry, matching photo pairs, archives,
allowed result-file exports and learning logs. It also supports the Dashboard's BC artifact import
and model Live playback actions. See [CLI result commands](../../HOW_TO_USE.md#saved-history-results-and-model-playback)
for the corresponding options; use the same account and output root to select the same saved records.

Retention counts across runs in this output root, independently for each cadence.
Only automatic image episode directories are removed; manual photos are retained. One capture writer holds the
retention lock for a root. Historical seat paths and older `images/group1` or
`group1/group2_capture/` archives remain readable; new writers do not migrate or
prune those archives.

Every control step is appended to CSV and JSONL, with flush/fsync at least once per
second while stepping. Stop and episode completion flush immediately and produce
statistics. A kill or host failure can lose the unflushed tail; previously durable
rows remain usable. Full raw numerical data and SQLite quantile samples grow on
disk with run duration; there is no automatic numerical-log deletion. Aggregate
statistics keep constant per-episode RAM, and exact pointing p95 uses an on-disk
index. The browser retains at most 8,000 display rows per scene and decimates with
extrema; full data remains downloadable. Cumulative return is read from the worker,
never reconstructed from a sampled curve. Coverage stays 0–100%, starts a new
segment at cycle changes, and reports unique episode coverage and completed cycles.

Standalone CLI runs write the same worker files beneath
`<OUT_DIR>/<generated ID>/metrics/`; manager runs supply `--run-id` and use their fresh
scene directory directly. `--run-config` overrides overlapping CLI settings; both
launchers forward `RUN_CONFIG` and `RUN_ID`. The older `--group2-save-mode 0/1/2/3`
interface remains available with legacy `mode_N` buckets and now accepts 1–5
retained episodes. Dashboard cadence buckets are separate from those legacy modes.

For a ten-step photo smoke, use the CLI with `MAX_STEPS=10`, `EPISODES=1`,
`ABORT_EVERY=0`, `REQUIRE_GREEN=0`, `GROUP2_CAPTURE_EVERY=1`,
`GROUP2_SAVE_MODE=1`, `GROUP2_KEEP_EPISODES=1`, a fresh `GROUP2_STORAGE_ROOT`,
and **empty `RUN_CONFIG`**. A dashboard configuration overrides `MAX_STEPS` with
its simulation duration; do not accidentally combine it with this bounded test.

Refresh/restart the API with the same output root to recover saved comparisons.
Only recorded jobs are polled through `sacct`. Pause/resume/stop operate on those
jobs alone. A failed or timed-out submission records the error and comparison ID;
an unknown submission remains blocked from automatic retry until its Slurm outcome
is reconciled by an operator. Pending cancellation uses `scancel --state=PENDING`;
running workers receive the durable cooperative stop request. No automatic hard
kill is used. Slurm's pre-timeout USR1 request allows a final save when the worker
can reach its next control boundary.

## Files and validation

`dashboard_web.py` serves HTTP and complete image pairs. `../run_config.py`
validates configuration and translates startup arguments. `../flight_tasks.py`
owns flight records and cooperative Pause/Resume/Stop. `dashboard_workstation.py`
owns the CPU API lifecycle. `../workstation_backend.py` owns GPU job submission, stream ports and worker startup.
`dashboard_static/` holds the page, parameter controls, charts and WebRTC client.
There is no Node build step. See [vendor provenance](dashboard_static/vendor/README.md)
and the [package structure and runtime overview](../../README.md).

Run CPU checks from `jwst_code`:

```bash
python -m pytest -q -p no:cacheprovider
node tests/interface/dashboard/dashboard_static/test_telemetry.mjs
bash -n sbatch/run_batch.sbatch
bash -n sbatch/run_webrtc.sh
```

Single-scene execution, prior pause/resume, current Stop/CSV, real paired capture
and Group 1 WebRTC have workstation evidence above. Dual-scene resource/stream
behavior, uninterrupted overview during capture and full coverage cycles remain
separate checks. Local doubles and source tests do not establish these results.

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

All four workbench stages show their settings directly. There is no Advanced settings section and the
training result table is read-only; both searches use automatic registered choices. Run scene defaults to **JWST · Group 1**. The single
**Parameter sets to test** control spans **1-500**, default **200**. A single set measures starting values and
independently validates them; it cannot establish an improvement over other combinations. Larger
budgets compare additional proposals. Initial exploration is derived within the total budget by
`min(total, max(2, min(16, ceil(total / 3))))`; there is no manual exploration editor.

Every set flies each selected scenario as a separate episode; three selected scenarios and 500 sets
therefore mean 1,500 search episodes, with additional qualification flights. Inspection has no commands;
Hover / Abort flies an early Continue, then an Abort from a settled Hover; Viewpoints flies 3-4 goals and a
final Hover. Commands wait for completion and phase eligibility; every trial reuses the same frozen cases.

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

For episode budget N, each parameter set flies one episode per selected family:

| Family | Planned commands | Timing metric |
| --- | --- | --- |
| Inspection | No commands | First time unique coverage exceeds 95% |
| Hover / Abort | A Hover continued 5-30 steps later, then an Abort from a settled Hover and Return after a 100-300-step outer-orbit stay | Mean of the coverage, Hover-to-stable-hold and Abort-to-Return ratios |
| Viewpoints | 3-4 goals from the JWST viewpoint table (near arcs, at most one far), a final Hover, then back to Total | Summed time to complete the goals; no coverage requirement |

Trigger steps count the base budget N, which pauses during Hover and Abort cycles; viewpoint goals run on it.
An unavailable command waits for its legal phase and prior completion event. Plans record both planned and actual trigger steps.
Hover uses physical tolerances plus a continuous 5 s hold, rather than a fixed-duration completion assumption.
Abort and Return use existing phase completion conditions. The episode budget remains a hard timeout;
unexecuted or incomplete requests fail qualification. Demonstration collection retains varied seeded timings.

First qualify safety, distance/pointing accuracy (standoff MAE <= 1 m, pointing p95 <= 2.5 deg), coverage
(except in pure viewpoint cases) and all requested maneuvers and viewpoint goals in every case.
Teacher speeds stay below the sampled speed limit (inspection at most 80%, approach and abort at most
90%), and every teacher flight's measured peak speed and angular rate stay under 95% of their limits.
Coverage below target indicates an incomplete task within the budget and is shown separately from quality.
The first parameter set freezes the measured baseline. Missing or unqualified baseline timings stop the
study without exporting a teacher; increasing the budget alone does not waive safety or accuracy requirements.

For each identical scenario name/seed, T = candidate time / baseline time (the family's time metrics) and
I = candidate / baseline estimated impulse up to task completion, the later of reaching coverage (where
required) and the last scheduled maneuver or viewpoint goal completing. Impulse = translation impulse + attitude impulse / lever arm (Group 1: 0.89 m,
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

The circled ? beside Mission scenarios explains the three families. Inspection has no commands. In Step 1 every
Hover / Abort case flies one fixed shape at random base-clock times: a Hover with an early Continue, then an Abort
from a settled Hover with a 100-300-step outer-orbit stay before Return. Held-out and later cases fly 1-2 Hover
and 1-2 Abort requests in random order and at random times, one of them varied: a Continue before the brake has
settled, an Abort during or after a Hover, or an outer-orbit stay before Return. Viewpoints flies consecutive
goals, each reached after 2 s within 1 m with the camera aligned, and a goal not reached within 120 s ends the
case.
Continue requires a continuous stable hold (default 5 s); Return follows completed retreat. Requests wait for
legal phases and required prior completion. A request replaced by a planned later command counts as
user-interrupted, not as a failure. All parameter sets reuse the same cases; selecting all three means three
flights per set.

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


## Demonstration collection

Step 2 exposes Teacher source and one collection setting: **Demonstration episodes**, in steps of the family
weight sum (Viewpoints count twice: 4 for all three families), at least three seed episodes and at most 256;
the default 192 is 48 Inspection / 48 Hover / Abort / 96 Viewpoints, 24 of them mixed (every fourth viewpoint
case). It inherits the selected teacher's actual parameters and baseline step budget N. Only families present
in both that teacher's search and held-out validation are used.

| Collection family | Seeded episode plan |
| --- | --- |
| Inspection | No commands; retain the baseline N steps. |
| Hover / Abort | 1-2 Hover and 1-2 Abort cycles in random order; one special per case in turn: early Continue, Abort during the Hover, Abort after the stable hold, outer-orbit stay before Return. |
| Viewpoints | Mixed cases first (1-2 near goals inside Total inspection), then pure cases of 3-6 goals with an optional final Hover. |

Saved seeds choose the cycles, goals and spaced trigger positions within the base budget. The collection uses
**N + actual steps spent in complete maneuver cycles**, with the same scheduler as stages 1, 4 and 5; viewpoint
goals run on the base clock. Cycle timeouts, a 120 s goal timeout or the total cap min(3*N, 864,000) reject the
attempt. About half of each family's cases, mixed and pure viewpoint cases alike, carry recovery perturbations.

**Demonstration admission is separate from full task qualification.** Low coverage alone is retained,
including safe Inspection flights. Safety violations, distance/pointing failures, unstable Hover outside
planned interrupts, failed or unfinished requests, excessive Abort response time and interrupted runs are
excluded; a request replaced by a planned interrupt counts as finished. Stages 1 and 5 still require their
fixed coverage threshold.

Only missing family quotas (including the mixed viewpoint quota) are retried, for at most three rounds
internally. Earlier excluded shards and reasons remain saved. Native/recording/hash/shape failures stop the job
rather than triggering random replacement flights. Collection stores the 44 policy inputs of each control step
(state, phase, planner and viewpoint guidance) and a per-row pole-cap flag; Step 3 derives the model's 61-value
feature frame from them. The page shows saved counts, family quotas, current episode/step/phase and exclusions.

Manifests use **jwst-bc-demonstrations-v3** with `input_schema` `jwst-bc-policy-inputs-v2`,
`admission_policy: safe_demonstrations`, separate strict `assessment.feasible` and `assessment.demonstration`,
per-episode plans/budgets and rejection reasons. Older datasets remain readable: v1/v2 stored frames are sliced
to the policy inputs, and 38-input rows load as Total rows. The MLP reads the 61-value frame through a force
head and a torque head; 53-value two-head checkpoints still load and earlier ones are refused.

The validation panel uses the overview's `assessment_plans` (`learning_results.artifact_episode_plans()`, from
the model's pinned teacher lineage) and each teacher summary's `assessment_plan`, both
`learning_episode_plan(families, "validate")`, for the actual worker scenario allocation.
`comparison_maneuver_outcomes()` enriches only in-memory display copies through the core `maneuver_outcomes()`
evaluator. The shared frontend shows five fixed rows (safety, coverage, standoff, pointing, translation impulse),
plus Hover / Continue and Abort / Return when Hover or Abort was scheduled, Viewpoint goals when goals were
scheduled and User-interrupted requests when any occurred, and collapsed timing details; it sums recorded
resultant impulse and keeps legacy missing records explicit. No weights are loaded for these additional summaries.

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

## BC Dashboard presentation

Step 1 shows one chip per server family (`scenario_families`) with a short hint; a family the scene cannot fly
is disabled. The pipeline line shows each stage's allocation per family, for example "Inspection 48 · Hover /
Abort 48 · Viewpoints 96 (24 mixed)", the teacher validation and, from Step 1, the search flights (sets x
families). Collect demonstrations shows a dynamic scenario/episode table from the selected teacher's tested and
validated families, split as collection splits them. Without a teacher, the table previews the current Step 1
selection. The circled help of Mission scenarios, Demonstration scenarios and Search performance explains the
three families, goal arrival and interrupts. Validate's circled help explains paired candidate batches and the
separate final test.

These are presentation changes. The API adds `collection_families` to its summary from frozen teacher
metadata; no flight, collection, scoring, training, recording or output-path rules change. Scripted gain
units remain s^-1 / s^-2, as confirmed against the existing controller equations.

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
- CLI flags, output folders, raw CSV schemas and native Slurm/PhysX execution routes are unchanged.
  Source fingerprints change after this refactor; in-progress studies keep their existing identity guard.



## Shared services

`../flight_tasks.py`, `../learning_tasks.py` and `../workstation_backend.py` serve both browser and
terminal callers. `dashboard_workstation.py` only owns CPU API service startup/reuse/shutdown.
Scripted defaults/ranges live in `../run_config.py`; policy forms consume that shared schema.
The CLI supports the same run settings through named flags or `--set`, and BC settings through
named flags or `--learning-set`. Existing history and output paths remain unchanged.
