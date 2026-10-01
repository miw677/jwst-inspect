# JWST Autonomous dashboard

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

## BC workbench

Scripted and BC use a common top resource-row layout, with separate policy settings. GPU slices default
to 4 and use the account/partition maximum; Live and headless submit the requested count using `--gres=shard:N` and nested
workers inherit the awarded allocation. The optional **GPU time limit** checkbox enables a manual
minute value. Unchecked Live WebRTC uses 60 minutes. New workstation batches first reuse matching fresh
resource evidence or run a bounded real-workload measurement, then submit with a checked plan and
measurement-derived time plus reserve. More slices do not imply linear speedup.

`request.json/time_budget` records the initial estimate; `gpu/<stage>/worker_request.json` records the
actual stage request. A CPU coordinator prepares and submits each BC stage after predecessor artifacts
exist. Cases and candidates use real measured concurrency; variable-budget demonstrations retain their
individual step limits. `progress.json/stage_timings` records completed stages. Effective account limits
are checked before each submission and Slurm remains authoritative. Uncertain submissions are not retried.
Standalone/historical requests retain their fallback budgets. Physics, model architecture and CSV columns stay unchanged.

The BC policy opens four independent panels: Optimize parameters, Collect demonstrations, Train model
and Validate flight. `dashboard_static/bc_workbench.js` owns these forms and requests; its CSS is scoped
to BC. Shared flight forms, telemetry charts and WebRTC remain common to all policies.

`dashboard_learning.py` validates/pins inputs, imports existing result directories, records owned Slurm
jobs and exposes measured progress/history/logs. `launchers/run_bc_workflow.py` validates the allocation and calls the core workflow; the four numbered
stage implementations handle teacher search, collection, CUDA training and paired assessment.
The learning routes use the same HTTP owner/origin/token protection as flight routes. Learning and live
flights share a launch lock. Independent steps can reuse previous artifacts; sequential runs stop on
failed qualification and retain earlier results. `Open BC live flight` uses the existing FlightTasks
streamed path and does not certify the model by itself. Local Windows previews disable GPU submission.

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
Local verification is recorded in [the cleanup results](../../../outputs/dashboard_web_cleanup_2026-09-14/RESULTS.md).

## Configuration module organization

`dashboard_config.py` keeps schema versions, UI defaults and numeric ranges together,
followed by its five public entries: `defaults`, `validate_config`, `load_config`,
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
See [configuration cleanup results](../../../outputs/dashboard_config_cleanup_2026-09-14/RESULTS.md).

## Flight management module organization

`dashboard_flights.py` reads in lifecycle order: contracts, `FlightTasks` initialization
and capabilities, task creation/control/polling, status/result readers and private helpers.
`FlightControl` follows with command input, synchronous control-step checkpoints and signal cleanup.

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
See [flight management cleanup results](../../../outputs/dashboard_flights_cleanup_2026-09-14/RESULTS.md).

## Workstation module organization

`dashboard_workstation.py` now reads from CPU API lifecycle to flight backend lifecycle,
stream ownership, private helpers and the shell dispatcher at the end. The default
`run_command` transport is defined first because API defaults refer to it. Functions
have purpose statements and follow the existing 120-column layout convention.

`ensure_session()` verifies API ownership, submits the CPU API and waits for readiness.
`submit_flight()` prepares one worker config and submits a GPU job for either launch
mode. `stream_worker()` owns Live connection metadata, port leases and the WebRTC
process. `default_output_root()` supplies the same root for the API and launcher.
PPO workers load the selected checkpoint from the caller's readable filesystem.

Stream workers retain their leases until exit and use the same durable stop file as
headless workers. Startup failures preserve saved row counts; handlers and leases are
released on failure as well as normal exit.
See [workstation cleanup results](../../../outputs/dashboard_workstation_cleanup_2026-09-14/RESULTS.md).

## Dashboard behavior

Local implementation of the approved English V5 interface. The browser reads real
worker records; it does not generate demonstration telemetry or run physics itself.
Each flight owns one GPU Slurm job and one environment. Both launch modes invoke the same `autonomous.environment.inspection_environment.run_inspection` through `interface.isaac.isaac_simulation_adapter`.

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
See [workstation validation](../../../outputs/dashboard_validation_2026-09-10/RESULTS.md).

## Start the interface

The simplified launcher was verified on the personal workstation checkout on
2026-09-10, including the camera and pause repairs. Once the desired
version is present in each member's personal checkout, use these three lines in
PowerShell (replace only the workstation username):

```powershell
$ws = "your_username@jwst-ws"
$apiPort = ssh $ws "bash ~/jwst_inspect/autonomous/src/jwst_code/sbatch/run_dashboard.sh"
ssh -N -L "8089:127.0.0.1:$apiPort" $ws
```

Open <http://localhost:8089/> and keep that PowerShell window open. Wait for the
second command to succeed and return a port before running the third. No local
`.cmd` or `.ps1` is needed. If laptop port 8089 is occupied, change only the first
port in the third command and the browser URL. SSH uses the member's existing
authentication; the launcher does not store keys.

`run_dashboard.sh` locates the code from its own location, loads the existing
Isaac Lab Python environment, and starts or reuses one personal **CPU Slurm** API
job (1 CPU, 2 GB, default 8 hours). It waits for an HTTP identity check before
printing only the numeric port to stdout; progress and errors go to stderr.
Slurm job state, user, code root, source fingerprint and session ID must agree.
An already queued job is reused on retry; an ambiguous submission blocks a blind
resubmit. Editing code while an API is active requires stopping that API job and
restarting. The API and numerical/image outputs use the member's private
`/data/scratch/<username>/jwst_dashboard`, with service state/logs in `.service/`.
Each connection to the managed API must belong to the same Linux UID, checked
against the loopback socket opened by the member's SSH forwarding process. The
real SSH-to-UID check passed through the member's PowerShell SSH tunnel on
2026-09-10.

Closing the browser/tunnel does not cancel flights. Repeating the first two lines
reconnects to the same API while its job remains active. The web Stop control stops
the flight cooperatively. To end the API itself, use `scancel <API_JOB_ID>` for the
API job printed by the launcher; this does not stop separate flight jobs. If the
API expires, starting it again reads retained run records. API startup does not
submit a simulation or generate photos.

Merge does not move a personal checkout. The current student guide requires
running from the member's own clone; publication creates a separate shared,
read-only generation. If the package stays at `autonomous/src/jwst_code`, the
command above stays the same after members update their checkout. If a migration
changes that layout, change the script path in the second line. Discovery inside
the launcher remains relative to the script. The inspected old GitLab personal
clone contains the full runtime; the GitTemu Group 3 published generation still
lacks it. This change performs no migration or Git operation.

Optional workstation-side settings: `JWST_DASHBOARD_ROOT` (private outputs),
`JWST_DASHBOARD_TIME` (CPU wall time), `JWST_DASHBOARD_WAIT_SECONDS` (default 300;
a timeout leaves the same queued job available for retry), `ISAACLAB_ROOT`, and
`JWST_DASHBOARD_PYTHON` (an existing Python with NumPy). Defaults need no extra
input. The script installs no environment or software.

### Direct Python / existing manual launchers

Use Python 3.11+ with NumPy. The API does not import Isaac, Torch or a PPO model.
It binds only to loopback; closing the browser or API does not cancel submitted jobs.

```bash
cd /path/to/jwst_code
python -m launchers.run_dashboard --port 8088 --out-dir /data/scratch/$USER/jwst_dashboard
```

On the laptop, forward the HTTP port using the workstation's existing SSH access:

```bash
ssh -N -L 8088:127.0.0.1:8088 hzhang@jwst-ws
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
- Section 03 exposes thrust (0.50–1.00 N, default 0.50), linked torque
  (`thrust × 0.10 m`, 0.050–0.100 N·m per axis), speed limit (0.50–1.00 m/s),
  and angular speed limit. Its range starts at 5°/s and ends at
  `min(20, 15 × sqrt(thrust / 0.5))` °/s, rounded down to the slider's 0.1°/s
  step. Reducing thrust clamps an out-of-range angular selection. This modest
  tuning envelope scales with the square root of available torque for fixed
  inertia/stopping angle; it is not a NASA hardware limit or a proven safe bound.
- Section 04 keeps **Distance recovery**, **Speed response**, **Camera alignment**
  and **Turn braking**, with short formulas, examples and `/s` or `/s²` units.
  Section 05 contains the three speed commands, each 0.50–1.00 m/s with no help
  buttons. Section 06 contains reward/scoring. Reset restores all linked values.
- PPO uses the existing compatible checkpoint + sibling `params/agent.yaml`
  loader. Weights in the dashboard rescore evaluation; they do not train PPO.
  Christian's real checkpoint has not been validated by this change. BC is visibly
  disabled until its controller/model arrives. Perception and strict R2P remain
  unavailable; the reserved R2P section displays no invented measurements.
- **Steps per episode** is the input, default 6,000; at 0.1 s per control step
  the page shows 10 simulated minutes. Integer counts from 1 to 864,000 are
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

### Simplified execution controls — local addition, 2026-09-10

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
truncation. See [verification](../../../outputs/dashboard_steps_2026-09-10/RESULTS.md).

### Linked propulsion and braking — local addition, 2026-09-10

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
See [local verification](../../../outputs/dashboard_angular_control_2026-09-10/RESULTS.md).
The subsequent fixed-allowance change has separate
[verification](../../../outputs/dashboard_fixed_allowance_2026-09-10/RESULTS.md);
the earlier analytic flight numbers do not validate its changed braking region.

### Attitude effort scoring — local addition, 2026-09-10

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
[verification](../../../outputs/attitude_effort_2026-09-10/RESULTS.md).

## Images and numerical data

Live workers support optional RT/PT capture. Readiness depends on delivered
overview frames, and a pair is published only after both PNGs decode at the requested
resolution. Warm-up, Pause and capture service Kit while the render guard prevents
extra physical motion. A renderer failure remains an error, not an empty successful
capture. These rendering safeguards are retained from the existing capture path.
The September 17 Slurm migration has local regression coverage; a native flight
through the new Live launch path still needs workstation validation.

For Group 1 capture, set the readable external Factory directory, normally
`/data/groups/benchmark/synthetic_data_factory`. Current capture requires the Kit
viewport, so enable WebRTC. The adapter reuses the reviewed Factory renderer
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
<dashboard output>/
  <comparison UUID>/comparison.json
  <comparison UUID>/metrics/       # one selected scene per run
    config.json, manifest.json, status.json, control.json
    telemetry.csv, telemetry.jsonl, episodes.csv, gate.json
    quantiles.sqlite
    group2_capture_<id>/          # small frame/transition sidecars when enabled
  <comparison UUID>/worker.log  # Slurm worker output
  <comparison UUID>/group2_capture/
    .live/                       # bounded current pair; cleared on shutdown
    episode_<key>/
      episode.json               # cadence, retention count and episode identity
      flight_data.csv
      step_<number>/
        rgb_rt.png, rgb_pt.png, frame.json
```

Live and headless runs both use
`/data/scratch/<user>/jwst_dashboard/<run-id>/` by default. `JWST_DASHBOARD_ROOT`
changes the shared root. Manual launchers use this default too; explicit
`RUN_OUTPUT_ROOT` or `OUT_DIR` still overrides their output location. Windows local
previews use the package's `output/` directory when no root is supplied.

Retention counts across runs in this output root, independently for each cadence.
Only old image episode directories are removed. One capture writer holds the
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

`dashboard_web.py` serves HTTP and complete image pairs. `dashboard_config.py`
validates configuration and translates startup arguments. `dashboard_flights.py`
owns flight records and cooperative Pause/Resume/Stop. `dashboard_workstation.py`
owns API lifecycle, GPU job submission, stream ports and worker startup.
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

For episode budget N, each parameter set flies one episode per selected family:

| Family | Planned commands | Timing metric |
| --- | --- | --- |
| Inspection | No inserted maneuver | First time unique coverage exceeds 95% |
| Hover / Continue | Hover at 0.5N; Continue after completion and sustained stable hold | Hover start to confirmed stable hold |
| Abort / Return | Abort at 0.5N; Return after completed retreat | Abort start to completed Return |
| Combined | Hover at 0.3N, then Continue; Abort at 0.7N, then Return | Mean of the three matched metric ratios |

Steps are absolute whole-episode control steps, including Approach and maneuvers. An unavailable command
waits for its legal phase and prior completion event. Plans record both planned and actual trigger steps.
Hover uses physical tolerances plus a continuous 5 s hold, rather than a fixed-duration completion assumption.
Abort and Return use existing phase completion conditions. The episode budget remains a hard timeout;
unexecuted or incomplete requests fail qualification. Demonstration collection retains varied seeded timings.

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
Hover at 0.3N and Abort at 0.7N after inspection has resumed, where N is the whole episode budget.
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

Cycle starts wait for a random 30-90 seconds of eligible INSPECT steps and the previous complete
resume event. Temporary HOLD phases do not erase accumulated INSPECT dwell. Continue requires
the existing positional/speed conditions and continuous stable hold (default five seconds); Return
requires retreat completion. The shared environment owns every physical transition. Saved seeds,
commands and per-episode budgets reproduce the plan. Counts can reduce to fit the hard cap.

Complete-cycle durations come from the final teacher's qualified native validation receipts or
contiguous telemetry. Hover timing includes Continue and resumed inspection; Abort timing includes
Return and resumed inspection. Missing timings trigger separate calibration flights on new seeds
before collection. Calibration failures stop collection; durations are never invented.

Each maneuver episode uses **N + sum of measured cycle steps + 30% maneuver reserve**, with reserve
and total rounded up to 1,000 steps. For N = 12,000 and one measured 2,000-step Abort/Return cycle,
the budget is 15,000 steps (12,000 + 2,000 + 1,000 rounded reserve). The hard cap is min(3*N, 864,000).
Identical budgets share one native batch; each shard may have a different number of rows. Before
starting another cycle, the scheduler checks remaining time against its measured cost plus reserve.
It may cancel unstarted remaining cycles, but never cancel an already issued maneuver. The requested
family must still contain at least one completed cycle of each required type to enter training.

**Demonstration admission is separate from full task qualification.** Low coverage alone is retained,
including safe Inspection flights. Safety violations, distance/pointing failures, unstable Hover,
failed/incomplete issued cycles, excessive Abort response time and interrupted runs are excluded.
Ordinary braking or low speed alone is not a rejection. The original coverage/flight assessment is
saved alongside this admission decision; Stage 1/4 still require their fixed coverage threshold.
More time helps preserve inspection opportunities but does not guarantee high coverage or BC success.

Only missing family quotas are retried, for at most three rounds internally. Earlier excluded shards
and reasons remain saved. Native/recording/hash/shape failures stop the job rather than triggering
random replacement flights. Collection records four causal frames internally; Step 3 can still search
history lengths by rebuilding windows. Old manual collection-round/history preferences are ignored.
The page shows saved counts, family quotas, current episode/step/phase, automatic budget and exclusions.

New manifests use **jwst-bc-demonstrations-v2**, `admission_policy: safe_demonstrations`, separate strict
`assessment.feasible` and `assessment.demonstration`, per-episode plans/budgets and rejection reasons.
Historical v1 datasets remain readable. Physics/action contracts omit episode duration, so unequal
shard lengths are compatible. Pre-action recording, seed-separated splits, phase-balanced training,
MLP architecture, shared 18-D state/6-D action, CSV schemas and camera/runtime lifecycle remain intact.

The validation panel uses `assessment_allocations()` / `model_assessment_plan()` for the actual
worker scenario allocation and pinned lineage. `comparison_maneuver_outcomes()` enriches only
in-memory display copies through the core `maneuver_outcomes()` evaluator. The shared frontend
shows seven primary rows and collapsed timing details; it sums recorded resultant impulse and
keeps legacy missing records explicit. No weights are loaded for these additional summaries.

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

