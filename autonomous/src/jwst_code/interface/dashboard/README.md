# JWST Autonomous dashboard

> Local reorganization, 2026-09-14: this directory is now `interface/dashboard`.
> Start the standalone API through `launchers/run_dashboard.py`; workstation shell
> commands retain their filenames. Earlier deployment evidence below predates this move.

## HTTP module organization

`dashboard_web.py` owns HTTP translation and the HTTP server lifecycle. `make_server()`
creates an unstarted loopback server with its own request token and image cache;
`run_server()` handles status polling, readiness, signals and shutdown. Both public
signatures are unchanged.

GET and POST share request validation and error handling, then dispatch separately.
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
The run-config remains authoritative over overlapping launcher arguments.
See [configuration cleanup results](../../../outputs/dashboard_config_cleanup_2026-09-14/RESULTS.md).

## Flight management module organization

`dashboard_flights.py` reads in lifecycle order: contracts, `FlightTasks` initialization
and capabilities, task creation/control/polling, status/result readers and private helpers.
`FlightControl` follows with command input, synchronous/generator checkpoints and signal cleanup.
All 26 functions have purpose statements; the public signatures remain unchanged.

Polling delegates seat and Slurm reconciliation to separate methods. It selects recent
task IDs directly instead of first loading public views, so it does not reread status or
load display-only manifests/stream files. A malformed display manifest no longer prevents
recording terminal worker state. Public `get()` retains its display-file validation behavior.
The single-task Slurm comparison reads three JSON files instead of seven.

`latest_pair()` checks the managed live cache first, then `_read_retained_pair()` selects
the newest retained episode/step belonging to the capture run. Current and legacy archive
layouts, download boundaries, telemetry byte cursors, uncertain-submission handling and
cooperative stop/partial-save behavior are preserved. Synchronous pause still services the
display; resident pause still yields to Kit without recursive application updates.
See [flight management cleanup results](../../../outputs/dashboard_flights_cleanup_2026-09-14/RESULTS.md).

## Workstation module organization

`dashboard_workstation.py` now reads from CPU API lifecycle to flight backend lifecycle,
stream ownership, private helpers and the shell dispatcher at the end. The default
`run_command` transport is defined first because API defaults refer to it. All 36
functions have purpose statements, with the existing 120-column layout convention.

`ensure_session()` keeps reuse/identity decisions together and delegates submission and
readiness waiting. `start_seat()` keeps checkout, dispatch and failure release together;
`_prepare_seat_files()` owns configuration, optional PPO checkpoint copying and startup
metadata. Both flight backends share `_worker_config`; checked command execution uses
one transport contract. Service JSON and recorder JSON retain their distinct formats
and temporary-file creation rules.

The shell path and all existing flags remain unchanged. Stream workers retain their
leases until exit and use cooperative stop files. If signal installation fails partway
through startup, installed handlers are now restored before releasing the lease.
See [workstation cleanup results](../../../outputs/dashboard_workstation_cleanup_2026-09-14/RESULTS.md).

## Dashboard behavior

Local implementation of the approved English V5 interface. The browser reads real
worker records; it does not generate demonstration telemetry or run physics itself.
Each flight owns one environment: a standalone Slurm process or the team's resident
seat invokes the same `autonomous.environment.inspection_environment.run_inspection` through `interface.isaac.isaac_simulation_adapter`.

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

- Choose Group 1 or Simple. A Live run asks `jwst-ov-pool` for the caller's warm
  team seat and uses only the returned seat, host and ports. The Dashboard does
  not encode a username, team name, MIG identifier or fixed stream port, so the
  same source works for every group. It snapshots the runtime under the shared
  seat scratch root because the seat service account cannot read a member's
  private checkout. A non-Live run continues through `run_batch.sbatch`. The API
  remains CPU-only, and the platform's persistent seat jobs remain Slurm-managed.
  See
  [resource controls](../../HOW_TO_USE.md#webrtc-and-resource-controls).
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
runtime; neither is an editable page control. The platform seat lifetime and a
headless batch's Slurm wall time remain separate resource limits and may stop a
run before all requested simulation steps finish.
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

The September 13 update permits optional RT/PT capture on a managed seat
without the temporary `JWST_SEAT_CAPTURE_ENABLED` flag. Readiness now depends on
delivered overview frames, and a pair is published only after both PNGs decode
at the requested resolution. A renderer failure remains an error, not an empty
successful capture. Warm-up, Pause and capture yield to Kit; explicit control
steps remain the only source of physical motion. Workstation checks displayed
real Group 1 WebRTC and 1920 x 1080 RT/PT images, verified Pause/Resume/Stop and
CSV downloads, and completed 300- and 500-step runs at 100-step capture cadence.
New seat PNGs grant read/write access to the existing shared group so the
member's CPU API can serve them. CPU regression: 161 passed; focused permission
regression: 117 passed. These short runs do not establish full mission success.

For Group 1 capture, set the readable external Factory directory, normally
`/data/groups/benchmark/synthetic_data_factory`. Current capture requires the Kit
viewport, so enable WebRTC. The adapter reuses the reviewed Factory renderer
configuration and render-product validation; it supplies cooperative viewport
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
  <comparison UUID>/logs/worker.log  # Slurm worker output
  <comparison UUID>/group2_capture/
    .live/                       # bounded current pair; cleared on shutdown
    episode_<key>/
      episode.json               # cadence, retention count and episode identity
      flight_data.csv
      step_<number>/
        rgb_rt.png, rgb_pt.png, frame.json
```

The layout above applies to the personal API/headless output. Managed-seat
workers use `/data/scratch/ov-pool/dashboard/<seat>/<username>/<comparison UUID>/`
with `source/`, `metrics/`, `logs/` and sibling `group2_capture/`. The API's
personal `comparison.json` records the actual worker location. An optional
`JWST_SEAT_RUN_ROOT` replaces the prefix, not the seat/member isolation.

Retention counts across run directories within the same seat/member scope,
independently for each cadence. Only old image episode directories are removed.
Manual launchers use separate personal `jwst_batch` and `jwst_webrtc` roots.
One capture writer holds the retention lock for a root. Old `images/group1`
archives and older seat `group1/group2_capture/` archives remain readable and
are never migrated or pruned by new-layout writers.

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
owns API lifecycle, ports, Slurm calls and team-seat dispatch.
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
