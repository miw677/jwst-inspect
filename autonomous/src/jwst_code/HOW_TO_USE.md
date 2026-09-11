# How to Use JWST Autonomous

## 1. Start the Dashboard — PowerShell commands and website

### Quick start 

On your Windows computer, open **PowerShell** and paste these three commands. You can run them from any local folder; there is no need to enter `F:\Harvard\Capstone\jwst_code` first.

```powershell
$ws = "username@jwst-ws"
$apiPort = ssh $ws "bash /data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code/sbatch/run_dashboard.sh"
ssh -N -o ExitOnForwardFailure=yes -L "8089:127.0.0.1:$apiPort" $ws
```

**Website: <http://localhost:8089/>**

Keep that PowerShell window open. In the browser, choose **Group 1** or **Simple**, adjust the settings and click **Start run**. Check **Live WebRTC** to show the simulation overview. The website starts the selected simulation through Slurm; opening the page alone does not start a flight.

The second command waits for the API and returns its remote port; the last command keeps the tunnel running without a new prompt. That is normal. If startup reports an error instead of a ready port, resolve it before opening the tunnel. Repeating the startup command attaches to a pending/current session rather than blindly submitting a duplicate.

**Other team members:** replace only `username` in the first line with your workstation username. If your personal checkout is in a different directory, also change the remote script path in the second line.

The launcher locates its own `jwst_code` directory, activates the existing environment, and starts or reuses your CPU Slurm API job. Each member uses their own SSH identity, personal checkout and output directory. No local `.cmd` or `.ps1` is required. If your checkout moves, change the script path in the second line; a merge itself does not move the checkout. The checkout must contain the current dashboard files and bundled WebRTC client.

**PowerShell line breaks:** a backtick (`` ` ``) at the end of a line continues the same command. Do not add spaces after it. Separate assignments such as `$ws = ...` and `$apiPort = ...` are complete commands and need no continuation character. Bash uses `\` instead; do not paste a Bash block directly into PowerShell.

### Stop the Dashboard API manually

Closing the page or pressing **Ctrl+C** in the tunnel window does **not** stop the remote API. The API has no idle auto-shutdown; it runs until you stop it or its Slurm time limit expires (8 hours by default).

To finish everything, first use **Stop & keep results** for any active flight and wait for it to finish saving. Then press **Ctrl+C** in PowerShell to close the tunnel, and run:

```powershell
ssh username@jwst-ws "bash /data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code/sbatch/run_dashboard.sh --stop"
```

This command checks your saved session and the live CPU job's owner, name and partition before stopping only the API. It keeps flight jobs, numerical results and pictures; it does not stop Jupyter. Repeating it after the API has stopped is safe. Other members replace the SSH username and, if needed, their checkout path.

After a code update, if startup reports **A different code version already owns this dashboard**, run the stop command above, then repeat the three quick-start commands. The new remote API port is detected automatically; the browser address stays **<http://localhost:8089/>**. Do not open the tunnel if the startup command failed or returned an empty port.

On the workstation itself, the equivalent command is:

```bash
bash /data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code/sbatch/run_dashboard.sh --stop
```

`--stop` applies to the managed launcher. For a directly started foreground `python -m interface_web.api` process, **Ctrl+C** in that process's terminal stops the API.

### Browser address: always localhost:8089 for this workflow

For the three commands above, keep `8089` as written and open **<http://localhost:8089/>**. `$apiPort` is obtained automatically; you do not need to find it or type it into the browser.

The two ports serve different machines: laptop **8089** → SSH tunnel → workstation **$apiPort**. The SSH address `your_username@jwst-ws` is a login destination, not a browser URL. An API log may print its workstation-side address; the laptop browser still uses localhost:8089 through this tunnel.

A directly started Windows preview is a separate API process and cannot submit Slurm flights. For workstation flights, use the three commands above. Dashboard HTTP uses the SSH tunnel; WebRTC signaling/video separately require connectivity to the workstation's Tailscale address and assigned TCP/UDP ports.

### Workstation desktop or administrator

In the **workstation's Bash terminal**, use the same managed launcher:

```bash
bash /data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code/sbatch/run_dashboard.sh
```

Open `http://127.0.0.1:<returned-port>/` in a browser on that workstation, using the same Linux account. No laptop tunnel is involved.

For direct API startup, enter the package root and load the installed environment. Outside an existing allocation, use a CPU Slurm task:

```bash
cd /data/groups/autonomous/jwst_inspect/autonomous/src/jwst_code
source /data/shared/env/IsaacLab/env_isaaclab/bin/activate
srun -p cpu --cpus-per-task=1 --mem=2G --time=08:00:00 \
  python -B -m interface_web.api --port 8088 \
  --out-dir "/data/scratch/$USER/jwst_dashboard"
```

If already inside a CPU allocation, run just the Python command. Open <http://127.0.0.1:8088/> on that machine; `--port 0` instead selects a free port and prints its actual URL. The direct entrypoint does not provide managed session reuse or the launcher's connection-owner check. Use one startup method per output root.

### Start and stop a flight
Section **03 / NBV & COVERAGE** contains Coverage angle (half-angle 20–60°,
default 40°), Travel penalty (0–0.10, default 0.05) and Waypoint tolerance
(2–8°, default 5°). The question-mark buttons explain each setting. The yellow
coverage estimate includes previously covered patches and does not change the
optical camera FOV. Travel penalty and waypoint tolerance control Scripted
navigation; all three values are retained in the saved run configuration.


Select **Group 1** or **Simple** and a controller, set steps/episodes, then click **Start run**. Each run submits one Slurm worker. **Pause / Resume** keeps the live view responsive while freezing physical motion; **Stop & keep results** saves the available partial results. Closing the browser or SSH tunnel does not stop a flight. Use a second PowerShell window for other commands while the tunnel is open.

## 2. Launch manually from PowerShell and choose parameters

The existing `.sh` and `.sbatch` modes remain available. These examples submit **one scene**; change `SCENE_SOURCE=group1` to `simple` as needed. They do not automatically add their results to dashboard history. For browser controls, six live telemetry charts and saved run history, use Section 1; the dashboard also starts one scene per run.

Set your connection in a new PowerShell window:

```powershell
$ws = "your_username@jwst-ws"
```

### Interactive WebRTC: run_webrtc.sh

```powershell
ssh -t $ws `
  'cd ~/jwst_inspect/autonomous/src/jwst_code && export INSPECTION_ROOT="$PWD" && env SCENE_SOURCE=group1 EPISODES=1 MAX_STEPS=6000 ABORT_EVERY=0 REQUIRE_GREEN=0 bash sbatch/run_webrtc.sh'
```

The quoted remote command is one line; PowerShell's backtick joins the `ssh` invocation. `INSPECTION_ROOT` uses the directory you entered, so moving the checkout only requires changing `cd`.

The launcher prints Server IP, Signal port and Stream port. Use them in your Isaac Sim WebRTC Streaming Client. Wait for **VIEWPORT READY** before connecting; initial shader compilation can take several minutes. This script starts a stream, not the dashboard HTTP page. `Ctrl+C` requests termination; check the output/status before assuming the save finished.

### Unattended evaluation: run_batch.sbatch

```powershell
ssh $ws `
  'cd ~/jwst_inspect/autonomous/src/jwst_code && export INSPECTION_ROOT="$PWD" && env SCENE_SOURCE=group1 EPISODES=1 MAX_STEPS=6000 ABORT_EVERY=0 REQUIRE_GREEN=0 sbatch --job-name=jwst-manual-group1 --gres=shard:8 --time=01:00:00 sbatch/run_batch.sbatch'
```

This returns a Slurm job ID and needs no open SSH session afterward. It produces numerical results without WebRTC or RGB capture. For Simple, change the scene and use `--gres=shard:4`. Both examples disable abort injection and gate-based nonzero exit codes for exploratory runs; this does not remove safety evaluation or change a red gate to green.

### Common launcher variables

Set variables after `env` in the examples. All paths are **workstation paths**, not Windows `F:` paths.

| Variable | Meaning | Default without RUN_CONFIG |
| --- | --- | --- |
| `SCENE_SOURCE` | Scene | `simple`; accepts `simple` / `group1` |
| `CONTROLLER` | Action source | `scripted`; also `ppo` with compatible files |
| `PPO_CHECKPOINT` | PPO file, requiring sibling `params/agent.yaml` | Empty |
| `OBSERVATION_SOURCE` | Decision-state source | `truth` only |
| `EPISODES` | Maximum number of episodes | Batch 2; WebRTC 3 |
| `MAX_STEPS` | Maximum control steps per episode | 2400; each step is 0.1 simulated seconds |
| `SEED` | First episode seed; increments per episode | 20260904 |
| `ABORT_EVERY` | Inject abort every Nth episode; 0 disables | Batch 2; WebRTC 3 |
| `ABORT_TRIGGER_STEP` | Step to trigger an injected abort | 600 |
| `GATE_MIN_EPISODES` | Minimum count for gate evaluation | Same as EPISODES |
| `REQUIRE_GREEN` | 1 returns a failure exit code if gate is red; 0 still records it | 1 |
| `OUT_DIR` | Explicit numerical result directory; bypasses the default layout | Batch: `/data/scratch/$USER/jwst_batch/<run-id>/<scene>`; WebRTC: `/data/scratch/$USER/jwst_webrtc/<run-id>/<scene>` |
| `RUN_OUTPUT_ROOT` | Override the manual launcher's parent of run directories | `/data/scratch/$USER/jwst_batch` or `jwst_webrtc` |
| `RUN_CONFIG` | JSON configuration for motion, gains, reward and long runs | Empty; see below |
| `RUN_ID` | Explicit run identity; write directly into OUT_DIR | Empty; normally let the runner generate it |
| `INSPECTION_ROOT` | Package root | `/home/$USER/jwst_inspect/autonomous/src/jwst_code` |
| `ISAACLAB_ROOT` | Existing Isaac Lab installation | `/data/shared/env/IsaacLab` |
| `SCENE_USD` | Simple scene and Inspector template, needed for both scenes | `<INSPECTION_ROOT>/scenes/simple_scene.usd` |
| `GROUP1_SCENE_USD` | Complete Group 1 asset | `/data/shared/assets/jwst_inspect_scene_v1.usd` |
| `TARGET_USD` | Optional target-only replacement, Simple only | Empty |

A step limit is a ceiling: termination, stop or Slurm wall time may end a run earlier. For example, 2400 steps = 4 simulated minutes; 6000 = 10 minutes. Wall time includes loading, rendering and pauses.

### WebRTC and resource controls

| Variable / option | Meaning and default |
| --- | --- |
| `DISPLAY_SPEED` | WebRTC renders once every N control steps; default 4. It is not a guaranteed 4× playback rate |
| `STREAM_PARTITION`, `GPU_SHARDS`, `TIME_LIMIT` | WebRTC allocation: `interactive`, Simple 2 / Group 1 8 slices, `01:00:00` |
| `sbatch --partition=... --gres=shard:N --time=...` | Batch allocation overrides; script defaults: `batch`, 4 slices, `01:00:00`. `GPU_SHARDS` / `TIME_LIMIT` do not configure this batch launcher |
| `JWST_STREAM_PUBLIC_IP` | Workstation Tailscale IPv4; normally detected automatically |
| `JWST_STREAM_SIGNAL_PORT`, `JWST_STREAM_UDP_PORT` | Manual WebRTC ports: 49100 TCP / 47998 UDP. Concurrent manual streams need different available, permitted pairs |
| `STREAM_WIDTH`, `STREAM_HEIGHT` | Stream resolution, 1920 × 1080 |
| `KIT_PORTABLE_ROOT` | Writable Kit cache, `/data/shared/ov-cache/kit-6.0/$USER/isaaclab-portable`; use separate roots for concurrent manual streams |
| `VALIDATION_FRAME` | Optional overview PNG path; requested after step 10, empty by default |

Dashboard workers reserve separate stream ports automatically. GPU access remains through Slurm; requesting slices does not guarantee immediate availability.

### NBV, motion, gains and reward through RUN_CONFIG

Shell variables such as `MAX_THRUST` or `SPEED_LIMIT` are **not** implemented. Use the dashboard sliders, or pass `RUN_CONFIG=/absolute/path/config.json` to either launcher. A minimal headless configuration using the current dashboard defaults is:

```json
{
  "schema": "jwst-run-config-v3",
  "scene": "simple",
  "controller": "scripted",
  "episode_length_steps": 6000,
  "episodes": 1,
  "continuous": true,
  "stream": false,
  "capture": {"enabled": false},
  "mission": {"max_thrust_n": 0.5, "velocity_limit_mps": 0.8, "angular_velocity_limit_radps": 0.17453292519943295}
}
```

Save it as a UTF-8 JSON file in your personal workstation directory. Set `SCENE_SOURCE` / `CONTROLLER` / `PPO_CHECKPOINT` consistently with that file because the shell performs its own preflight. RUN_CONFIG overrides overlapping episode, scene, controller and capture CLI settings, disables injected aborts and gate-required exit codes. Each manual worker accepts only `simple` or `group1`, not `both`. The launcher still determines WebRTC versus headless mode and the Slurm resource/time allocation; a JSON `stream` or `wall_time_minutes` value does not turn a batch submission into a streamed task.

| JSON fields (v3) | Range / new dashboard default |
| --- | --- |
| `mission.max_thrust_n` | 0.5–1 N / 0.5 N, per axis |
| `mission.max_torque_nm` | Derived: thrust × 0.10 m / 0.05 N·m, per axis |
| `mission.velocity_limit_mps` | 0.5–1 m/s / 0.8 m/s |
| `mission.angular_velocity_limit_radps` | 5–20°/s stored in radians/s / 10°/s |
| `scripted.radial_gain_per_s` — Distance recovery | 0.10–0.70 / 0.35 per second |
| `scripted.velocity_gain_per_s` — Speed response | 0.30–1.50 / 0.80 per second |
| `scripted.attitude_gain_per_s2` — Camera alignment | 0.30–1.50 / 0.80 per second squared |
| `scripted.angular_velocity_gain_per_s` — Turn braking | 0.60–2.40 / 1.20 per second |
| `scripted.approach_speed_mps`, `orbit_speed_mps`, `abort_speed_mps` | Each 0.5–1 m/s / 0.60, 0.50, 0.80 m/s |
| `reward.coverage`, `standoff`, `effort` | Ranges 0–20, 0–2, 0–0.2 / defaults 10, 0.5, 0.05 |
| `reward.attitude_effort`, `safety`, `speed` | Ranges 0–2, 0–100, 0–2 / defaults 0.5, 50, 0.5 |
| `episode_length_steps`, `episodes`, `seed` | 1–864000 steps / 6000; 1–100 episodes / 1; seed / 20260904 |
| `continuous` | True: restart coverage cycles at the current pose after full coverage, preserving motion and episode score |

The current mass/inertia remain 12 kg / 0.8 kg·m². V3 derives braking distance `m × v_limit² / (2F) + 0.10 m`, and braking angle `(I × omega_limit² / (2 torque)) × 180/pi + 2°`. Defaults are 7.78 m and 15.96°. These are braking settings, not guarantees that all slider combinations succeed. Scripted gains tune motion; reward weights score it without directly changing Scripted actions or retraining a loaded PPO.

Without RUN_CONFIG, manual runs retain base defaults: 1 m/s, 0.25 rad/s, 5 m approach braking distance and 0.9 target-speed fraction. V3 uses the selected speed limit directly and derives braking distance. To reproduce dashboard motion settings manually, use its configuration. Old v1/v2 configs remain readable. If supplying a `reward` object, include `attitude_effort` explicitly: old five-weight configs omit it and are interpreted with zero attitude-effort weight.

### PPO checkpoint playback

Keep `model_18.pt` and `params/agent.yaml` in the same parent directory; they must be compatible with the 18-value observation and six force/torque actions. For example, replace `/absolute/path/model_18.pt` before running:

```powershell
ssh -t $ws `
  'cd ~/jwst_inspect/autonomous/src/jwst_code && export INSPECTION_ROOT="$PWD" && env SCENE_SOURCE=group1 CONTROLLER=ppo PPO_CHECKPOINT=/absolute/path/model_18.pt EPISODES=1 MAX_STEPS=100 ABORT_EVERY=0 REQUIRE_GREEN=0 bash sbatch/run_webrtc.sh'
```

The adapter loads the existing RSL-RL policy; it does not train PPO. BC and image-based perception are not currently runnable. Shared capture, physics and logging do not prove checkpoint quality.

### Optional Group 2 live capture

A bounded capture test uses **10 steps, 1 episode, at most 10 RT/PT pairs**:

```powershell
ssh -t $ws `
  'cd ~/jwst_inspect/autonomous/src/jwst_code && export INSPECTION_ROOT="$PWD" && env SCENE_SOURCE=group1 EPISODES=1 MAX_STEPS=10 ABORT_EVERY=0 REQUIRE_GREEN=0 GROUP2_FACTORY_ROOT=/data/groups/benchmark/synthetic_data_factory GROUP2_CAPTURE_EVERY=1 GROUP2_SAVE_MODE=1 GROUP2_KEEP_EPISODES=1 bash sbatch/run_webrtc.sh'
```

| Variable | Meaning / manual default |
| --- | --- |
| `GROUP2_FACTORY_ROOT` | External Factory checkout; empty disables capture |
| `GROUP2_CAPTURE_EVERY` | Capture every N control steps / 1 |
| `GROUP2_WIDTH`, `GROUP2_HEIGHT`, `GROUP2_PT_SPP` | RGB resolution 1920 × 1080; requested PT samples 128 |
| `GROUP2_SAVE_MODE` | 0: live cache only; 1/2/3: archive eligible captures at steps divisible by 1/10/100 / 0 |
| `GROUP2_KEEP_EPISODES` | Independent last 1–5 episodes per mode, including the active one / 3 |
| `GROUP2_STORAGE_ROOT` | Image root for this run / `<run-directory>/group2_capture` |
| `GROUP2_RETENTION_ROOT` | Parent of run directories, used to retain episodes across runs / the launch category's output root |

Factory, sampling and save-mode variables above belong to the WebRTC launcher; both launchers forward storage/retention paths, including dashboard configuration. Sampling and saving are different: capture every 3 steps with mode 2 archives steps 0,30,60,…; saving does not generate missing frames. Images require a readable compatible Factory checkout. One image writer owns each retention root, preventing another run from evicting an active episode. A new run at retention 1 removes that mode's earlier episode when its new episode starts. For disposable tests, use a separate `RUN_OUTPUT_ROOT`. An explicitly supplied `GROUP2_STORAGE_ROOT` with no `GROUP2_RETENTION_ROOT` keeps the legacy shared-root layout; use an empty directory for a new root.

## 3. Live monitoring: charts, images and numerical fields

### Six dashboard charts

| Chart | Recorded field | Unit / interpretation |
| --- | --- | --- |
| Step policy score | `reward` | Score for each control step |
| Cumulative policy score | `episode_return` | Sum of rewards within the selected episode; preserved across coverage cycles |
| Standoff error | `standoff_error_m` | Signed radial error in metres |
| Speed | `speed_mps` | Actual translational speed in m/s |
| Coverage | `coverage_fraction` | Current cycle fraction, displayed as percent |
| Camera pointing error | `camera_pointing_error_deg` | Angular error to the visual target centre in degrees |

Each new run contains one scene. Historical comparison runs remain readable: select Group 1 or Simple to view that scene's own results. Curves use simulated time `step × dt_s`. Coverage resets for each new cycle, with a marked chart boundary; completed-cycle count and unique episode coverage remain available. Cumulative score resets at a new episode. Browser display may downsample long curves; full recorded rows remain on disk.

The page also shows phase, step/time, worker state, saved rows, last save, episode summaries and retained image sets. Inspector RT/PT panels show **Group 1 only**, tagged with matching episode/step IDs. Overview flight guides are excluded during sensor capture. Current decision state is still truth; RGB capture does not activate a perception model. R2P is a reserved panel, not a computed comparison.

### Capture and retention in the dashboard

| Capture cadence | Steps at dt = 0.1 s | Pairs in a full 6000-step episode | Default episodes kept |
| --- | ---: | ---: | ---: |
| Every step | 1 | 6000 | 1 |
| Every 1 s | 10 | 600 | 3 |
| Every 5 s | 50 | 120 | 3 |
| Every 10 s | 100 | 60 | 5 |

Each pair contains two RGB images. Each cadence independently keeps 1–5 episodes, including short/interrupted/current episodes. Starting its next episode evicts only that cadence's oldest excess episode. A completed coverage cycle is not a new retention episode. Uncheck **Save every capture** for a bounded live cache; numerical logs still persist. Uncheck capture to avoid rendering pairs; uncheck Live WebRTC for headless runs, which also disables capture. There is no byte quota: resolution and steps still determine archive size.

### Per-step numerical data

| Group | Main telemetry fields |
| --- | --- |
| Identity | `backend`, `observation_version`, `episode_id`, `seed`, `step`, `dt_s`, `phase`, `phase_id`, `termination_reason` |
| Pose | `position_x_m/y_m/z_m`, `quaternion_x/y/z/w` |
| Motion | `linear_velocity_x_mps/y_mps/z_mps`, `angular_velocity_x_radps/y_radps/z_radps`, `range_m`, `standoff_error_m`, `speed_mps`, `angular_speed_radps` |
| Actions and effort | Commanded/applied force and torque XYZ as normalized values; `translation_effort_ns`, `attitude_effort_nms` |
| Inspection | `navigation_goal_index`, `nbv_goal_reached_event`, `coverage_fraction`, `new_coverage`, `camera_pointing_error_deg`, `camera_aligned`, `reward`, `episode_return`, `task_success` |
| Continuous cycles | `cycle_id`, `cycle_completed`, `completed_cycles`, `unique_coverage_fraction` |
| Abort | `abort_requested`, `abort_trigger_event`, `abort_success` |
| Safety | `corridor_angle_deg`, `keepout_violation`, `corridor_violation`, `velocity_violation`, `angular_velocity_violation`, `outside_range`, `time_out` |

The slash notation above abbreviates separate XYZ/XYZW columns; exact headers are in [recorder.py](autonomous/evaluation/recorder.py). Actions have six normalized components, not six values already in newtons. Effort is step-integrated absolute force/torque in N·s / N·m·s; it is not a propellant-mass measurement. Coverage uses 256 directional proxy patches and 256 NBV candidates, not measured visibility of every JWST mesh surface. The policy observation has 18 values; the full telemetry table is larger.

For manual tasks, inspect the scheduler from PowerShell:

```powershell
ssh $ws 'squeue -u "$USER"'
```

Use the returned job ID for accounting, or follow the default batch log:

```powershell
$jobId = "YOUR_JOB_ID"
ssh $ws "sacct -j $jobId --format=JobID,State,Elapsed,ExitCode"
$wsUser = $ws.Split("@")[0]
ssh -t $ws `
  "tail -f /data/scratch/$wsUser/autonomous_batch_$jobId.log"
```

## 4. Saved outputs and episode metrics

### Where results are written

| Launch route | Result directory |
| --- | --- |
| Managed dashboard | `/data/scratch/<username>/jwst_dashboard/<comparison-id>/simple/` and/or `group1/` |
| Manual batch, default paths | `/data/scratch/<username>/jwst_batch/<run-id>/<scene>/` |
| Manual WebRTC, default paths | `/data/scratch/<username>/jwst_webrtc/<run-id>/<scene>/` |
| Manual launcher, explicit OUT_DIR | Directly in `<OUT_DIR>`; choose a fresh directory per run |
| Direct Python runner, no RUN_ID | `<out-dir>/runs/<generated-run-id>/` |
| Direct Python runner, explicit RUN_ID | Directly in `<out-dir>` |

`JWST_DASHBOARD_ROOT` can change the managed root when starting the API. Direct `python -m interface_web.api` uses `jwst_code/out/dashboard` unless `--out-dir` is supplied. The manifest records the resolved paths; old `telemetry/*.csv` / `metrics/*_episodes.csv` layouts belong to historical analysis and are not current runner output paths.

| File | Contents |
| --- | --- |
| `telemetry.csv`, `telemetry.jsonl` | Every recorded control step; CSV for analysis, JSONL for incremental reads |
| `episodes.csv` | Completed or partial episode summaries, including score and cycle totals |
| `gate.json` | Gate checks, applicability, scene and runtime metadata; written at finalization |
| `manifest.json` | Resolved configuration, scene, arguments, source hashes, paths and runtime readiness |
| `status.json` | Current worker state, persisted row count, latest telemetry and summaries |
| `quantiles.sqlite` | Disk-backed pointing-error samples for exact episode p95 computation |
| `config.json`, `worker.log` | Dashboard child configuration and worker output; manual batch log is `/data/scratch/<username>/autonomous_batch_<job-id>.log` |
| `comparison.json` | Dashboard comparison/child-job metadata in the parent comparison directory |
| `group2_capture_<id>/frames.jsonl`, `transitions.jsonl` | Capture step IDs, truth state/calibration/freeze checks, action and next-state linkage; only when capture is enabled |

Numerical rows append during flight and flush on the next append after roughly one second of wall time, plus pause/end/stop boundaries. Normal stop finalizes the available partial summary. A forced process kill preserves already-flushed rows but may lose the unflushed tail or final summary. Disabling image archives does not disable numerical recording.

New dashboard and manual runs use the same structure:

```text
<jwst_dashboard | jwst_batch | jwst_webrtc>/
  <run-id>/
    simple/                    # numerical results, when selected
    group1/                    # numerical results, when selected
    group2_capture/            # created only when capture is enabled
      episode_<key>/
        episode.json
        flight_data.csv
        step_00000000/
          rgb_rt.png
          rgb_pt.png
          frame.json
```

`group2_capture` describes the data's purpose; the scene source remains in the
frame metadata. Cadence and retention count are stored in `episode.json`, with
no intermediate cadence folders. Retention counts across runs independently per
cadence (or manual save mode), within one launch category. It removes only excess
image episode directories and their CSV/JSON; numerical results remain. Dashboard
WebRTC jobs stay under `jwst_dashboard`. The hidden `.live` pair cache is bounded
and cleared on normal close; small index and lock files also live in the image root.

Existing `images/group1/cadence_*/` archives remain readable in the dashboard.
They are not moved or included in new-layout cleanup. Explicit legacy manual
storage roots retain their `mode_1|2|3` archives and `mode_0` cache. Historical image
paths may be evicted under their own retention policy. The pair is RGB + truth
metadata, not a full depth/segmentation training dataset.

Each new archived episode also contains `flight_data.csv`. It has one row per
saved RT/PT pair and is appended and flushed during capture, including partial
episodes stopped by the user. Its columns are:

```text
step,time_s,rt_path,pt_path,x,y,z,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz
```

Image paths are relative to that episode directory. State values come from
`frame.json`: target-frame metres, xyzw attitude, m/s and rad/s. The complete
JSON and images remain together. Turning off image archives creates no CSV;
retention removes the CSV with its episode's images, not the numerical run logs.

After stopping the writer, rebuild a table from a compatible episode's saved
JSON and image pairs, from the `jwst_code` directory:

```powershell
python -m interface_group2.group2_export_dataset "<episode-directory>"
```

The exporter rejects incomplete/mismatched labels and older captures without
the PhysX camera-follow marker. A failed rebuild preserves an existing CSV.
The export checks do not replace GPU validation of image/pose alignment.

### Episode metrics

| Category | Columns in episodes.csv |
| --- | --- |
| Outcome | `episode_id`, `seed`, `duration_s`, `termination_reason`, `task_success`, `partial`, `steps` |
| Coverage / NBV | `final_coverage`, `time_to_coverage_target_s`, `nbv_goals_reached`, `completed_cycles`, `unique_coverage_fraction` |
| Distance | `min_range_m`, `standoff_mae_m`, `standoff_max_error_m` |
| Pointing | `p95_pointing_error_deg`, `camera_aligned_fraction` |
| Motion | `max_speed_mps`, `max_angular_speed_radps`, `path_length_m` |
| Actuation / score | `translation_effort_ns`, `attitude_effort_nms`, `episode_return` |
| Abort | `abort_injected`, `abort_success`, `abort_response_time_s` |
| Violations | `keepout_violation_count`, `corridor_violation_count`, `velocity_violation_count`, `angular_velocity_violation_count` |

Distance and pointing summary statistics use nominal hold/inspect/complete samples, excluding abort; they do not average the initial approach. Violation counts count flagged control steps, not distinct incidents. `final_coverage` is the last cycle's value; use completed cycles and unique coverage when evaluating a continuous run.

For completed non-continuous evaluation, `gate.json` checks episode count, nominal/required-abort presence, four zero-violation conditions, abort success, standoff MAE within 5% of commanded standoff, and nominal coverage/success. Continuous or incomplete runs have `applicable=false`; a saved result is not automatically a passed gate.

Current local camera/stream repairs and control settings require a new workstation GPU check; earlier ten-step rendering did not verify continuous camera following. See [current repair and validation scope](../outputs/python_structure_review_2026-09-10/RESULTS.md). This guide documents the local implementation and does not synchronize it to the workstation.
