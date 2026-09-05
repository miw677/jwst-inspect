# How to Use the Autonomous Inspection Runtime

This guide starts after you have already connected to the NVIDIA workstation
through SSH.

## Enter the project directory

```bash
cd ~/jwst_inspect/autonomous/src/jwst_code
pwd
ls
```

The expected directory is:

```text
$HOME/jwst_inspect/autonomous/src/jwst_code
```

## Available launchers

| Launcher                    | Command                            | Purpose                                   |
| --------------------------- | ---------------------------------- | ----------------------------------------- |
| `sbatch/run_batch.sbatch` | `sbatch sbatch/run_batch.sbatch` | Submit an unattended evaluation job       |
| `sbatch/run_webrtc.sh`    | `bash sbatch/run_webrtc.sh`      | Start an interactive Isaac Sim WebRTC run |

Both launchers call the same Python entry point:

```text
python -m autonomous.run_autonomous
```

They therefore use the same scene loader, PhysX environment, controller,
telemetry recorder, episode metrics, and final gate. WebRTC adds interactive
rendering; batch runs without a viewer.

## Scene, observation, and controller choices

| Variable               | Controls                          | Available values       | Default      |
| ---------------------- | --------------------------------- | ---------------------- | ------------ |
| `SCENE_SOURCE`       | Which 3D scene is loaded          | `simple`, `group1` | `simple`   |
| `OBSERVATION_SOURCE` | Where the policy state comes from | Currently `truth`    | `truth`    |
| `CONTROLLER`         | Which controller produces actions | Currently `scripted` | `scripted` |

`group2_rt` and `group2_pt` are reserved observation-source names. They are
not runnable until Group 2 publishes a compatible target-relative state model
and checkpoint. The launchers fail clearly instead of silently using truth.

## Episode and evaluation variables

| Variable               | Controls                                         | Format                                          |           Batch default |          WebRTC default |
| ---------------------- | ------------------------------------------------ | ----------------------------------------------- | ----------------------: | ----------------------: |
| `EPISODES`           | Number of complete episodes to run               | Positive integer                                |                   `2` |                   `3` |
| `MAX_STEPS`          | Maximum control steps in each episode            | Positive integer                                |                `2400` |                `2400` |
| `SEED`               | Random seed for the first episode                | Integer                                         |            `20260904` |            `20260904` |
| `ABORT_EVERY`        | Inject an abort into every Nth episode           | `0` disables it; otherwise a positive integer |                   `2` |                   `3` |
| `ABORT_TRIGGER_STEP` | Control step at which an injected abort begins   | Positive integer                                |                 `600` |                 `600` |
| `GATE_MIN_EPISODES`  | Minimum episode count required by the gate       | Positive integer                                | Same as `EPISODES` | Same as `EPISODES` |
| `REQUIRE_GREEN`      | Return a failure exit code when the gate is red  | `1` or `0`                                  |                   `1` |                   `1` |
| `OUT_DIR`            | Directory for telemetry, metrics, and gate files | Absolute workstation path                       | Automatically generated | Automatically generated |

One episode is not an epoch. It is one complete inspection attempt from reset
until success, abort success, safety termination, or timeout. With the current
`dt_s=0.1` and `MAX_STEPS=2400`, one episode contains at most 240 seconds of
simulation time.

## WebRTC display and resource variables

| Variable             | Controls                                    | Format           |         Default |
| -------------------- | ------------------------------------------- | ---------------- | --------------: |
| `DISPLAY_SPEED`    | Render once every N control steps           | Positive integer |           `4` |
| `STREAM_PARTITION` | Slurm partition for the interactive session | Partition name   | `interactive` |
| `GPU_SHARDS`       | Requested shared GPU slices                 | Positive integer | `2` for simple, `8` for Group 1 |
| `TIME_LIMIT`       | Interactive Slurm time limit                | `HH:MM:SS`     |    `01:00:00` |
| `VALIDATION_FRAME` | Optional rendered PNG used to verify the viewport | Absolute scratch path | Empty |

- **Kit Cache:** `KIT_PORTABLE_ROOT` is the writable per-user Kit data, log, and shader-cache root; its default is `/data/shared/ov-cache/kit-6.0/$USER/isaaclab-portable`.

`DISPLAY_SPEED=1` renders every control step. `DISPLAY_SPEED=4` renders every
four control steps and usually makes the demonstration finish sooner. It does
not change physics, control timing, actions, episode length, or telemetry.
Batch has no viewer, so `DISPLAY_SPEED` is intentionally not used by
`run_batch.sbatch`.

The simple scene requests the two interactive slices guaranteed by the
workstation. The larger Group 1 scene requests eight slices so its detailed
materials leave enough VRAM for both RTX rendering and WebRTC encoding. This
is an elastic burst and may wait until the additional slices are free. Set
`GPU_SHARDS` explicitly only when the current Slurm policy or an administrator
requires a different allocation.

## Advanced scene path variables

| Variable             | Controls                                             | Default                                           |
| -------------------- | ---------------------------------------------------- | ------------------------------------------------- |
| `SCENE_USD`        | Local simple scene and Group 3 Inspector template    | `scenes/simple_scene.usd`                       |
| `GROUP1_SCENE_USD` | Published Group 1 full scene                         | `/data/shared/assets/jwst_inspect_scene_v1.usd` |
| `TARGET_USD`       | Optional target-only replacement in the simple scene | Empty                                             |

Do not combine `TARGET_USD` with `SCENE_SOURCE=group1`, because the Group 1
option already loads a complete scene.

## Batch example

Run two nominal episodes in the simple scene:

```bash
SCENE_SOURCE=simple \
OBSERVATION_SOURCE=truth \
CONTROLLER=scripted \
EPISODES=2 \
ABORT_EVERY=0 \
REQUIRE_GREEN=1 \
sbatch sbatch/run_batch.sbatch
```

Use `SCENE_SOURCE=group1` in the same command to evaluate the published Group 1
scene.

After submission, check the job state with:

```bash
squeue -u "$USER"
```

The batch log path contains the Slurm job ID. Replace `JOB_ID` below with the
number printed by `sbatch`:

```bash
tail -f "/data/scratch/$USER/autonomous_batch_JOB_ID.log"
```

## WebRTC example

Run one nominal episode in the simple scene with the default display speed:

```bash
SCENE_SOURCE=simple \
OBSERVATION_SOURCE=truth \
CONTROLLER=scripted \
EPISODES=1 \
ABORT_EVERY=0 \
DISPLAY_SPEED=4 \
REQUIRE_GREEN=1 \
bash sbatch/run_webrtc.sh
```

For the Group 1 scene, change only the scene selection:

```bash
SCENE_SOURCE=group1 \
EPISODES=1 \
ABORT_EVERY=0 \
DISPLAY_SPEED=4 \
bash sbatch/run_webrtc.sh
```

The launcher prints the Server IP, Signal port, and Stream port immediately, but do not click Connect until the terminal prints `VIEWPORT READY camera=/World/envs/env_0/OverviewCamera`.

The first launch populates the writable per-user Kit shader cache and can take several minutes; later launches reuse it. If the client was connected early and remains blank, disconnect and reconnect after `VIEWPORT READY`.

Press `Ctrl+C` in the launcher terminal to stop the run.

The launcher supplies both `--livestream 2` and `--viz kit`. Livestream opens
the WebRTC connection, while the Kit visualizer keeps the viewport render loop
active during Isaac Lab environment steps. Do not replace this with
`--enable_cameras`; that option selects the offscreen sensor-camera experience
rather than the USD viewport used by this demonstration.

For a programmatic non-black-frame check, save one rendered viewport frame:

```bash
VALIDATION_FRAME="/data/scratch/$USER/autonomous_viewport.png" \
EPISODES=1 \
ABORT_EVERY=0 \
REQUIRE_GREEN=0 \
bash sbatch/run_webrtc.sh
```

The launcher fails if the requested PNG is not created.

## Current 3D NBV defaults

These values are owned by the Python mission configuration and do not need to
be repeated in each launcher:

| Setting                    | Current value | Meaning                                     |
| -------------------------- | ------------: | ------------------------------------------- |
| `coverage_patches`       |       `256` | Fibonacci-sphere proxy coverage patches     |
| `view_candidates`        |       `256` | Candidate 3D next-best-view directions      |
| `nbv_travel_weight`      |      `0.05` | Penalty for unnecessary angular travel      |
| `nbv_goal_tolerance_deg` |       `5.0` | Angular tolerance for selecting a new goal  |
| `coverage_target`        |      `0.35` | Proxy coverage required for mission success |

Both launchers automatically use these defaults. The gate JSON records
`coverage_patches`, `view_candidates`, and the planner name. These values still
describe Fibonacci-sphere proxy coverage, not real mesh visibility or
camera/render coverage.

## Output files

| Output                     | Contents                                                      |
| -------------------------- | ------------------------------------------------------------- |
| `telemetry/*.csv`        | Per-step pose, velocity, actions, coverage, and safety events |
| `metrics/*_episodes.csv` | Per-episode coverage, standoff, path, and violation metrics   |
| `metrics/*_gate.json`    | Final gate result, scene source, and runtime configuration    |

CSV files have one normal header row and no spreadsheet-only formatting. Their
short column names are kept in the following fixed category order, so they
remain easy to read in Excel while also loading directly in Python, Pandas, R,
or command-line tools.

### Telemetry CSV column groups

| Category | Columns |
| --- | --- |
| Basic | `backend`, `observation_version`, `episode_id`, `seed`, `step`, `dt_s`, `phase`, `phase_id`, `termination_reason` |
| Pose | Position XYZ and quaternion XYZW |
| Motion | Linear velocity XYZ, angular velocity XYZ, `range_m`, `standoff_error_m`, `speed_mps`, `angular_speed_radps` |
| Control | Commanded and applied force/torque XYZ, `translation_effort_ns`, `attitude_effort_nms` |
| Inspection | `navigation_goal_index`, `nbv_goal_reached_event`, coverage, camera pointing, reward, and task success |
| Abort | `abort_requested`, `abort_trigger_event`, `abort_success` |
| Safety | Corridor angle, keep-out/corridor/linear/angular velocity violations, outside-range, and timeout flags |

### Episode metrics CSV column groups

| Category | Columns |
| --- | --- |
| Basic result | `episode_id`, `seed`, `duration_s`, `termination_reason`, `task_success` |
| Inspection result | `final_coverage`, `time_to_coverage_target_s`, `nbv_goals_reached` |
| Distance control | `min_range_m`, `standoff_mae_m`, `standoff_max_error_m` |
| Camera control | `p95_pointing_error_deg`, `camera_aligned_fraction` |
| Motion | `max_speed_mps`, `max_angular_speed_radps`, `path_length_m` |
| Control effort | `translation_effort_ns`, `attitude_effort_nms` |
| Abort | `abort_injected`, `abort_success`, `abort_response_time_s` |
| Safety violations | `keepout_violation_count`, `corridor_violation_count`, `velocity_violation_count`, `angular_velocity_violation_count` |

CSV does not support multiple sheets. A workbook would make automatic Linux
evaluation less portable, so telemetry and episode summaries remain two
separate CSV files. A future notebook may present both as formatted tables.

The default output location is under `/data/scratch/$USER/`. WebRTC writes the
same evaluation artifacts as batch; a second batch run is not required just to
calculate metrics.
