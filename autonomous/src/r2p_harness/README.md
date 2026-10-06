# R2P Paired Harness

We build the G3-08 paired rasterized-versus-path-traced evaluation harness here. It drives the Group 3 flight simulator package (`jwst_code`) as an external program, runs the two renderer arms of a pair under identical seeds and settings, and exports schema-checked records that G3-09 and G3-12 analyze. The design is `autonomous/src/r2p_harness/docs/g3_08_r2p_paired_harness.md` in the GitLab fork, where members edit only `src`, `sbatch` and `interface` (`autonomous/docs/design/` on GitTemu); this file is the implementation contract every module follows.

## Contents

- [1. Scope Of Version One](#1-scope-of-version-one)
- [2. Base Code And Launch Path](#2-base-code-and-launch-path)
- [3. Knobs](#3-knobs)
- [4. Attempt Layout](#4-attempt-layout)
- [5. Pairs, Arms And Seeds](#5-pairs-arms-and-seeds)
- [6. Module Contract](#6-module-contract)
- [7. Record Schemas](#7-record-schemas)
- [8. Acceptance Checks](#8-acceptance-checks)
- [9. Running](#9-running)
- [10. Tests](#10-tests)
- [11. Coding Rules For This Package](#11-coding-rules-for-this-package)
- [12. Known Limits](#12-known-limits)

## 1. Scope Of Version One

- **Modes:** `replay` (one flight whose capture step renders both renderers at the same frozen physical state) and `closed_loop_null` (two separate flights with identical configuration whose arm labels name the image stream a future actor would consume). The `closed_loop` perception-action mode is declared but refused until a policy that consumes images exists, because every policy in the base package reads physical state only.
- **Policies:** `scripted` is the version one actor. The harness refuses to label a pair perception-action unless the policy declares that it consumes images.
- **Evidence:** every number we export traces to a file under the attempt root: the launcher's own `telemetry.csv`, `episodes.csv`, `status.json`, `manifest.json`, the capture `frames.jsonl`, `transitions.jsonl`, `frame.json`, the PNG pairs, the scheduler accounting, and the GPU samples.
- **Not in scope:** statistics over pairs (G3-09), the condition matrix (G3-09), the campaign (G3-12), policy training, the scripted gate, and any edit to `jwst_code`.

## 2. Base Code And Launch Path

- **Base root:** the `jwst_code` package directory, read from `R2P_BASE_ROOT`, default `INSPECTION_ROOT` when set, else `$HOME/jwst_inspect/autonomous/src/jwst_code`, the same default the team scripts use. The harness never imports it; it runs `python -u -B -m launchers.run_autonomous` from that directory with the Isaac Lab interpreter `R2P_ISAACLAB_ROOT/env_isaaclab/bin/python`.
- **Capture gating, verified:** on the current base code the configuration layer disables Group 2 capture unless the launch is visualized, meaning `--livestream` above 0 or `kit` in `--viz`. The run-verified form that captures with no client connected is `--livestream 2 --viz kit` plus the livestream `--kit_args`; the Kit host stays headless. `--enable_cameras` alone captured only on the older snapshot. The harness therefore launches arms in `livestream` mode by default and records the mode in every receipt; relaxing the gating is a request to the base owner, not an edit we make.
- **Exit codes are not evidence:** the launcher closes Kit inside a `finally` with fast shutdown, so an exception during the flight exits 0 with no outputs. An arm is accepted only when its outputs are verified: `status.json` state `completed`, `saved_rows` equal to the step budget, `episodes.csv` rows equal to the episode count, the expected number of frame pairs, every PNG decodable at the configured resolution, and the Slurm step in a terminal `COMPLETED` state.
- **Pinned inputs:** the base code pins the inspector specification and the Group 2 Factory source by hash and refuses silently when they move. The harness hashes every input before launch, records the hashes in `identity.json`, and stops with a printed reason when a pinned input does not match what the base code expects.
- **Launcher output rules, verified:** with `--run-id` given, `--out-dir` is used verbatim. The capture storage root must equal `<retention-root>/<run-id>/group2_capture`, one `.group2-retention.lock` per retention root, so each arm gets its own retention root.

## 3. Knobs

Every limit is an environment variable read through `knobs.knob(name, default, cast)` at the call site, and the resolved value is printed once. Defaults below are the documented defaults.

- **`R2P_BASE_ROOT`:** base package directory; default as in section 2.
- **`R2P_ISAACLAB_ROOT`:** default `/data/shared/env/IsaacLab`.
- **`R2P_RUN_ROOT`:** attempt roots live here; default `/data/scratch/$USER/jwst_output/r2p_harness`. Allowed roots are the member's private scratch and `/data/groups/autonomous/runs`; the harness refuses `/data/shared`, published group roots and `records` trees.
- **`JWST_PROJECT_SEED`:** the project seed, default 50.
- **`R2P_SCENE_SOURCE`** default `group1`; **`R2P_GROUP1_SCENE_MODE`** default `jwst`; **`R2P_CONTROLLER`** default `scripted`; **`R2P_CHECKPOINT`** default empty.
- **`R2P_EPISODES`** default 1; **`R2P_MAX_STEPS`** default 2400; **`R2P_ABORT_EVERY`** default 0; **`R2P_ABORT_TRIGGER_STEP`** default 600; **`R2P_DISPLAY_SPEED`** default 4.
- **`R2P_CAPTURE_EVERY`** default 100 (the base code accepts 1, 10, 50, 100); **`R2P_RESOLUTION`** default `2464 2056`; **`R2P_PT_SPP`** default 128; **`R2P_SAVE_MODE`** default 3; **`R2P_KEEP_EPISODES`** default 5.
- **`R2P_FACTORY_ROOT`:** default `/data/groups/benchmark/source/src/generation`, the published Group 2 entrance whose `factory/replicator.py` and `factory/class_labels.py` hash to the base code pins today.
- **`R2P_LAUNCH_MODE`:** `livestream` (default, run-verified), `viz_kit` (untested), or `headless_cameras` (works only on the older snapshot). **`R2P_STREAM_PUBLIC_IP`** default auto-detected from the `tailscale0` interface; **`R2P_STREAM_SIGNAL_PORT`** default 49100; **`R2P_STREAM_UDP_PORT`** default 47998; **`R2P_STREAM_WIDTH`** default 1920; **`R2P_STREAM_HEIGHT`** default 1080.
- **`R2P_DEVICE`** default `cuda:0`. **`KIT_PORTABLE_ROOT`** is passed through unchanged when set.
- **`R2P_STALL_WINDOW_S`:** default 900; sized from the run `R2_factoryroot_20261004T022312Z` whose launcher log spanned 378.5 s for 300 steps and 3 pairs, giving 2.4 times that span as the window during which no log line, no `status.json` change and no new image means a stall. **`R2P_POLL_S`** default 10.
- **`R2P_DIVERGENCE_TOLERANCE`:** default 0.0; every same-configuration repeat we measured was byte-identical, so the null control requires exact equality.
- **`R2P_REPLAY_SOURCE_ARM`:** which arm run supplies replay frame records, default `rasterized`.
- **`R2P_IMAGE_STATS`** default 1 (compute per-image mean intensity and saturated fraction); **`R2P_SATURATION_LEVEL`** default 250.
- **`R2P_GPU_SAMPLE_S`** default 1; **`R2P_PROBE_SECONDS`** default 300; **`R2P_PROBE_WARMUP_S`** default 60.
- **`R2P_SKIP_COMPLETED`** default 1: an arm whose `arm_receipt.json` says accepted is not rerun.
- **`R2P_KILL_GRACE_S`** default 60: seconds between SIGTERM and SIGKILL once a stall is confirmed by the liveness probe.
- **`R2P_ARM_WORKERS`** default 1: concurrent arm processes; version one refuses more than one because every arm binds the same stream ports and no concurrent ladder has been measured.
- **Knob snapshot:** `plan.json` records every knob above as resolved at plan time; knobs owned by run-time modules are resolved through those modules first.

## 4. Attempt Layout

An attempt root is `R2P_RUN_ROOT/<attempt_id>/` where `attempt_id` is `r2p_<UTC %Y%m%dT%H%M%SZ>_<short random hex>` chosen at plan time.

```
plan.json                                 pairs, arms, scenario, knob snapshot, derivation version
identity.json                             harness and base code identity, input hashes, renderer settings
job/
  job_identity.json                       Slurm job id, GRES, CPUs, memory, GPU uuid, name, VRAM, driver, budget
  gpu_samples.csv                         nvidia-smi compute-apps and device samples, one row per sample
  probe.json, probe.json.samples.json      jwst-gpu-preflight probe output when it ran
  sacct.json                              accounting rows for the job and its steps
pairs/<pair_id>/<arm>/
  launcher.argv.json                      exact argv, cwd, environment subset
  launcher.log                            launcher stdout and stderr
  arm_receipt.json                        accepted flag, reasons, wall seconds, exit status, output paths
  run/<run_id>/metrics/                   the launcher's metrics directory
  run/<run_id>/group2_capture/            the launcher's image archive
exports/
  pair_manifest.csv, seed_records.csv, identity_records.csv
  step_records.csv, episode_records.csv, frame_records.csv
  divergence.csv, frame_divergence.csv
  run_receipt.json, validation_report.json
  MANIFEST.sha256.csv                     sha256 and byte count of every file under exports
  README.md                               what the package contains and how it was produced
```

The arm `run_id` is `<pair_id>_<arm>`, so `--out-dir` is `pairs/<pair_id>/<arm>/run/<run_id>/metrics`, the storage root is `pairs/<pair_id>/<arm>/run/<run_id>/group2_capture`, and the retention root is `pairs/<pair_id>/<arm>/run`.

## 5. Pairs, Arms And Seeds

- **Arm labels:** `rasterized` and `path_traced`, the protocol's names. The base code's renderer tokens for the two images, `RealTimePathTracing` and `PathTracing` as recorded in `frame.json`, are stored beside the labels as `renderer_code_name`. Whether the real-time token is the rasterized arm the protocol intends is confirmed by Group 2, not assumed here.
- **Scenario identifier:** `scenario_id` is a short name given at plan time; `scenario_digest` is the first 16 hex of sha256 over the canonical JSON (sorted keys, no spaces) of the scenario settings: scene source, scene mode, controller, checkpoint, episodes, max steps, abort settings, display speed, capture cadence, resolution, pt spp, save mode, keep episodes, device.
- **Pair identifier:** `pair_id` is the first 16 hex of sha256 over `"{scenario_digest}|{policy_id}|{pair_index}"`. It never depends on time, process or worker order.
- **Substreams:** `initial_conditions`, `faults`, `sensing_noise`, `policy_sampling`. Each seed is `int(sha256(f"{project_seed}|{pair_id}|{stream}").hexdigest()[:8], 16)`, a 32-bit value. Derivation version string: `r2p-seeds-v1`.
- **What the base code consumes, verified:** the launcher takes one `--seed`, which Isaac Lab uses at reset for the initial distance, speed and direction draws; sensor noise draws per step only when `sensor_noise_std` is above 0; the scripted controller and the view planner are deterministic; abort injection is deterministic from the configuration. So `launcher_seed` is the `initial_conditions` seed, `faults` is recorded with the abort schedule digest, and `sensing_noise` and `policy_sampling` are recorded with `consumed_by` set to `unused_v1_recorded`. Both arms of a pair receive identical seeds.
- **Modes per pair:** a `closed_loop_null` pair has two arm runs. The `replay` records are built from the arm named by `R2P_REPLAY_SOURCE_ARM`, because every run already renders both images at each capture step. One pair therefore yields both modes. Because both modes share a table, `mode` is part of every record key; `replay` step and episode rows are the capture-step subset of the source arm's rows relabeled, and `replay` frame rows carry both renderer labels from that arm.

## 6. Module Contract

Package `autonomous/src/r2p_harness/`, Python 3.12 of the Isaac Lab environment, standard library plus `numpy`, `PIL`, `yaml`, `jsonschema`, `pyarrow` and `tqdm`, which are present there; `pandas` is not. No module imports Isaac, Omniverse or `jwst_code`.

- **`knobs.py`:** `knob(name: str, default, cast=None)` returns the environment value cast like the default, printing one line `knob NAME=VALUE source=env|default`; `knob_int`, `knob_float`, `knob_bool`, `knob_str` wrappers; `snapshot(names: list[str]) -> dict` returns resolved values for the plan. Written by us as the style anchor.
- **`streams.py`:** `DERIVATION_VERSION = "r2p-seeds-v1"`; `STREAMS = ("initial_conditions", "faults", "sensing_noise", "policy_sampling")`; `canonical_json(obj) -> str`; `digest16(text: str) -> str`; `scenario_digest(settings: dict) -> str`; `pair_id(scenario_digest: str, policy_id: str, pair_index: int) -> str`; `substream_seeds(project_seed: int, pair_id: str) -> dict[str, int]`; `seed_records(project_seed, pair_id, abort_every, abort_trigger_step) -> list[dict]` with keys `pair_id, project_seed, derivation_version, stream, seed, consumed_by, note`.
- **`pairs.py`:** `load_plan` also re-derives `launcher_seed`, every `seed_records[*].seed`, `arm_root` and `mode` and refuses a plan where any of them disagrees with the settings, so an edited plan cannot drive a run.
- **`pairs.py` details:** `POLICIES = {"scripted": {"policy_kind": "scripted", "consumes_images": False}, "bc": {...False}, "ppo": {...False}}`; `ARMS = ("rasterized", "path_traced")`; `scenario_settings() -> dict` reads the knobs of section 3; `build_plan(scenario_id: str, pairs: int, policy_id: str, attempt_root: Path, knob_snapshot: dict) -> dict` returns the plan document with `attempt_id, created_utc, scenario_id, scenario_digest, policy, mode, derivation_version, project_seed, settings, pairs: [{pair_id, pair_index, seeds, arms: [{arm, run_id, arm_root}]}]`; `write_plan(plan, path)`, `load_plan(path)`. `mode` is `closed_loop_null` unless the policy consumes images, in which case `closed_loop`; the perception-action mode is refused in version one with a printed reason.
- **`identity.py`:** `sha256_file(path) -> str`; `git_identity(repo_dir) -> dict` with `commit, branch, dirty, status_porcelain`; `input_identity(base_root: Path, factory_root: Path, settings: dict) -> dict` hashing: the base code `interface/group1/group1_scene/inspector_profile.json`, its `source_spec` and `asset_usd` targets and the expected `source_sha256`; `factory/replicator.py` and `factory/class_labels.py` under the Factory root with the pins read from the base code's `interface/group2/group2_capture.py` by regex on `FACTORY_SHA256` and `FACTORY_LABELS_SHA256`; the schema path and pin `GROUP2_SCHEMA_REFERENCE`, `GROUP2_SCHEMA_SHA256`; the scene entry files `jwst_scene.usda`, `inspector.usda`, and for `solar` mode `group1_scene.usda`, `solar_system.usda`, `solar_system_data.usdc`; the legacy pointer `/data/shared/assets/jwst_inspect_scene_v1.usd` with its resolved sublayer path and that version's `PUBLICATION_MANIFEST.csv` digest when present; `pin_check(identity) -> list[str]` returns the mismatches between on-disk hashes and the pins; `renderer_settings(settings, factory_root) -> dict` records realtime and pathtraced tokens, spp, resolution, and the Factory defaults for denoiser and max bounces extracted by regex from `replicator.py` with their line numbers, each value tagged `source` as `knob`, `code_constant` or `unknown`; `renderer_settings_digest(d) -> str`; `harness_identity(repo_dir) -> dict`; `write_identity(path, identity)`.
- **`arms.py`:** `launcher_argv(plan, pair, arm, settings) -> dict` with `argv, cwd, env` for the configured launch mode (livestream kit args built from the stream knobs, `viz_kit`, or `headless_cameras`); `run_arm(plan, pair, arm, settings) -> dict` runs the subprocess with stdout and stderr to `launcher.log`, polls every `R2P_POLL_S`, treats the newest mtime among `launcher.log`, `status.json` and any file under the storage root as the liveness signal, prints a liveness probe line before any termination when `R2P_STALL_WINDOW_S` passes with no change, and never kills on elapsed time alone; `verify_arm(arm_root, settings) -> dict` applies the acceptance list of section 2 and returns `accepted, reasons, paths`; `write_receipt(arm_root, receipt)`; `load_receipt(arm_root)`. Each arm prints `arm start`, periodic progress with saved rows and pairs so far, and `arm finish` with elapsed and the verdict.
- **`records.py`:** `find_run_dir(arm_root) -> dict` locating `metrics`, `status.json`, `manifest.json`, `telemetry.csv`, `episodes.csv`, the `group2_capture_*` folder with `frames.jsonl` and `transitions.jsonl`, and every `episode_*/step_*` archive folder recursively, so both the flat and the `mode_N/` layouts resolve; `read_csv_rows(path) -> list[dict]`; `read_jsonl(path) -> list[dict]`; `step_records(pair_id, arm, mode, run) -> list[dict]`; `episode_records(pair_id, arm, mode, run) -> list[dict]`; `frame_records(pair_id, arm, mode, run, settings) -> list[dict]` with two rows per captured step, one per renderer, computing image sha256, byte count, size and channels with PIL, mean intensity and saturated fraction with numpy when `R2P_IMAGE_STATS` is on, and `telemetry_step_match` by comparing `true_state` with the telemetry row of the same step for steps at or above 1; `action_digest(row) -> str` over the six `commanded_*_normalized` values; `state_digest(row) -> str` over position, quaternion, linear and angular velocity columns.
- **`divergence.py`:** `compare_steps(rows_a, rows_b, tolerance) -> dict` aligning by `(episode_id, step)`, reporting `steps_compared, divergence_detected, first_divergence_step, differing_columns_at_first, max_abs_diff_overall, differing_column_count`, exact string comparison for non-numeric columns and absolute difference for numeric ones; `telemetry_data_sha256(path) -> str` over every line after the header; `divergence_row(pair_id, mode, arm_a, arm_b, result, tolerance, sha_a, sha_b) -> dict`; `explain_first_divergence(rows_a, rows_b, step) -> str` naming which of the observation, timing or action fields differ first; `frame_divergence_rows(frame_rows) -> list[dict]` pairing the two renderer rows of each captured step and computing mean absolute pixel difference with numpy and whether the digests are identical.
- **`export.py`:** `atomic_write_text(path, text)`, `atomic_write_json(path, obj)`, `write_csv(path, rows, columns)` through a temporary file and `os.replace`; `write_manifest(exports_dir)` producing `MANIFEST.sha256.csv` with `relative_path, sha256, bytes` for every file except itself; `write_package_readme(exports_dir, plan, validation)`.
- **`validate.py`:** `run_checks(attempt_root) -> dict` implementing section 8 and writing `validation_report.json`; each check has `name, status, details, evidence`, with `status` one of `pass`, `fail`, `not_applicable`, `not_run`.
- **`slurm.py`:** `job_identity() -> dict` from `SLURM_*`, `CUDA_VISIBLE_DEVICES`, `nvidia-smi --query-gpu=uuid,name,memory.total,driver_version` and `jwst-gpu-budget --export` when inside a job; `start_gpu_sampler(path, cadence_s) -> subprocess.Popen` running `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader` and the device query each cadence; `stop_sampler(proc)`; `summarize_samples(path) -> dict` with per-process peak, device peak, utilization median and p95; `sacct_rows(job_id) -> list[dict]` with `-P` and the fields `JobID,JobName,Partition,QOS,State,ExitCode,DerivedExitCode,Submit,Start,End,Elapsed,ElapsedRaw,Timelimit,AllocTRES,ReqTRES,NCPUS,ReqMem,NodeList,WorkDir,SubmitLine,MaxRSS,TotalCPU,TRESUsageInMax`.
- **`cli.py`:** `python -m r2p_harness.cli plan --scenario ID --pairs N [--policy scripted] [--run-root PATH]` writes the attempt root and `plan.json`; `run --attempt ROOT` executes every arm not yet accepted, inside a Slurm allocation, writing identity and job files first and refusing to start outside an allocation; `collect --attempt ROOT` builds every export and the validation report from accepted arms, and exits 0 inside the job while the only check left is the accounting one, so a provisional verdict never turns the job's own exit code into a failed accounting record; `receipt --attempt ROOT` appends final `sacct` rows after the job ended; `validate --attempt ROOT` reruns the checks. Every subcommand prints what it is about to do, progress, and what it produced.
- **`autonomous/sbatch/r2p_pairs.sbatch`:** a job script that takes the attempt root as its first argument, prints the allocation, runs `jwst-gpu-budget`, starts the GPU sampler and the preflight probe, runs `cli run` then `cli collect`, stops the sampler and writes `job/` files. It runs under `sbatch --gres=shard:N --comment="$(jwst-gpu-plan comment plan.json)"` on `batch`, or under `srun -p interactive --gres=shard:N --cpus-per-task=8 --mem=32G bash autonomous/sbatch/r2p_pairs.sbatch ROOT` for a bounded interactive proof. It refuses to run outside an allocation and never exceeds the member ceiling of 6 slices.

## 7. Record Schemas

All tables are CSV with a header, UTF-8, written atomically, and listed in `MANIFEST.sha256.csv`. Booleans are `true` or `false`; missing values are empty strings. The JSON schema file `schemas/r2p_v1.json` names the column list of every table and the shape of every JSON document; `schema.validate_table(name, rows)` and `schema.validate_document(name, obj)` refuse missing columns, unknown columns, wrong types and duplicate keys. `schema.SCHEMA_VERSION = "r2p-records-v1"`.

- **`pair_manifest.csv`:** `pair_id, pair_index, mode, scenario_id, scenario_digest, policy_id, policy_kind, policy_consumes_images, arm, renderer_arm_label, renderer_code_name, project_seed, seed_initial_conditions, seed_faults, seed_sensing_noise, seed_policy_sampling, seed_derivation_version, launcher_seed, episodes, max_steps, capture_every, resolution_w, resolution_h, pt_spp, save_mode, scene_source, group1_scene_mode, controller, checkpoint, launch_mode, base_code_commit, base_code_dirty, harness_commit, harness_dirty, inspector_profile_sha256, inspector_spec_sha256, inspector_asset_sha256, factory_replicator_sha256, factory_labels_sha256, scene_entry_sha256, scene_resolved_version_path, scene_resolved_manifest_sha256, renderer_settings_digest, isaac_sim_version, isaac_lab_version, telemetry_schema, episode_schema, observation_version, run_id, slurm_job_id, status_state, saved_rows, frame_pairs, accepted, acceptance_reasons, wall_s, exit_status`. Key: `(pair_id, arm)`.
- **`seed_records.csv`:** `pair_id, project_seed, derivation_version, stream, seed, consumed_by, note`. Key: `(pair_id, stream)`.
- **`identity_records.csv`:** `name, path, sha256, bytes, expected_sha256, matches_expected, source`. Key: `name`.
- **`step_records.csv`:** `pair_id, arm, mode, action_digest, state_digest` followed by the 72 telemetry columns of `jwst-telemetry-v6` in the launcher's order, beginning `episode_id, seed, step, dt_s, phase, episode_status, termination_reason, time_out, position_x_m, ...`. Key: `(pair_id, arm, mode, episode_id, step)`.
- **`episode_records.csv`:** `pair_id, arm, mode` followed by the 45 episode columns of `jwst-episode-metrics-v7`. Key: `(pair_id, arm, mode, episode_id)`.
- **`frame_records.csv`:** `pair_id, arm, mode, episode_id, control_step, frame_id, sim_time_s, renderer_label, renderer_code_name, image_path, image_bytes, image_sha256, width, height, channels, mean_intensity, saturated_fraction, freeze_check, factory_sha256, inspector_spec_sha256, samples_per_pixel, telemetry_step_match, next_action_digest`. `image_path` is relative to the attempt root. Key: `(pair_id, arm, mode, episode_id, control_step, renderer_label)`.
- **`divergence.csv`:** `pair_id, mode, arm_a, arm_b, tolerance, steps_compared, divergence_detected, first_divergence_step, differing_columns_at_first, differing_column_count, max_abs_diff_overall, telemetry_sha256_a, telemetry_sha256_b, explanation`. Key: `(pair_id, arm_a, arm_b)`.
- **`frame_divergence.csv`:** `pair_id, arm, episode_id, control_step, rasterized_sha256, path_traced_sha256, identical_digest, mean_abs_pixel_diff, mean_intensity_rasterized, mean_intensity_path_traced`. Key: `(pair_id, arm, episode_id, control_step)`.
- **`run_receipt.json`:** `attempt_id, job_identity, sacct_rows, workers_requested, workers_effective, arms: [{pair_id, arm, run_id, wall_s, exit_status, max_rss_kib, gpu_peak_process_mib, accepted}], gpu_summary, probe_path, sampler_path, harness_identity, base_identity`.
- **`validation_report.json`:** `attempt_id, schema_version, checks: [{name, status, details, evidence}], overall`.
- **Render cost (H.4, outside the validated export):** capture writes `render_cost` (`realtime_s`, `pathtraced_s`, renderers, `samples_per_pixel`, `resolution`) into each committed frame's `frame.json` and `frames.jsonl`; `flight_data.csv` is unchanged. `python -m r2p_harness.render_cost <arm or capture dirs> --out <dir>` writes `render_cost_frames.csv` (one row per frame) and `render_cost_episodes.csv` (mean, median, `R2P_RENDER_COST_QUANTILE` quantile and total per episode). Each time spans the renderer switch, frame wait, readback and PNG decode with physics frozen.

## 8. Acceptance Checks

`validate.run_checks` evaluates these against real outputs only; a check without its inputs is `not_run`, never `pass`.

- **`matching_start`:** both arms of a pair have identical step 0 `true_state` in their first frame record and identical telemetry row 1; the abort schedule digest and every seed match.
- **`modes_distinguishable`:** `replay` rows exist only at capture steps and `closed_loop_null` rows exist for every step; the `mode` column separates them.
- **`divergence_trace`:** `divergence.csv` has one row per pair; when a divergence is detected the explanation names the first differing observation, timing or action fields.
- **`null_control`:** for `closed_loop_null` pairs the two arms' telemetry data rows have equal sha256 and `divergence_detected` is false at tolerance `R2P_DIVERGENCE_TOLERANCE`.
- **`truth_firewall`:** `not_applicable` with the note `declared oracle track: state-only policy` for policies that do not consume images; `not_run` otherwise.
- **`clean_headless_export`:** every arm is accepted per section 2 and the Slurm job and step rows are `COMPLETED`.
- **`frame_pairing`:** every captured step has both renderer rows, `freeze_check` is `passed`, and `telemetry_step_match` is true for steps at or above 1.
- **`schema_valid`:** every table and document passes `schema.validate_*`.
- **`inputs_pinned`:** `identity_records.csv` shows every pinned input matching its expected hash and names the scene version the legacy pointer resolved to.

`overall` is `pass` only when every check is `pass` or `not_applicable`.

## 9. Running

```
cd ~/jwst_inspect_gittemu/autonomous/src
export R2P_BASE_ROOT=<jwst_code directory>
python -m r2p_harness.cli plan --scenario jwst_nominal --pairs 1
srun -p interactive --gres=shard:6 --cpus-per-task=8 --mem=32G --time=03:00:00 -J g3-08-pair \
  bash ../sbatch/r2p_pairs.sbatch <attempt root printed by plan>
python -m r2p_harness.cli receipt --attempt <attempt root>
```

The interactive partition is exempt from the GPU plan gate up to a three hour limit. A `batch` submission needs a measured `plan.json` through `jwst-gpu-plan comment`, sized from `job/gpu_samples.csv`, `job/probe.json` and the arm wall seconds of a prior attempt.

## 10. Tests

`tests/` holds pytest modules for the pure functions: seed derivation determinism, schema validation, record parsing against the real probe outputs, divergence on a real same-configuration pair and on a real different-scene pair, atomic writes and the manifest. Fixtures point at real probe artifacts under the root named by `R2P_TEST_PROBE_ROOT`, default `/data/scratch/$USER/jwst_output/g3_08_probe`, and skip when they are absent. No test fabricates launcher output and no test stands in for the GPU run.

## 11. Coding Rules For This Package

- **Voice:** we write in first person plural in prose and docstrings; one-sentence docstrings; single-line `#` comments stating intent.
- **Prints:** single-line f-strings with the value, path, count or elapsed time; before every launch and loop, periodically inside long loops, and after every result; `tqdm` for loops over roughly five items.
- **Literals:** every limit, cadence, threshold and path default enters through `knob`; schema identifiers, column names and the project seed default are the only acceptable literals.
- **Failures:** fail loudly with the detected and configured values side by side; never convert a missing output into an empty row or a zero.
- **Typography:** no em dashes, no emojis, no tab characters in prints, no banners.
- **Files:** write through a temporary file and `os.replace`; never write under `/data/shared`, a published group root or a `records` tree.

## 12. Known Limits

- **Closed-loop arms are label-only in version one:** no policy consumes images, so both arm runs are configured identically and the pair doubles as the same-renderer repeat that measures the noise floor.
- **Capture needs the visualized launch on the current base code:** a change to its configuration layer, requested from the base owner, would let a plain headless launch capture as the older snapshot did.
- **Scene composition goes through a legacy pointer:** the base code composes the JWST target from `/data/shared/assets/jwst_inspect_scene_v1.usd`, which resolves to retired version `v1_1` while `current` is `v2`; the harness records the resolved version and its manifest digest and flags it in `inputs_pinned`.
- **Path-traced images are not repeatable across jobs:** two attempts of the same pair with identical seeds gave byte-identical telemetry but no byte-identical PNG; the real-time images differed negligibly while 10 of 48 path-traced images differed by more than 1.0 in mean intensity, the largest by 8.91, because the viewport capture waits for a frame count rather than a fixed sample count. A renderer gap read from images must be compared against this repeat floor, and a fixed-sample capture is a request to the base owner.
- **Renderer settings not written by the base code:** denoiser, max bounces and multi-GPU are code constants of the Factory; the harness records them from the source text with line numbers rather than from the running renderer.
- **Minimum slice count is unmeasured on the current base code:** every successful capture run used 6 slices.
