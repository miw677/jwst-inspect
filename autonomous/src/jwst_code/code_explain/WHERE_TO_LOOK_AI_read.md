# Where to look: a task-oriented index of the Group 3 code base for agents

Test artifacts: `interface/test_output.py` owns the personal test-session layout;
`tests/conftest.py` routes pytest defaults, and `launchers/run_test.py` wraps ad-hoc checks.
Qualification uses the same reports/runs/logs/tmp folders and preserves team publication.
Normal task/history storage remains in `interface/task_storage.py`. Usage and overrides: HOW_TO_USE.


## Segmentation capture flights (G2_benchmark, Temu branch) — 2026-10-23

One Slurm job per collection flight: `G2_benchmark/sbatch/capture_flight.sbatch` runs
`G2_benchmark/capture/collect_flight.py` (request and step-budget checks, the region flow handed over through
`interface/isaac/region_flow_driver.py`, Kit cache slot reservation, port lease, stop on flow completion or a Slurm
signal, startup, frame and close watchdogs, per-flight checks, publication into captures/sources by one rename, the
collection record). The flight itself is ordinary
`launchers/run_autonomous.py` with two launcher-only flags, `--exit-after-flight` and `--group2-source-export`; the
hook is in `interface/isaac/isaac_simulation_adapter.py` (`_IsaacFlightRun.prepare`, `on_step_start`) and writes
through `G2_benchmark/capture/flight_export.py`, which also owns the tone keys, camera exposure attributes, USD JSON
values, render-product records and the L0 lighting hash that `G2_benchmark/raster/rtx_calibration.py` and
`G2_benchmark/capture/check_source.py` (CPU QA of one source) import. `G2_benchmark/capture/source_index.py`
(`index_source`) is the index contract both the wrapper and the full index use. Usage: `G2_benchmark/README.md`
("Collection flights"); the Temu-only lines in shared files and the Factory note: `G2_benchmark/VENDORED.md`. Tests:
`tests/G2_benchmark/test_flight_export.py`, `tests/G2_benchmark/test_collect_flight.py`,
`tests/G2_benchmark/test_check_source.py` with `tests/G2_benchmark/capture_fixtures.py` and the golden L0 fixture
`tests/G2_benchmark/data/l0_lighting_capture_727a.json`.

## Segmentation training and scoring (G2_benchmark, Temu branch) — 2026-10-23

- Train or score the segmentation models: `G2_benchmark/training/train.py`, `G2_benchmark/eval/score.py`.
- Build a dataset or split spec: `G2_benchmark/dataset/build.py`. Read the rows.csv format in
  `G2_benchmark/dataset/tables.py`.
- Class policy and the ignore rules: `G2_benchmark/models/taxonomy.py`. Preprocessing: `G2_benchmark/models/infer.py`.
- Group 2 checkpoints and our checkpoint format: `G2_benchmark/models/checkpoints.py`.
- The before/after table: `G2_benchmark/eval/compare.py`. The check against job 22900:
  `G2_benchmark/eval/check_22900.py`.
- Fixtures for these tests: `tests/G2_benchmark/dataset_fixtures.py`.

## Domain randomization of the Raster and the perception R2P gap — 2026-10-31

- Randomized Raster renders: `G2_benchmark/raster/randomize.py` (`DEFAULT_RANDOMIZATION`, `Randomizer`,
  `render_randomized`), job script `G2_benchmark/sbatch/render_randomized.sbatch`.
- Training on one renderer, on randomized variants and with camera randomization: `G2_benchmark/training/train.py`
  (`--train-renderers`, `--raster-variants`, `--aug sensor`, `--sensor-config`), `G2_benchmark/training/data.py`
  (`SENSOR_RANDOMIZATION`), `G2_benchmark/dataset/variants.py` (`read_variants`).
- The perception R2P gap with paired intervals: `G2_benchmark/eval/r2p_gap.py`.
- Past the renders (2026-11-02): camera effects `G2_benchmark/dataset/camera_effects.py`, used by the training
  randomization (`SENSOR_EXTRAS`, `PART_RANDOMIZATION`, `--part-config`, the ramp `--ramp-epochs` and copy-paste
  `--copy-paste-p` in `G2_benchmark/training/data.py` and `train.py`) and by the scoring stress test
  (`G2_benchmark/eval/camera_model.py`, `eval.score --camera-model`). Distillation from teacher snapshots
  (2026-11-03): `--teacher`, `--kd-weight`, `--kd-temperature` in `train.py` (`load_teachers`), the loss in
  `G2_benchmark/training/losses.py` (`teacher_probabilities`, `distillation`). Flips and turns (2026-11-03):
  `--geometry-p` in `train.py`, `GEOMETRY_DEFAULTS` and `ViewDataset.orientation` in `G2_benchmark/training/data.py`.
  Moves, background stars and reflections (2026-11-04): `--affine-p`, `--background-p`, `--reflection-p` (and their
  `--*-config`) in `train.py`, `AFFINE_DEFAULTS`, `BACKGROUND_DEFAULTS`, `REFLECTION_DEFAULTS`, `ViewDataset.move`,
  `_move`, `_background` and `_reflections` in `G2_benchmark/training/data.py`.
- Several long trainings on one card, stopped and scored at each doubling (2026-11-05):
  `G2_benchmark/training/campaign.py` (`decide`, the gates), the staged inputs `G2_benchmark/training/run_inputs.py`,
  job script `G2_benchmark/sbatch/train_campaign_aws.sbatch`; tests `tests/G2_benchmark/test_campaign.py`.
- Usage: `G2_benchmark/README.md` ("Domain randomization and the perception R2P gap"). Tests:
  `tests/G2_benchmark/test_randomize.py`, `tests/G2_benchmark/test_r2p_gap.py`, `tests/G2_benchmark/test_camera_model.py`,
  and the randomization tests at the end of `tests/G2_benchmark/test_training_data.py` and
  `tests/G2_benchmark/test_train_cpu.py`.

## Image-reading viewpoint policy and the policy-level R2P gap — 2026-10-31

- The package and its README: `autonomous/viewpoint_policy/` (a policy that picks the next viewpoint from
  segmentation features of what its camera has seen plus its state; the hidden target attitude makes the images
  necessary, the blind control measures how much they help).
- The viewpoint atlas: `atlas_truth.py` (shell poses and true visibility, pxr), `atlas_raster.py` (Raster images on
  a template capture, built on `G2_benchmark/capture/pose_rows.py` and `render_randomized(source_rows=...)`),
  `atlas_rtx.py` (RTX real-time and path-traced images, parity-checked), `atlas_features.py` (every model on every
  image), `atlas.py` (format, `mask_features`, camera axes).
- Episodes, observation and the expert: `env.py`; the policy: `policy.py`; BC with DAgger, PPO and evaluation:
  `learn.py`; the domain-randomization study and its paired analysis: `study.py`, `analysis.py`.
- Tests: `tests/autonomous/viewpoint_policy/`, `tests/G2_benchmark/test_pose_rows.py` and the source-rows test in
  `tests/G2_benchmark/test_randomize.py`.


## Qualification and the Group 2 path — 2026-10-19

Merged between 2026-10-16 and 2026-10-19 (`3ad89ae` to `8f0e083`). The baseline the tool compares against is
`baseline-2026-10-20` on `8f0e083` (`qualify/baseline.json`, evidence `/data/groups/autonomous/runs/qualify/8f0e083/`,
byte-identical to `baseline-2026-10-16` on every one of the 200 flights; decided 2026-10-21);
full-file byte identity is the rule again after the additive-schema interim (`qualify/baseline.py`,
`compare_additive_schema`). Level 3 ends with the **capture smoke** (`qualify/capture.py`, `recipe.CaptureSmoke`): one
streamed 400-step flight through the team's CLI with both delivery options and the U2 handoff, the exporter for
Option A (with the package) and Option B, the three validators the deliveries ship, and the archive's `manifest.json`
held under 20 KB per saved pair. Nine **regional campaigns** (`segment-all`, `segment-<family>`; `recipe.segment_campaigns`,
regional metrics in `runs.campaign_metrics`) join the eight capability campaigns. `--u2-export <scene>` flies the gate's
seeds with the U2 handoff on and assembles the **trajectory dataset** for Group 2 (`qualify/u2_dataset.py`). The tool
re-flies once a flight lost to the Isaac startup abort (`slurm.startup_abort`, `Qualifier.refly_startup_aborts`), waits
on the QOS submit cap instead of aborting (`Slurm.submit`), and its generated flight wrapper restarts a requeued flight in
an empty run directory (`slurm.FLIGHT_WRAPPER`, `SLURM_RESTART_COUNT`). On the Group 2 side the live archive's
`manifest.json` names the scene contract by digest (`capture_delivery._scene_identity`; the 207 KB contract per pair had
made dense captures slower with every pair); `delivery_export.portable_paths` also reduces host paths embedded in strings
and used as keys; the U2 package copies flight records path-portable and keeps the original's hash as `source_sha256`
(`u2_recording.attach_artifacts`, `_portable_copy`); a session close on a worker that is still flying or finalising is
latched and the flight stopped cooperatively, never cancelled (`flight_tasks.FlightTasks.control`), and the CLI's
`--wait` returns only when the session has left (`cli_runtime._await_session_close`). `task_storage.default_output_root`
falls back to `<project>/output` on a Linux machine without `/data/scratch`. Group 2's how-to, self-service included:
`interface/group2/GROUP2_DELIVERIES.md`; the regional module and where its campaigns are measured: `SEGMENT_NBV.md`.

Also on `main` since 2026-10-14 and not indexed until now: the scheduled close-up (`--close-up-at-step`, `mission.close_up_trigger_step` in
`autonomous/environment/definitions.py`; measured by the `close-up` campaign), the coasting orbit (`scripted.standoff_hold_band_m`,
`scripted.pointing_rate_feedforward`, same file; the `coasting` campaign), the per-capture render cost (`group2_capture.render_cost_record`,
`render_cost` in `frame.json`) and, since 2026-10-29, the worker's memory at each capture phase (`group2_capture.process_memory_mb`, `process_memory_mb` in `frame.json`, `capture memory:` lines in the worker log), the run report (`launchers/run_report.py`, `autonomous/evaluation/run_report.py`), and the resumable R2P and PPO
campaign drivers (`launchers/run_r2p_campaign.py`, `launchers/run_ppo_campaign.py`; rows in §1 and §6).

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
identity. A writes frames.csv plus camera labels.csv; B writes pairs.csv plus GT for JWST/Solar.
`Group2Storage` and `ManualCaptureStorage` own publication and retention; managed manual folders use
`step_<step>_<capture-id>/`. `capture_delivery` owns compact tables and calibrated camera-pose/motion labels;
`delivery_export.export_delivery` owns portable A/B exports and answer-free test inputs, and
`component_gt.export_factory` preserves the B entry point. Older paths and wide flight_data.csv
descriptions below apply to legacy archives, not new option roots. Full-step telemetry and flight gates
are unchanged. See [the current output contract](../interface/group2/README.md).

Companion to the root `AGENTS.md`. Organised by the question an agent arrives with, not by folder. Every entry names the files and functions to read, the tests that pin the behaviour, and the document section with the detail; it does not re-explain the code. Paths are relative to `autonomous/src/jwst_code/` unless they start with `autonomous/`, `digital_twin/`, `benchmark/` or `/data`. No line numbers on purpose: they rot. Verified against `main` `9f2cc35` (tag `baseline-2026-10-06`) on 2026-10-06 and extended for the milestones D and E merge the same day; `tests/docs/test_agent_index.py` fails when a path named here stops existing. It is shared awareness, not a rulebook; the person directing an agent may choose otherwise. Edit it in the same change that moves or renames what an entry points at.

## 0. Five-minute orientation

1. `autonomous/README.md`: what Group 3 builds and the definition of done.
2. `README.md` §1–§4 (package): what the package does, code structure, how a flight starts, where to make changes.
3. `code_explain/EXECUTION_FLOW_AI_read.md` §2: one episode and one control step, the sequence everything else hangs on.
4. This file for the task at hand; `code_explain/FUNCTION_GUIDE_AI_read.md` for the function-level reference.
5. `HOW_TO_USE.md` when you need to run something.

## 1. "I want to run …"

| Goal | Entry | Detail |
| --- | --- | --- |
| the test suite | `python -m pytest -q -p no:cacheprovider` from the package root, inside the Isaac Lab environment on the workstation CPU lane (`pyproject.toml` sets `pythonpath`, `testpaths`, `--import-mode=importlib`) | §9 below; `AGENTS.md` §6 for the `sbatch` line |
| one flight, env-driven, headless | `sbatch/run_batch.sbatch` (reads `INSPECTION_ROOT`, `SCENE_SOURCE`, `GROUP1_SCENE_MODE`, `CONTINUOUS`, `EPISODES`, `SEED`, `MAX_STEPS`, `ABORT_EVERY`, `ABORT_TRIGGER_STEP`, `GATE_MIN_EPISODES`, `REQUIRE_GREEN`, `RUN_CONFIG`, `OUT_DIR`; forwards extra arguments to the launcher, so `--set 'survey_mode="directional"'` works) | `README.md` "Unified command entry"; `HOW_TO_USE.md` §2.5 for the shared flight parameters |
| one flight with a live view | `sbatch/run_webrtc.sh` (builds and preloads `sbatch/eintr_shim.c`, which restarts the epoll waits that the workstation's GPU share governor interrupts every second; without it NVIDIA's stream server doubles its poll buffer until the worker is killed, 2026-10-29); the Dashboard's WebRTC session (`interface/flight_session.py`) | `HOW_TO_USE.md` §1.2, §2.2 |
| the native launcher directly (inside an allocation) | `python -m launchers.run_autonomous --help` (`build_parser` is the single parser the unified CLI reuses) | `code_explain/FUNCTION_GUIDE_AI_read.md` §3.30 |
| the unified CLI, from the workstation or a laptop | `python -m launchers.run_cli --help` (`interface/cli_runtime.py`; remote default source is the shared clone, `JWST_CLI_PROJECT` overrides) | `HOW_TO_USE.md` "Select the source once", §2 |
| the Dashboard | `bash sbatch/run_dashboard.sh` (loopback CPU job; `launchers/run_dashboard.py`, `interface/dashboard/dashboard_workstation.py`) | `HOW_TO_USE.md` §1; `code_explain/DASHBOARD_INTRO.md` §1 |
| the BC five-stage workflow | `python -m launchers.run_cli` with a learning stage, or `python -m launchers.run_bc_workflow`; `autonomous/behavior_cloning/workflow.py` (`run_workflow`) | `HOW_TO_USE.md` §2.3; §6 below |
| PPO training | `python -m launchers.run_ppo_training` (`--scene`, `--iterations`, `--num-envs`, `--gpu-slices`, `--checkpoint`, `--mode recovery`, `--dry-run`, `--config`, `--run-config`) | `HOW_TO_USE.md` "PPO training and interruption recovery"; §6 below |
| the qualification of a checkout (tests, CLI, nine gate flights against the baseline hashes, twelve capability smokes (the last two the perception-gated dwell and its ungated twin), the capture smoke) | `python -m launchers.run_qualify --level 3` (about 25 min when the card is free; `--dry-run` prints every command; `--full` adds the 100-seed gate on both scenes, about 2 h; `--no-publish`, `--branch`, `--window`, `--scratch`, `--poll`, `--gate-spec`); package `qualify/` (`recipe.py` what is flown, `baseline.py` + `baseline.json` the pointer and hashes, `runs.py` reading and judging a flight, `slurm.py` jobs, wrapper, plans and the retries, `capture.py` the capture smoke, `perception_gate_smoke.py` the gate smoke's preflight (spec and the launcher's own settings checks), its judge and its twin's, `perception_gate_spec.json` its pinned shadow spec, `u2_dataset.py` the trajectory dataset, `cli_check.py`, `report.py` the status file and publication) | `qualify/README.md`; `AGENTS.md` §2 |
| a capability measured at the gate's scale (100 seeds with one feature on, metrics against the reference runs, bootstrap intervals) | `python -m launchers.run_qualify --campaign valves` (`delays`, `cw`, `roman`, `propellant-saver`, `coasting`, `close-up`, `all-constraints-with-valves`, and the regional `segment-all`, `segment-mirror`, `segment-structure`, `segment-sunshield`, `segment-bus`, `segment-solar_array`, `segment-antenna`, `segment-sensor`, `segment-mli`); `--reference <folder>` compares with another published run set; table in `qualify/recipe.py` `CAMPAIGNS`; report under `runs/qualify/<head>_campaign-<name>/` | `qualify/README.md` "Campaigns"; `SEGMENT_NBV.md` for the regional ones |
| a gate campaign (100 seeds) | `python -m launchers.run_qualify --level 3 --full` (a submission window of 16 on `batch`; the member QOS allows 24 submitted jobs); the hand-run lane wrapper of the earlier campaigns is kept in the evidence folders (`/data/groups/autonomous/runs/g3-02_gate95_30019d1/lane_v2.sbatch`) | `qualify/README.md`; `autonomous/README.md` "Hard gate" |
| a trajectory dataset for Group 2 (the gate's seeds flown with the U2 handoff on, assembled with the camera transform) | `python -m launchers.run_qualify --u2-export jwst` (`simple`, `roman`; add `--no-publish` from an account that cannot write the team folder); `qualify/u2_dataset.py` (`assemble`, `camera_record`, `private_path_hits`); the dataset lands in the session's `dataset/`, published as `runs/qualify/<head>_u2-export-<scene>/`; ready-made copies in `/data/groups/autonomous/runs/datasets/` | `qualify/README.md` "The Group 2 export"; `interface/group2/GROUP2_DELIVERIES.md` "Run it yourself" |
| an image delivery for Group 2 (a streamed capture flight, the exporter, the shipped validators) | `python -m launchers.run_cli --local --controller scripted --scene jwst --mode webrtc --group2-option both --u2-handoff --gpu-slices 2 --gpu-time-limit 60 --max-steps 2000 --seed 50 --wait`, then `python -m interface.group2.component_gt …` and `python tools/delivery_validation.py .` inside the export; the capture smoke runs this path on every level 3 (`qualify/capture.py`) | `interface/group2/GROUP2_DELIVERIES.md` §1–§2 |
| a region check of a published BC model (component launches, or in-flight command flows) | `python -m launchers.run_cli --region-check MODEL_DIRECTORY` or `--region-dynamic-check MODEL_DIRECTORY` (validate-only process task); teacher-only flows before a model exists: `python -m interface.isaac.region_flow_driver --teacher TEACHER_DIRECTORY --output NEW_DIRECTORY` | `code_explain/EXECUTION_FLOW_AI_read.md` §5.9 |
| the exported JWST viewpoint table that BC viewpoint goals fly | `python -m interface.group1.viewpoint_table --scene-mode jwst` (a workstation CPU job with pxr and the pinned runtime assets; `--check` rebuilds and compares) writes `interface/group1/viewpoint_table_jwst.json` | `code_explain/FUNCTION_GUIDE_AI_read.md` (`interface/group1/viewpoint_table.py`) |
| the R2P paired harness (G3-08) | `python -m r2p_harness.cli plan --scenario jwst_nominal --pairs 1` from `autonomous/src/`, then `autonomous/sbatch/r2p_pairs.sbatch` inside an allocation | `autonomous/src/r2p_harness/README.md` §9 |
| the perception-only paired pilot (G3-08 handoff to Group 2) | `autonomous/sbatch/r2p_perception.sbatch <collected attempt>` inside an allocation (`python -m r2p_harness.cli perception`) | `autonomous/src/r2p_harness/README.md` §9 |
| the camera-only navigation demo (Christian, 2026-10-30) | `autonomous/sbatch/camera_nav/cnav.sh` (the one entry point; `env.sh` holds paths and mounts; one job script per step under `autonomous/sbatch/camera_nav/jobs/`: dataset, train, fly, render, compose, assemble, tests) | `autonomous/src/camera_nav/README.md`; package `autonomous/src/camera_nav/` (`oa/` mission loop, filter, supervisor, PT sensor; `tools/`; `configs/`) |
| the PPO inspection and R2P study of October 2026 (Christian; a research package, not the runtime) | start at `autonomous/docs/ppo_unet_campaign/README.md`; PPO training and the native runtime capsule under `autonomous/src/ppo_unet_campaign/ppo/`, the U-Net bundle tools and the frozen corrected study under `autonomous/src/ppo_unet_campaign/perception/` | `autonomous/src/ppo_unet_campaign/README.md` |
| Full R2P evaluation as a resumable campaign of harness attempts, one per matrix cell (J.2) | `launchers/run_r2p_campaign.py` (`init`, `run`, `finalize`, `status`) → `autonomous/evaluation/r2p_campaign.py` (`init_campaign`, `run_cells`, `finalize`, `summary`); job script `../../sbatch/r2p_campaign_long.sbatch` (long, `--requeue`, USR1 before the limit); tests `tests/autonomous/evaluation/test_r2p_campaign.py` |
| the drift check of a flown trajectory against the Clohessy-Wiltshire reference (E.3) | `python -m launchers.run_drift_check --run <flight directory> --out drift.json` (CPU, reads the recorded applied thrust; exit code 0 when the drift class is met) | §4 below |
| the recognition gap along our flight path under both renderers (Option B, open loop; card 3.0) | `autonomous/evaluation/r2p_along_path.py` (`read_stats` on Group 2's per-capture counts, `read_per_frame` on our scorer's table, `along_path`, `draw_flight`; the delivery folder through `autonomous/evaluation/delivery.py`); HOW_TO_USE "The perception loop's tools" |
| the frames where a model and the truth disagree, by family, renderer and viewing angle, as a folder for Group 2 (card 3.2) | `autonomous/evaluation/r2p_failures.py` (`failures`, `by_view_bin`, `worst`, `panel`; Group 2's azimuth and elevation bins) |
| one camera frame in, one component observation out, in Group 2's adapter record shape (card 2.2) | `interface/group2/live_wrapper.py` (`LiveSegmenter.observe`, the `check` command); the predicted mask beside the truth in a capture archive: `interface/group2/perception_gate.py` spec key `archive_masks` (card 2.3) |
| an offline score of saved runs | `autonomous/evaluation/metrics.py` (`compute_episode_metrics`, `compute_gate_summary`) and `autonomous/evaluation/coverage_validation.py` ("Independent coverage and trajectory checks" in `HOW_TO_USE.md`) | §5 below |

## 2. Where Group 1 enters (scene, zones, vehicle, labels)

| Piece | Their artefact | Our code that takes it | What breaks it |
| --- | --- | --- | --- |
| Scene geometry (JWST v2, Roman v3) | published asset versions, frozen for us in the runtime snapshot `/data/groups/autonomous/runs/g3_runtime_20261003` | `interface/group1/group1_adapter.py` (`mount_group1_scene`) through the text wrappers `interface/group1/group1_scene/{jwst,roman,solar}_scene.usda`, whose `@locked:…@` tokens `interface/group1/asset_baseline.py` (`bind_scene_assets`) rewrites in memory | a byte change in any locked file: `interface/runtime_assets.json` (schema `jwst-runtime-dependencies-v1`, 429 files) is bound to the SHA-256 of `interface/group1/asset_lock.json` (161 files); verification in `interface/runtime_assets.py` and `asset_baseline.py`; failure is fatal at start-up |
| Safety zones (keep-out, standoff, outer range) | five `Zones/*` sphere prims inside the scene | `group1_adapter.py` (`read_group1_scene_spec`, `mission_config_from_group1`) → `autonomous/environment/task_rules.py` (`derive_config_from_scene_zones`); the common centre becomes the mission origin | re-authored prims, missing `zone:derivedRadiusMeters`, offset centres |
| Inspector vehicle (mass, inertia, actuation, camera) | `inspector_microsat` v2 and its `inspector_spec.yaml` | `interface/group1/group1_scene/inspector_profile.json` (profile `g3-inspector-162kg-v1`, carries the spec hash) → `interface/group1/group1_inspector.py` (`inspector_mission`, idempotent; `configure_inspector`; `PHYSICS_PROFILE` identity consumed by BC checkpoints) | editing the profile without regenerating it from the spec; `inspector_mission` refuses a mode change on a configured mission |
| Semantic labels and regions | surface registries published with the scene | `interface/group1/group1_survey.py` (`read_surface_survey`, `REGION_CLASSES`) → optional `RegionalInspection`, `surface_exposure.py` and `surface_survey.py`; fresh tasks use `inspection_mode=segment_total_nbv` | a renamed class or registry shape |
| Camera intrinsics | in the spec | applied from the profile in `group1_inspector.py`; the aim point is measured from render bounds in `group1_adapter.py` | a geometry edit moves the aim silently |
| Solar system (optional) | Group 1 solar data | `interface/group1/group1_solar_system.py`, `group1_solar_dynamics.py`; off for JWST and Roman | |

Tests that pin this: `tests/interface/group1/`, `tests/interface/test_runtime_assets.py`. Documents: `interface/group1/README.md`, `interface/group1/group1_scene/README.md`, `code_explain/EXECUTION_FLOW_AI_read.md` §3.1 and "Pinned runtime resolution". Their side: `digital_twin/README.md`.

## 3. Where Group 2 leaves and enters (capture, handoff, perception slot)

| Piece | Our code | Contract | Switch |
| --- | --- | --- | --- |
| Paired rasterized / path-traced captures with truth state | `interface/group2/group2_capture.py` (`Group2Capture`), attached by `interface/isaac/isaac_simulation_adapter.py`; storage and retention in `interface/group2/group2_storage.py`; one-shot photos in `interface/group2/manual_capture.py`; the path-traced wait and render profiles (`capture.pt_wait`, `capture.render_profile`) in `interface/group2/render_profiles.py` | Group 2's generation code pinned in `interface/runtime_assets.json` (`group2_factory`: `factory/replicator.py`, `factory/class_labels.py` under the Factory root) and `synthetic_schema_v2.json`; the hash constants `FACTORY_SHA256`, `FACTORY_LABELS_SHA256`, `GROUP2_SCHEMA_SHA256` sit at the top of `group2_capture.py` | run-config `capture` section; capture needs a viewport (WebRTC or `--viz kit`), headless lanes produce no images |
| U2 handoff package (flight records for Group 2) | `interface/group2/u2_recording.py` (`U2FlightRecorder`), started from the adapter; validators `interface/group2/u2_validation.py` (pins the telemetry schema) and `u2_native_validation.py`; `interface/group2/u2_handoff.py`. Origin: David Trott's provisional package (merge request !1, commit `dc3cf8be`, 2026-09-30: generator, validator, consumer example, synthetic fixtures and 24 tests), integrated by Haibin into `BC_V2`; see `README.md` "Flight delivery packages for Group 2" and `code_explain/COMPLETED_WORK.md` | `truth_state.csv`, `observations.csv`, `commands.csv`, `events.csv`, `contract.json`, `manifest.json` | run-config `u2_handoff` (default off) |
| Portable Option A / Option B deliveries for Group 2 (export, shipped validator, how-to with both pose conventions) | `interface/group2/delivery_export.py` (`export_delivery`, `portable_paths`), `interface/group2/delivery_validation.py` (`validate_delivery`, copied into every export as `tools/delivery_validation.py`), guide `interface/group2/GROUP2_DELIVERIES.md` |
| What a delivery or package may not contain | no workstation path anywhere in its text: `delivery_export.portable_paths` reduces a host path to its basename whether it is a whole value, embedded in a string or a key; the live archive's `manifest.json` names the scene contract by digest (`capture_delivery._scene_identity`); the U2 package copies flight records path-portable with `source_sha256` (`u2_recording._portable_copy`) | the receiving validators read whole files (`delivery_validation.py` `portability.no_host_paths`, `u2_native_validation.py`) | none; `HOST_PATH_ROOTS` lists the roots |
| Finishing a streamed flight | the flight's `status.json` says `completed` before the worker closes the capture archive and the U2 package (minutes for a dense capture: every saved image is hashed); `FlightTasks.control("close_session")` on a running session latches the close and stops the flight cooperatively, cancelling the job only when the worker is idle or starting; `cli_runtime._await_session_close` makes `--wait` return when the worker has left | `interface/flight_session.py` (`SESSION_OPEN`, `read_session`) | `--keep-session` leaves the worker up for another flight |
| Inbound perception (the empty slot) | `launchers/run_autonomous.py` `--observation-source {truth, group2_rt, group2_pt}`; `interface/group2/group2_adapter.py` (`PerceptionStateEstimate`, `PERCEPTION_STATE_SCHEMA_VERSION`), not wired into the environment; `sbatch/run_batch.sbatch` refuses `group2_*` sources | nothing produces or consumes an estimate yet; Group 2's `observation_contract_v1.json` is pending Group 3 acceptance | to wire: replace the truth `TargetRelativeState` before `build_policy_observation` (`autonomous/environment/definitions.py`) in the adapter, lift the wrapper guard, record `runtime.observation_source` in the manifest, add fake-estimator tests |
| Perception-gated dwell (opt-in, G3-08/G3-09 pilot): a frozen Group 2 model reading the flight's own capture image gates one Scripted dwell decision | `interface/group2/perception_gate.py` (`PerceptionGate`, `require_gate_settings`, `load_spec`), the pure rule `interface/group2/perception_gate_rule.py`, the wrapper `interface/group2/perception_gated_controller.py`; attached by `_IsaacFlightRun._start_perception_gate` in `interface/isaac/isaac_simulation_adapter.py`; launcher flags `--perception-gate`, `--perception-stream` in `launchers/run_autonomous.py`. Tests: `tests/interface/group2/test_perception_gate.py`, `test_perception_gate_rule.py`, `test_perception_gated_controller.py` | spec `group3-perception-gate-spec-v1` written by the R2P harness (`autonomous/src/r2p_harness/perception_gate.py`); ledgers `metrics/perception_gate.jsonl`, `metrics/policy_inputs.jsonl`; manifest `runtime.perception_gate` | the two launcher flags, absent by default (`argparse.SUPPRESS`); `autonomous/src/r2p_harness/README.md` §1, §8, §9 |
| U3 adapter contract (pinned adapter API, minimal report schema, integration receipt) | `interface/group2/u3_contract.py` (`ADAPTER_API_VERSION`, `REPORT_SCHEMA_VERSION`, `build_report`, `round_trip`); guide `interface/group2/U3_ADAPTER_CONTRACT.md` | `interface/group2/u3_adapter_api.json` (pin), `interface/group2/u3_report_schema.json`; the receipt file from `python -m interface.group2.u3_contract receipt` | bump `ADAPTER_API_VERSION` and add a pin when the adapter surface changes |

Tests: `tests/interface/group2/`, `tests/integration/test_inspection_capture.py`, `tests/integration/test_u2_flight.py`. Documents: `interface/group2/README.md`, `code_explain/EXECUTION_FLOW_AI_read.md` §3.3. Their side: `benchmark/README.md`; the shared R2P artefact templates `autonomous/interface/failure_taxonomy.md` and `autonomous/interface/raster_vs_path_traced_eval.csv`.

## 4. The flight core: configuration, state, step, phases

| Question | Where |
| --- | --- |
| What a run can be configured with | `interface/run_config.py`: schema `jwst-run-config-v11`, defaults (`_build_default_config`), ranges, `validate_config`, `apply_to_args` (saved JSON → explicit CLI → `--set FIELD=JSON`), `mission_config` (config → `FreeFlyerConfig`). New knobs go here first. Tests: `tests/interface/test_run_config.py` |
| The mission parameters | `autonomous/environment/definitions.py`: `FreeFlyerConfig` (41 fields, validated in `__post_init__`), `RewardWeights`, `MissionPhase`, `PHASE_NAMES`, `OBSERVATION_VERSION` (the 18-value state vector, built by `build_policy_observation`), `TargetRelativeState` |
| One control step | `autonomous/environment/inspection_environment.py` (`InspectionEnvironment`: `reset`, `build_policy_observation`, `get_controller_inputs`, `prepare_action`, `step`, `request_flight_command`, `flight_state`, manual control and recovery methods); the episode loop and operator-command boundaries in `autonomous/environment/flight_loop.py` (`run_inspection`) |
| Phases, violations, termination codes, zone geometry | `autonomous/environment/task_rules.py` (`MissionEvaluation`, `compute_termination_codes`, `episode_success`, `FLIGHT_COMMAND_PHASES`, `derive_config_from_scene_zones`) |
| Where to look next, coverage, patrol after 100 % | `autonomous/environment/nbv_planner.py` (`NBVPlanner`); regional survey `autonomous/environment/surface_survey.py` |
| Batched viewpoint goals (GPU BC batches only) | `autonomous/environment/viewpoint_goals.py` (`ViewpointGoals`: arrival, dwell, timeout, navigation/pointing/target-attitude overrides); `request_viewpoint_goal`, `clear_viewpoint_goal`, `attitude_polar_cap` and the `viewpoint_camera` argument of `InspectionEnvironment` in `inspection_environment.py`; the controller-input keys `region_mode`, `target_attitude_valid`, `target_attitude`; jsonl-only fields `VIEWPOINT_STEP_FIELDS`, `VIEWPOINT_EVENT_FIELDS`, `SUPERSEDED_STEP_FIELDS` in `definitions.py`; torch twins `aim_camera_rotation_batch`, `pole_guided_optical_up` in `surface_survey.py`. Tests: `tests/autonomous/environment/test_viewpoint_goals.py` |
| Comms delays (D.3): observation and command delays | `FreeFlyerConfig.observation_delay_steps` and `command_delay_steps` (`autonomous/environment/definitions.py`, default 0); the delayed-observation history and the command queue in `autonomous/environment/inspection_environment.py` (`build_policy_observation`, `request_flight_command`, `_deliver_due_commands`, `_apply_flight_command`, `delivered_commands`); launcher flags `--observation-delay-steps`, `--command-delay-steps` (`launchers/run_autonomous.py`), applied in the bridge's `build_environment_config`; recorded in `manifest.json` under `mission`. Tests: `tests/autonomous/environment/test_comms_delay.py`, `tests/interface/isaac/test_isaac_simulation_adapter.py` |
| Relative motion about the target (E.1) and the drift check (E.3) | `autonomous/environment/relative_dynamics.py` (Clohessy-Wiltshire terms `cw_acceleration`, closed form `cw_closed_form`, `rk4_trajectory`, `compare_trajectories`, `mean_motion_from_period`); mission fields `relative_motion_model` (`none`/`cw`), `cw_mean_motion_radps`, `hill_radial_axis_xyz`, `hill_along_track_axis_xyz` (`definitions.py`); the force `InspectionEnvironment.relative_motion_force` added per physics substep in `interface/isaac/isaac_physx_bridge.py` (`_apply_action`), kept out of thrust, effort and the ledger; launcher flags `--relative-motion`, `--cw-mean-motion-radps` / `--cw-orbit-period-s`, `--hill-radial-axis`, `--hill-along-track-axis`, translated by `interface/run_config.py` (`relative_motion_settings`); the replay `autonomous/evaluation/drift_check.py` and `python -m launchers.run_drift_check --run <flight> --out drift.json`. Tests: `tests/autonomous/environment/test_relative_dynamics.py`, `test_milestone_e.py` |
| Physics of the vehicle: ideal versus valve model (D.1) | `autonomous/environment/thruster_actuation.py` (28-valve model, minimum impulse, saturation, `command_delay_s`, propellant); `autonomous/environment/flight_math.py`; optional Solar forces `autonomous/environment/orbital_dynamics.py`; the switch is `--published-thrusters` (Group 1 only, `launchers/run_autonomous.py`) → `inspector_mission(..., use_published_thrusters=True)` in the bridge's `build_environment_config`; with valves on, `interface/run_config.py` (`mission_config`) stops the UI force/torque from overriding the envelope and caps speed limits at what the valves can brake from. Tests: `tests/autonomous/environment/test_milestone_d.py` |
| Controllers (all expose `reset(mask=None)` and `act(**inputs)`) | `autonomous/controllers/scripted_controller.py`, `manual_controller.py`, `bc_controller.py`, `ppo_controller.py`; the BC learning teacher `guided_scripted_controller.py` (regional braking shared with the live Segment controller through `segment_scripted_controller.arc_braked_tangent`); registry `interface/policy_registry.py`; Isaac factories `interface/isaac/isaac_policy/{isaac_scripted,isaac_bc,isaac_ppo}.py`; Dashboard descriptors `interface/dashboard/dashboard_policy/` |
| Where Isaac is touched (and nowhere else) | `interface/isaac/isaac_physx_bridge.py` (`build_environment_config`, the Isaac Lab env), `isaac_simulation_adapter.py` (`run_isaac_simulation`, Live session, manual controls, capture, U2), `isaac_scene_loader.py`, `isaac_camera_display.py`, `isaac_contact_monitor.py`, `isaac_flight_controls.py`, `native_flight_runner.py` (learning flights), `region_flow_driver.py` (region check flows), `runtime_bootstrap.py` |
| Shared control names, units and grids | `autonomous/environment/parameter_settings.py` (`experiment_mission` applies an experiment plan) |

Extension recipes with anchors: a telemetry column, metric and gate check; a controller; a termination code or phase; flying without Isaac in a test (`tests/autonomous/environment/test_inspection_environment.py` shows how): `code_explain/FUNCTION_GUIDE_AI_read.md` §3.1–3.9 and `README.md` §4.

## 5. Reward, scoring, gate and the recorded artefacts

| Question | Where |
| --- | --- |
| The reward function | `autonomous/environment/task_rules.py` `compute_reward(gained_patches, standoff_error_m, translation_effort_ns, evaluation, inspection_started, weights, attitude_effort_nms, maneuver_step, maneuver_reward, angular_velocity_violation)`; the per-episode return is recorded as `episode_return` and `maneuver_reward` in `episodes.csv`; schema name `jwst-phase-maneuver-reward-v2` in the manifest (`autonomous/evaluation/recorder.py`) |
| The weights and their defaults | `RewardWeights` in `autonomous/environment/definitions.py`: coverage 10.0, standoff 0.5, effort 0.05, safety 50.0, speed 0.5, attitude_effort 0.5, and ±10.0 for hover / abort success and failure |
| Tuning the weights without editing code | the `reward` section of the run configuration (`interface/run_config.py`: default `asdict(RewardWeights())`, ranges `REWARD_RANGES`, applied in `mission_config` as `reward_weights=RewardWeights(**config["reward"])`); Dashboard "07 / Reward & scoring" (`code_explain/DASHBOARD_INTRO.md` §3) and `--set 'reward.coverage=…'` on the CLI. Scoring changes affect reported reward and learning, not the scripted controller's decisions |
| Propellant and delta-v accounting (D.4, D.5) | `autonomous/evaluation/propellant_ledger.py` (`EpisodeLedger`, `LEDGER_FILE` = `propellant_ledger.csv`, `LEDGER_STEP_FIELDS`, `tsiolkovsky_delta_v`, `constant_burn_reference`); advanced once per control step in `inspection_environment.py` (`_advance_propellant_ledger`, `_ledger_telemetry`; the reserve retreat in `_check_propellant_reserve`, field `propellant_reserve_fraction`, termination `propellant_reserve`; deadbands in `scripted_controller.py` `act` and `torque_for_attitude`, tests `tests/autonomous/environment/test_propellant_management.py`); written by the recorder beside `episodes.csv` (one row per episode) and carried per step in `telemetry.jsonl`; `manifest.json` describes it under `propellant_ledger`. `telemetry.csv` and `episodes.csv` keep their exact column sets. Fields are empty under ideal actuation, which has no tank. Tests: `test_milestone_d.py` |
| Ending a flight at the coverage target (`stop_on_coverage_target`, off by default) | the field and its refusals in `FreeFlyerConfig` (`autonomous/environment/definitions.py`); the rule in `inspection_environment.py` `_coverage_target_stop` (code `MISSION_SUCCESS` on the success row, `terminated` raised after the snapshot); the top-level run-config key with `_validate_stop_on_target` and `refuse_stop_on_target` in `interface/run_config.py`; the launcher flag `--stop-on-coverage-target`; the learning refusals in `learning_requests.teacher_flight_config`, `p1_automl_search.validate_settings`, `interface/isaac/native_flight_runner.py` and the PPO request check `normalize_request` in `autonomous/ppo/training_config.py` (so submission, `--dry-run` and the GPU plan refuse it before any job); tests `tests/autonomous/environment/test_stop_on_coverage_target.py`; qualification smoke `smoke-stop-on-target` (`qualify/runs.py` `stop_on_target_reasons`); operator notes `HOW_TO_USE.md` §2.5 |
| Per-step and per-episode metrics | `autonomous/evaluation/metrics.py` (`OnlineEpisodeMetrics`, `compute_episode_metrics`, `compute_gate_summary`); independent coverage and trajectory checks `autonomous/evaluation/coverage_validation.py` |
| The gate | `compute_gate_summary` → `gate.json` (`applicable`, `gate_green`, `reason`, twelve named checks: safety failure, episode count, nominal and abort episodes present, zero keep-out / corridor / velocity / angular / range violations, 100 % abort success, standoff MAE within 5 %, nominal coverage floor, plus collisions when a monitor exists); read `applicable` first, `gate_green` is `None` for regional or assisted runs. The recorded bar: `AGENTS.md` §7 |
| Recorded files and every column | `autonomous/evaluation/recorder.py` (`FlightRunRecorder`: `telemetry.csv`/`.jsonl` schema `jwst-telemetry-v13`, `episodes.csv` schema `jwst-episode-metrics-v14`, `inspection_tasks.json` schema `jwst-inspection-tasks-v2`, `manifest.json` with `source_sha256`, `status.json`, `gate.json`); column reference `code_explain/EXECUTION_FLOW_AI_read.md` §4.3–4.4 and fresh visit contract `SEGMENT_NBV.md`; schema constants and Group 2 accepted-version pins must move together |
| Sizing an R2P sweep matrix from measured cost (pilot I.2, full evaluation J.1) | `autonomous/evaluation/sweep_plan.py` (`measured_cost` from a harness attempt, `validate_config`, `plan_matrix`, `write_plan`; refuses fewer than `R2P_EVAL_EPISODES` per cell and evaluation seeds that overlap training seeds); proposal `autonomous/evaluation/sweeps/r2p_pilot_v1.json`; tests `tests/autonomous/evaluation/test_sweep_plan.py` |
| Tests that pin scoring | `tests/autonomous/environment/test_task_rules.py`, `tests/autonomous/evaluation/`, `tests/integration/test_maneuver_scoring.py` |

## 6. Learning: data, models, PPO

| Question | Where |
| --- | --- |
| A free-text note on every job we submit (`JWST_JOB_NOTE`, stored in the job's `Extra` field for administrators and agents who read a job record before acting on it, 2026-11-03) | `gpu/slurm_jobs.py` `job_command`; `qualify/slurm.py` `job_note` in `tests_job_argv`, `flight_job`, `cpu_step_argv` |
| The QOS our jobs run under (`JWST_JOB_QOS` → `--qos`, 2026-11-04) and the qualification tool's lanes (`JWST_QUALIFY_BATCH_PARTITION` for the gate flights, `JWST_QUALIFY_TESTS_PARTITION` for the tests job and CPU steps) | `gpu/slurm_jobs.py` `job_command`; `qualify/slurm.py` `job_qos`, `lane`; `launchers/run_qualify.py` `fly_gate_set` and the level-3 flights ask `lane("BATCH")` |
| Behaviour cloning pipeline | `autonomous/behavior_cloning/workflow.py` (`run_workflow`: p1 teacher search → p2 collect → p3 train / AutoML → p4 DAgger → p5 validate); stage modules `p1_automl_search.py`, `p2_collect_demonstrations.py`, `p2_dataset.py`, `p3_automl_search.py`, `p3_train.py`, `p4_dagger.py`, `p5_validate_flight.py` (Stage 5 capabilities: `model_capabilities`); post-publication region checks `p5_region_checks.py`; feedback-sensitivity probes and publication gate `feedback_probes.py` (`probe_feedback_sensitivity` called from `p3_train.py`, `require_feedback_gate` from `p3_automl_search.py` and `p4_dagger.py`); expert relabelling (perturbation primitives shared with the probes, memoryless teacher, training-time copies) `expert_relabel.py`; settings `automl_settings.py`; acceptance limits `flight_evaluation.py`, scenario families, cases and schedulers `flight_cases.py`; the operator's lane settings for the coordinator and stage jobs (`JWST_BC_COORDINATOR_PARTITION`, `JWST_BC_STAGE_PARTITION`, `JWST_BC_STAGE_MAX_MINUTES`, `JWST_BC_ADMIN_STAGES` and companions) are read in `launchers/run_gpu_task.py` and described in `HOW_TO_USE.md` "Which Slurm lane the pipeline's jobs use" |
| Dataset and model contracts | `autonomous/behavior_cloning/bc_model.py`: `INPUT_SCHEMA` (44 stored policy inputs: 18 observation, 8 phase one-hot, 12 guidance, 6 viewpoint guidance), `FEATURE_SCHEMA` (61-value derived state/error frame, `FEATURE_GROUPS`; `FRAME_LAYOUTS` and `frame_layout` serve the 53-value v2 prefix to older checkpoints), `FeatureEncoder`, `mission_from_contract`, `CHECKPOINT_SCHEMA`, `mission_contract` and `contract_hash` (a checkpoint refuses a mission with a different vehicle, actuation or asset baseline); datasets are NPZ shards plus a manifest (`p2_dataset.py`; a per-row `polar_cap` flag; inputs-v1 shards load as Total rows) |
| BC scenario families, counts and viewpoint goals | `autonomous/behavior_cloning/flight_cases.py` (`SCENARIO_FAMILIES` nominal / maneuvers / viewpoint, `scenario_suite`, `episode_count_plan` with `FAMILY_EPISODE_WEIGHTS`, `ScenarioScheduler`, `BatchScenarioScheduler` resolving the viewpoint goals); defaults `SETTINGS`, `available_scenarios` and `learning_episode_plan` in `interface/learning_requests.py`; the exported table `interface/group1/viewpoint_table.py` (build, read, verify, command line) and `interface/group1/viewpoint_table_jwst.json`; batch wiring `batch_viewpoint_table` in `interface/isaac/isaac_bc_search.py` and the table identity in `interface/isaac/bc_search_runner.py`. Tests: `tests/autonomous/behavior_cloning/test_flight_experiments.py`, `tests/interface/group1/test_viewpoint_table.py`, `tests/interface/isaac/test_bc_viewpoint_batches.py` |
| BC capabilities, verification status and region checks | Stage 5 verdicts `model_capabilities` (written to the model's training report; `assess_model` qualifies on `nominal` alone) and the verification status `model_command_support` with `REGION_CHECK_PREREQUISITES`, `CAPABILITY_LABELS`, `BC_FAMILIES` and `BC_ALWAYS_UNSUPPORTED` in `autonomous/behavior_cloning/p5_validate_flight.py`; its cache and receipt readers in `interface/learning_results.py` (`maneuver_support`, `model_checks`); the BC launch settings rule `require_bc_flight_settings` in `interface/flight_control.py`; region checks `autonomous/behavior_cloning/p5_region_checks.py` (`REGION_FLOWS`, `RegionFlow`, `assess_region_static`, `assess_region_dynamic`, `judge_flight`, `region_check_workload`), their Live flights `run_live_flights` in `interface/isaac/native_flight_runner.py` and the in-flight flow delivery `interface/isaac/region_flow_driver.py`. Tests: `tests/autonomous/behavior_cloning/test_region_checks.py`, `tests/autonomous/behavior_cloning/test_validate_flight.py`, `tests/interface/isaac/test_region_flow_driver.py`, `tests/interface/test_maneuver_support.py` |
| Where BC data and models land | per-account output root `/data/scratch/<account>/jwst_output` (`interface/task_storage.py`: `default_output_root`, `learning_root` = `bc/learning`, `model_root` = `bc/model`, `profile_root` = `gpu/profiles`, Group 2 roots under `group2/`); flights of learned policies under `<policy>/flights/<dashboard|cli>/<headless|webrtc>/<task-id>/metrics` |
| PPO training | `launchers/run_ppo_training.py` (`build_parser`, `main`) → `interface/isaac/isaac_ppo_training.py` (`run_training`: Isaac Lab `RslRlVecEnvWrapper` + RSL-RL `OnPolicyRunner`); recipe defaults and request normalisation `autonomous/ppo/training_config.py` (`DEFAULTS`, `normalize_request`, `build_runner_config`, `check_dependencies`); interruption and exact-checkpoint recovery `autonomous/ppo/recovery.py` |
| PPO checkpoints and how a flight loads them | a run directory holds `model_<n>.pt`, `params/agent.yaml` and `training_manifest.json`; `autonomous/controllers/ppo_controller.py` (`checkpoint_files`, `PPOFlightController`) loads them; `interface/isaac/isaac_policy/isaac_ppo.py` is the factory; the observation is the 18-value state (`OBSERVATION_VERSION`), no images |
| Long PPO training that survives requeue (campaign of resumable segments), curves CSV | `launchers/run_ppo_campaign.py` (`init`, `run`, `status`, `curves`) → `autonomous/ppo/campaign.py` (`next_segment`, `latest_checkpoint`, `apply_retention`, `run_campaign`, `export_curves`); job script `sbatch/train_ppo_long.sbatch` (long partition, `--requeue`, USR1 before the limit); tests `tests/autonomous/ppo/test_campaign.py` |
| What PPO optimises | the same `compute_reward` as every controller (§5), through the Isaac Lab environment in `isaac_physx_bridge.py`; a `--run-config` JSON carries the scene, mission and reward weights |
| Tests | `tests/autonomous/behavior_cloning/`, `tests/autonomous/controllers/`, `tests/autonomous/ppo/`, `tests/launchers/test_run_ppo_training.py`, `tests/integration/test_learning_workflow.py` |
| Documents | `README.md` "BC five-stage workflow and output layout", `HOW_TO_USE.md` §2.3 and the PPO section, `code_explain/EXECUTION_FLOW_AI_read.md` §5, `autonomous/README.md` (core) |

## 7. The front end and the Dashboard

| Question | Where |
| --- | --- |
| Page and scripts | `interface/dashboard/dashboard_static/`: `index.html`, `app.js` (page state and API calls), `parameters.js` (form bounds from the server), `flight_controls.js` (operator commands), `bc_workbench.js` + `bc_workbench.css`, `charts.js`, `telemetry.js` (display decimation only), `handoff_view.js`, `stream_state.js`, `viewer.html` / `viewer.js` (WebRTC client), `style.css`; vanilla JavaScript, no build step |
| HTTP API | `interface/dashboard/dashboard_web.py` (loopback only, same-uid check, per-process token on POST; `GET /api/health`, `/api/config`, `/api/runs…`, `/api/learning…`; `POST /api/runs`, run control, learning requests) |
| What the API hands to workers | the file protocol in `interface/flight_tasks.py`, `flight_session.py`, `flight_control.py` (task records, Live session, operator commands as JSON files polled by the worker), `interface/task_storage.py` (roots, task ids `YYYYMMDD_HHMM_<label>_NNNN`), `interface/workstation_backend.py` (submits Slurm jobs), `interface/dashboard/dashboard_workstation.py` (the CPU API job) |
| Per-controller form descriptors | `interface/dashboard/dashboard_policy/{dashboard_scripted,dashboard_bc,dashboard_ppo}.py` |
| Adding a setting bound to a run-config field | form binding in `app.js`, descriptor or `native_form_fields` in `run_config.py`, a validation range, the saved-JSON round trip; the Dashboard has no continuous toggle, so it never produces gate flights |
| Adding a flight command | `flight_control.py` (command names and parameters), the worker side in `inspection_environment.py` (`request_flight_command`, `FLIGHT_COMMAND_PHASES` in `task_rules.py`), a button in `flight_controls.js` |
| Adding a read-only card (for example qualification status) | one GET route in `dashboard_web.py` reading a fixed JSON file, a `<section>` in `index.html`, a periodic fetch in `app.js`, one test with the HTTP test client in `tests/interface/dashboard/` |
| Tests | `tests/interface/dashboard/`, `tests/interface/test_flight_tasks.py`, `test_flight_session.py`, `test_flight_control.py`, `test_workstation_backend.py`, `tests/sbatch/test_run_dashboard.py` |
| Documents | `interface/dashboard/README.md` (module organisation, start-up, files and validation), `code_explain/DASHBOARD_INTRO.md` (every control in page order), `README.md` §3 |

## 8. Operations: wrappers, Slurm, GPU plans, outputs

| Question | Where |
| --- | --- |
| The shell doors | `sbatch/run_batch.sbatch` (headless flight, env-driven, `umask 077`), `sbatch/run_webrtc.sh` (Live), `sbatch/run_dashboard.sh`, `sbatch/run_gpu.sh` (coordinate / measure / work modes for the managed path); the wrappers forward variables only when set (`[[ -v VAR ]]`), so an unset variable never overwrites a saved JSON |
| GPU plans and limits | `gpu/gpu_plan.py` (measurement, `select_plan`, `official_plan_comment` calling the site's `jwst-gpu-plan`), `gpu/gpu_limits.py` (account caps; the account's pool grants and lane checks `granted_pool`, `cpu_only_partitions`, `validate_resources`), `gpu/slurm_jobs.py` (`SlurmJobs`: submit and observe owned jobs); `launchers/run_gpu_task.py` | 
| Unified CLI internals | `interface/cli_runtime.py` (request JSON `{"argv": [...], "config"?: {...}}`, result/history/playback operations, the argument allow-lists), `launchers/run_cli.py` (remote default project) |
| Output roots and task ids | `interface/task_storage.py`; `HOW_TO_USE.md` "Shared source and personal outputs" (layout: `scripted/<dashboard|cli>/<headless|webrtc>/<task-id>/metrics`, `bc/learning`, `bc/model`, `gpu/profiles`, `group2/`) |
| Exit codes and the launcher-step fault | the native launcher's gate exit code (`--require-green`) in `launchers/run_autonomous.py`; a Slurm step can end with exit 0 before the flight finishes, so completion is read from `status.json` (`state: completed`) |
| Slurm behaviour that lost flights (all handled in the tool since 2026-10-19) | a `batch` flight preempted by any account's `interactive` job is requeued and restarts from the top: the generated wrapper clears its run directory first (`qualify/slurm.py` `FLIGHT_WRAPPER`, `SLURM_RESTART_COUNT`, `--open-mode=append`); the Isaac startup abort (launcher exit 134 within a minute, no `status.json`, about one flight in 700) is re-flown once and recorded under `retries` (`slurm.startup_abort`); a submission refused on the QOS cap waits a minute and retries (`Slurm.submit`); a BC coordinator (`jwst-gpu-prepare`) that Slurm requeues continues in its stage folder, re-attaching to a running or completed stage job and resubmitting a failed one as an explicit resume (`launchers/run_gpu_task.py` `coordinate`, 2026-11-03) |
| Facts about the scheduler and the CLI | the plan gate exempts `interactive` GPU requests up to 180 minutes (longer ones need a measured plan in `--comment`); the CLI (`run_cli --local`) started inside a non-`cpu` allocation without `gres/shard` refuses to start ("no verified GPU shard budget"): run it from a login shell or unset the `SLURM_*` variables first (`qualify/capture.py` `cli_environment`); a streamed flight and a learning job cannot run on one account at once (`interface/flight_tasks.py`, which looks under the CLI's output root; the capture smoke therefore gives the CLI a root of its own, `capture.cli_environment(output_root=...)`, so a member's training elsewhere does not block level 3); per member 6 GPU slices, 12 running and 24 submitted jobs per QOS, 96 GB across running GPU jobs |
| Tests | `tests/sbatch/` (runs the real wrappers with stub `salloc`/`srun`/`python` through the `launch` fixture), `tests/gpu/test_gpu_management.py`, `tests/launchers/`, `tests/interface/test_task_storage.py`; `tests/integration/test_package_layout.py` asserts literal wrapper lines, update it with the wrapper |

## 9. Tests: layout, fixtures, what is faked

- Run from the package root: `python -m pytest -q -p no:cacheprovider` (1,799 tests on the baseline, about 2.5 minutes on the workstation CPU lane). No test starts Isaac Sim, Slurm, `nvidia-smi` or the site plan tools; all are faked. About 35 files import `torch`; some need `pxr` and skip without it.
- Layout mirrors the package: `tests/autonomous/{environment,controllers,evaluation,behavior_cloning,ppo}/`, `tests/interface/{dashboard,group1,group2,isaac}/` plus flat interface tests, `tests/launchers/`, `tests/gpu/`, `tests/sbatch/`, `tests/integration/` (CPU end-to-end flights through the real recorder), `tests/docs/` (this index), `tests/qualify/` (the qualification tool against a fake scheduler), `tests/native_c5/` (GPU safety cases run by hand, see its README, not pytest).
- Fixtures: `tests/conftest.py` (`manager`: fake Slurm transport; `launch`: runs the real shell wrappers with stub binaries that log through `G3_FAKE_BIN` and `G3_*_LOG`), `tests/helpers.py` (`row`, `state`, `recorder`, `checkpoint_bundle`, `native_environment_config_builder`).
- Adding a test: put it next to the module's tests, use the helpers, and keep it independent of the network and `/data` so it runs anywhere; tests hard-code the 44-input/61-value BC frame (and the 53-value v2 prefix, pinned by golden frames in `tests/autonomous/behavior_cloning/data_bc_v3`) and the schema version strings on purpose, so a schema change must update them in the same merge request.
- The harness has its own suite: `autonomous/src/r2p_harness/tests/` (skips without real probe artefacts under `R2P_TEST_PROBE_ROOT`).
- The camera navigation demo's tests are scripts, not pytest modules: `autonomous/src/camera_nav/tests/`, run inside the Isaac container by `autonomous/sbatch/camera_nav/jobs/tests.sbatch`.
- The PPO and R2P study package has one pytest module, `autonomous/src/ppo_unet_campaign/perception/tests/test_bundle_tools.py`; the rest of that package is documented procedures.

## 10. Assets, pins and physics model files

| Item | File | Who may change it |
| --- | --- | --- |
| Pinned runtime dependencies (429 files, bound to the lock) | `interface/runtime_assets.json`, verified by `interface/runtime_assets.py` | regenerated when a new frozen baseline is adopted (a team decision); `autonomous/behavior_cloning/runtime_dependencies.py` carries the learning-side pins |
| Group 1 asset lock (161 files) | `interface/group1/asset_lock.json`, `interface/group1/asset_baseline.py` | same |
| Vehicle profile | `interface/group1/group1_scene/inspector_profile.json` (`g3-inspector-162kg-v1`; regenerated from the spec rather than hand-edited; the resolution of the 2026-10-06 merge conflict took this file) | G3-04 / G3-02 leads with Group 1 |
| Scene wrappers | `interface/group1/group1_scene/{jwst,jwst_eval,roman,solar}_scene.usda`, `inspector.usda`, `solar_system.usda`; `jwst_eval` reads JWST v3 in place, pinned in `interface/published_assets.json` and verified by `runtime_assets.verify_published_asset` | with Group 1 |
| Simple scene | `autonomous/scenes/simple_scene.usd` (LFS) and `autonomous/scenes/README.md` | Group 3 |
| Thruster certificate | the `thruster_model` section of the profile, consumed by `autonomous/environment/thruster_actuation.py` | with Group 1 |

## 11. Evidence, records and comparisons

- Team record: `/data/groups/autonomous/decisions.md` (date first, authority last). Evidence folders: `/data/groups/autonomous/runs/<name>/` with `runs/<scene>-<seed>/{gate.json,episodes.csv,manifest.json,status.json}`, `lane_logs/`, summaries and a README.
- The baseline pointer the tool compares against: `qualify/baseline.json` (tag, `main` commit, evidence folder, per-run SHA-256 of `telemetry.csv` and `episodes.csv`); the convention is to replace it through a merge request.
- Current baseline and its evidence: tag `baseline-2026-10-20` on `8f0e083`, `/data/groups/autonomous/runs/qualify/8f0e083/` (200 flights, both scenes, byte-identical to the 2026-10-16 set; decided 2026-10-21). Earlier: `baseline-2026-10-16` on `3ad89ae` with `runs/qualify/3ad89ae/`; `baseline-2026-10-06` on `9f2cc35` with `g3-02_gate95_main_9f2cc35/`; `g3-02_integrate_29caacd/`, `g3-02_gate95_30019d1/`, `g3-02_signoff_bcv2_30019d1/`, `g3-02_gate_2026-09-30/` (the previous vehicle and scene).
- Published qualification layout: `/data/groups/autonomous/runs/qualify/<head>/` for a qualification, `<head>_campaign-<name>/` for a campaign, `<head>_u2-export-<scene>/` for a trajectory export (each with `latest.json`, `summary.md` and the small files of every run; `runs/smoke-capture/capture.json` for the capture smoke). Ready-made trajectory datasets for Group 2: `/data/groups/autonomous/runs/datasets/flight_trajectories_<scene>/v1/` with a README.
- First regression check between two heads: `cmp` of `telemetry.csv` and `episodes.csv` for the same seed; they are byte-identical when the flight code is unchanged. Second: `manifest.json` `source_sha256` tables and `mission` fields.
- Weekly reports and the issue board live on Gwen's GitLab project; the task glossary with owners is in `AGENTS.md` §7.

## 12. Historical pending-branch snapshot (2026-10-06)

Closed on 2026-10-19: every branch below is merged or superseded; the list stays as history. Still open from the follow-ups: the browser level, the BC playback smoke and the nightly run.

This list records the October 6 state. Current qualification commands are in section 1 and `qualify/README.md`;
the retired two-region smoke below has been replaced by optional component inspection and its separate regional gate.

- `gwen-sarapata/run-report`: `autonomous/evaluation/run_report.py` and `launchers/run_report.py` (safety report with the R2P gap and bootstrap intervals), `autonomous/evaluation/training_provenance.py`, `launchers/record_training_env.py`.
- `jcirone/g3-04-latency-knob` (historical, to be re-implemented on `run_config`): a launcher knob for `latency_steps`.
- Qualification tool follow-ups: the browser level (Dashboard through Playwright from a member's PC), a BC playback smoke once a team-readable checkpoint is published, a coverage bar for the `regions` smoke once its first flights are recorded, and a nightly run (the box reads the NVIDIA fork, updated by hand after each merge).
- R2P harness fixes (Justin): the pin reader in `autonomous/src/r2p_harness/identity.py` and a pinned `survey_mode`.
- Merged through `integrate/milestones-d-e` (Gwen's D.1, D.3, D.4, D.5, E.1, E.3 work): see §4, §5 and §1; the Dashboard and unified CLI do not expose the new flags yet.

## 13. Keeping this index true

This file and `AGENTS.md` describe how the code base is laid out today; they are shared awareness, not rules, and the usual way to change them is a merge request. When a change moves, renames or removes anything named here, update the entry in the same change; `tests/docs/test_agent_index.py` fails on a path that no longer exists, which is a helper for keeping the pointers accurate and can be adjusted like any test. When you add a module, a launcher, a schema or a wrapper variable, add one line to the matching table. Keep entries as pointers; the explanation belongs in the linked document.

## Optional BC GPU batches and recovery

- Search proposals, baseline gate and recoverable ask/tell: `autonomous/behavior_cloning/p1_automl_search.py`.
- Batch request/receipt identity and resource sampling: `interface/isaac/bc_search_runner.py`.
- Native GPU scene/contact assembly: `interface/isaac/isaac_bc_search.py`.
- Checkpointed process flights: `interface/isaac/native_flight_runner.py` → `isaac_bc_cases.py`;
  `ProcessCasePublisher` snapshots finalized episodes from the original environment/reset lifecycle;
  enabling checkpoints does not select a separate Kit loop.
- Batched control loop, independent completion and bounded telemetry transfer: `autonomous/behavior_cloning/batch_flight.py`.
- Scalar/tensor scheduling, deadlines and case budgets: `autonomous/behavior_cloning/flight_cases.py`;
  the episode hard cap is owned by `autonomous/environment/definitions.py`.
- Explicit tensor surface backend: `TensorSurfaceSurvey` in `autonomous/environment/surface_survey.py`;
  scalar/tensor optics and goal thresholds share constants there. Float64 device BVH traversal is in
  `autonomous/environment/surface_visibility_gpu.py`.
- Per-row deadline API: `InspectionEnvironment.set_episode_step_limit`; completed body retirement/holding:
  `IsaacInspectionEnv.retire_flight_rows` / `hold_retired_flight_rows` in `interface/isaac/isaac_physx_bridge.py`.
- Device-side policy inputs, recovery events and DAgger teacher labels: `autonomous/behavior_cloning/batch_hooks.py`.
- Learning teacher of batch flights, DAgger labels and relabelling: `autonomous/controllers/guided_scripted_controller.py`.
- Exported viewpoint goals: `interface/group1/viewpoint_table.py` → `batch_viewpoint_table` in
  `interface/isaac/isaac_bc_search.py` → `BatchScenarioScheduler` in `flight_cases.py` →
  `autonomous/environment/viewpoint_goals.py`; process flights refuse viewpoint cases.
- Stable cases, stage receipts, source/runtime identity and writer locks: `workflow_checkpoint.py` in the same folder.
- Initialization provenance, epoch generations, optimizer/RNG recovery and worker signal lifetime:
  `training_checkpoint.py`; fixed CPU normalization and injected-budget data placement: `training_data.py`.
- Continuation compatibility and hash preflight: `p3_train.validate_continuation`, called by
  `interface/learning_requests.py` before a new continuation is submitted.
- Stage selection: `launchers/run_bc_workflow.py`; new BC tasks use GPU batching for all flight stages.
  The model checks (`MODEL_CHECK_PURPOSES` in `autonomous/behavior_cloning/workflow.py`: `cpu_compatibility`,
  `region_static`, `region_dynamic`) evaluate one frozen model in a separate process task; purpose/backend
  identities prevent cross-task/cache reuse and keep CPU reports separate from GPU qualification.
- Recovery entry: `LearningTasks.recovery()` / `resume()` in `interface/learning_tasks.py`; CLI and Dashboard
  share eligibility and explicit verification. `learning_results.recovery_summary()` reads saved progress;
  checkpoint owners validate generations/stage receipts rather than duplicating persistence rules.
- Dashboard API: `/api/learning/recovery` verifies a selected history task; `/api/learning/compatibility`
  submits a validate-only CPU check and `/api/learning/region-check` a region check. `task_storage.record_model_validation()` separates purpose/backend records.
- Scalar defaults remain available. Ordinary flights and PPO do not automatically switch backend.

## Coverage views and scoped gate results

- `metrics.load_inspection_history()` validates the optional task sidecar against its run manifest.
- `OnlineEpisodeMetrics` accumulates original coverage, eight historical fractions and fresh visit evidence;
  `compute_regional_gate()` checks every task/visit and `compute_gate_summary()` combines Common/Total/Regional.
- `recorder._build_run_gate()` applies run eligibility without replacing individual task results; episode
  export and merged-flight paths retain the visit sidecar and geometry. CSV schemas remain v13/v14.
- `FlightTasks.get()` exposes the same saved gate, task history and available artifacts to CLI and Dashboard.
- `dashboard_static/telemetry.js` builds independent chart series; `gate_view.js` renders saved verdicts.
- `qualify/runs.py` reads the component evidence, `report.py` publishes it, and `baseline.py` distinguishes
  strict original-field equivalence from byte identity using canonical SHA-256 projection checks.

## Optional regional module (2026-10-15)

`RegionalInspection` owns lazy eight-family geometry, the optional history ledger and planner activation.
Default Total uses the original directional planner and two-family survey. `inspection_task` and
`region_history` use the same validated control-boundary protocol in CLI, Dashboard and Isaac.
`flight_control.available_flight_commands` carries worker permissions to CLI requests, `FlightTasks.get`
and the native panel; do not rebuild regional permissions from the legacy phase table in a UI.
`record_inspection_artifacts` saves geometry on first activation and whenever append-only candidates
advance `candidate_revision`. In `segment_nbv_planner.py`, `update()` counts actual active-region images
in transit; `finishing` retains the component goal after the threshold until a current visible aim sample
and arrival within 1 m are verified. `_repair_candidates()` and `_recover_goal()` bound additional angles
and once-only retries; new commands clear those visit budgets without changing the sample population.
`requested_samples()` keeps the goal's aim sample measurable even after coverage/completion.
`inspection_environment._update_segment_task()` applies the same current-view condition before automatic
Hover, including after Abort/Return. `RegionalEpisodeMetrics` owns fresh-visit evidence and the conditional
regional gate, including declared `completion_view_rule`/`completion_view` facts; common/Total formulas
stay in `metrics.py`. Local checks do not establish all-region 95% capability.
See [controls, outputs and limitations](../SEGMENT_NBV.md).

Measured at the gate's scale since 2026-10-19: `python -m launchers.run_qualify --campaign segment-all` and
`--campaign segment-<family>` fly the gate's 100 seeds with one family (or all eight) selected, continuous, and report the
regional metrics (visits requested and completed, visit coverage, per-family sample coverage, pointing) against the
reference runs; evidence under `/data/groups/autonomous/runs/qualify/<head>_campaign-segment-<name>/`. The results
recorded so far (zero safety events, every abort complete, a single family completing on nominal flights, the eight-family
tour reaching about two families in the episode budget) are in those folders; `SEGMENT_NBV.md` "Measured at the gate's
scale" summarises them.

For regional nearby-view behavior, start with `segment_nbv_planner._nearby_candidates`, `_choose_goal`
and `_best_goal`. Candidate origins follow the existing safe shell; normals only constrain optical
visibility. `update` handles actual target-frame dwell and transit-gain feedback. For manual Hover,
`inspection_environment._update_segment_task` supplies anchor/settling completion eligibility;
`RegionalEpisodeMetrics.append` retains a genuine earlier settling event only for that same Hover/task.
These refinements are local and do not change original Total. Test receipts and ideal-view geometry
comparisons at workspace `outputs/regional_nearby_views_2026-10-15` are not native flight qualification.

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
4096 flight destinations. Gain is ranked against travel and pointing cost, with bounded nearby/full-shell
search and useful retries available for actual residuals. Candidate IDs stay append-only.

`component_clear_v2` requires incidence at most 75 degrees and projected surface resolution at most
0.02 m/pixel: distance / (minimum focal pixels * incidence cosine). Authored sidedness, camera FOV and
full original-mesh occlusion still apply. The legacy `surface_detail_v1` retains its original calculation.
`SurveyGeometry.visible_samples` and `visible_sample_pairs` share the scalar optical predicate;
`TensorSurfaceSurvey` implements the same rule for tensor observations.

`surface_survey.aim_camera_rotation` includes the rotated camera mounting offset and fixed goal optical
up. Both predictions and `SegmentScriptedFlightController` use this calibrated attitude. Only active
regional Inspect/Hover rows use it; other phases and Total delegate to the original controller. Existing
torque limits, braking, speed, safe radius and episode length are unchanged. Predicted visibility never
adds coverage; actual camera observations and final arrival/Hover evidence remain necessary.

