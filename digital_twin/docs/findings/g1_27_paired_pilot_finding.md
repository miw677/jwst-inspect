# G1-27 Paired Pilot Finding

- **For:** Arthur Perotti (`apmc5`), release owner, and the Benchmark and Autonomous Inspection groups, who choose a render arm per task.
- **From:** our team (Digital Twin), task card G1-27.
- **Run of record:** `paired_replay_v1`, Slurm job 12616, sealed at `/data/groups/digital_twin/records/runs/render_fidelity_regression/paired_replay_v1__20261009T062702Z__apmc5__65eb46`.

## Contents

- [1. Finding](#1-finding)
- [2. What Was Replayed](#2-what-was-replayed)
- [3. Agreement Between Arms](#3-agreement-between-arms)
- [4. Settings Lock And Sensor Record](#4-settings-lock-and-sensor-record)
- [5. Limits](#5-limits)
- [6. Evidence](#6-evidence)

## 1. Finding

One fixed survey trajectory, replayed through the path tracer, RTX Real-Time and nvdiffrast twice each, yields the same scene state in every arm: semantic labels agree on at least 99.98 percent of pixels between nvdiffrast and the path tracer and exactly between RTX Real-Time and the path tracer, depth agrees within 6 micrometres, and each arm's repeat reproduces its own labels and depth exactly. The arms differ in appearance and cost, not in what is where, so a policy can be trained in a cheap arm and evaluated in the path tracer on identical labels and physical state.

## 2. What Was Replayed

- **Trajectory:** the 12-frame JWST survey arc of the sealed mission scene consumer run (job 12607), its camera poses read from the run's telemetry; every arm renders from those poses within 1.1e-14 m.
- **Arms:** `pt_mdl` (RTX path tracing, MDL materials, the reference), `legacy` (RTX Real-Time, MDL) and `nvdiffrast_preview` (rasterized preview materials), each rendered twice in separate launches.
- **Scene:** the session root the consumer wrote over `mission_scene/versions/v2`, `combined_full` scenario, `mirror_specular` preset, 1 m per scene unit.

## 3. Agreement Between Arms

- **Labels:** RTX Real-Time against the path tracer agrees on every pixel of every frame; nvdiffrast against the path tracer agrees on 99.981 to 100 percent, median 99.984 percent.
- **Depth:** median absolute difference 0 to 2 micrometres and 95th percentile at most 6 micrometres between nvdiffrast and the path tracer, and 0 between the two RTX modes.
- **Repeats:** each arm's two launches agree on labels and depth exactly, which sets the reproducibility tolerance the acceptance uses (label minimum 1.0, depth 95th percentile 0 m).
- **Launch time:** 356 and 365 s for the path tracer, 83 and 62 s for RTX Real-Time and 25 s for nvdiffrast, each for 12 frames including Kit startup; the cost per valid frame and per GPU-hour comes from the throughput report on an otherwise idle card.

## 4. Settings Lock And Sensor Record

- **Settings lock:** `reports/settings_lock.json` records, per arm, the backend, render mode, material model and the launch, runtime and settle settings read back from each capture report, the trajectory and its stage digest, frame size and the exposure.
- **Shutter, blur and delay:** the specification's global shutter, a 5 ms exposure and 31.9 ms camera latency; at the 0.02 m/s survey speed the blur at range is 0.018 px, so the replay renders still frames, with no rendered blur and no replay delay, and the latency applies when a closed loop consumes the frames.

## 5. Limits

- **Appearance is not compared:** the pilot scores labels and physical state, which must agree across arms; radiometric agreement is the R2P question the benchmark measures.
- **One trajectory, one preset:** the arc covers the sunshield-dominated JWST standoff view under `mirror_specular`; other presets and the Roman target follow the same notebook with knobs.

## 6. Evidence

- **Tables:** `attempt/outputs/runs/20261009T073352Z_paired_replay_v1_full/tables/{agreement.csv,agreement_summary.csv,camera_state.csv,launches.csv}`.
- **Records:** `reports/{acceptance.json,settings_lock.json,sensor_record.json,run_summary.json}` in the same run.
- **Consumer run:** `/data/groups/digital_twin/records/runs/reuse_reproduction/mission_scene_consumer_v1__20261009T055433Z__apmc5__4f40a4`.
