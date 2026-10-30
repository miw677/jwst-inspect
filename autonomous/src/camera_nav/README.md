# Camera Navigation Demo

Camera-only navigation for the JWST inspector, and everything needed to rebuild the demo video on the workstation.

The inspector estimates its own position from what its navigation camera sees. A landmark detector finds known
telescope features in each navigation frame; an error-state filter fuses them with the IMU and the star tracker
(`oa/ekf.py`); a fail-soft supervisor holds, backs off or returns home when the estimate degrades, and a clearance
guard keeps the predicted uncertainty outside the keep-out zone (`oa/flight_modes.py`). The frozen iteration-2 PPO
policy chooses where to look next (`oa/oldstack.py`). The navigation camera is rendered either by the fast raster
(FAST) or by Isaac Sim RTX path tracing (PT, `oa/pt_sensor.py`). The truth arm flies the same mission on true state
and is the reference for every camera flight.

The demo video shows two path-traced flights: a full inspection mission from development start 0, and a hover demo
that flies to a point in front of the primary mirror and holds it. Each frame shows the navigation camera
re-rendered at the logged true pose with the flight's own PT stage, a third-person chase view, the detector's
landmarks, telemetry, and a map of the true and estimated paths.

## Layout

- `oa/`: mission loop (`oa/loop.py`), filter, supervisor, PT sensor, detector wrapper, iteration-2 adapters.
- `tools/`: video frames, compositor and assembly; detector data generation and training; replay, plots and tables.
- `configs/`: start files for the development and final starts, and flight queues. `queue-demo.txt` holds the two
  flights in the demo video.
- `tests/`: estimator, supervisor and mission-rule tests.
- `../../sbatch/camera_nav/`: `cnav.sh` (the one entry point), `env.sh` (paths and mounts), `setup_runtime.sh`,
  and one Slurm job script per step under `jobs/`.

Two inputs are not in git:

- The input kit at `/data/groups/autonomous/runs/camera-nav-kit/v1`, readable by Group 3: the iteration-2 code and
  scene (`o2/`), the Python extras the container lacks (`pydeps/`: usd-core, numpy, opencv headless), the
  detectors and landmark catalog (`data/`), and the two recorded demo flights (`missions/`). `SHA256SUMS` and
  `MANIFEST.csv` list every file with its sha256; setup verifies them before copying anything.
- The Isaac Sim 6.1.0 container at `/data/shared/containers/isaac-sim-6.1.0.sqsh`.

Inside the container the runtime root is `/root` (with `/root/o2`, `/root/pydeps`, `/root/isaacpy.sh`), the code
is `/root/v3`, and the work folder is `/work`. Paths given to `cnav.sh` steps are container paths.

## Setup

Once per member, from a clone of the personal fork:

```bash
cd ~/jwst_inspect
autonomous/sbatch/camera_nav/cnav.sh setup
```

Setup verifies the kit, builds the runtime root in `CNAV_ROOT` (default `~/camera-nav-runtime`), and copies the
detectors into `autonomous/src/camera_nav/data/`, which git ignores. Work goes to `CNAV_WORK` (default
`/data/groups/autonomous/runs/camera-nav-<user>`, readable by the team); set a fresh `CNAV_WORK` for each attempt.
Then run the tests:

```bash
autonomous/sbatch/camera_nav/cnav.sh tests
```

## Rebuild The Demo Video From The Recorded Flights

```bash
autonomous/sbatch/camera_nav/cnav.sh use-recorded
autonomous/sbatch/camera_nav/cnav.sh demo-video
```

`use-recorded` copies the two recorded flights from the kit into `/work/mission/runs`. `demo-video` submits the
whole chain with Slurm dependencies: the mission frames in seven parts and the hover frames in two, each part
twice so the second pass finishes anything a timed-out first pass left (rendering skips frames already on disk);
then the three compose parts and the hover compose; then the CPU assembly. The result is
`$CNAV_WORK/out/jwst_camera_nav_progress_1080p.mp4` and `..._720p.mp4`. Rendering dominates the run time;
each render part prints its seconds per frame in its log under `$CNAV_WORK/logs`.

The steps can also be run one at a time, for example a three-frame check of the mission render:

```bash
autonomous/sbatch/camera_nav/cnav.sh render /work/mission/runs/pt-dev000-g1 /work/frames/check --t0 600 --t1 1500 --every 400 --back 8 --up 2.5 --side 3
```

## Fly The Missions

```bash
autonomous/sbatch/camera_nav/cnav.sh fly-queue autonomous/src/camera_nav/configs/queue-demo.txt
```

This submits one job per queue line; each flight writes its trajectory, decisions, captures, events and score to
`/work/mission/runs/<name>`. Other arms use the same entry point:

```bash
autonomous/sbatch/camera_nav/cnav.sh fly truth-dev000 --arm truth --start dev000
autonomous/sbatch/camera_nav/cnav.sh fly fast-dev000 --arm camera --start dev000 --floods 3e6 --nav-detector /root/v3/data/detector-dr-v2.ts
```

A short flight (`--max-sim-s 300`) is the measurement for a full one: its log prints wall seconds per simulated
second on every progress line. A full PT mission runs longer than the interactive partition allows without a plan,
so size it from that measurement with `jwst-gpu-plan template`, then submit with a longer limit and the plan:

```bash
CNAV_SBATCH_OPTS="--time=16:00:00 --comment=$(jwst-gpu-plan comment fly-pt-plan.json)" autonomous/sbatch/camera_nav/cnav.sh fly-queue autonomous/src/camera_nav/configs/queue-demo.txt
```

Flights do not repeat bit for bit: path-traced frames and GPU inference differ slightly between runs, so a re-flown
mission follows a slightly different path and its video differs in detail. The recorded flights in the kit are the
ones shown in the demo video. To render a re-flown mission instead, fly it under the same name in a fresh
`CNAV_WORK` and run `demo-video` there.

## Retrain The Detector

The kit carries the three detector stages: `detector-fl-v1` (fine-tuned from the iteration-2 detector in
`o2/pose/experimental/` on plain floodlit FAST frames), `detector-dr-v1` (adds appearance randomization) and
`detector-dr-v2` (adds randomization v2, the detector flown in the demo). Training frames are FAST renders from
random poses, never from study routes and never path-traced. Image names carry the shard seed: the shards behind
the shipped detector used seeds 4 to 6 (plain, made before the randomization options existed), 21 to 24 (`--dr`)
and 31 to 32 (`--dr --dr-v2`).

Retraining from scratch is not packaged yet. The generator's default landmark catalog, `landmarks-v5.json`, extends
`landmarks-v4.json` with dark-side corners chosen by `tools/landmarks_v5.py` from an iteration-2 truth route, and
neither that catalog nor its input route is in the kit; the original training shards are not published either. The
tools themselves run on the workstation, and the last stage's recipe is:

```bash
autonomous/sbatch/camera_nav/cnav.sh dataset /work/ds-drv2/shard31 --n 4000 --seed 31 --dr --dr-v2 --landmarks /root/v3/data/landmarks-v5.json
autonomous/sbatch/camera_nav/cnav.sh train /work/det-dr-v2 /work/ds/shard4 /work/ds/shard5 /work/ds/shard6 \
  /work/ds-dr/shard21 /work/ds-dr/shard22 /work/ds-dr/shard23 /work/ds-dr/shard24 /work/ds-drv2/shard31 /work/ds-drv2/shard32 \
  --finetune-ts --init data/detector-dr-v1.ts --minutes 90 --batch 8 --workers 32 --lr 3e-4 --aug-shadow 0.5 --big-glow
```

Training stops on wall time, so a retrained detector is close to, not identical with, the shipped one. Fly it by
passing its `detector.ts` as `--nav-detector`.

## Check A Reproduction

`tools/check_repro.py` compares a reproduction with the demo on the host, without a GPU: `frames` reports the pixel
difference of every navigation and chase frame present in both folders, and `flight` compares a flight log with
the recorded one over the first `--t1` simulated seconds (true and estimated position, and the decision sequence).

```bash
python3 autonomous/src/camera_nav/tools/check_repro.py frames $CNAV_WORK/frames/check <reference_frames_dir> --out $CNAV_WORK/frames-check.json
python3 autonomous/src/camera_nav/tools/check_repro.py flight $CNAV_WORK/mission/runs/<name> $CNAV_KIT/missions/pt-dev000-g1 --t1 120
```
