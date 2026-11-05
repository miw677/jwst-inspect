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
- `tools/`: video frames, compositor and assembly; detector data generation and training; replay, plots and tables;
  the R2P study's L1 and L2 replays, statistics, tables and video.
- `configs/`: start files for the development and final starts, and flight queues. `queue-demo.txt` holds the two
  flights in the demo video; `study/` holds the R2P study's pre-registration, start hashes and flown queues.
- `tests/`: estimator, supervisor and mission-rule tests.
- `../../sbatch/camera_nav/`: `cnav.sh` (the one entry point), `env.sh` (paths and mounts), `setup_runtime.sh`,
  and one Slurm job script per step under `jobs/`.

Two inputs are not in git:

- The input kit at `/data/groups/autonomous/runs/camera-nav-kit/v2`, readable by Group 3: the iteration-2 code and
  scene (`o2/`), the Python extras the container lacks (`pydeps/`: usd-core, numpy, opencv headless), the
  detectors and landmark catalog (`data/`), and the two recorded demo flights (`missions/`). `SHA256SUMS` and
  `MANIFEST.csv` list every file with its sha256; setup verifies them before copying anything. Kit v2 is kit v1
  plus the four matched detectors of the R2P study (`det-fast-m1`, `det-fast-m2`, `det-pt-m1`, `det-pt-m2`); v1 is
  unchanged.
- The Isaac Sim 6.1.0 container at `/data/shared/containers/isaac-sim-6.1.0.sqsh`.

Inside the container the runtime root is `/root` (with `/root/o2`, `/root/pydeps`, `/root/isaacpy.sh`), the code
is `/root/v3`, and the work folder is `/work`. Paths given to `cnav.sh` steps are container paths.

## Setup

Once per member, from a clone of the personal fork:

```bash
cd ~/jwst_inspect
export CNAV_ROOT=$HOME/camera-nav-runtime CNAV_WORK=/data/groups/autonomous/runs/camera-nav-$USER-attempt1
autonomous/sbatch/camera_nav/cnav.sh setup
```

Setup verifies the kit, builds the runtime root in `CNAV_ROOT` (default `~/camera-nav-runtime`), and copies the
detectors into `autonomous/src/camera_nav/data/`, which git ignores. Work goes to `CNAV_WORK` (default
`/data/groups/autonomous/runs/camera-nav-<user>`, readable by the team); use a fresh `CNAV_WORK` for each attempt.
Export both in every shell that runs a step: without them `cnav.sh` falls back to the defaults, and a fly job pointed
at another work folder skips a finished flight of the same name there or deletes an unfinished one.
`source autonomous/sbatch/camera_nav/env.sh` also sets `$CNAV_KIT` and `$CNAV_STUDY` for the host-side commands
below. The package is published read-only at `/data/groups/autonomous/source` (the repository's `autonomous/`
folder), but it runs from a clone, because setup writes the detectors into it. Then run the tests:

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

`fly-queue <queue.txt> <name>...` submits only the named lines. Each flight job is named `cnav-fly-<name>` and asks
for 7 of the card's 32 GPU slices (a render job asks for 6); a job waits (`QOSMaxGRESPerUser`) while the member's
running jobs hold the per-member limit, which `jwst-submit --status` shows.

A short flight is the measurement for a full one. Fly it under its own name so that it does not take the full
flight's folder, for example the PT line of start final001 cut at 300 simulated seconds:

```bash
autonomous/sbatch/camera_nav/cnav.sh fly pt-final001-m300 $(awk '$1 == "pt-final001" {$1 = ""; print}' autonomous/src/camera_nav/configs/study/queues/pt.txt) --max-sim-s 300
```

Its log prints wall seconds per simulated second every 300 simulated seconds, so a 300 s flight prints one line. On
the shared card (31 October) PT ran at 10.1 wall seconds per simulated second after about 6 minutes of start-up,
FAST at 0.8 to 1.9 depending on how busy the card was, and a truth mission took 4 to 10 minutes. A full PT mission
(5,560 to 6,730 simulated seconds in the study) therefore takes 16 to 19 hours: it goes to the `batch` partition with
a longer limit and a measured GPU plan (`jwst-gpu-plan template`, then `jwst-gpu-plan check`). For one mission the
plan is one independent unit flown by one worker, a one-point ladder from the measurement, and bottleneck
`ordered_dependency` (a mission is one ordered trajectory). The flight log does not report GPU memory; sample it
during the measurement with `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` run through
`srun --overlap --jobid=<id>`, taking the flight's own process. Give the limit a wide margin: a flight that runs out
of time is lost, because the next fly job of that name deletes the unfinished folder and starts again (there is no
resume).

```bash
CNAV_PLAN=fly-pt-plan.json CNAV_SBATCH_OPTS="--partition=batch --time=2-00:00:00" autonomous/sbatch/camera_nav/cnav.sh fly-queue autonomous/src/camera_nav/configs/queue-demo.txt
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

## The R2P Study (31 October 2026)

The raster-to-path-tracing (R2P) study measured how much the navigation camera's renderer changes an inspection
mission, at four levels: L0 a renderer check, L1 perception at matched poses, L2 decision replay, and L3 closed-loop
missions on 19 unseen starts plus one exposed start. The design, the rules and the reproduction pass criteria are in
`configs/study/PREREGISTRATION.md`. The code was frozen as tag `study-v1` (55970c9) in the development repository
before any final image was rendered. This package is that code, plus the analysis tools written after the tag
(`tools/l1_replay.py`, `tools/l2_replay.py`, `tools/study_stats.py`, `tools/l1_l2_tables.py`,
`tools/make_study_video.py`) and these launchers. Nothing in the flown stack changed: `oa/`, the detectors, the start
configs and the mission command lines.

The archived study is at `$CNAV_STUDY` (`/data/groups/autonomous/runs/r2p-study-20261031`, read-only, with
`SHA256SUMS` and `MANIFEST.csv`):

- `runs/`: every mission, each with its `mesh_clearance.json`: the truth, FAST and PT arms on all 20 final starts,
  the PT-trained arm (`ptm1-`) on final001 to final009, the four repeats (`-r`), and the freeze smoke test.
- `crashed/`: the two infrastructure failures, kept as found (a GPU held at low clock by its power cap, and a
  simulator crash). Both missions were re-flown from the start, as the rules require.
- `l1/eval`, `l1/pt2048-src`, `l1r/`, `l2/`: the L1 detector scores, the PT2048 sample, the L1 navigation replay
  and the L2 decision replay.
- `analysis/`: the study's statistics and tables.

Recompute the statistics and the tables from the archive (CPU, under a minute). The job reports whether each
output is identical to the archived one:

```bash
autonomous/sbatch/camera_nav/cnav.sh analysis
```

The flown command lines are in `configs/study/queues/`: `truth`, `fast`, `pt`, `ptm1` (PT-trained arm), `repeats`,
`smoke`, and `repro` (one truth and one FAST mission, the workstation check below). Kit v2 carries every detector
they name, and the start files match the hashes recorded before the study:

```bash
(cd autonomous/src/camera_nav/configs && sha256sum -c study/starts.sha256)
```

Fly a queue (or some of its lines), score the clearance of the finished flights, and compare each with the archived
mission:

```bash
autonomous/sbatch/camera_nav/cnav.sh fly-queue autonomous/src/camera_nav/configs/study/queues/repro.txt
autonomous/sbatch/camera_nav/cnav.sh score truth-final001 fast-final001
source autonomous/sbatch/camera_nav/env.sh
for r in truth-final001 fast-final001; do
  python3 autonomous/src/camera_nav/tools/check_repro.py outcome $CNAV_WORK/mission/runs/$r $CNAV_STUDY/runs/$r --out $CNAV_WORK/$r-outcome.json
  python3 autonomous/src/camera_nav/tools/check_repro.py flight $CNAV_WORK/mission/runs/$r $CNAV_STUDY/runs/$r --t1 9000 --out $CNAV_WORK/$r-flight.json
done
```

`score` is a CPU job of about 2 minutes once it has its CPUs (it can wait a few minutes for them); it builds the mesh
geometry from the kit scene on its first use. `outcome` applies the pass criteria below and prints `passed`. Its
outcome class is how the mission ended (HOME, NAV_ABORT, truth ABORT or the horizon) and whether the minimum
clearance stayed at or above 2 m, the study's success rule (`mission()` in `tools/study_stats.py`); the `success`
field of `score.json` also asks for all four targets, so it is false for most study missions. `flight` shows how
closely the path followed the study's: read `actions_match` and `decision_time_offsets_s`, because
`decisions_match` is exact to the tick and is false whenever a decision moved by 0.1 s.

A FAST mission of the study runs past the interactive limit on a busy card (fast-final001 took 2 h 50 min on
31 October), so it needs a longer limit and a measured plan like a PT mission (see Fly The Missions; `CNAV_PLAN`
carries the plan into every job submitted).

The L1 and L2 tools (`tools/make_dataset.py --states`, `tools/render_poses_pt.py`, `tools/eval_detectors.py`,
`tools/l1_replay.py`, `tools/l2_replay.py`) run inside the container like any other step; their usage lines are at
the top of each file. They are not wrapped in `cnav.sh` steps yet.

The study video (title, levels, the L1 and L2 cards, one path-traced mission, the L3 card, an end card) is rebuilt
around one flight in `$CNAV_WORK/mission/runs/<name>`, normally a PT mission flown on the workstation and scored with
`score`:

```bash
autonomous/sbatch/camera_nav/cnav.sh study-video pt-final001
```

It renders the mission every 3 simulated seconds in parts of 999 s (each part submitted twice, like `demo-video`),
composes the frames, and assembles `$CNAV_WORK/video/out/jwst_r2p_study_1080p.mp4` and `..._720p.mp4`. The cards'
numbers come from the archived analysis and the mission card's from the flight itself; the end card's lines are in
`configs/study/video-end.txt`. The renderer takes about 5 minutes to start and then 5 to 24 s per frame, depending
on how busy the shared card is (1 November: 1 to 2 hours per 333-frame part), so each part fits the interactive limit;
a 6,300 s mission is seven parts. The step submits 18 jobs at once (14 render, 3 compose, 1 on the CPU) and a member
may queue at most 24 (`QOSMaxSubmitJobPerUserLimit`), so check that `squeue -u $USER` lists 6 jobs or fewer before
running it: a submission refused part way leaves render jobs without their compose and video jobs.

Without a full PT flight of your own, rebuild it around the study's recorded flight of that start instead. The step
copies it from `$CNAV_STUDY/runs` into `$CNAV_WORK/study/runs`, the mission card takes its outcomes from the archived
analysis, and the card says the clip was rendered on the workstation from the recorded flight. Both forms write the
same frame and video folders, so give each its own `CNAV_WORK`:

```bash
autonomous/sbatch/camera_nav/cnav.sh study-video pt-final001 --recorded
```

Missions do not repeat bit for bit across machines: in the study, all four repeats differed from their originals
from the first control step (by floating-point rounding in FAST), with the same outcomes. A reproduction is
therefore judged by the pre-registered criteria, not by bit identity: the same outcome class; for truth and FAST,
captures within ±2; for PT, captures within the spread of the PT repeats (one capture: final007 57 and 56, final016
60 and 60) or ±10% if that is smaller, so `outcome --captures-tol 1`.

Workstation check, 31 October 2026, with this package, kit v2, a fresh runtime root and a fresh work folder:

- `cnav.sh tests`: every test passes.
- `cnav.sh analysis`: `stats.json`, `stats.txt`, `tables.json` and `tables.txt` are byte-identical to the archived
  analysis.
- All 88 lines of `configs/study/queues/` match the command lines recorded in the archived runs' `config.json`.
- truth-final001 (`repro`): the same 121 decisions at the same times and the same HOME return at 5,525.6 s;
  60 captures passed, 3 of 4 targets, minimum clearance 2.659 m and shape-to-mesh minimum 4.124 m, all equal to the
  study's, with the mesh geometry rebuilt by `score`. True positions agree to 1e-14 m; the log files are not
  byte-identical (floating-point rounding).
- fast-final001 (`repro`): passes the criteria. The same 119 decisions with the same actions, at times within 0.2 s
  of the study's, and the same voluntary HOME return at 5,806.6 s; 59 captures passed and 3 of 4 targets, as in
  the study; minimum clearance 2.506 m (study 2.492 m) and shape-to-mesh minimum 4.069 m (study 4.077 m). True
  positions differ by at most 0.046 m. It ran with `CNAV_PLAN` and `CNAV_SBATCH_OPTS="--time=05:00:00"`.
