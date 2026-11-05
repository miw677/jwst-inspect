# Group 1 Recurring GPU Windows

Plan section 8.2 asks Arthur to publish the recurring GPU windows Group 1 books from, after Sarthak's throughput report. This is the draft for that decision, due September 25. It combines the booking envelope of the September 23 run of record (`2026-09-22_g1_gpu_throughput.md`, section 6) with one week of the scheduler's own accounting for the shared team card, so each window is sized from work we actually ran and placed in the hours the card is actually quiet. Arthur adopts, amends or rejects it by a decision entry; granting a window above the member ceiling is the administrator's step.

## Contents

- [1. What The Card Carried](#1-what-the-card-carried)
- [2. Group 1 Operating Points](#2-group-1-operating-points)
- [3. Proposed Windows](#3-proposed-windows)
- [4. Booking Rules](#4-booking-rules)
- [5. What This Does Not Cover](#5-what-this-does-not-cover)
- [6. Evidence](#6-evidence)

## 1. What The Card Carried

The ledger reads every GPU job the three groups ran on the team card's slices (`shard:user`, partitions `batch`, `interactive` and `long`) from September 23 to 30.

- **Load:** 916 jobs; 1,089.6 slice-hours on our account (which also carries the observatory service's sessions), 491.4 on Benchmark's and 33.1 on Autonomous's. Averaged over the 168 hours the card held 9.5 of its 32 slices, and its busiest hour reached 31.1.
- **Quiet hours:** from midnight to 08:00 Pacific the card averaged 4.6 to 8.9 slices in use.
- **Busy hours:** from 15:00 to 22:00 Pacific it averaged 12.6 to 16.5. Most of that is our own work, 9.6 slices on average across those hours against Benchmark's 4.0 and Autonomous's 0.5, so moving our long captures out of them is the largest lever we hold.
- **Days:** Wednesday (4.5 slices) and Saturday (4.1) were the quietest days; Tuesday (16.6) and Monday (14.0) the busiest.
- **Saturation:** seven of the 168 hours had 24 or more slices in use.

Slices reserve scheduler access and a memory budget; they do not fence memory or compute, so a busy hour slows every job on the card whether or not its grant fits. That is the spread the throughput report measured between two jobs of the same configuration (13 percent at the validation frame, 35 percent at the sensor frame).

## 2. Group 1 Operating Points

What our recurring work used this week, from the workload table. Median and maximum are per job.

- **Release and pipeline builds (`dt-pipeline`):** 76 jobs, 294.9 slice-hours, usually 4 slices and up to 32 under a window, median 15.8 minutes and longest 129.3 minutes.
- **Raster lanes and fixtures (`dt-raster`, G1-27):** 28 jobs at 4 slices, 52.4 slice-hours, median 11.2 minutes and longest 217.3 minutes. The raster trade-off run of record (job 8488) needed 64G of host memory at 4 slices; the lane-fixture runs of record (8366 on JWST v2, 8457 on Roman v3) ran at 4 slices and 32G.
- **Material ranges (`dt-material-ranges`, G1-11S):** 9 jobs at 12 slices, 41.7 slice-hours, longest 102.2 minutes.
- **Optics (`dt-optics-v2`):** 14 jobs, usually 4 slices, 37.3 slice-hours, median 38.2 minutes.
- **Regression suite (`dt-golden`, G1-18):** 14 jobs, usually 4 slices, 18.8 slice-hours, median 16.2 minutes.
- **Paired fixtures (`dt-paired`):** 13 jobs at 4 slices, 13.3 slice-hours, median 10.2 minutes.
- **Human sessions:** editor sessions (`vscode`) 71.8 slice-hours at 2 slices, median 60.4 minutes; streamed Isaac sessions (`ovstream-isaac`) 61.7 slice-hours, all at 12 slices.
- **Release validation set (G1-14):** from the envelope, twelve views cost 0.022 GPU-hours at the validation frame and 0.035 at the sensor frame on a warm shader cache, in a six-slice job.

Everything our team schedules fits the 12-slice member ceiling except 14 jobs that ran above it under windows: flight-replay stages (5), pipeline builds (4), dependency renders (4) and one regression-suite run.

## 3. Proposed Windows

Placed in the quiet hours, sized from section 2, and tied to the plan dates they serve.

- **W1 Nightly capture, every night 00:00 to 08:00 Pacific, up to 12 slices on `batch`:** long captures that do not need a person watching them start here: lane films, raster trade-offs, release validation sets on a new scene, and regression-suite runs. The card averaged 8.9 slices or fewer in use in these hours, which leaves room for a 12-slice job beside what already runs.
- **W2 Weekly large window, Wednesday 00:00 for up to 24 hours, `bigslice` (16 slices):** the builds, stage renders and sweeps that exceeded the member ceiling this week. Requested from the administrator with the measured plan, and booked for:
  - the October 7 release set of scene v2, ahead of the October 9 release;
  - the October 14 paired rasterized and path-traced pilot, ahead of G1-27's October 16 date;
  - the October 21 production-settings candidate, ahead of October 23.
- **W3 Daytime interactive, 08:00 to 15:00 Pacific, 2 to 4 slices per person:** authoring, editor sessions and fixture checks. Streamed sessions book 4 slices unless the session's own measurement shows it needs more; this week every streamed session held 12, which was 61.7 slice-hours for 13 sessions of median 28.5 minutes.
- **Avoid 15:00 to 22:00 Pacific** for anything over an hour: the card is busiest then, mostly with our own work, and Benchmark's long jobs share those hours.

## 4. Booking Rules

- **Batch a release's views into one job.** Twelve views in one job deliver 536 frames per GPU-hour warm, and one job per view pays the startup every time (throughput report, section 6).
- **State the shader-cache assumption.** A cold start costs about four minutes against 35 seconds warm; a window sized on warm numbers says so.
- **Book with 35 percent margin at the sensor frame and 13 percent at the validation frame,** the spread two jobs of the same configuration measured.
- **Request only the slices the plan measured.** The GPU plan gate refuses a `batch` job whose plan sizes a different slice count, and idle slices are reclaimed after the measured idle window.
- **Keep scheduled maintenance clear.** The administrator's reservation `jwst-zwork-oct1` holds every node from 02:00 to 08:00 on October 1; W1 does not run that night.

## 5. What This Does Not Cover

- **One week.** The ledger covers September 23 to 30. It should be re-run for the week of October 7 once scene v2 changes per-frame cost, and whenever a window is renewed.
- **The administrative card.** Work granted onto `shard:admin` is outside the team card's budget and outside these windows.
- **Group 2 and Group 3 schedules.** Their loads appear in the ledger as the context the windows avoid. They book their own windows.

## 6. Evidence

- **Ledger:** `tools/gpu_window_ledger.py` under protocol `research/studies/render_fidelity_regression/protocols/gpu_windows_v1.md`, attempt `gpu_windows_v1__20260930T154210Z__apmc5__644d2d` at commit faeae0e0, sealed as `records/runs/render_fidelity_regression/gpu_windows_v1__20260930T154210Z__apmc5__644d2d` (manifest 72732f72).
- **Tables in that record:** `attempt/outputs/team_card_20260923_20260930_jobs.csv` (one row per job), `..._workloads.csv` (per account and job name), `..._occupancy.csv` (mean slices per weekday and hour, by account), and the sidecar `team_card_20260923_20260930.sidecar.json` with the period, filters and totals; the run log is `attempt/logs/gpu_windows_v1.log`.
- **Booking envelope:** `2026-09-22_g1_gpu_throughput.md` section 6, run of record `render_throughput_v1__20260923T185013Z__sbaral__d2a7aa`, job 6513.
- **Runs of record named above:** Slurm accounting for jobs 8366, 8457 and 8488.
- **Window forms and rules:** `/data/shared/docs/slurm_policy.md` sections 12 (member ceiling, `bigslice`, `wholegpu`) and the GPU plan gate.
