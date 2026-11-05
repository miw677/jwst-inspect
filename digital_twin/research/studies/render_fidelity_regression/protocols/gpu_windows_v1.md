# GPU Windows Protocol V1

The recurring GPU windows of plan section 8.2 are placed from what the shared team card actually carried and sized from what our recurring work actually used. This protocol fixes how that is read.

## Contents

- [1. Question](#1-question)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Question

Which hours and slice counts can our recurring captures, builds and sessions book on the shared team card without competing with the work already running there?

## 2. Conditions

- **Source:** the scheduler's accounting (`sacct`) for the three group accounts over one stated period, read-only. Nothing is rendered or estimated.
- **Card:** jobs whose allocation names the team card's slice type (`DT_WINDOW_SHARD_TYPE`, default `user`) on the partitions that reach it (`DT_WINDOW_PARTITIONS`). Grants onto the administrative card are excluded, whatever their partition.
- **Period:** a whole number of weeks, so every weekday and hour is sampled equally.

## 3. Metrics

- **Slice-hours:** slices granted times elapsed seconds, per job, summed per account and job name.
- **Occupancy:** mean slices in use for each weekday and hour across the period, split by account, with each job's slices apportioned to the hours it overlapped.
- **Workload shape:** jobs, completed jobs, most common and largest slice grant, median and longest elapsed time per job name.

## 4. Acceptance

- **Consistent with the card:** no hour's mean occupancy exceeds the card's slice count.
- **Complete:** the occupancy table carries every weekday and hour of the period, and the job table carries every GPU job the filters admit.
- **Refusal:** a period with no admitted jobs stops without writing tables.

## 5. Evidence

The tables and sidecar are written to the allocated attempt root and sealed under `records/runs/render_fidelity_regression/`; `docs/reports/gpu_throughput/recurring_windows.md` cites the sealed record.
