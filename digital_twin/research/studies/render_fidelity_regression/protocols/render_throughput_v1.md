# Render Throughput Protocol V1

Plan section 8.2 asks Group 1 for valid frames per GPU-hour, memory, startup overhead and bytes per complete sensor sample for the configurations the project proposes to run, and makes the recurring GPU windows depend on the answer. This protocol fixes how those four quantities are measured so a later run can be compared against this one.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The cost of a render job is the startup it pays once plus the per-frame cost it pays for every delivered sample, and both are measurable from evidence the project has already retained. A configuration's rate holds across jobs on the same device class, so a booking window sized from this envelope delivers the frames it promises, and the proposed inspector sensor frame costs its pixel ratio against the retained validation frame rather than an unrelated amount.

## 2. Conditions

- **Retained half:** every `capture_report.json` and `render_baseline.json` under the published asset tree, the retained records and the tracked archive. Read-only; nothing is re-rendered to produce these rows.
- **Fresh half:** the published release scene, rendered through the views, variants and calibrated exposure the retained validation set recorded, at the retained frame size and again at the inspector camera resolution the Benchmark interface publishes. Same annotator bundle, same sample count, same allocation, same card.
- **Device:** one shard grant on the team card. The fresh half exists because the MIG layout that carried the earlier interactive timings retired on September 17, so a rate quoted across that change is not a measurement.
- **Blocked rather than shrunk:** if the granted budget is below the configured requirement, the fresh half reports the deficit and does not render. Frame size, sample count and view list are never reduced to fit an allocation.

## 3. Metrics

- **Valid frames per GPU-hour:** steady state is one hour divided by the median seconds a delivered frame takes, counting render, annotation extraction and write. The booking figure divides the frame count by the whole job including startup, so it is always the smaller number.
- **Memory:** the peak device memory the card reported during the job and the peak delta since the job started, both from the device probe the capture already runs; an unmeasured probe is recorded as unmeasured rather than as zero.
- **Startup overhead:** Kit reaching its first usable frame, plus the stage open, plus the shader warm-up, read from the report's own startup block and its named ranges.
- **Bytes per complete sensor sample:** the declared array payload of one frame of the annotator bundle, and the bytes those files plus their encoded previews and label map occupy on disk where the files survive.

## 4. Acceptance

- Every quoted rate is backed by at least the configured minimum of timed frames; a configuration below it is reported as thin evidence and is not quoted as a rate.
- Every row names the report it was read from, and the count of reports read, used and set aside is reported with the reason for each exclusion.
- The fresh matched repeat is rendered at the same frame size, sample count, annotator bundle and views as the retained set it is compared against, and its renderer lane is read back at startup rather than assumed.
- The booking envelope reports GPU-hours, delivered rate, startup share and storage for every declared job size.

## 5. Evidence

- Sealed under `records/runs/render_fidelity_regression/<attempt_id>/`; the report table, the envelope table, the per-frame table, the figure sidecars and the telemetry carry every number the report cites.
