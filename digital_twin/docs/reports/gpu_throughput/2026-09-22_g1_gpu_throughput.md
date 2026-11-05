# Group 1 GPU Throughput Report, September 2026

Plan section 8.2 asks Group 1 for valid frames per GPU-hour, memory, startup overhead and bytes per complete sensor sample for the configurations we actually propose to run, and makes the September 25 publication of the recurring GPU windows depend on the answer. This report is that answer. It was due September 18 and first delivered September 22; the numbers below come from the September 23 rerun, which is the run of record.

The first delivery rendered its frames in one job and re-executed the notebook in another, so its notebook of record reported cache hits for frames it had not rendered, and the job that did render them ended FAILED on an unrelated export step. That was a reviewer's finding, not ours. The entrypoint now runs the work inside the executed notebook, and the numbers here come from that single job. Where the two measurements disagree, both are reported and the disagreement is treated as the spread it is.

Every number below is read from a stored artifact, and section 9 names the file each one comes from. Nothing here is a projection.

## Contents

- [1. What We Propose To Run](#1-what-we-propose-to-run)
- [2. Headline Rates](#2-headline-rates)
- [3. Memory](#3-memory)
- [4. Startup Overhead](#4-startup-overhead)
- [5. Bytes Per Complete Sensor Sample](#5-bytes-per-complete-sensor-sample)
- [6. Booking Envelope](#6-booking-envelope)
- [7. What Changed Against The Retained Evidence](#7-what-changed-against-the-retained-evidence)
- [8. What This Does Not Measure](#8-what-this-does-not-measure)
- [9. Evidence](#9-evidence)

## 1. What We Propose To Run

Two configurations carry Group 1's rendering commitments for the rest of the schedule.

- **Validation and regression frame, 1920 by 1080 at 128 samples per pixel,** with the Benchmark team's five-annotator bundle (colour, depth, normals, semantic and instance segmentation). This is what G1-14 delivers per release at its declared floor of twelve views, and what G1-18 repeats to establish the regression noise floor.
- **Inspector sensor frame, 2464 by 2056 at 128 samples per pixel,** the same bundle. The resolution is the camera Group 2 published in `benchmark/interface/inspector_sensor_reference_v1.json` on September 21, so it is the frame G1-27's paired fixtures and cost envelope are sized against rather than a number we chose.

Both were rendered on the published release scene through the twelve retained validation views at their recorded variants and calibrated exposure, so the two rows differ in frame size and in nothing else. A third body of evidence, every capture report and render-baseline sidecar the project has retained, gives the historical rates the fresh pair is compared against.

## 2. Headline Rates

Measured inside one six-slice allocation on the team card, twelve delivered frames each, counting render, annotation extraction and write.

- **Validation frame:** 3.806 s per delivered frame, 946 valid frames per GPU-hour at steady state.
- **Inspector sensor frame:** 7.627 s per delivered frame, 472 valid frames per GPU-hour at steady state.

The sensor frame carries 2.44 times the pixels and costs 2.00 times the time, so cost grows more slowly than pixel count on this scene.

The September 22 measurement of the same two configurations, on the same card and the same views, read 3.357 s and 10.308 s. The validation frame therefore repeats to within 13 percent across jobs and the sensor frame to within 35 percent, which is the honest precision of a single-job rate here. Size a window from the slower of the two and treat anything inside that spread as unresolved until a repeat measures it; G1-18's noise envelope has to carry the same spread.

## 3. Memory

- **Validation frame:** 21,243 MiB peak device memory with 4,107 MiB of that added by this job, 7,362 MiB attributed to the Kit process.
- **Inspector sensor frame:** 23,358 MiB peak device memory, 6,217 MiB added by this job, 9,438 MiB in the process.

Peak device memory is what the whole card reported, so it carries whatever a co-tenant held at the same moment; the delta and the process figure are this job's own. The larger frame costs about 2.1 GiB more of its own device memory than the smaller one. The September 22 run read the same quantities through a different probe backend, `pynvml` against `nvidia-smi` here, and reported 17,244 and 18,823 MiB device peaks; the backend is recorded in every sidecar so the two are not silently mixed. A four-slice grant does not carry either configuration with headroom, which is why the job asserts its requirement before it renders and blocks rather than shrinking the frame.

## 4. Startup Overhead

Startup is Kit reaching its first usable frame, the stage opening, and the shader warm-up. It is paid once per job, not once per frame, and on a cold shader cache it is the dominant cost of a short job.

- **On a warm shader cache both configurations started in about 35 s:** 34.9 s at the validation frame and 34.7 s at the sensor frame, of which Kit itself is roughly 25 s, the stage opens in about 6 s and the shader warm-up costs 3 to 4 s.
- **On a cold cache the same startup cost about four minutes.** The September 22 run paid 243.2 s and 240.1 s, with the compile landing in the shader warm-up at one frame size and in the stage open at the other. The cache is host-mounted per capture name, so the first run of a new capture name pays it and later runs do not.
- **That is a seven-fold difference in the only cost a short job cannot amortise,** so a booking should state which it assumes. The retained September validation set, also warm, paid 53.5 s.

The consequence for booking is in section 6: a warm 35 s start is a modest share of even a twelve-frame job, while the cold four-minute start is most of it.

## 5. Bytes Per Complete Sensor Sample

One complete sample is every annotator buffer of one frame plus the label map that makes the segmentation readable.

- **Validation frame:** 66,355,840 bytes declared, 63.3 MiB, and 67,098,652 bytes on disk once the encoded previews and label map are counted.
- **Inspector sensor frame:** 162,112,128 bytes declared, 154.6 MiB. The ratio to the validation frame is the pixel ratio, so sample size scales linearly even though time does not.

Storage per job therefore tracks the frame count exactly: a twelve-view release set is 0.74 GiB at the validation frame and 1.81 GiB at the sensor frame; six hundred frames are 37.1 GiB and 90.6 GiB.

## 6. Booking Envelope

What a job of a declared size costs once startup is amortised across the frames it renders. These are the rows a recurring window should be booked from.

- **Validation frame, twelve views:** 0.022 GPU-hours, 536 delivered frames per GPU-hour, 43 percent of the wall-clock spent on startup, 0.74 GiB written.
- **Validation frame, thirty-six views:** 0.048 GPU-hours, 754 delivered frames per GPU-hour, 20 percent startup, 2.22 GiB.
- **Validation frame, one hundred and twenty views:** 0.137 GPU-hours, 879 delivered frames per GPU-hour, 7 percent startup, 7.42 GiB.
- **Validation frame, six hundred views:** 0.644 GPU-hours, 932 delivered frames per GPU-hour, 2 percent startup, 37.08 GiB.
- **Sensor frame, twelve views:** 0.035 GPU-hours, 342 delivered frames per GPU-hour, 28 percent startup, 1.81 GiB.
- **Sensor frame, thirty-six views:** 0.086 GPU-hours, 419 delivered frames per GPU-hour, 11 percent startup, 5.44 GiB.
- **Sensor frame, one hundred and twenty views:** 0.264 GPU-hours, 455 delivered frames per GPU-hour, 4 percent startup, 18.12 GiB.
- **Sensor frame, six hundred views:** 1.281 GPU-hours, 469 delivered frames per GPU-hour, 1 percent startup, 90.59 GiB.

These rows assume the warm shader cache the rerun measured. On a cold cache, startup is about seven times larger and a twelve-view job spends most of its wall-clock before its first frame, as the September 22 measurement showed.

Three consequences for the windows.

- **Batch a release's views into one job.** Twelve views scheduled as one job deliver 536 frames per GPU-hour warm; the same twelve views scheduled one job per view would pay the startup twelve times, and on a cold cache that is four minutes each.
- **State the cache assumption when booking.** The difference between a warm and a cold start is larger than any per-frame tuning available to us, so a window sized on warm numbers should say so.
- **Leave margin for the spread between jobs.** The same configuration measured 13 percent apart across two jobs at the validation frame and 35 percent apart at the sensor frame, so a window sized to the faster measurement will not hold.

## 7. What Changed Against The Retained Evidence

The MIG layout that carried the project's earlier timings retired on September 17, so the fresh pair exists to re-establish the rate on the card as it is now.

- **The current card renders the validation frame about twice as fast.** The published v1.1 validation set measured 7.452 s per delivered frame; the matched repeats measured 3.806 s on September 23 and 3.357 s on September 22, at the same frame size, sample count, annotator bundle, views and exposure.
- **Startup depends on the shader cache, not on the card.** Warm, the current card starts in about 35 s; cold, in about four minutes; the retained set paid 53.5 s warm. Rate and startup have to be quoted together, with the cache state named, or a window sized from either alone is wrong.
- **Older rows are still useful but are not all complete samples.** The retained estate spans sixteen configurations and 918 usable reports. The rows drawn from render-baseline sidecars time the render alone with no annotator write, which is why their rates are much higher than any configuration that delivers a sample.

## 8. What This Does Not Measure

- **No fast lane exists to measure.** Every one of the 918 usable retained reports and both fresh captures read `PathTracing` back from the renderer at startup. The pipeline's Kit contract declares one renderer, so a rasterized-lane rate cannot be quoted until the lane is built and verified under the open register item on render-mode naming.
- **Two jobs per configuration, and they disagree.** Each row is twelve delivered frames in a single allocation. The two jobs that measured these configurations differ by 13 percent at the validation frame and 35 percent at the sensor frame, which bounds how precisely a single job can be read but does not explain the difference; co-tenancy on the shared card is the obvious candidate and is not controlled here. Resolving it belongs with the G1-18 noise-floor work.
- **One scene.** Both fresh rows render the published release scene. A heavier scene at scene v2 will move the per-frame cost, and this report should be re-run against it when v2 lands on October 9.
- **No multi-process scaling.** One Kit application per configuration, views rendered in order. Decision D-123 already records that eight concurrent path-traced captures lengthened individual captures without reducing wall time, so a scaling claim needs its own measurement rather than an assumption.

## 9. Evidence

- **Stage source:** `notebooks/experiments/render_fidelity_regression/render_throughput_v1.py`, protocol `research/studies/render_fidelity_regression/protocols/render_throughput_v1.md`, experiment record `research/studies/render_fidelity_regression/experiments/render_throughput_v1.yaml`, knobs `config/experiments/render_throughput_v1.yaml`, entrypoint `sbatch/run_render_throughput.sbatch`, reduction `src/dtlib/throughput.py` with `tests/test_throughput.py`.
- **Executed notebook proof set:** `docs/notebooks/render_throughput_v1_full_d2a7aa/` carries the executed notebook of the run of record, its HTML and PDF exports, and the manifest with each file's sha256, byte count, attempt root and scheduler job.
- **Superseded proof set, retained beside it:** `docs/notebooks/render_throughput_v1_full_fb78c5/`. The figures this report compares against are quoted from that run, and its attempt root is private to one account, so the set is where anyone else can check them. Its notebook reports cache hits, which is why it is superseded rather than cited as the run of record.
- **Run of record:** attempt `render_throughput_v1__20260923T185013Z__sbaral__d2a7aa`, run `20260923T185019Z_render_throughput_v1_full`, Slurm job 6513 on device `GPU-0663d34b-8e26-1cbf-1839-95829593d38c` with six slices, COMPLETED. The frames were rendered inside the executed notebook, so the proof set is the run that produced the numbers rather than a replay of them.
- **Superseded measurement:** attempt `render_throughput_v1__20260922T093423Z__sbaral__fb78c5`. Job 6332 was the capture job: step 6332.0 rendered the 1920x1080 set and step 6332.1 the 2464x2056 set, both completing before the batch ended FAILED 1:0 when the PDF export found no browser, because nbconvert's webpdf reads playwright's own install and the job environment did not point at the shared one. Jobs 6333 and 6334 were reductions: they re-executed the notebook against the attempt cache and rendered nothing, which is why their notebooks report cache hits. The entrypoint now defaults `PLAYWRIGHT_BROWSERS_PATH` to the shared install, so that export failure cannot recur. The numbers from that attempt are quoted above only as the second measurement of the same configurations.
- **Report tables:** `reports/render_throughput_v1.csv` (one row per configuration), `reports/render_throughput_envelope.csv` (the booking rows in section 6) and `tables/render_throughput_frames.parquet` (every timed frame) under that run.
- **Figures with sidecars:** `figures/throughput_rate.png`, `figures/throughput_envelope.png` and `figures/compute_usage.png`, each beside the sidecar JSON carrying the numbers it plots.
- **Fresh capture reports:** `renders/matched_1080p/capture_report.json` and `renders/proposed_sensor/capture_report.json` in the same run, each carrying the renderer readback, the per-view timings, the device memory peak and the per-buffer byte counts.
- **Sizing record and allocation:** `outputs/reports/sizing_6513.json` and `outputs/reports/allocation_6513.txt` in the attempt root, and the scheduler log at `${DT_PRIVATE_SCRATCH}/logs/dt_throughput_6513.log`.
- **Retained evidence:** `/data/shared/assets/jwst_inspect_scene_v1_1/validation_renders/*/capture_report.json`, the M2 execution record under `/data/groups/digital_twin/records/milestones/`, and `archive/pre_m2/`.
