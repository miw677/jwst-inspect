# G1-27 Render Cost Report

- **For:** Justin Wei, the card's reviewer, and Chi Chun Siu, who books sensor renders for Group 2; Arthur Perotti (`apmc5`), delivery owner.
- **From:** our team (Digital Twin), task card [G1-27](http://jwst-ws:3970/gittemu/task/G1-27), owner Sarthak Baral.
- **As of:** the throughput run of job 13043 on attempt `render_throughput_v1__20261010T162946Z__apmc5__52a8ff` (October 10, 2026), read beside the retained capture reports it reduces and the September run of record, job 6513.

## Contents

- [1. Summary](#1-summary)
- [2. What Was Measured](#2-what-was-measured)
- [3. Valid Output Per GPU-Hour](#3-valid-output-per-gpu-hour)
- [4. Power And Card Conditions](#4-power-and-card-conditions)
- [5. Peak Memory And Storage](#5-peak-memory-and-storage)
- [6. Booking Envelope](#6-booking-envelope)
- [7. Fast Render Paths](#7-fast-render-paths)
- [8. What This Does Not Measure](#8-what-this-does-not-measure)
- [9. Evidence](#9-evidence)

## 1. Summary

A complete inspector sensor sample, path traced at the camera's 2464 by 2056 pixels and 128 samples with RGB, depth, normals and both segmentations, costs 14.1 s on the admin card as the workstation runs today, 255 valid frames per GPU-hour, with 6.5 GiB of peak device memory over the start of the launch and 162 MB on disk. At the 1920 by 1080 validation frame the same bundle runs 551 frames per GPU-hour. Both rates are set by power, not by the renderer: the card ran at 100 percent utilization while the power governor held it at 150 to 240 W of its 600 W rating, reserving 277 to 380 W for the processor under the workstation's load. The September run on the other card without that cap delivered 946 and 472 frames per GPU-hour, so a booking sized from it would run out of time by about 1.7 to 1.9 times today.

## 2. What Was Measured

- **Fresh capture:** one Kit launch per configuration of the 12 retained validation views on the published JWST v2 scene, at the validation frame (1920 by 1080) and at the inspector camera's frame from `benchmark/interface/inspector_sensor_reference_v1.json` (2464 by 2056), path traced at 128 samples with the five-annotator bundle, one launch owner, 6 slices of the admin card.
- **Retained evidence:** 2,679 usable capture reports of 2,698 read, over 53 configurations, from the records and attempts the notebook searches; each configuration's steady-state rate is its median seconds per frame after the launch's startup.
- **Selection of the lighting variant:** the throughput capture selects each view's lighting preset on its owning prim (`THROUGHPUT_LIGHTING_VARIANT_PRIM`, default `/World/Environment`), which the first submission of this run lacked.

## 3. Valid Output Per GPU-Hour

- **Inspector sensor frame:** 14.12 s per frame, 255.0 frames per GPU-hour steady, 50.4 s startup (job 13043).
- **Validation frame:** 6.538 s per frame, 550.6 frames per GPU-hour, 41.2 s startup (job 13043).
- **Retained validation frame:** 5.281 s per frame, 681.7 frames per GPU-hour, over 1,039 reports and 13,228 frames of the same bundle and size.
- **September run of record (job 6513):** 3.806 s and 945.9 frames per GPU-hour at the validation frame; 7.627 s and 472.0 at the sensor frame.
- **Ratio:** the sensor frame costs 2.16 times the validation frame today and 2.00 times in September, close to its 2.44 times the pixel count less the fixed per-frame work.

## 4. Power And Card Conditions

- **Today:** admin card `GPU-6fef62e5`, governor limit 150 to 240 W (median 206 W over its 30 allocations in the run), processor reserve 277 to 380 W inside the 950 W envelope, device utilization median 100 percent over the 86 capture samples.
- **September:** job 6513 ran on the other card, `GPU-0663d34b`, on September 23, before the governor's present envelope; its power was not recorded beside it.
- **Replicate at a lower cap:** job 13231 ran the same capture after the member card's clock lock was cleared, which removed the 92 W the lock had freed from the governor's GPU budget (median 479 W against 530 W), so the admin card held 150 to 161 W (median 155 W); the sensor frame took 15.44 s, 233.2 frames per GPU-hour, and the validation frame 8.647 s, 416.3 frames per GPU-hour.
- **Reading:** a saturated card delivering 0.54 to 0.58 of September's rate is a card limited by the power it is allowed, so on this workstation the processor load of every account sets the path-traced throughput of the GPU jobs. The September and today's runs differ in card as well as power, so this run does not separate the two; it shows the rate a booking gets today.

## 5. Peak Memory And Storage

- **Peak device memory over launch start:** 6,689 MiB at the sensor frame, 4,464 MiB at the validation frame; the device-wide sample peaks at 16,816 MiB inside the 17,580 MiB budget of 6 slices.
- **Bytes per complete sample:** 162,112,128 at the sensor frame and 66,355,840 at the validation frame, as the capture reports declare them.
- **600-frame job:** 90.6 GiB at the sensor frame.

## 6. Booking Envelope

- **Sensor frame:** 12 frames take 0.061 GPU-hours with startup 23 percent of the job; 120 frames 0.485 GPU-hours (3 percent startup); 600 frames 2.37 GPU-hours.
- **Validation frame:** 600 frames take 1.10 GPU-hours at 545 frames per GPU-hour with 1 percent startup.
- **Use:** book from the envelope rows, not from a single frame's time, because startup dominates jobs of a few dozen frames.

## 7. Fast Render Paths

- **Same bundle at 1080p from retained reports:** RTX Real-Time 2,250.8 frames per GPU-hour and raytraced lighting 5,143.9, against 681.7 path traced, so the fast paths deliver 3.3 and 7.5 times the path tracer's frames for the same annotators.
- **Paired pilot:** the fixed-trajectory replay that pairs these paths frame by frame merged with request 177 (`docs/findings/g1_27_paired_pilot_finding.md`).

## 8. What This Does Not Measure

- **The same card at two caps:** the governor sets the cap from the workstation's load, so no run here holds the card at a chosen power; a matched cost curve against power would need an administrative window with a fixed cap.
- **Closed-loop cost:** the policy-in-the-loop sensor rate belongs to the October 23 production settings.

## 9. Evidence

- **Run:** `records/runs/render_fidelity_regression/render_throughput_v1__20261010T162946Z__apmc5__52a8ff`, run `20261010T233830Z_render_throughput_v1_full` (job 13043, 7 min 21 s): `reports/render_throughput_v1.csv`, `reports/render_throughput_envelope.csv`, `reports/telemetry.csv` (Parquet bytes under that name), `reports/run_summary.json`.
- **Proof set:** `docs/notebooks/render_throughput_v1_full_52a8ff`; September's `docs/notebooks/render_throughput_v1_full_d2a7aa`.
- **Power:** `records/runs/render_fidelity_regression/snapshots_20261010/throughput_power_13043/directory/admin_card_allocations.csv`.
- **Replicate:** `records/runs/render_fidelity_regression/render_throughput_v1__20261011T015408Z__apmc5__98a34b` (job 13231), proof set `docs/notebooks/render_throughput_v1_full_98a34b`, power `records/runs/render_fidelity_regression/snapshots_20261010/throughput_power_13231/directory/admin_card_allocations.csv`.
