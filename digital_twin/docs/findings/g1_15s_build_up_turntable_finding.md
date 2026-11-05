# G1-15S Build-Up Turntable Finding

For G1-15S we rendered the JWST build-up turntable as a presentation sequence of the pinned JWST v2 release: the top-level subsystems appear bottom to top while the craft turns about its centre, 777 frames at 4K under RTX path tracing, in resumable chunks of 32 frames. We interrupted the run of record once, resumed it on the same attempt, and checked the card's acceptance on the sealed outputs.

## Contents

- [1. Answer](#1-answer)
- [2. What Changed](#2-what-changed)
- [3. The Runs](#3-the-runs)
- [4. Results](#4-results)
- [5. Operating Point](#5-operating-point)
- [6. Limits](#6-limits)
- [7. Evidence](#7-evidence)

## 1. Answer

The shot meets the card's acceptance. Every one of the 777 delivered frames has a sidecar stating `render_category` `presentation` and its own time code, read back from the timeline equal to the requested one; the encoded sequence has 777 frames, one per time code 0 to 776 of the stage. The operator's interruption cost 31 rendered frames, all in the one chunk that was rendering, which is less than one 32-frame checkpoint interval; the resumed launch skipped the 20 finished chunks and redid only the 3 chunks in flight.

## 2. What Changed

- **Layer guard:** `tools/jwst_build_up_rotation.py` refuses to write its layer onto the source stage, any layer the stage composes, a protected release root (`DEMO_PROTECTED_ROOTS`) or a file it did not write itself, answering the review of request 213.
- **Time-coded capture:** `capture_suite` accepts an optional `time_code` per view; a capture whose views carry time codes stops the timeline, sets each view's time, settles for `DT_CAPTURE_TIME_SETTLE_UPDATES` updates, refuses a read-back off by more than `DT_CAPTURE_TIME_CODE_TOLERANCE`, steps with the timeline held so every accumulated sample sees one time, and writes requested and read-back time codes into the sidecar. Views either all carry a time code or none do.
- **Resumable renderer:** `tools/render_build_up_turntable.py` authors the layer into the attempt, takes the camera from `/DemoCamera`, holds the release's calibrated exposure, renders chunks of `DT_TURNTABLE_CHUNK_FRAMES` frames with `DT_TURNTABLE_WORKERS` concurrent launches, counts a chunk only when its capture report is measured and every frame's image and sidecar exist, moves an interrupted chunk's partial output to `frames/interrupted/`, and encodes the ordered frames with a sequence sidecar.
- **Health log:** `progress.jsonl` records each launch with its commit, every skip, redo, queued chunk and finished chunk with elapsed time, frames per hour and peak process memory, and the sequence. `capture_many` now reports each result as it finishes (`on_result`), so a chunk is logged when it ends rather than when the launch ends.
- **Script Editor wrapper:** `tools/jwst_build_up_rotation_kit.py` no longer defaults to a path inside one member's home; it finds the shared authoring module from `DEMO_SCRIPT_DIR`, its own location when opened as a file, or `DT_PACKAGE_ROOT/tools` when pasted, and refuses with that instruction otherwise. `tools/check_build_up_kit.py` runs it in headless Isaac Sim on the pinned scene (`src/programs/build_up_kit_check.py`).
- **Protocol, experiment and batch script:** `research/studies/scene_reconstruction/protocols/build_up_turntable_v1.md`, `experiments/build_up_turntable_v1.yaml` and `sbatch/run_build_up_turntable.sbatch`.

## 3. The Runs

- **Run of record:** attempt `build_up_turntable_v1__20261025T163849Z__apmc5__5ab19b`, at commit `1eb5c26b` with a clean tree, on the team card `GPU-0663d34b` with 12 slices and 3 workers, at 3840 by 2160, 128 samples per pixel, the `mirror_specular` preset at its calibrated 0.0009765625 s exposure.
- **Launch A:** job 26076, 16:38:49 to 17:27:01 UTC, finished chunks 0 to 19 (640 frames) in 205 to 496 s per chunk; we cancelled it while chunks 20, 21 and 22 were rendering, as the protocol's interruption test.
- **Launch B:** job 26090, 17:27:34 to 18:14:19 UTC, on the same attempt; it skipped chunks 0 to 19, moved the partial output of chunks 20 (31 frames), 21 and 22 (none) to `frames/interrupted/`, rendered chunks 20 to 24 and encoded the sequence.
- **Worker ladder:** test-mode runs of 96 frames in three 32-frame chunks at 1, 2 and 3 workers (jobs 26066, 26069, 26073 on 4, 8 and 12 slices).
- **Progress-log check:** test-mode job 26091 at commit `64831f17`, two 2-frame chunks with one worker; the scheduler placed it on admin-card slices (`GPU-6fef62e5`), which does not bear on what it checks.
- **Script Editor wrapper check:** job 26114 at commit `d06b34b2`, headless Isaac Sim on the pinned JWST v2 scene, the wrapper started three ways; the scheduler placed it on admin-card slices. An earlier run, job 26113 at `4d46dc55`, read the timeline before Kit applied the change and is superseded.
- **First structural test:** job 26062 at `1eb5c26b`, 4 frames in test mode.

## 4. Results

- **TT-01:** 777 sidecars, all `presentation`, 777 distinct time codes 0 to 776, each read back equal to the requested code; no frame lacks its image.
- **TT-02:** 777 ordered frames encoded with `h264_nvenc` at 60 frames per second into a 12.95 s video of 41,400,581 bytes, sha256 prefix `063c7939a99a9922`.
- **TT-03:** launch B's health log has 20 skips (chunks 0 to 19) and 3 redos (chunks 20 to 22), and no finished chunk was rendered twice. The work discarded by the interruption was the 31 frames of chunk 20, kept under `frames/interrupted/` as evidence.
- **Progress log:** in job 26091 the first chunk was logged at 18:19:24 and the second at 18:21:20, before the sequence closed at 18:21:22, so the health log shows progress while a launch runs. The run of record predates this change: its launch A wrote no per-chunk lines before it was cancelled, and the capture report in each chunk directory carries those chunks' times.
- **Script Editor wrapper:** opened as a file and pasted with `DT_PACKAGE_ROOT`, it left exactly one build-up layer on the session layer and set the timeline to frames 0 to 776 at 60 frames per second; pasted with no location it refused with the instruction and changed nothing.
- **Frames reviewed:** frames 0, 260, 520 and 776 and the poster were inspected; the craft builds up and turns over the sequence, and frame 776 shows the assembled observatory.
- **Memory:** peak Kit process memory 10.3 GB per worker; ECC on both cards was on with zero corrected and uncorrected errors and no remapped rows at the start of every job and after the last one.

## 5. Operating Point

- **Ladder:** 96 frames took 896 s with 1 worker, 562 s with 2 and 437 s with 3, that is 386, 615 and 791 frames per hour; throughput was still rising at 3 workers, so we ran the largest point we measured, which is not shown to be saturation.
- **Estimate against measurement:** at 791 frames per hour the 777 frames estimate to about 59 min of rendering; launch A finished 640 frames in its first 39 min.
- **Power governor:** from 17:16:24 UTC the workstation's power governor stepped the team card's clock lock down to 180 MHz, to give an admin-card job its power budget inside the box envelope, and the card's SM clock stayed at or below 200 MHz until 18:05 UTC. Chunks 20 to 22 rendered during that window at 45 to 46 frames per hour against 398 for chunk 23 after it; the frames are unaffected because the sample count, not the clock, fixes the image.

## 6. Limits

- **One shot:** this request delivers the build-up turntable only. The card's shot list tied to findings, captions, other shots and the optional 8K frames are not part of it.
- **Presentation only:** the category keeps the frames out of every training and evaluation set; nothing here is a mission or detection claim.
- **Loss bound with several workers:** each worker loses at most its own in-flight chunk, so an interruption costs at most one interval of wall time but up to one chunk per worker of rendered frames; this run's interruption caught one chunk with frames and two that had none.

## 7. Evidence

- **Run of record:** `records/runs/scene_reconstruction/build_up_turntable_v1__20261025T163849Z__apmc5__5ab19b`, seal manifest `f86acc5a0207c089`, 6,577 files: `outputs/jwst_build_up_turntable.mp4`, `jwst_build_up_turntable_poster.png`, `jwst_build_up_turntable.sidecar.json`, `progress.jsonl`, `frames/chunk_*/` with every frame's buffers, image, sidecar and capture report, `frames/interrupted/`, `reports/sizing_26076.json`, `sizing_26090.json` and the allocation records.
- **Ladder:** `records/runs/scene_reconstruction/build_up_turntable_v1__20261025T160627Z__apmc5__a9ddb8` (1 worker, `f00d33cd0109c28a`), `..._20261025T162124Z__apmc5__7e84cb` (2 workers, `f66ad4b7391d8a1d`), `..._20261025T163055Z__apmc5__f0f513` (3 workers, `0ca09576f11e0b67`).
- **Tests:** `records/runs/scene_reconstruction/build_up_turntable_v1__20261025T181755Z__apmc5__4f6a47` (progress log, `6db52dc58aeb465e`) and `..._20261025T160104Z__apmc5__812e38` (first test, `d7cb66307c050bfd`).
- **Script Editor wrapper check:** `records/runs/scene_reconstruction/build_up_turntable_v1__20261025T185749Z__apmc5__a56954`, seal manifest `eac2f95b97ccd129`: `outputs/build_up_kit_check.json` and its log; the superseded run is `..._20261025T185544Z__apmc5__ebc359` (`77699717301cf3f0`).
- **Operations:** `records/runs/scene_reconstruction/snapshots_2026-10-25/g1_15s_turntable_ops`, seal manifest `49e9b65481bdfa25`: `sacct_turntable.psv`, `ecc_after_runs.csv`, `dcgm_team_and_admin_cards.csv` (SM clock, power and utilization per minute) and `governor_team_card_clock_events.log`.
- **Protocol and experiment:** `research/studies/scene_reconstruction/protocols/build_up_turntable_v1.md` and `experiments/build_up_turntable_v1.yaml`.
- **Scene:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda` and its `lighting_exposure_v1.json`.
