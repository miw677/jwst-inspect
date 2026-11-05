# Render Mode Naming Finding

The open register item asks whether the fast RTX lane rasterizes, because the project's headline is a rasterized-to-path-traced gap and a fast-versus-reference comparison cannot be labelled that way unless the fast lane really rasterizes. This is the measured answer, taken on the pinned Isaac Sim 6.1.0 container. The run of record is Slurm job 7746 on three slices of the team card on 2026-09-26, with no other process on the card, beside the earlier runs of jobs 7737, 7056 and 6337, each of which has its own executed proof set.

The answer is that RTX Real-Time is selectable, once the build is told to offer it. An earlier revision of this finding said the opposite; that claim was wrong and is corrected below, as are two later readings taken on a shared card and one metric that averaged in the alpha channel. Every number is read from a retained probe sidecar or capture report, and section 6 names the run and proof set each one comes from.

## Contents

- [1. What Was Probed](#1-what-was-probed)
- [2. The Mode Is Held Once The Build Is Told To Offer It](#2-the-mode-is-held-once-the-build-is-told-to-offer-it)
- [3. What The Specified Tests Show](#3-what-the-specified-tests-show)
- [4. The Finding](#4-the-finding)
- [5. What The Lanes Actually Differ By](#5-what-the-lanes-actually-differ-by)
- [6. Evidence](#6-evidence)
- [7. Four Modes, And The Verdict](#7-four-modes-and-the-verdict)

## 1. What Was Probed

The pipeline declared one renderer until this work, so no lane existed to probe. The render mode is now a parameter of the Kit contract, written to `/rtx/rendermode` and `/rtx-defaults/rendermode` at launch because opening a stage re-applies the defaults branch over the live one. Every capture sidecar records the lane the frame was rendered in beside the fast lane the study declares, and that declared lane is the stage's one knob, `DT_PAIRED_FAST_RENDER_MODE`.

In the run of record each of the three modes the build offers was probed at launch sample counts 1 and 128, and RTX Real-Time was probed a second time at each count with its offering flag declared false. Each probe reads the requested mode back after startup, sweeps the path-tracing sample knobs across a ladder and renders an identical frame several times. The reference path tracer was probed through the identical tests as the control, which is what makes the other rows readable. Job 7737 probed the same set, job 6337 probed the modes at both launch counts without the flag, and job 7056 probed them at one launch count with it.

## 2. The Mode Is Held Once The Build Is Told To Offer It

`RaytracedLighting` is selectable. Writing `/rtx/rendermode` at launch is not enough on its own: with the flag `/persistent/rtx/modes/rt/enabled` absent or declared false, the live branch reports `RealTimePathTracing` however the mode is requested, and the substitution is silent.

- **Flag absent:** `/rtx/rendermode` reads `RealTimePathTracing` at both launch counts (job 6337, before the contract declared the flag).
- **Flag declared false, read back false:** `RealTimePathTracing` at both launch counts (jobs 7746 and 7737). The setting is honoured; it simply does not offer the mode.
- **Flag declared true, read back true:** `RaytracedLighting` at both launch counts (jobs 7746 and 7737, and job 7056 at one).

`RealTimePathTracing` and `PathTracing` are held without any flag. NVIDIA's renderer documentation lists the same startup switch, `--/persistent/rtx/modes/rt/enabled=true`, for this mode.

Two earlier readings were wrong and are recorded here rather than quietly dropped. The first concluded that the mode was substituted because our contract wrote it only through the application's renderer argument; writing it on both carb branches changed nothing, so that was not the cause. The second concluded that the mode was not selectable at all; it is, and the flag is what decides. Both errors came from treating an absence of effect as an absence of capability, on a build whose own director already documented that the render mode is not a single-setting switch.

Every mode costs its first use on a fresh shader cache, and RTX Real-Time costs the most. Jobs 7746 and 7737 each ran on a cache root of their own. In job 7746 the first probe of each mode took 392.7 s for `RaytracedLighting`, 256.5 s for `RealTimePathTracing` and 261.0 s for `PathTracing`, against 29.8 to 38.9 s for every later probe once its mode's cache was warm (job 7737: 427.2, 275.9 and 280.0 s, warm 29.8 to 37.7 s). The compile comes after Kit start-up, which took 23.5 to 28.0 s in every probe. For the two path tracers it landed in the stage load (225.8 s and 225.7 s). For RTX Real-Time it landed in the first frame in job 7737 (393.9 s), and in job 7746 outside all three phases the probe times: start-up, load and first frame account for 29.7 s of its 392.7 s, so the rest fell in the untimed warm-up steps before the first timed frame. An earlier figure of 379.6 s came from a run without a proof set and is replaced by these.

## 3. What The Specified Tests Show

The register specifies two tests: the sample knobs must have no effect on the output, and a repeated identical frame must show no accumulation. Both were run on every mode at both launch counts in jobs 7746 and 7737, with the same outcome.

- **The runtime sample knobs separate nothing.** They changed every mode's bytes at both launch counts, the reference's included (a largest pixel difference of 103 to 255 in job 7746). In job 6337 the reference kept its bytes at launch 128, so whether the reference answers these knobs is not even stable between runs; this pipeline sets samples through the launch configuration, and a knob written mid-session is not the control its frames travel through.
- **Repeats separate the reference at launch 128, and nothing more.** At launch 1 no mode repeated byte for byte. At launch 128 the reference repeated byte for byte and both candidates differed between repeats, in jobs 7746, 7737 and 6337. That tells the reference apart from the candidates; it does not say what the candidates are.
- **Launch sample cost is not evidence either way.** From launch 1 to launch 128 the per-frame cost rose 5.63 times for the reference, 1.30 times for RTX Real-Time and 0.96 times for Real-Time 2.0 in job 7746, 7.12, 1.04 and 0.96 times in job 7737, and 0.52, 1.09 and 1.30 times in job 6337. Each reading is the median of two single frames, and the reference goes from dearest to cheapest between runs. The finding artifact's `launch_cost_discriminated` applies its rule to one job alone; this section is the reading across runs.

## 4. The Finding

- **Verified selectable.** `RaytracedLighting` is held when `/persistent/rtx/modes/rt/enabled` is declared true at launch, and is silently replaced by `RealTimePathTracing` when it is not. The contract declares that flag with the lane, so a caller asking for RTX Real-Time gets it or the probe refuses. The refusal was taken for real in job 7732 (section 6).
- **Named for what runs.** The fast lane of the study is `RaytracedLighting` and the reference is `PathTracing`. Whether that lane rasterizes, and may therefore carry the rasterized-to-path-traced name, is a separate question this finding does not settle. Under the register's two tests it behaves like Real-Time 2.0: it moves its bytes across the sample ladder and differs between repeats. And neither test can separate a rasterizer from a path tracer drawing one sample per pixel without accumulation, because both would ignore the sample controls and repeat themselves. Until something can, the comparison is named fast-renderer-to-reference-renderer, and the R2P task identifiers stay.
- **What the vendor documents.** Isaac Sim's rendering-mode reference maps `RaytracedLighting` to "RTX Real-Time (Legacy)" and `RealTimePathTracing` to "RTX - Real-Time 2.0", which "uses path tracing with NVIDIA DLSS neural rendering technologies". The Legacy page calls its mode "a physically based rendering mode", "less accurate and less performant than the RTX - Real-Time 2.0 mode", and says it "will eventually be removed"; it does not say whether primary visibility is rasterized. So the documentation does not settle the naming either, and the study's fast lane is a mode the vendor plans to retire.
- **Measured, not open.** RTX Real-Time and Real-Time 2.0 render beside the reference in one job on an unshared card, so what separates them is read from one allocation under one condition (section 5).
- **Consequence beyond Group 1.** The naming reaches the Group 2 and Group 3 plans, which carry the same R2P framing. That is a program decision for the delivery owners rather than a Group 1 documentation correction.

## 5. What The Lanes Actually Differ By

Job 7746 rendered the twelve retained validation views on all three lanes, one launch at a time, at identical cameras, exposure, materials, stage, frame size, sample count and device. A census of the compute processes the device listed beside every frame found none but each lane's own capture and this notebook's kernel, on all three lanes, so every cost below is a reading of the lane alone. The difference is the mean absolute difference over the three colour channels, with alpha premultiplied as `dtlib.regression` defines it for G1-18, in eight-bit levels.

- **Appearance:** RTX Real-Time differs from the reference by a median of 10.54 of 255, with 76.6 percent of pixels changed at the median view. Real-Time 2.0 differs by 7.35, with 76.1 percent. So RTX Real-Time differs from the reference more than Real-Time 2.0 does.
- **Where it differs:** on RTX Real-Time, `bus_detail` is nearly identical to the reference, a mean of 0.034 over 3.9 percent of its pixels. The mirror views differ across 90 to 100 percent of their pixels at means of 7.0 to 12.7, and `sunshield_closeup` at 13.7 over 92 percent. The disagreement concentrates on specular gold and the sunshield, which is the regime the benchmark exists to measure.
- **Renderer time:** the median view takes 0.150 s on RTX Real-Time, 0.143 s on Real-Time 2.0 and 2.540 s on the reference. View for view, RTX Real-Time takes 1.04 times Real-Time 2.0's renderer time and is the slower of the two on 9 of the 12 views, and outside the calibration view the reference takes 18.5 times RTX Real-Time's renderer time and 18.1 times Real-Time 2.0's. The two fast modes cost about the same.
- **Delivered-frame time:** RTX Real-Time delivers a frame in a median of 0.68 s, Real-Time 2.0 in 0.67 s and the reference in 3.07 s, 4.6 and 4.7 times faster, or 4.8 times each without the calibration view. Buffer writes take a median of 0.45 s on both fast lanes and 0.42 s on the reference, so on an unshared card the write is not a property of the lane.
- **The first view, explained:** `mirror_face_on` is the only view where the reference is faster. It is the exposure calibration view: the exposure probe renders at that exact pose immediately before the timed loop, and with one exposure time across the twelve views the settle steps run only before the first. On the reference its renderer time is 0.117 s against a median of 2.590 s for the other eleven views, while RTX Real-Time's is 0.137 s. The reference arrives at that view with its accumulation already spent at that pose, which is why it is cheap; the per-lane medians are reported with and without it.

Three readings of the shared-card run, job 7737, are corrected by this one and recorded rather than dropped.

- **The fast-mode ordering.** Job 7737 read RTX Real-Time as the faster fast mode on 11 of 12 views, at 0.68 times Real-Time 2.0's renderer time. Its census listed another session's Observatory Kit process beside all three lanes and a Group 2 dataset-generation process of another account beside the Real-Time 2.0 lane and the reference only, so the two fast lanes ran under different contention. On the unshared card the ordering reverses to 1.04, so that reading was the card, not the lanes, and it is withdrawn with the earlier two-job sentence that RTX Real-Time is slower.
- **The write cost.** Job 7737's Real-Time 2.0 writes took a median of 4.53 s against 0.45 s on RTX Real-Time, in the lane that shared the card with the extra process. On the unshared card both take 0.45 s, which settles the question of a lane-dependent write cost.
- **The difference metric.** Every earlier proof set averaged the difference over all four channels of the rgba buffer. The alpha channel is 255 in every frame of jobs 7737 and 7746, so that mean reads a quarter low: job 7737's recorded 8.01 and 5.62 are 10.68 and 7.49 over the colour channels, which the run of record reproduces at 10.54 and 7.35. Jobs 7056 and 6337 recorded 7.93 and 5.57 with the same mean over the capture's rgba buffer, in agreement with job 7737 on that definition.

One behaviour of the build belongs with the lane. Replicator's own `set_render_rtx_realtime()` moves the live mode to `RealTimePathTracing` even when RTX Real-Time is held, and the viewport engine binding puts it back. Every RTX Real-Time probe in jobs 7746 and 7737 records that trail, so anything reaching for that helper to select RTX Real-Time gets Real-Time 2.0 silently. With the flag declared false, the engine binding cannot bring RTX Real-Time back.

## 6. Evidence

- **Stage source:** `notebooks/experiments/render_fidelity_regression/paired_render_v1.py`, protocol `research/studies/render_fidelity_regression/protocols/paired_render_v1.md`, experiment record `research/studies/render_fidelity_regression/experiments/paired_render_v1.yaml`, knobs `config/experiments/paired_render_v1.yaml`, entrypoint `sbatch/run_paired_render.sbatch`, probe program `src/programs/rendermode_probe.py`.
- **Run of record:** attempt `paired_render_v1__20260926T132346Z__apmc5__5f6d2a`, run `20260926T132351Z_paired_render_v1_full`, Slurm job 7746 on `GPU-0663d34b-8e26-1cbf-1839-95829593d38c` with three slices on the interactive tier (D-apmc5-117), code `2e508f0` with a clean worktree, PASSED on a fresh shader-cache root with no other process on the card; proof set `docs/notebooks/paired_render_v1_full_5f6d2a/`. It carries the declared-false and declared-true rows, the first-use compile, the binding trail, both register tests, the launch cost, the three lanes, the census, the calibration view and the colour-channel difference.
- **Shared-card run:** attempt `paired_render_v1__20260926T041619Z__apmc5__471844`, Slurm job 7737 at `cfa4b7a`, proof set `docs/notebooks/paired_render_v1_full_471844/`, with its census in `reports/paired_lanes.csv` and the four-channel difference.
- **Refusal:** attempt `paired_render_v1__20260926T040336Z__apmc5__1bc3a0`, Slurm job 7732 at `ecc3372`, the refusal path with RTX Real-Time requested under the declared-false flag and no substitution variants. Both probes wrote `rendermode_probe_refusal_v1` sidecars after about 30 s, the paired render was blocked, and the job's verdict refused the run (`probes_measured=0 probes_failed=2 lanes_rendered=0/3`). The probe program and the blocked-render path are unchanged between that commit and the run of record's.
- **Flag absent and the earlier pairing:** proof set `docs/notebooks/paired_render_v1_full_784d72/` (job 6337, run `20260922T111015Z_paired_render_v1_full`), and the sealed probe `records/probes/rtx_rendermode_rt_enable_job7024` (D-apmc5-048).
- **First paired run of RTX Real-Time:** proof set `docs/notebooks/paired_render_v1_full_ab3d56/` (job 7056, run `20260925T021533Z_paired_render_v1_full`).
- **Sealed records:** all three attempts above are sealed read-only under `records/runs/render_fidelity_regression/<attempt_id>/`, each with its manifest and `seal.json`.
- **Probe sidecars and frames:** `probes/<mode>_launch<spp>_<variant>/rendermode_probe.json` with the retained `.npy` frames beside each one; the reduced tables are `reports/mode_probe.csv` and `reports/launch_cost.csv`, and the finding is `reports/rendermode_finding.json`.
- **Paired lanes:** `renders/{fast,compare_realtimepathtracing,reference}/capture_report.json`, the per-view comparison at `reports/paired_views.csv`, the per-lane summary with its census at `reports/paired_lanes.csv`, the same-job comparison with `census_matched` in `reports/run_summary.json`, and the figures with sidecars under `figures/`.
- **Vendor documentation, retrieved 2026-09-26:** https://docs.isaacsim.omniverse.nvidia.com/6.0.1/reference_material/rendering_modes.html and https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_rt_legacy.html.

## 7. Four Modes, And The Verdict

This finding left open whether the fast lane rasterizes, because the two tests the register specified cannot tell a rasterizer from a path tracer drawing one sample per pixel. `raster_verdict_v1` answers it from the GPU work each lane issues, and records a fourth mode this finding did not probe.

- **The build offers four modes, not three.** `MinimalRendering` is held at launch beside the three above, with shading modes the build's settings widget names No Rendering, Constant Diffuse, Texture Diffuse and Diffuse/Glossy/Emission.
- **None of the four rasterizes primary visibility.** Under Nsight Systems, with the path tracer, Hydra Storm and nvdiffrast as controls that held, RTX Real-Time and Real-Time 2.0 write their G-buffer every frame with the ray-generation shader `Gbuffer.rgs.hlsl`, the path tracer does the same, and Minimal shades inside the annotator ray-generation pass. The RTX rasterizing plugin compiles only overlay shaders, and no setting path in the renderer libraries selects a rasterized G-buffer.
- **So the fast-renderer-to-reference-renderer name stands for every RTX lane.** A rasterized-to-path-traced comparison needs a raster lane outside Kit's RTX renderer; Hydra Storm and nvdiffrast are the two our team measures, in `docs/findings/rasterized_lane_finding.md`.
- **Evidence:** attempt `raster_verdict_v1__20260928T205909Z__apmc5__5db077`, run `20260928T225055Z_raster_verdict_v1_full`, Slurm job 8248, `reports/verdicts.csv`, `reports/signatures.csv`, `reports/renderer_inventory.json` and `reports/minimal_modes.json`.
