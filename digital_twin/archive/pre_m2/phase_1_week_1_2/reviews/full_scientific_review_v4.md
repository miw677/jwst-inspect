# Technical verdict: conditional GO for Week 3

Start the Week 3 authoring lanes on schedule. Do not publish the Level of Detail (LOD) convergence result, the per-phase Graphics Processing Unit (GPU) memory and energy figures, or a release bundle until the corrections in this document land.

This revises the earlier blanket NO-GO. Independent verification against the complete run tree shows the blockers are narrower, cheaper to fix, and located differently than the previous revision diagnosed. Three findings previously rated P0 block no task in the Week 3 plan: the external render path, the CPU physics device, and the lighting frame. One prescribed remedy would consume substantial GPU hours without changing the outcome, and three others describe work the run has already done. A ledger of every superseded statement appears in "Corrections to the previous revision" near the end of this document, so nothing is silently dropped.

Every number in this document was reproduced from `runs/20260809T191423Z_full_scientific` or from notebook source. Where a figure could not be reproduced, that is stated explicitly.

## Review scope and evidence integrity

I reviewed plan revision 4, the 14 megabyte raw notebook, the executed notebook and its Portable Document Format export, the technical review report, and the complete run tree.

**Correction to the previous revision's scope statement.** The earlier review concluded from a 402-file slim archive that checkpoints, NumPy arrays, OpenEXR images, raw sweep blocks, Nsight Systems traces, and the executed notebook were unavailable for verification. They are all present. The run directory is 912 megabytes and contains:

* `outputs/capture/sweep_blocks/quality/device0/` with 151 files, including 108 measured luminance arrays and 12 reference arrays at 512 samples per pixel.
* `outputs/reports/nsys/cold_persistent.nsys-rep` at 61 mebibytes and `cold_persistent.sqlite` at 166 mebibytes.
* `outputs/exports/` with the executed notebook, offline Hypertext Markup Language, a print variant, and two Portable Document Format files.
* `outputs/logs/telemetry_20260809T191423Z_full_scientific.parquet` with 3,511 raw samples across 21 columns.
* `src/` with 13 generated modules including the NVIDIA Warp kernels.
* `outputs/audit/collider_ray_bundle.npz` with the raw ray geometry.

Because these exist, most of the previous revision's "could not validate" statements are now resolved, and several of its conclusions change as a result. I recomputed the convergence metrics from raw pixels, reconstructed `phase_summary.csv` from the raw telemetry parquet, reconstructed the launch journal totals, and rederived the collider ray hits from the raw bundle. All four reconstructions matched the run's own reported values, which means the instrumentation is faithfully recording what it claims to record. The disputes in this document are about what those recordings mean, not about whether they are real.

The notebook executed in strict order: 137 code cells, execution counts 1 through 137, no Jupyter error outputs. That confirms completion, not scientific correctness.

**The real packaging gap.** `src/package_run.py` is staged in the run tree and executable, and it never ran. There is no release bundle, no `SHA256SUMS`, no final manifest, and no release index. `outputs/reports/release_gate.json` is frozen at `"written_by": "notebook"`, `"bundle_sha256": null`, `"final_manifest_sha256": null`, `"release_ready": false`. The three required states the reports describe as "deferred to packaging" were therefore never decided rather than merely postponed, and acceptance row W2-I is currently unsatisfiable because its stated remedy is to rerun the reproduction drill "against this run's verified bundle after packaging," and no such bundle exists.

What does exist in `bundles/` for this run is a review tarball, a slim review tarball, two detached hashes, and two Portable Document Format files, all produced by an ad-hoc path 17 minutes to 25 minutes after notebook exit. For comparison, the sbatch-launched run `20260809T174817Z_test` carries the full packaging set including `post_packaging_report.json`, `release_index.json`, and `slurm_accounting.json`.

The run was also interactive rather than batch. `gpu_allocation.json` records empty Slurm identifiers, `"step_mode": "standalone_srun"`, `"sacct_is_terminal": false`, and a cgroup of `/user.slice/.../app-org.chromium.Chromium-703589.scope`. MLflow was configured with `MLFLOW_ENABLE: auto` and never attempted because credentials were absent; `run_full.sbatch` sources those credentials, and sbatch was bypassed. This is a completed notebook execution in `full_scientific` mode, not a completed full-scientific release run.

## Findings by tier

Sections below are numbered in reading order, which is not strictly tier order. The tier is what decides whether a finding blocks Week 3.

| Tier | Section | Finding | Consequence |
| --- | --- | --- | --- |
| P0 | 1 | The convergence gate is misspecified and the OptiX denoiser is an uncontrolled confound | The G1-17 fidelity-versus-compute curve cannot carry a quality claim |
| P0 | 2 | Per-phase GPU memory and energy are whole-device figures summed across two devices | Resource and energy results are not attributable and must be retracted |
| P1 | 3 | Packaging never ran, so the release chain is open and W2-I is unsatisfiable | No promotion is possible and the reproduction drill cannot close |
| P1 | 4 | The member-facing render path shares nothing with the governed path and is exempt from every image gate | Team reproduction produces materially different images with no detection |
| P1 | 5 | The physics device was never chosen, the collider recommendation is self-refuting, and collider overlap is ungated | Physics evidence is unattributed to a decision and the LOD selection is noise |
| P1 | 7 | Eight report statements are contradicted by their own artifacts | The primary report is not yet a paper-quality technical record |
| P2 | 6 | The lighting attitude gap is correctly declared, but Horizons frame provenance is not captured | Ephemeris reproducibility rests on an undeclared convention |
| P2 | 8 | The deliverable notebook is unlinted and untyped, release gates use bare assertions, and coverage is unmeasured | Release-critical checks can be disabled by one environment variable |
| P2 | 9 | Three NVIDIA dependencies are carried with documented claims to work they do not perform | The stack narrative overstates measured GPU usage |

---

## 1. The convergence gate is misspecified, and more samples will not fix it (P0)

The measured result is correct and reproducible. The diagnosis and the remedy in the previous revision are both wrong.

### What the run measured

From `outputs/reports/persistent_render_sweep.json`, key `quality.per_spp`. Bars are masked log-luminance root mean square error at most 0.02, Structural Similarity Index Measure at least 0.98, and edge agreement at least 0.90. Confidence intervals are 95 percent block bootstrap over 1,000 resamples.

| Samples per pixel | Log-luminance error (CI high) | Structural Similarity (CI low) | Edge agreement (CI low) | Converged |
| --- | --- | --- | --- | --- |
| 16 | 0.13745 (0.17787) | 0.92505 (0.92108) | 0.72208 (0.71762) | false |
| 32 | 0.11376 (0.15637) | 0.95062 (0.93509) | 0.76113 (0.75137) | false |
| 64 | 0.10746 (0.13021) | 0.96052 (0.94495) | 0.79195 (0.78854) | false |
| 128 | 0.09451 (0.11170) | 0.96418 (0.95711) | 0.82625 (0.80454) | false |

`converged_spp` is `[]` and `recommended_spp` is `null`. All 60 rows of `quality.per_regime` also report false; the best single regime is `held_out_b` / `aft_optics` at 128 samples per pixel with 0.0274, still above the bar.

I reconstructed the analysis mask from the labelled instance segmentation intersected with the reference log floor, obtained exactly 84,781 pixels for `held_out_a` matching `reference.held_out_a.mask_pixels`, and recomputed masked log-luminance error against the mean of the four reference frames. Every per-frame value reproduced to five decimal places. **The negative result is a real measurement of real pixels, and the gate logic implements the stated criterion correctly.**

### Why the previously prescribed remedy would fail

The previous revision instructed the team to extend the sweep to 256, 512, and 1024 samples per pixel and to use at least three cameras. Two of those instructions are already satisfied and the third would not work:

* 512 samples per pixel already exists. It is the reference, not a missing rung. The ladder is 16, 32, 64, and 128 measured against a 512 reference. The genuinely absent levels are 256 and 1024.
* Three cameras already exist: `held_out_a` at azimuth 118 degrees, `held_out_b` at 214 degrees, and `held_out_c` at 302 degrees.
* Extending the ladder cannot converge. Across an eightfold increase from 16 to 128 samples per pixel, the error falls only from 0.13745 to 0.09451, a factor of 1.45 against the 2.83 that ideal Monte Carlo scaling predicts. The empirical exponent is approximately -0.18, not -0.5. Reaching 0.02 would require roughly 2,860 samples per pixel under ideal square-root scaling and roughly 714,000 at the observed rate. **Adding 256 and 1024 would consume GPU hours and return the same verdict.**

That the observed exponent is nowhere near -0.5 is itself the finding. Something other than sample noise dominates the residual.

### What actually causes the failure

**The bar pools a 4.5-decade dynamic range under one relative tolerance.** Binning the 128 samples-per-pixel error by reference brightness:

| Brightness band | Pixels | Log-luminance error |
| --- | --- | --- |
| Darkest 25 percent | 21,196 | 0.16111 |
| 25 to 50 percent | 21,196 | 0.11568 |
| 50 to 75 percent | 21,196 | 0.05986 |
| 75 to 90 percent | 12,718 | 0.02118 |
| Brightest 10 percent | 8,479 | 0.02006 |

The brightest decile sits at the 0.02 bar. The pooled failure is carried entirely by the dark tail. The log floor is set three decades below the masked median, and 10.2 percent of masked pixels sit within one decade of that floor. A single relative bar asks near-black pixels to agree as tightly as fully lit ones, which no achievable sample count will satisfy. The run already computes the right quantities and does not gate on them: `highlight_rmse` is 0.02109 at 128 samples per pixel while `shadow_rmse` is 0.16133.

**The OptiX denoiser is running and is neither declared nor swept.** `outputs/reports/nsys/cold_persistent_nvtx_sum.txt` records `RenderOp: Optix-7 Denoising` executing 306 times at a mean of 68,097 nanoseconds, plus creation of an `optixdenoising::OptixDenoising75` context. Denoising is absent from `design.fixed_across_settings` and is not a factor in the sweep. A denoiser fundamentally reshapes the error-versus-sample-count curve, and if it is active at both 128 and 512 samples per pixel it can contribute a sample-count-dependent bias that the study currently attributes to sampling. This is the most likely explanation for the -0.18 exponent, and it is the single highest-value thing to test.

**The three blocks are not independent.** Pairwise masked log-luminance error between blocks at identical sample count and camera:

| Camera at 128 spp | Block 0 to 1 | Block 0 to 2 | Block 1 to 2 |
| --- | --- | --- | --- |
| held_out_a | 0.00141 | 0.11978 | 0.11980 |
| held_out_b | 0.00146 | 0.10772 | 0.10768 |
| held_out_c | 0.00092 | 0.08830 | 0.08824 |

Blocks 0 and 1 produce essentially the same image while block 2 differs by the same magnitude as the error being measured. The instance-mask footprints are pixel-identical across all three, so this is a different sample sequence, not a camera or geometry difference. The bootstrap resamples three blocks that carry approximately two distinct realizations, so the interval it produces, and specifically the `loglum_rmse_ci_hi` the gate keys on, is not a usable uncertainty. The three repeats are worse: averaging them reduces error by a factor of 0.999 rather than the 1.732 that independent draws would give.

**The reference is single-launch.** `SWEEP_REFERENCE_BLOCK` is 0, and `quality.reference.*.blocks` names one GPU-and-block identifier for all three cameras. Any per-process state that shifts the image, as block 2 demonstrably does, is baked into the ground truth. The four reference repeats are correlated in the same way, so `reference_own_error` of 0.01296 understates true reference noise, and the bar's stated 1.5-times headroom rests on that underestimate.

**The hero preset is off the ladder.** `capture_suite_sidecar.json` records `hero_preset.spp: 256`, a level the convergence study never measured. The most expensive renders in the pipeline carry no quality evidence.

**The null result does not propagate.** `recommended_spp` and `converged_spp` appear in no file other than the sweep sidecar. They are absent from `results.json`, `review_report.md`, `execution_report.md`, `decisions.md`, and `acceptance_week1_2.csv`. The notebook standard output states the finding plainly, but a reader of the reports would not learn that the study failed.

### Required correction

1. Replace the single pooled bar with per-band bars. Gate `highlight_rmse` and `shadow_rmse` separately against separately justified tolerances, and state the log floor's derivation rather than inheriting it.
2. Declare the OptiX denoiser in `design.fixed_across_settings` and run one denoiser-off arm at 128 and 512 samples per pixel. If the exponent moves toward -0.5 with denoising off, the denoiser is the confound and the study design changes accordingly.
3. Diagnose the block 2 divergence before quoting any interval. Until the per-render noise is understood, report point estimates without confidence intervals rather than reporting an interval built on two realizations.
4. Render the reference from at least three independent launches, and measure reference own-error from genuinely independent draws.
5. Add 256 samples per pixel so the hero preset is scored. Do not add 1024 until items 1 through 3 are resolved.
6. Propagate `recommended_spp: null` into `results.json`, the review report, and the acceptance table so the negative result is visible outside the sweep sidecar.

The convergence negative result is one of the strongest scientific findings in the run. It belongs on page 1 of the technical report, stated as a finding about the metric and the denoiser rather than as a bare failure.

### The cheap experiment that unblocks G1-17

The Week 3 plan fixes the LOD comparison at 1024 by 1024 and 64 samples per pixel and decides the curve on Structural Similarity, mean absolute difference, and embedding root mean square error. The question that actually gates that decision is narrow: **does render variance exceed the image difference between LOD candidates?**

That is directly answerable from data the run already has, without waiting for the convergence redesign. Render one pilot LOD candidate at 64 samples per pixel on the three held-out cameras, compute the same metrics against the full-detail asset, and compare that delta against the measured within-condition repeat noise at 64 samples per pixel. If the LOD delta is comfortably above the noise floor, the sweep can proceed at 64 samples per pixel with the noise floor published as the instrument's resolution. If it is not, the preset must rise before any sweep hours are committed. This costs a handful of renders and replaces an open-ended convergence campaign with a decision.

---

## 2. GPU memory and energy are whole-device figures summed across two devices (P0)

The previous revision was right and understated the magnitude. I reconstructed `phase_summary.csv` from the raw telemetry parquet and reproduced it, which confirms the code path below is the one that produced the shipped file.

### What the numbers actually measure

`outputs/reports/phase_summary.csv` has 43 phase rows and columns `phase, start_ts, wall_s, gpu_active_s, gpu_energy_kj, peak_gpu_mem_gb, io_mb, artifacts, mb_per_s`. The sampler in notebook cell 41 collects both device-level and process-scoped memory:

```python
row[f"gpu{i}_mem_gb"] = mem.used / 1024**3
...
procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
row[f"job_gpu{i}_mem_gb"] = sum(p.usedGpuMemory or 0 for p in procs if p.pid in tree_pids) / 1024**3
```

The summary in cell 286 then uses the device-level column and sums across both visible GPUs:

```python
gpu_active_s = float(sum((grp[f"gpu{g}_util_pct"] > 5).sum() for g in tel_gpu_ids)) * TELEMETRY_INTERVAL_S
gpu_energy_j = float(sum(grp[f"gpu{g}_power_w"].sum() for g in tel_gpu_ids)) * TELEMETRY_INTERVAL_S
peak_mem_gb = float(max(grp[f"gpu{g}_mem_gb"].max() for g in tel_gpu_ids))
```

Two NVIDIA RTX PRO 6000 Blackwell devices were visible, each with 97,887 mebibytes. The run held eight of sixteen site shards and asserted no sole occupancy anywhere.

### Measured consequences

**Memory is off by a factor of 40.8 and tracks a co-tenant.** Reported peak is 95.59 gigabytes, which is exactly the full device capacity. The job's own peak was 2.34 gigabytes on GPU0 and 0.00 on GPU1. The correlation between `gpu0_mem_gb` and `job_gpu0_mem_gb` is **-0.080**, essentially zero and slightly negative. The decisive evidence is a dip: four consecutive phases report 9.32 to 9.40 gigabytes while the job's own footprint was unchanged at 1.28 to 1.34 gigabytes. A foreign allocation of roughly 80 gigabytes was released and retaken, the reported metric moved tenfold with it, and the workload's actual memory did not move at all.

**Energy is billed mostly to a device that never rendered.** All GPU rendering ran on GPU1, confirmed by `nsys_profile_record.json` and by `persistent_render_sweep.json`. GPU0 contributed 1,370.7 kilojoules of the reported 1,952.01 kilojoules, or **70.2 percent**, while the job's process tree held an average of 1.24 gigabytes there. Across samples in phases that do no GPU work at all, GPU0 still reads 98.0 watts, 6 percent utilization, and 90.3 gigabytes against 1.49 gigabytes of job memory. That idle floor alone accounts for roughly 344 kilojoules, or **17.6 percent of the reported total**, attributable to no phase of this run.

**Nine phases report GPU-active seconds exceeding wall-clock seconds**, because activity is summed across two devices. The worst are `9.2.4 dcgm diagnostic` at 258 seconds wall against 502 GPU-active, and `9.2 capture run` at 626 against 1,211. Three phases imply a mean power above the 525 watt limit of the larger card, peaking at 722.4 watts.

### The fix is not simply to swap columns

The previous revision implied that switching to the process-scoped column resolves this, and that the compute figure needs rebuilding. Both need correcting. The figure in cell 282 already plots `job_gpu{g}_mem_gb`, the correct column; it is the comma-separated summary that uses the wrong one. And the job-scoped column is itself wrong in the other direction: it reads 0.00 for all 3,511 samples on GPU1 even though GPU1 demonstrably rendered with 36.07 gigabytes resident, because Kit and Isaac Sim render inside containerized `srun` children whose process identifiers never appear in the parent's process tree.

**The honest statement is that this run has an over-attributing metric in the summary and an under-attributing metric in the telemetry, and no correct per-phase GPU memory or energy figure for the containerized render work at all.**

### One energy number survives

The sweep's per-frame energy is sound and should be kept. It reads `nvmlDeviceGetTotalEnergyConsumption` inside the rendering process, differenced around each whole sample-count setting, on a handle opened by device Universally Unique Identifier under a guard:

```python
assert visible.startswith("GPU-"), f"CUDA_VISIBLE_DEVICES must name the device by UUID so energy and clocks are attributed to the device that rendered, got {visible!r}"
```

I verified the arithmetic end to end from the per-block rows: 100.18, 177.23, 330.38, and 642.66 joules per frame at 16, 32, 64, and 128 samples per pixel, each the exact median across the three blocks. It remains a device counter rather than a per-process one, so it needs a tenancy caveat, but it is bracketed, single-device, and identifier-pinned. **Retract the per-phase figures; keep this one with its caveat stated.**

### Required correction

* Rebuild `phase_summary.csv` from process-scoped memory, and solve the containerized-child attribution problem by having each `srun` child report its own peak through the existing sidecar mechanism rather than inferring it from the parent's process tree.
* Stop summing GPU-active time and power across devices. If an aggregate is wanted, name it aggregate device-seconds and report it beside the per-device series, never as a job metric.
* Record the rendering device explicitly per phase, so energy is attributed to the device that did the work.
* Add a co-tenant sentinel. The sampler already enumerates every compute process on both devices every second and discards the foreign ones; recording their presence costs nothing and would have flagged the 90 gigabyte floor immediately.
* Run scientific energy benchmarks in a verified no-co-tenant window, and record that verification.
* Fix two secondary defects: `wall_s` is a sample count rather than measured elapsed time, and `set_phase()` appends two extra samples per transition, so short phases are inflated by up to two seconds. Separately, `GPU_COUNT_EXPECTED` is 1 under the single-GPU profile while the assertion is `>=`, which is why a two-device environment passed a one-device profile check silently. That mismatch is the root cause of the cross-device summing and should become an equality check.

Current per-phase memory and energy figures should be retracted from the paper evidence.

---

## 3. Packaging never ran, so the release chain is open (P1)

Fifteen of eighteen required states hold. The three that do not are `artifact_registry_coverage`, `mlflow`, and `package`, each recording `"measured": "not_evaluated_in_notebook"`, `"decided_by": "src/package_run.py"`, and the note "packaging has not run yet; the gate stays closed until it does."

The reports describe these as deferred, which would be reasonable if packaging subsequently ran. It did not. The consequences are concrete: `promote.sh` would refuse this run, the release gate carries a null bundle hash, and W2-I cannot close because its remedy requires a verified bundle for this run. The reproduction drill on file reproduced run `20260801T214642Z_full`, not this one.

Notebook-side states are otherwise clean. `release_gate.json` records "notebook-side states not at a pass value: none," and registry coverage at notebook exit is 776 of 776.

Two acceptance rows deserve credit rather than criticism and should be preserved as-is through any rewrite. W2-C is deferred solely on absent MLflow credentials with every technical condition passing, which is an honest deferral rather than a disguised failure. W1-D reopened itself on a content-hash mismatch, detecting that reviewed content drifted after review rather than counting a stale approval.

### Required correction

Run the corrected pipeline through one batch command:

```bash
sbatch run_full.sbatch
```

That run must produce and verify the executed notebook, offline Hypertext Markup Language, the technical review report, the final manifest, `SHA256SUMS`, a detached release index, the bundle and its detached hash, re-extraction verification, MLflow parent closure, and Slurm terminal accounting after the parent job exits. MLflow credentials must be present in the environment or at `MLFLOW_CRED_FILE` before launch, since bypassing sbatch is what skipped the credential sourcing block on this run.

---

## 4. The member-facing render path shares nothing with the governed path (P1)

The governed Kit applications report zero errors and zero tracebacks across 18 launches. The external `jwst-gui render` deployment check reports 162 error records and 5 tracebacks, and exits 0 after writing a Portable Network Graphics file. The clean-start gate excludes it explicitly, on the grounds that the notebook does not choose that application's configuration.

The gate-design defect is real: the path members are expected to use is precisely the path that must be governed most strictly. But the causal story in the previous revision is wrong, and the divergence is far wider than an error-policy exemption.

### The memory errors did not produce the bad image

The 162 errors split cleanly in time around the image write:

* **101 errors before the file was written**, between 18.9 and 25.7 seconds: one inotify watch exhaustion warning and all the extension-import tracebacks, at startup.
* **61 errors after the file was written**, between 61.9 and 67.2 seconds: every CUDA and Vulkan out-of-memory record, during teardown.

The log ordering is unambiguous, with `wrote .../baseline_scene_check_model_a_tool_launch.png (mean 20.57)` preceding the first memory error by more than 20 seconds. **The delivered image was not corrupted by the memory failures.** Attributing the bad image to out-of-memory conditions would send the fix at the wrong target.

### The image is wrong because the tool is a different renderer

`jwst-gui render` takes only a stage path and an output path as positional arguments; everything else arrives through the environment. Its wrapper launches the stock `isaacsim.exp.base.python.kit` experience, not the authored, hash-pinned `dt_p1_phase1.kit` whose 19 extension dependencies, 7 required extensions, and 10 render settings the governed path verifies on every launch. That is the direct cause of the 101 startup errors: those extension imports fail because nobody curated the extension set.

| | Governed path | `jwst-gui render` |
| --- | --- | --- |
| Kit experience | `dt_p1_phase1.kit`, hash-pinned, 19 dependencies verified | `isaacsim.exp.base.python.kit`, stock |
| Sun direction | Horizons-derived vector at epoch | Hard-coded `RotateXYZ(-45, 25, 0)` |
| Sun angular size | 0.5198 degrees, measured at epoch | Hard-coded 0.53 |
| Sun intensity | 227,058.41, irradiance divided by measured response | `RENDER_SUN` environment variable, default 1200 |
| Dome and star map | Authored, intensity 0.4935978 | Absent, `RENDER_DOME` defaults to off |
| Earthshine | Authored, intensity 0.2595985 | Absent |
| Exposure | Solved scale 0.0049929, extended Reinhard, white point 4x | None |
| Camera | Hero azimuth 35, elevation 18, 35 millimetre | Fixed offset times diagonal times zoom |
| Content check | Content metrics, per-view quality gates, silhouette, linear OpenEXR | Mean at least 2 |
| Error policy | Zero errors, zero tracebacks, enforced | None |

The over-exposure follows deterministically. The notebook passes `RENDER_SUN = 227058.41`, an intensity calibrated to be viewed through an exposure scale of 0.0049929, into a script that applies no exposure scale at all. That is 189 times the tool's own default with no exposure solve. The tool's only guard is a mean floor of 2, with no ceiling, so a blown-out frame passes by design.

### The images differ as expected

Recomputed with the notebook's own metric definitions, both images 1920 by 1080 from the same stage:

| Image | Non-background | Saturated | Mean | 99th percentile |
| --- | --- | --- | --- | --- |
| Governed cold launch | 3.41 percent | 0.00 percent | 1.457 | 71 |
| Governed cache-warm | 3.28 percent | 0.00 percent | 1.403 | 71 |
| `jwst-gui` tool launch | 9.94 percent | 6.58 percent | 20.570 | 255 |

The governed sidecar independently records `nonbg_frac: 0.03412085` and `sat_frac: 0.0` alongside a full gate panel that passes. The tool output carries no sidecar, no linear array, no silhouette array, and no linear OpenEXR. It is the only render in the run exempt from measurement, and it is registered as a "deployment path reference render."

The deployment check asserts exactly two things:

```python
assert tool_code == 0, f"the member-facing render command failed on {stage_list[0]} (exit {tool_code}): {tool_text[-500:]}"
assert tool_png.exists() and tool_png.stat().st_size > 0, f"jwst-gui render reported success but wrote no file at {tool_png}"
```

### Required correction

* Make `jwst-gui render` launch the same `dt_p1_phase1.kit` experience and consume the same generated render specification, lighting specification, camera contract, and exposure solve as the governed path. The justification is systematic divergence across nine dimensions, not the 162 log lines.
* Treat any CUDA out-of-memory, Vulkan allocation failure, Kit error, fatal record, or Python traceback as a nonzero result, whether it occurs before or after the image is written.
* Require image-metric agreement against the governed render and run the same content and quality gates on the tool output, rather than checking file existence.
* Remove the ungoverned-process exemption from the release gate.
* Add a regression test that injects a failed render which still writes an image, and verify that the gate closes.

Until this is fixed, the documented member reproduction path is unsafe.

---

## 5. The physics device was never chosen (P1)

The previous revision reported that "the process was launched with a CUDA device setting, but the actual simulation backend recorded by the run was the Central Processing Unit," and treated this as a GPU fallback. The first half of that sentence is false, and the correction changes what Week 3 should do.

### What the field means, and what it does not

`outputs/reports/physics_report.json` records:

```json
"runtime": {
  "scene": "/PhysicsScene", "gravity": 0.0, "device": "cpu",
  "dt_held": 0.016666666666666666, "view_updates": 1, "backend": "numpy",
  "stepping": "isaacsim.core.simulation_manager", "bodies": "isaacsim.core.experimental.prims"
}
```

`device` is genuinely the PhysX simulation device, not an array-backend flag. In Isaac Sim 6.0.1, `SimulationManager.get_device()` derives its answer from the `/physics/suppressReadback` setting combined with the scene's broadphase type being GPU and GPU dynamics being enabled. The symmetric setter confirms it: `set_device("cuda:N")` sets the CUDA device, enables readback suppression, sets broadphase to GPU, and enables GPU dynamics. So `"cpu"` means multi-box-pruning broadphase, GPU dynamics off, readback on.

`backend: "numpy"` is the misleading field. It is a hardcoded string literal in the report writer, not a readback, and the only call behind it is `SimulationManager.set_backend("numpy")`, deprecated since version 1.8.0 with the note that the experimental core API relies solely on Warp regardless.

### Nothing requested GPU physics

There is no fallback here because there was no request. Across the whole notebook: zero occurrences of `set_physics_sim_device`, `SimulationManager.set_device`, `enableGPUDynamics`, `gpuDynamics`, `useGpu`, `broadphase`, or `PhysxSceneAPI`. The stage authors nothing either:

```usda
def PhysicsScene "PhysicsScene"
{
    float physics:gravityMagnitude = 0
}
```

With no `PhysxSceneAPI` applied, `get_enabled_gpu_dynamics()` raises, and `get_device()` short-circuits to CPU. The field is recorded once, asserted nowhere, and carried into no gate.

**The correct criticism is not that PhysX fell back. It is that the run never made a device decision at all.** Every physics number in this report was produced by CPU PhysX by default rather than by choice. Whether CPU is right for a 1,600-shape, single-body, zero-gravity scene is arguable and probably yes; the problem is that nobody argued it, so the number carries no engineering claim either way.

### The cook warnings are real and had no effect on this run

There are two warning families from the cooking plugin, emitted in pairs: 274 records of "failed to cook GPU-compatible mesh, collision detection will fall back to CPU" and 274 paired records naming oblong shape as the cause. They cover **139 unique prim paths** and all originate from a single launch, `physics_smoke`, which recorded 694 warnings. Attributing by interleaving against the script's own level prints: 135 during the `convexHull:16` cook and 139 during the `convexHull:255` cook, zero during the authored hull, bounding sphere, bounding cube, or `convexHull:8`.

The nuance that matters: PhysX attempts a GPU-compatible cook regardless of whether GPU dynamics is on. Since GPU dynamics was never enabled, **this fallback had no effect on how this run actually simulated.** It is a signal about collider geometry quality, not about a degraded simulation.

Across the 18 governed launches there are 1,692 warnings against zero errors and zero tracebacks. The gate limits errors and tracebacks and does not limit warnings.

### The collider LOD recommendation is self-refuting

| Approximation | Step (ms) | Cook (s) | p95 error (m) | Hit agreement | Worst inside (m) | Selectable |
| --- | --- | --- | --- | --- | --- | --- |
| `convexHull` (authored) | 1.2879 | 0.453 | 1.8905 | 0.98755 | 17.1705 | yes |
| `boundingSphere` | 1.3205 | 0.290 | 12.1845 | 0.60745 | 11.2023 | no |
| `boundingCube` | 1.2568 | 0.721 | 6.5937 | 0.80410 | 17.1031 | no |
| `convexHull:8` | 1.2728 | 0.399 | 9.1896 | 0.72935 | 10.1711 | no |
| `convexHull:16` | 1.2229 | 0.740 | 3.9143 | 0.88785 | 17.1705 | no |
| `convexHull:255` | 1.2644 | 0.687 | 1.8905 | 0.98755 | 17.1705 | yes |

The previous revision noted that `convexHull:255` and the authored hull report identical p95 fidelity. It is stronger than that: **their raw 20,000-element distance arrays are bit-identical.** `convexHull:16` is not. So `convexHull:255` is not an independent data point, it is the authored hull re-measured. The selection logic nonetheless sorts selectable levels by step cost and cook time and recommends switching on a 1.9 percent step-time difference that is pure timing noise. The emitted recommendation refutes itself on its face: "switch to convexHull:255, which costs 1.02 times less per step at a p95 hit-distance error of 1.890 m against the authored 1.890 m."

Reported cook times of 0.29 to 0.74 seconds are also warm-cache figures. The knob's own note records the cold cost at 318 seconds, so the 900 second budget is never exercised by these numbers.

### Collider fidelity gaps

* 153 of 7,312 reference hits, or **2.0925 percent**, land on geometry with no collider, against a 5 percent ceiling.
* Worst inside-collider discrepancy is **17.1705 metres** on the aft flap assembly, which is the worst offender for four of the six approximations.
* Twelve prims are recorded as unsuited to a single convex hull. After the aft flap outlier, the next four are sunshield membrane layers at 0.8306, 0.3036, 0.2622, and 0.1600 metres, consistent with a hull chording across a curved shell.
* The fidelity limit `PHYSICS_LOD_FIDELITY_TOL_M` is a **single global 2.5 metre scalar**, not class-specific, and its source note concedes it was set from the observed distribution rather than from the envelope. It sits roughly 32 percent above the 1.89 metre value it must accept.
* **Collider overlap is measured and completely ungated.** 335 of 400 sampled colliders, or 83.75 percent, overlap another shape, across 2,161 overlapping pairs, while `PHYSICS_OVERLAP_FRAC_MAX` is 1.0. This was not noted in the previous revision and is a live gap.

**The stray cube is confirmed.** `rays.uncollided_prims` names `/root/Cube/Cube` as the sole entry with 153 hits. I verified it independently from `outputs/audit/collider_ray_bundle.npz` by reconstructing hit points as origin plus distance times direction: the bounding box spans -1.00000195 to 1.00000227 in x and -1.00000149 to 1.00000184 in y, an axis-aligned 2 metre cube centred on the world origin. `geometry_audit.csv` corroborates with 8 points, 6 faces, total area 24.0, and six identical 4.0 square metre faces. It carries no collider and is invisible to the per-instance coverage metric, which sits at 1.0.

### The closed-form bars are two bars, and one residual is a reference-choice artifact

The acceptance text saying "closed-form agreement 1 percent" is wrong, but so is treating the 1.9 percent result as a violation. The notebook uses 1 percent for linear velocity, displacement, ballistic drift, and angular velocity, and 2 percent for rotation only. Worst residuals: rotation at **1.8628 percent** against its 2 percent bar, and every other quantity at or below 1.28e-6. Conservation over 240 unforced steps passes with linear momentum drift at exactly 0.0 and kinetic energy at 2.628e-5 against a 0.002 bar.

The rotation row deserves scrutiny for a different reason than the previous revision gave. All three torque axes land at 1.862 to 1.863 percent, consuming 93 percent of their bar while everything else sits six orders of magnitude below. That is systematic, not scatter. For torque about x the measured value is 0.009977280, the scored closed form is 0.010166667, and the recorded alternate continuum form is 0.010000. The measurement is 0.23 percent from the continuum form and 1.86 percent from the form it is scored against, and the report also carries a path-length value matching the arclength integral and a stepwise value matching the measurement. **This is a geodesic-versus-arclength reference discrepancy, not an integrator error.** The 2 percent bar exists to accommodate a methodological choice, which should be stated as such rather than presented as measurement tolerance.

### The ground truth was on the GPU

Worth stating plainly because the device field invites the opposite reading: the ray reference that the entire collider fidelity study is measured against runs on the GPU through NVIDIA Warp. A `wp.Mesh` bounding volume hierarchy is built from world-space render triangles and queried with a `ray_first_hit` kernel on `cuda:0`, with initialization asserting a CUDA device is present. The CPU side is the PhysX collider query being measured, executed through `raycast_closest` in a Python loop at 0.078 to 0.101 seconds per level.

### Required correction

1. Make the physics device an explicit, asserted, recorded decision rather than an inherited default. Author `PhysxSceneAPI` on the stage, set the device deliberately, assert that `SimulationManager.get_device()` returns what was requested, and gate on the match. **Do not mandate CUDA.** CPU is a defensible choice for this scene; an unexamined default is not.
2. If a GPU lane is opened, treat GPU-to-CPU collision fallback as release-fatal for that lane only, and report CPU and GPU baselines separately with step time, cook time, collision-query time, GPU memory, shape count, and accuracy against render geometry.
3. Remove `convexHull:255` from the selectable set or make the selector reject candidates whose distance arrays are identical to an existing candidate. A 1.9 percent step-time difference is not a fidelity-versus-cost tradeoff.
4. Report cold cook time beside warm, since the 318 second cold cost is what a fresh environment pays.
5. Replace the single global 2.5 metre limit with class-specific limits. Mirror segments, booms, membranes, bus surfaces, and contact-critical structures should not share one absolute error bar.
6. Set a real `PHYSICS_OVERLAP_FRAC_MAX`. An 83.75 percent overlap rate against a bar of 1.0 is an unmeasured dimension.
7. Replace oblong and curved-shell hulls with segmented convex hulls or convex decomposition, and remove the stray origin cube.
8. Add a collider-error heatmap over the spacecraft and a table of the worst affected prims.

---

## 6. The lighting attitude gap is declared and on-plan (P2, downgraded from P0)

The previous revision rated this a P0 blocker described as the Sun vector being applied in the wrong frame. The physics of that statement is accurate. The severity rating is not, and it should not gate Week 3.

### What is true

The Horizons vector's components are ecliptic, and they are handed to a stage-frame light with no rotation. `LIGHTING_SPEC` carries the raw direction to every render instrument, and there is no call to the frame-conversion function anywhere on the render path. Effectively both the ecliptic-to-observatory and observatory-to-stage rotations are identity.

### Why it is not a blocker

This is a declared limitation with a machine-readable state, an owner, and a scheduled week, not a silent bug. `lighting_model.json` says so in the artifact itself:

```json
"frame": "Horizons ecliptic frame, applied in the stage frame pending the V1/V2/V3 mapping"
```

The same declaration appears in the capture sidecar, in notebook standard output, in `frame_transform_tests.json` as an `attitude_gap` explaining that the missing leg is an observing-schedule product rather than an ephemeris one, in `release_gate.json` as the informational state `frame_attitude_unscheduled`, and in acceptance row W2-F2 at tier `evidence_only` with status `expected_gap`. Captures are labelled with the pose they were rendered at rather than as epoch-correct. Plan revision 4 schedules the attitude source at G1-10S in weeks 7 through 11, so the run is on plan.

The observatory-to-stage leg is genuinely earned rather than asserted. V1 is the fitted plane normal of 36 reference-anchored mirror segments with its sign resolved by the field-of-regard constraint rather than by convention, V3 is the mirror-to-shield centroid displacement with the V1 component removed, and V2 closes right-handed. Orthonormality holds to 2.22e-16. Two features taking no part in the construction agree: the sunshield normal sits 0.0077 degrees out of the V1-V3 plane and the mid-boom axis 0.1164 degrees off V2.

**The previous revision listed two defects that are one.** With no attitude source, the ecliptic-to-observatory rotation is undefined, so identity is as defensible as any other choice. Applying the measured observatory-to-stage rotation alone would change the direction by 0.125 degrees and would not make the frame more correct. The accurate description is that the lighting direction is an arbitrary but documented pose, not an epoch-correct one.

### The radiometry is correct

Every derived quantity reproduces against first principles. Sun angular diameter of 0.5198 degrees matches `2·asin(695700/(1.02513906·149597870.7))`. Visible-band irradiance of 629.216 watts per square metre matches 661.25 divided by the square of the range in astronomical units. Earthshine, diffuse sky, lit radiance floor, exposure reference radiance, exposure scale, stops below unity, and the renderer sun intensity of 227,058 all reproduce exactly. The range of 1.02514 astronomical units is correct for 2026-07-27, when Earth is near aphelion; the commonly quoted 1.01 figure would have been wrong for this epoch.

`radiometric_calibration.json` is a real 12-point fit with an R-squared of 0.99999967 and a maximum residual of 0.082 percent, and it records what it replaced: hand-raised renderer-unit literals of 3000 and 1200 that treated the symptom of an unlit environment rather than either cause. Both dome and earthshine are authored in every render mode, which is the fix for the previously near-black path-traced frames.

### The genuine remaining gap

`ephemeris_manifest.csv` records only filename, row count, byte count, hash, and creation time. **The Horizons reference frame, centre, target, and query parameters are captured nowhere.** The "ecliptic" label in `lighting_model.json` is asserted by the notebook, not carried by the data. I confirmed it empirically: at 2022-01-01 the sun-centred z-component is -0.00185 where an equatorial frame would give approximately 0.387, so the tables are unambiguously ecliptic. But a pipeline this rigorous about provenance should not require a reviewer to infer its reference frame from arithmetic.

### Required correction

* Record the Horizons query parameters, specifically reference plane, centre, and target, in `ephemeris_manifest.csv`.
* For the Week 3 G1-04 work, declare the canonical synthetic attitude explicitly. Define a reproducible observatory pose satisfying the sunshield pitch and roll constraints, name it as synthetic in the lighting specification, and apply it through the measured observatory-to-stage rotation so the frame chain is exercised end to end. This costs little and removes the implicit-identity ambiguity without waiting for week 7.
* Keep irradiance and attitude as separate factors in the Week 3 lighting experiment. The before-and-after exposure comparison is valid under the synthetic regime and does not need epoch correctness.

---

## 7. Eight report statements are contradicted by their own artifacts (P1)

The measurement layer of this run is strong. The reporting layer is where it breaks down, and the failure mode is consistent: prose assembled from the wrong key of the right file, or from a snapshot taken before the run finished. The previous revision found three of these; there are eight. Ranked by how much a reader would be misled.

### 7.1 Figure counts, stated two ways in the same file

The reports, the release gate, and the acceptance table all say **28 figures with 14 vector companions**. `figure_publication_closeout.json` says **33 and 19**, and the filesystem agrees: `outputs/figures/` holds exactly 33 Portable Network Graphics files and 19 Scalable Vector Graphics files.

The stale source is `figure_publication.json` and `figure_ledger.csv`, both snapshots taken five figures before the run finished, and the state string in `release_gate.json` was built from them. Meanwhile `execution_report.md` states both numbers: line 37 says 28 and 14, and line 87, fifty lines later, says "19 of 33 carry a vector companion."

The underlying gate is legitimately passing. All 14 raster-only entries are plates, so every plot and table does ship a vector companion, and the largest raster is 2.997 megapixels against a 3.0 ceiling. The rule holds across all 33; only the count is wrong. Note also that W2-U's criterion says "every figure in the deliverable," which a ledger covering 28 of 33 does not evidence.

**Fix:** regenerate the ledger and the publication record at run end rather than mid-run, and rebuild the state string and the acceptance row from the closeout artifact.

### 7.2 "117 of 112 table paths are host tables"

Arithmetically impossible, and the previous revision was right to flag it. The 117 is `backends.pandas`, counting every pandas-backed path of any kind. The 112 is `paths.tables`, counting tables only. They are not commensurable.

### 7.3 The correction to 7.2 is also wrong

The previous revision proposed the execution report's phrasing, "108 host and 3 device table paths," as the fix. That is wrong too. **All three cuDF paths have `kind=parse`, not `kind=table`.** Every one of the 111 table rows in `dispatch_log.csv` has `backend=pandas`.

The correct counts are: **111 table paths, all host, zero device.** Six parse paths, three host and three device. Four array paths, three host and one device. Plus one concat and one merge, both host. Total device paths across all kinds: four. Report each category independently and never mix a backend total with a kind total.

A related off-by-one persists: `backend_dispatch.json` reports 117 pandas against the log's 116, and `paths.tables` 112 against `measured_tables` 111, because one path was recorded after the log was flushed.

### 7.4 The renderer median of 1.449 seconds is pooled, which the same documents forbid three times

I recomputed from the four latency files, 64 frames each. The two real stage medians are **0.7089 seconds** for `material_check` and **2.2000 seconds** for `scene_check_model_a`, matching `persistent_stats_per_stage_device` exactly. The value 1.449 appears nowhere in the sidecar; it is the median of all 256 frames pooled across both stages, which I reproduced as 1.4486.

It is labelled "per frame per stage-device pair," and there is no stage-device pair with that median. It contradicts the figure's own bar, which says renderer cost is "reported per stage-device pair rather than pooled"; it contradicts `review_report.md` line 120, which says medians are "never pooled across two different products"; and it contradicts the sidecar's `pooling_note`, which pools launch latency deliberately and states that nothing pools renderer cost.

The derived claim inherits the defect. "One warm launch equals 107 frames" is 155.3 divided by 1.449. Done per stage it is 219 frames for `material_check` or 71 for `scene_check_model_a`. The true answer differs threefold depending on which scene is meant, and 107 is neither.

One further caveat the reports drop: the sidecar warns that frame times sit on rungs roughly 0.060 seconds apart rather than scattering about a centre, and that a median can fall in the empty space between rungs. The cold-versus-warm agreement check honours this by comparing floors. The published headline is a median.

**Fix:** report launch amortization independently for each stage, and publish the tenth-percentile floor beside every median as the sidecar instructs.

### 7.5 The 40-million-row cuDF crossover is a sentinel, not a measurement

The previous revision cited this as a measured crossover supporting host placement. The placement decision is correct; the provenance is not.

`dispatch_calibration.csv` tops out at **4,000,000 rows**, and the best end-to-end speedup anywhere on the ladder is 0.489. The device never wins at any tested size, so `op_breakeven` is null for all four operations, and the code emits ten times the top rung as a "never wins" placeholder:

```python
_dispatch_beyond = DISPATCH_LADDER[-1] * 10
```

That sentinel is then printed as "the measured 40000000-row break-even" on all 111 pandas dispatch rows and repeated in the review report. The conclusion stands and the counterfactual is honest, at 2.23 seconds of transfer cost avoided, but the word "measured" must go.

The array break-evens are genuinely measured and should be labelled differently: 1e7 elements for percentile statistics at 5.491 times, 9,998,244 for windowed filtering at 8.474 times, and 1e8 for elementwise reduction at 3.105 times.

### 7.6 The decision log names the wrong plan revision

`decisions.md` D-009 records the plan baseline as "digital_twin_plan.md revision 2." Both reports and `release_gate.json` say revision 4, with the same expected hash, so this is a stale label rather than a different baseline. It matters because `document_lint.json` claims to check that the plan revision agrees with the ratified baseline and reports no revision claim found in `decisions.md`, meaning the check passed over the exact string it exists to catch.

### 7.7 W2-N reports a mid-run snapshot as a result

The acceptance row and the execution report state "103 table paths (largest 3202 rows) ... 2186 ms." The final values are 111 measured table paths of 112, largest 3,507 rows, and 2,231 milliseconds avoided. The row is not marked as a snapshot.

### 7.8 Registry size is stated three ways

The review report says 789 registry rows, the coverage figure says 776 countable files, and the provenance figure says 442 registered artifacts. The underlying files give 789 rows in the comma-separated registry, 816 records and 801 distinct paths in the JSON-lines registry, and 833 tree files with 776 countable and 776 registered in the release gate. These reconcile through the volatile-glob exclusions, but no report explains the 442, and a reader has no way to derive it.

### The lint that passes over all of this

`document_lint.json` reports `"state": "documents_consistent"` with `"problems": []`. All seven of its checks are string-presence checks: terminology, run identifier presence, acceptance identifiers appearing exactly once, no orphan identifiers, state names and values appearing in both reports, one decision-log entry per experiment, and plan revision agreement. **None compares a number in a report against the artifact that produced it.** That is why it passes while the review report says "117 of 112" and the execution report states two different figure counts fifty lines apart.

It also ran against text that was subsequently edited. The lint records the execution report at 30,063 bytes and the review report at 39,733; on disk they are 30,143 and 39,751. Both files changed after the lint ran, so the consistency verdict does not cover the shipped text.

**Fix:** add numeric assertions to the lint. Every quantity that appears in report prose should be sourced from a named key in a named artifact and compared at lint time, and the lint should run last, after the final byte of both reports is written.

### Two prior criticisms that the artifacts do not support

**Gate naming.** The previous revision objected that `scene_release_gate_pass` is misleading while three release rules fail. The mechanism is pinning rather than suppression: the gate is fixed to those three rules at those exact counts and still blocks on any rule outside them or on any of them getting worse. That is a defensible construction and is documented in `metadata.expected_phase_gap_reason`. The naming could still be clearer, so adopting distinct state names remains worthwhile, but this is cosmetic rather than a gate-design defect.

**Scale conclusions.** The previous revision asked for tighter language. The run's language is already correct. Every number verifies: best fit 0.9984651, cluster interval 0.9946 to 1.0002, x-axis leverage 1.125 percent against a 5 percent floor, two landmark families, three distinct family-level draws from 4,000 resamples, F of 7.03 at p of 0.0070. Despite that p-value the run declines to claim anisotropy, returning `uniform_scale_not_separable_population_underdetermines_axes`, setting `gates_the_verdict: false`, stating that the p-value is not treated as calibrated, and labelling the interval "coarse" with an explicit instruction to read the leave-one-family-out span beside it. One detail worth adding to the record: the `mirror_span` family has exactly one member, so leave-one-family-out reduces to a single-landmark fit. The actionable item from the previous revision stands unchanged: add off-plane, independently sourced landmarks in Week 3 before any anisotropic conclusion.

**Taxonomy completeness.** All four numbers verify: definition completeness 1.000, vocabulary alignment 0.8333 which is exactly 10 of 12 component classes carrying prim-name evidence, 2,697 unmatched prims, and 98 unresolved conflicts each literally marked "unresolved, needs review." But the run already draws the distinction the previous revision asked for. Acceptance row W1-E reads "definition completeness 1.000 (a class-list property, never scene coverage)," and the figure bar says the same. This is a metric-naming problem, not an overclaim: rename the metric so a reader skimming the state vector does not see a perfect score beside a taxonomy that fails to match 56 percent of meshes.

---

## 8. Notebook and code quality (P2)

Measured counts, correcting the previous revision where it was wrong:

| Metric | Value | Previous revision |
| --- | --- | --- |
| Cells | 297 total, 137 code, 160 markdown | 137 code, correct |
| Lines in code cells | 17,655 | 17,655, correct |
| Function definitions | **318**, of which 248 top-level | 187, wrong |
| Class definitions | 16 | not stated |
| `assert` statements | **432**, of which 222 at column 0 | 359, wrong |
| `raise` statements | 25 | not stated |
| Median code cell | 85 lines | 85, correct |
| Maximum code cell | 843 lines | 843, correct |
| Type-annotated definitions | 4 of 318 | not stated |

A median of 85 lines and a maximum of 843 in one cell is too large for reliable scientific review, and 17,655 lines in a single notebook remains the central structural problem. That conclusion from the previous revision stands.

### Tests already exist and pass

**The instruction to "add unit and integration tests" is already satisfied and should be removed from the backlog.** There are 44 test files totalling 7,760 lines, with 428 test functions expanding to 485 collected cases. They run in about 21 seconds with 484 passing and 4 skipped.

The design is better than typical. `tests/nbsource.py` extracts real functions from the notebook by abstract syntax tree and real knob defaults from `knob(...)` calls, then executes them in a test-supplied namespace, on the stated principle that "the notebook is the deliverable, so a test suite that re-implements its mathematics tests the re-implementation." Coverage spans material mathematics, frames and geometry, image metrics, backend dispatch, the state graph, the promotion gate, physics runtime, ephemeris windows, the watchdog, and provenance, with five JSON fixtures capturing real regression cases.

What is actually missing is measurement: there is no coverage tooling at all, no `pytest-cov` and no coverage target, so line coverage over roughly 15,000 statements is unknown.

### What the linter does not see

`ruff.toml` selects a reasonable rule set at a 160 character line length, and it passes cleanly. But it excludes `runs`, `releases`, `bundles`, `backup`, `outputs`, `src`, and `*.ipynb`. **Neither the 17,655-line deliverable notebook nor the roughly 257 kilobytes of generated `src/` modules is linted.** Coverage is effectively the test suite and tooling only.

Substitute checks exist and are real: `assets/run_checks.sh` validates notebook JSON, compiles every cell with warnings promoted to errors, checks define-before-use ordering across cells in execution order, and verifies the checkpoint contract. The exclusion rationale is technically sound, since a file-oriented linter chokes on the `%%step_checkpoint` magics. Still, the deliverable receives no unused-import, shadowed-builtin, or mutable-default analysis.

There is no type checking of any kind: no mypy, no pyright, no configuration, and only 4 of 318 functions annotated.

### Two directories both called `src`

The repository `src/` holds 3 files totalling 24,977 bytes, untouched since August 1 while the notebook is dated August 9. The run `src/` holds 13 generated files totalling roughly 257 kilobytes, written out at runtime from string literals in the notebook, including a `capture_suite.py` 3.4 times the size of the repository version of the same name.

Production code is therefore not modularized. It is embedded in the notebook and emitted at execution time. This is deliberate and documented, and it produces genuinely clean artifacts such as `warp_geometry.py`, but it means a quarter of a megabyte of executable code has no reviewable source of truth outside a 14 megabyte notebook, and the repository `src/` is a stale remnant that should be removed or reconciled.

### Release gates rest on bare assertions

With 432 assertions against 25 raises, release-critical checks are assertions and vanish silently under `python -O`:

```python
assert sys.executable.startswith(_shared_env_root), f"kernel interpreter {sys.executable} is outside the shared root {_shared_env_root}; ..."
assert _isaac_img.exists(), f"pinned Isaac Sim container missing at {_isaac_img}"
assert len(_req_bad) == 0, f"requirements.txt does not reproduce this kernel: {...}"
assert OPTIX_CACHE_BIN.is_file() and OPTIX_CACHE_BIN.stat().st_size > (1 << 20), ...
```

Also assertion-gated: renderer settings read-back verification, validator rule budgets, calibration validity, and the generated `promote.sh` run-identifier check. Under optimization the run would proceed with an unpinned environment, a missing container, absent OptiX weights, or a renderer quietly in the wrong mode.

In fairness the risk is latent rather than active. Execution goes through `jupyter nbconvert --execute`, which does not pass `-O`, and `PYTHONOPTIMIZE` is set nowhere. The messages are also unusually good, explaining consequence and remedy rather than just the failed predicate. But release-gating logic that one environment variable can disable is a fragile foundation, and converting the roughly 20 environment and gate assertions to explicit exceptions is mechanical.

`requirements.txt` is a strength and needs no change: all 30 dependencies are exactly pinned, several with recorded reasons for their ceilings, and the pins are enforced at runtime against the live kernel.

### Required correction

* Move production implementations into versioned modules under a maintained `src/`, and reduce the notebook to configuration, orchestration, result loading, analysis, and figures. Remove or reconcile the stale repository `src/`.
* Bring the notebook and the maintained modules inside the linter, and add static type checking.
* Add coverage tooling and publish coverage and test duration.
* Convert release-critical assertions to explicit exceptions.
* Extend the existing suite to the gaps this review opens: convergence band gating, error-log gating including the external render path, backend dispatch category counting, GPU physics device selection, collider candidate de-duplication, resource attribution, and packaging hash-chain closure.

---

## 9. NVIDIA stack assessment

Reported versions: cuDF 25.10.00, cuML 25.10.00, CuPy 14.0.1 on CUDA 13, RMM 25.10.00, Warp 1.16.0, nvImageCodec 0.9.0, NVML driver 580.95.05, Asset Validator 1.19.3, Isaac Sim 6.0.1, on an NVIDIA RTX PRO 6000 Blackwell.

The classification below separates components that are merely imported, constructed but unused, and measurably executing work.

| Component | Status | Required action |
| --- | --- | --- |
| NVIDIA Warp | **Executing.** 4 kernels over 1,601 meshes, 493,791 faces, 508,482 points at 1.84e9 faces per second; produces the ray ground truth for the collider study | Expand into LOD geometry metrics and collider-distance analysis |
| RTX path tracing and Isaac Sim | **Executing.** 5 Kit startups, hash-pinned experience, 19 dependencies and 10 settings verified per launch | Unify all rendering behind the governed Kit application |
| OptiX denoiser | **Executing but undeclared.** 306 invocations in the trace, absent from the sweep design | Declare it and make it an explicit experimental factor |
| NVTX | **Executing.** 74 ranges recorded, 74 found in trace, worst relative difference 0.0004 against a 0.35 tolerance | Retain; this is the strongest cross-check in the project |
| USD Asset Validator | **Executing.** 60 rules across 7 categories over 8 stages | Make expected-gap and release states semantically distinct |
| CuPy | **Executing.** 24.8x end-to-end at 1e8 elements for windowed filtering, 13.2x for percentile statistics | Retain; note only 1 of 4 array paths qualified in this run |
| RAPIDS cuDF | **Executing narrowly.** 2.34x and 2.52x on two ephemeris parses; correctly dispatched away from all 111 tables | Retain measured placement; relabel the crossover per finding 7.5 |
| Nsight Systems | **Executing with limits.** Raw trace and database present; hardware counters blocked and the CUDA kernel table is empty | Obtain counter permissions or state the limitation in the report |
| DLSS and frame generation | **Deliberately disabled**, with the reasoning that an invented frame is a fabricated measurement | Retain and cite this as a methodological strength |
| cuML | **Import and version only.** The sole attribute access anywhere is `__version__` | Use it for a real workload or remove it from the stack and from `requirements.txt` |
| RAPIDS Memory Manager | **Import and version only.** No memory resource configured; CuPy uses its own default pool | Configure and measure a real memory resource or remove the claim |
| nvImageCodec | **Constructed, never invoked.** Decoder and Encoder are referenced exactly once each, on the lines that create them; the texture lane uses OpenImageIO | Run the conversion lane through it and benchmark, or remove it and its three backend wheels |
| PhysX GPU | **Never requested.** See finding 5 | Make the device an explicit asserted decision |
| Nsight Compute | **Absent entirely.** No invocation, no report file, no mention | Add one kernel-level study or drop it from the stack narrative |
| DALI, TensorRT, Triton, CV-CUDA, cuPyNumeric, nvmath, MatX, cuSpatial | **Absent entirely** | No action; they are not in scope for this phase |

### Two documented claims the code does not perform

These are worse than unused imports, because the documentation asserts work that does not happen and pulls GPU dependencies into a "reproducible" environment on false premises.

The cuML import comment reads "GPU estimators for weld-candidate and taxonomy clustering," and `requirements.txt` states that "the geometry audit clusters weld candidates and the taxonomy clusters unmatched prims on device rather than on host." The geometry audit does find weld candidates, 249,091 of them across 1,497 meshes, using a **Warp hash-grid kernel**. No cuML workload exists anywhere.

The nvImageCodec construction prints "decoder and encoder constructed for the GPU texture lane." There is no GPU texture lane; the conversion path uses OpenImageIO throughout.

### What the profiling actually shows

Nsight Systems 2025.3.2 profiled one target, the cold persistent render launch, and both the raw trace and the exported database ship with the run. Two limitations are self-reported and both should appear in the technical report: GPU hardware counters were not collected because `RmProfilingAdminOnly` is set, so occupancy and memory throughput are absent; and although CUDA tracing was requested, the CUDA kernel table is empty because the renderer submits through Vulkan and OptiX. The profile is therefore an NVTX, OptiX API, and Vulkan timeline rather than a CUDA kernel profile, and describing it as GPU kernel analysis would overstate it.

Its useful findings: startup is dominated by extension loading, with `omni.client` alone consuming 18.8 seconds of a 34.0 second application initialization, and 400 pipeline-creation events totalling 9.2 seconds of shader compilation. Those are the real optimization targets for launch cost, and they are currently unexploited.

### Independent cross-validation worth preserving

Two engines agree without sharing code. The Warp geometry audit independently found 1,497 meshes with weld candidates and 91 with invalid normals; the Asset Validator, a completely separate implementation, reports `WeldChecker: 1497` and `NormalsValidChecker: 91`. That is a genuine verification result and belongs in the paper.

Note also that the 3,008 validator warnings are identical across seven of eight stages, which means every defect is inherited from the delivered source asset and no pipeline stage introduces or repairs any. That is a useful negative control.

### The right strategy

The dispatch study deserves particular credit and should be defended rather than "fixed." It publishes CuPy and cuDF **losing** on most real paths, keeps 111 tables on the host because the largest is 3,507 rows, and quantifies the counterfactual at 2.23 seconds of pointless transfer. NVIDIA-centric engineering means measured placement, not mandatory GPU placement. The correct posture is RTX and OptiX for rendering, Warp for geometry and collision analysis, CuPy for large image operations, RAPIDS only above a measured crossover, PhysX with a deliberate device choice, Nsight Systems and Nsight Compute for verified bottleneck analysis, and management-library telemetry under controlled attribution.

Imports are not evidence. Measured execution is evidence, and three components currently supply only the former.

---

# Corrections to the previous revision

Recorded so that superseded guidance is traceable rather than silently dropped. Anyone acting on the earlier document should read this table first.

| Previous statement | Status | Correct position |
| --- | --- | --- |
| The archive is a slim package excluding arrays, OpenEXR, sweep blocks, Nsight traces, and the executed notebook | **Wrong** | The run tree is 912 MB and contains all of them. The real gap is that `src/package_run.py` never ran |
| Extend the sweep to 256, 512, and 1024 samples per pixel | **Wrong** | 512 is already the reference. Error scales as spp^-0.18, so extension cannot converge. Redesign the bars instead; add 256 only to score the hero preset |
| Use at least three cameras | **Already satisfied** | `held_out_a`, `held_out_b`, and `held_out_c` were used throughout |
| Repeat the high-sample reference across independent processes and blocks | **Correct, retained** | The reference is single-launch and its repeats are correlated |
| Evaluate an OptiX denoiser configuration rather than an undocumented default | **Correct and understated** | It is already running, 306 invocations, undeclared and unswept. It is the leading explanation for the -0.18 exponent |
| The process was launched with a CUDA device setting and PhysX fell back to CPU | **Wrong** | No `set_device` call, no `PhysxSceneAPI`, no GPU request anywhere. The device was never chosen |
| Enable and verify PhysX GPU dynamics; hard-fail on CPU collision fallback | **Reframed** | Make the device an explicit asserted decision. CPU is defensible for this scene; the plan does not require GPU physics |
| The 274 GPU cook fallbacks invalidate the physics results | **Overstated** | GPU dynamics was never on, so the fallback did not affect how this run simulated. It is a collider-geometry signal |
| `convexHull:255` and the authored hull report identical p95 fidelity | **Correct and understated** | Their raw distance arrays are bit-identical; `:255` is the authored hull re-measured |
| The ephemeris Sun vector is applied in the wrong frame (P0) | **Downgraded to P2** | Declared in seven places including a gate state and acceptance row W2-F2, and scheduled at G1-10S for weeks 7-11 |
| There are two frame defects: no attitude, and an ecliptic vector treated as a stage vector | **One defect** | With no attitude the rotation is undefined; identity is as defensible as anything |
| The external render's CUDA and Vulkan failures produced an invalid image | **Wrong causally** | All 61 memory errors occurred after the file was written. The image is wrong because of a different Kit experience and a missing exposure solve |
| Use process-scoped GPU memory instead of device memory | **Insufficient** | The process-scoped column reads 0.00 on the rendering device because Kit runs in containerized children outside the process tree |
| Rebuild the compute figure from corrected data | **Wrong target** | The figure already plots the correct column; the comma-separated summary is what uses the wrong one |
| Retract the render sweep's joules-per-frame figures | **Partially wrong** | That measurement is bracketed, single-device, and identifier-pinned. Keep it with a tenancy caveat; retract the per-phase figures |
| Fix the backend denominator to "108 host and 3 device table paths" | **Also wrong** | 111 table paths, all host, zero device. The three cuDF paths are parses |
| The measured 40-million-row cuDF crossover supports host placement | **Conclusion right, provenance wrong** | 40 million is a "never wins" sentinel at ten times the top ladder rung. The ladder stops at 4 million |
| `scene_release_gate_pass` is a gate-design defect | **Downgraded** | The mechanism pins three rules at exact counts and still blocks on regression or on any rule outside them. Renaming is cosmetic |
| Scale conclusions need tighter language | **Already correct** | The run declines to claim anisotropy despite p = 0.0070 and labels the interval coarse. The off-plane landmark recommendation stands |
| Taxonomy completeness is presented as scene completeness | **Already distinguished** | W1-E and the figure bar both say it is a class-list property. Rename the metric |
| 187 function definitions, 359 assert statements | **Wrong** | 318 definitions and 432 assertions |
| Add unit and integration tests | **Already satisfied** | 428 tests, 485 cases, 484 passing in 21 seconds. What is missing is coverage measurement |
| Include the raw Nsight trace in the bundle | **Already satisfied** | Both the trace and the database ship. The real limitations are blocked hardware counters and an empty CUDA kernel table |
| Nsight Compute listed in the target strategy | **Gap not flagged** | It has zero use anywhere in the project |
| Replace release-critical assertions with explicit exceptions | **Correct, retained** | Roughly 20 environment and gate assertions; risk is latent because execution does not pass `-O` |
| Add static type checking; publish coverage | **Correct, retained** | No type checking exists and only 4 of 318 functions are annotated |

---

# Week 3 lane decision

Assessed against the actual Week 3 tasks in plan revision 4, not against a generic notion of readiness.

| Week 3 lane | Decision |
| --- | --- |
| G1-02 segment extraction, 18 named posable prims | **Proceed now.** Nothing in this review blocks it |
| G1-03 zone authoring as knob-dimensioned prims | **Proceed now.** Nothing in this review blocks it |
| G1-04 environment layer and the exposure experiment | **Proceed now.** Declare the synthetic attitude explicitly. The before-and-after histogram experiment is valid and does not need epoch correctness |
| G1-05 gold mirror and kapton authoring | **Proceed now.** Hold comparative render conclusions until the convergence instrument is fixed |
| G1-06 contract freeze and render-validate skeleton | **Proceed now, highest priority.** The sidecar schema should carry the corrected resource fields from the outset |
| G1-17 LOD candidate generation by quadric decimation | **Proceed now.** Geometry work is independent of the render instrument |
| G1-17 LOD render harness at 1024 by 1024 and 64 samples per pixel | **Proceed to build; run the noise-floor pilot before committing sweep hours** |
| G1-17 metrics pipeline, peak GPU memory column | **Blocked.** See below |
| G1-17 fidelity-versus-compute conclusion | **Hold** until the pilot or the convergence redesign establishes the instrument's resolution |
| G1-20 physics overlay authoring, colliders and cited mass | **Proceed now.** The plan requires collision approximations per component class and `Usd:Physics` validation, none of which needs GPU PhysX. Make the device an explicit recorded decision as part of the authoring |
| Paper-ready performance, energy, or GPU scaling results | **Hold** |

**One Week 3 task is directly blocked by finding 2 and needs sequencing attention.** Seema's LOD metrics pipeline is specified to collect "triangle and vertex counts, render time, peak GPU memory, per-camera image deltas into parquet." Peak GPU memory is currently the 40.8-times-overstated whole-device figure that tracks a co-tenant rather than the workload. If the pipeline is built on the existing telemetry column, every LOD candidate will record approximately the same meaningless number and the memory axis of the fidelity-versus-compute curve will be worthless. Fix the per-child memory reporting before that column is wired, or the Week 3 deliverable inherits the defect.

---

# Required exit gate before the Week 3 scientific experiments

This replaces the earlier nine-item gate. Items already satisfied and items that cannot work have been removed; the remainder is specific and testable.

1. **A render instrument with known resolution.** Either the convergence redesign passes (per-band bars with justified tolerances, the denoiser declared and tested with one off arm, the block 2 divergence diagnosed, a multi-launch reference, and 256 samples per pixel added so the hero preset is scored), or the noise-floor pilot demonstrates that the LOD delta at 64 samples per pixel exceeds the measured within-condition noise, with that noise floor published as the instrument's resolution. One of the two, not neither.

2. **One governed render path.** `jwst-gui render`, notebook probes, captures, and sweeps use the same Kit experience, camera specification, lighting specification, exposure solve, and error policy. Zero CUDA allocation failures, Vulkan allocation failures, Kit errors, fatal records, and tracebacks, whether before or after the image is written. The tool output passes the same image gates as the governed render.

3. **An explicit physics device decision.** `PhysxSceneAPI` authored, the device set deliberately, the runtime device asserted to match the request, and the choice recorded with its rationale. Selectable collider candidates de-duplicated so bit-identical levels cannot be recommended against each other. A real overlap bar in place of 1.0. The stray origin cube removed. Class-specific fidelity limits replacing the single 2.5 metre scalar.

4. **Valid resource attribution.** Per-child process memory reported by each containerized render step rather than inferred from the parent process tree. No whole-device metric labelled as a job metric. No GPU-active time summed across devices. The rendering device recorded per phase. A co-tenant sentinel running throughout, and energy benchmarks taken in a verified no-co-tenant window.

5. **Complete batch execution.** One `sbatch run_full.sbatch` with MLflow credentials present, packaging run to completion, the bundle verified by re-extraction, terminal accounting collected after the parent job exits, and the reproduction drill rerun against this run's verified bundle so W2-I can close.

6. **A corrected primary report.** All eight contradictions in finding 7 resolved, numeric assertions added to the document lint so report prose is compared against its source artifacts, and the lint run last so it covers the shipped text. Page 1 states the render non-convergence, the external render divergence, the physics device decision, the resource attribution limitation, and the packaging status. Every negative result is presented as a finding rather than hidden behind a pass state.

7. **A declared frame regime.** Horizons query parameters recorded in the ephemeris manifest, and the observatory attitude either loaded from a documented source or explicitly declared synthetic and applied through the measured observatory-to-stage rotation.

---

# Final decision

**Approve Week 3 as an authoring and remediation phase, starting on schedule.** G1-02, G1-03, G1-04, G1-05, G1-06, G1-20, and LOD candidate generation are all unblocked, and the highest-value remediation work runs in parallel with them.

**Do not publish the G1-17 fidelity-versus-compute result, any per-phase GPU memory or energy figure, or a release bundle** until the exit gate above passes in one clean batch `full_scientific` run.

The underlying instrumentation is good enough that this is a reporting and attribution problem more than a measurement problem. Four independent reconstructions from raw data matched the run's own numbers exactly, the run repeatedly declines to overclaim where evidence is thin, and the dispatch study publishes its own GPU losses rather than manufacturing a success story. The work required is to fix what the numbers are labelled as, close the packaging chain, and make three unexamined defaults into deliberate decisions.
