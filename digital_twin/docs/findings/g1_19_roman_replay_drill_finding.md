# G1-19 Roman Replay Drill Finding

For G1-19 we rebuilt the published Roman scene v4 in full mode from a clean worktree at the commit its `REPRODUCE.json` names, under a member account that did not publish it, and compared the rebuilt package with the published one, following the JWST drill (protocol `jwst_replay_drill_v1`, request 200) as the template. This finding states what reproduced, how the rendered differences measure against the G1-18 golden set, what the recorded command and record leave out, and how the sealed copy was judged.

## Contents

- [1. Answer](#1-answer)
- [2. The Run](#2-the-run)
- [3. Stage Timings](#3-stage-timings)
- [4. File Comparison](#4-file-comparison)
- [5. Rendered Differences](#5-rendered-differences)
- [6. Release Checks On The Rebuild](#6-release-checks-on-the-rebuild)
- [7. Defect List](#7-defect-list)
- [8. Acceptance Against The Protocol](#8-acceptance-against-the-protocol)
- [9. Limits](#9-limits)
- [10. Evidence](#10-evidence)

## 1. Answer

The Roman scene reproduces. All 16 deterministic scene files of v4 came out of the rebuild; 15 are byte-identical to the published files, the root `roman_inspect_scene_v4.usda` among them, and the sixteenth, `layers/physics_v1.usda`, differs only in its two declared provenance lines. `tools/compare_rebuilt_package.py` returns `reproduced: true` on the sealed copy with nothing missing but the staging record. The 136 rendered files that differ are not a reproduction failure: every semantic segmentation matches once the label ids are mapped through each run's own label table, the colour renders differ by at most 5 of 255 levels on a few pixels, and the frozen G1-18 regression check passes 35 of 36 views against the published renders; the one view over its ceiling is over it by less than the published release's own renders are against the golden frames on that view (section 5). The recorded command does not run as written on a member's grant, and the record names one commit where the published v4 was built across four.

## 2. The Run

- **Release under drill:** `/data/shared/assets/digital_twin/roman_inspect_scene/versions/v4`, root sha256 `da12c1363d88eee5411b31dcd93bd6de48f7c0fb2f4ebe3bc5f0d91d8c0f5a25`, 453 files in `asset_manifest.csv`. Its `REPRODUCE.json` names commit `7ff0fc93dc5ab40d7774f225d14796183721dd0d` with `DT_TARGET=roman DT_RELEASE_NAME=roman_inspect_scene_v4` and a `<plan.json>` placeholder.
- **Publisher's run of record:** `records/runs/reuse_reproduction/target_build_v1__20261011T012911Z__apmc5__9b9b89`, seven jobs: 13223, 13253, 13257, 13259 and 13277 on 12 member slices, 13294 and 13388 on 6 administrative slices.
- **Checkout:** a detached worktree of the member's clone at `7ff0fc93`, clean before and after; no source file was edited.
- **Raw inputs:** all 22 inputs that `REPRODUCE.json` pins re-hash to their recorded sha256 (job 24966, repeated into a sealed record in job 25126).
- **Attempt:** `target_build_v1__20261021T014909Z__sdaingade__001f91`, full mode, batch partition, 6 slices of the team card, with a plan beside the attempt.
- **First job, 24915:** stopped after 62 s in its first stage: the calibration capture's container step was refused with "CPU binding outside of job step allocation", because the job had been submitted from inside an editor job (24913, CPUs 0 to 3) whose binding the batch job inherited (defect 9).
- **Second job, 24916:** the same settings submitted from a shell outside any job, into the same attempt. Stages 1 to 7 are green. The release gate ran every section and built the package; it is not green, so the launcher stopped with exit 1 and the scheduler records the job as FAILED after 05:30:23 (section 6).
- **Settings:** `--gres=shard:user:6 --cpus-per-task=16 --mem=64G --time=14:00:00`, `DT_LOOKDEV_RENDER_WORKERS=2`, `DT_RELEASE_CAPTURE_WORKERS=1`. `DT_EXPORT_ONLY` was left at its default of 0, as in the publisher's run, so every stage ran as a script and again as its executed notebook and the timings compare. `PLAYWRIGHT_BROWSERS_PATH` was not passed; the launcher at `7ff0fc93` exports it.
- **Seal:** the attempt is sealed as `records/runs/reuse_reproduction/target_build_v1__20261021T014909Z__sdaingade__001f91` (8,837 files, manifest `635707e2`), every subtree except the two validation runs' Nsight profiles (`validation_set_profile.nsys-rep` and `.sqlite`), which embed the job's environment, home paths included, and stay in the member's scratch.

## 3. Stage Timings

Elapsed seconds per stage from each attempt's `outputs/runs/ledger.csv`, the green row of each stage; both runs include each stage's script and executed-notebook passes. The publisher ran stages 1 to 7 on 12 slices and the gate on 6 administrative slices; the drill ran all eight on 6.

- **calibrated_environment_v1:** publisher 126, drill 309.
- **geometry_rebuild_v1:** publisher 368, drill 670.
- **measured_materials_v1:** publisher 133, drill 130.
- **labels_and_zones_v1:** publisher 2,648, drill 2,231.
- **physics_overlay_v1:** publisher 127, drill 188.
- **lookdev_review_v1:** publisher 489, drill 1,152.
- **validation_renders_v1:** publisher 7,995, drill 12,739, the drill with one preset owner.
- **release_gate_v1:** publisher 3,676 (green, staged and published), drill 2,402 (not green, nothing staged).
- **Sum:** publisher 15,562, drill 19,821. The publisher's ledger also holds failed tries before its green rows: two look-dev rows of 240 s, a validation row of 4,864 s and a gate row of 3,062 s.

## 4. File Comparison

`tools/compare_rebuilt_package.py`, the gate's unstaged package against the published manifest of 453 files, at main `d52d8670` on the working attempt (job 24962) and again on the sealed copy at main `30ed5c82` (job 25120), with the same counts.

- **Deterministic scene files:** 15 of 16 identical, the root included. `layers/physics_v1.usda` differs in two lines, `physics:massBudgetPath` (`git:7ff0fc93:...` published, the worktree path rebuilt) and `physics:sourceScene`, the declared provenance attributes; the tool lists it under `provenance_differing` and reports no deterministic difference.
- **Missing:** `REPRODUCE.json` only, the custody record that publication writes. Nothing extra is in the rebuild.
- **Rendered files:** 206 of 342 identical and 136 differing. All 18 under `layers/textures` are identical. Under `validation_renders` the semantic segmentation of all 36 views (npy and png) and the RGB of 32 of 36 views differ: 44 of 108 files for `grazing_relief` and 46 of 108 for each of `mirror_specular` and `sunshield_backlit`. Depth, normals and instance segmentation are identical on every view.
- **Run-bearing records:** 8 of 94 identical and 86 differing: 78 under `validation_renders` (26 per preset, the per-view sidecars and label tables among them), and 8 top-level records whose differences are run ids, working paths and render-measured values (for example `coordinate_frames.md`, `semantic_labels_v1.json` and `material_library_v1.json` differ only in the run id).
- **Working-detail decision:** `dp_g1_a_working_lod.json` reaches the same decision on the rebuild, `lod_r0100` at 1024 samples with 309,440 faces, with a measured delta of 0.009218 against the published 0.009135.

## 5. Rendered Differences

Measured on the granted GPU (job 24964, 2 slices) by `measure_render_differences.py`, which is sealed with its outputs in the attempt's record, for all 36 validation views.

- **Semantic segmentation:** the raw buffers differ on all 36 views, and on none once each rebuilt id is mapped to the published id of the same label through the two runs' `labels.json` tables: 0 pixels differ. The label sets are identical; the renderer numbered them in a different order (on `grazing_relief/approach`, 9 of 11 labels carry a different id).
- **RGB:** 4 of 36 views are identical. Over the 36, the largest single-channel difference is 5 of 255 levels, the worst view's mean absolute difference is 0.0099 levels, at most 0.00034 percent of a view's pixels differ by more than 1 level, and the lowest PSNR is 68.2 dB.
- **Cause:** the rendering code is unchanged between the publisher's validation commit `92a37e98` and `7ff0fc93`. Renders of the unchanged v4 are identical on repeat within one job but differ between jobs, warm or cold shader cache (D-apmc5-634, D-apmc5-635), and the rebuild's validation stage is a different job from the publisher's; the worker count (one preset owner against the publisher's three) and the frame counter at capture, which 30 sampled sidecars record 30 to 41 frames apart, are the run-time differences we can see, and D-apmc5-631 found a frame-counter offset alone leaves Roman renders bit-identical. Which part of the between-job difference moves these frames is not isolated.

The protocol judges rendered buffers with the frozen render regression check once a golden set exists; `roman_render_regression_golden` v2 was published on October 20 with floors pooled from repeats in separate jobs (D-apmc5-635). We ran `programs.regression_check` on the granted GPU (job 25118, 2 slices) at v2's per-view thresholds, once against the golden frames and once against the published validation renders, for the sealed rebuild and, as the control, for the published renders themselves.

- **The published release against its own golden frames:** 34 of 36 views pass. `grazing_relief/sunshield_top` (2.5 times its tile ceiling) and `grazing_relief/array_antenna_side` (1.29 times its structural ceiling, 1.11 times its mean absolute difference ceiling) fail for the unchanged release, because the validation renders were captured in another job than the golden frames; GATE-10 re-renders every candidate with the golden capture for this reason (`release_gate_v1.py` section 7.2).
- **The rebuild against the golden frames:** 34 of 36, failing the same two views at the same margins, every label unchanged.
- **The rebuild against the published renders:** 35 of 36 views pass, every label unchanged and the embedding checked; the median view sits at 0.07 of its ceiling and the largest mean absolute pixel difference is 3.9e-05. The one view over its ceiling is again `grazing_relief/array_antenna_side`, at 1.26 times the structural ceiling and 1.08 times the mean absolute difference ceiling: less than the published release's own renders against the golden frames on the same view. That view's ceiling sits inside the spread between two captures of the unchanged release, so the breach is a property of the threshold on that view and not a change the rebuild made (D-apmc5-637).
- **Reading:** the 136 differing files are the between-job difference of a path-traced capture, at the size the golden set's floors measure for an unchanged v4; the semantic difference is numbering only.

## 6. Release Checks On The Rebuild

- **Release gate criteria:** GATE-01, 02, 03, 05, 06 and 07 pass. GATE-04 records FAIL with `staged=False` and GATE-08 with `approved_run=none`, both not measured for a member's rebuild, as in request 200. GATE-09 is BLOCKED: nothing was staged, so publishing did not run.
- **Acceptance report:** green, 9 of 9 dimensions, on the unstaged package.
- **Named checks at the recorded commit:** 3 of 5 pass (`target_adapter`, `telemetry_schema`, `mission_frames`). `provenance` fails one row, `paths_are_declared`, on 27 paths that all name the unstaged package in the working attempt. `fault_truth` is not judged: no Roman anomaly scenes are published (`roman_anomaly_scenes/versions/v1` does not exist).
- **Provenance on the sealed package:** at main `30ed5c82` (job 25121), three rows pass and `paths_are_declared` finds one undeclared path where the working package had 27: `physics_v1.usda` naming `/data/groups/digital_twin/config/targets/roman/mass_budget.yaml`, the attribute sealing writes as the published group root and staging writes as its `git:` pin (D-apmc5-636). Every other path is a sealed record or a published root.

## 7. Defect List

Departures from the recorded entry point that the run needed on a member's grant:

1. **Slices:** the launcher requests 4; look-dev's two capture owners need 16,208 MiB, so the job was submitted with 6.
2. **`DT_LOOKDEV_RENDER_WORKERS=2`:** look-dev's default of three owners does not fit a member's 6 slices.
3. **`DT_RELEASE_CAPTURE_WORKERS=1`:** validation's default of three preset owners does not fit either.
4. **The plan:** the entry point names `<plan.json>` and the record carries no plan or sizing figures.

What the record leaves out about the run that built v4:

5. **Four commits, not one:** the publisher's stages ran at `d39a6555` (stages 1 to 5, job 13223), `fe647c6b` (look-dev, job 13257), `92a37e98` (validation renders, job 13277) and `7ff0fc93` (release gate, job 13388), read from each stage log; `REPRODUCE.json` names only the last. The drill ran every stage at `7ff0fc93` and still reproduced every deterministic file, so for v4 the commits differ only in code the deterministic files do not depend on.
6. **Slices and jobs:** seven jobs, 12 member slices for stages 1 to 7 and 6 administrative slices for the gate; the record names one submission.

Other defects and pitfalls:

7. **Unstaged package names working paths:** 27 by the provenance check on the working copy; one remains on the sealed copy (section 6).
8. **Semantic ids are not stable across runs:** the same labels carry different integer ids in each run, so a consumer comparing semantic buffers across releases has to map through `labels.json`. The regression check's label verdict compares by label name and is unaffected.
9. **Submitting from inside a job:** a batch job submitted from an editor job inherits that job's CPU binding and its container steps are refused (job 24915); submit from a login shell.
10. **Container exit after a good import:** in job 24916 the geometry stage's raw-import container step exited 1 at shutdown after writing its outputs (step 24916.2); the stage recorded the import as measured and was green.
11. **Validation renders and the golden set:** the release's own validation renders fail 2 of 36 views against the golden frames (section 5), so a drill that compares validation buffers needs the published renders as its reference, or a GATE-10 capture of the rebuild.
12. **Nsight profiles name the job environment:** the validation stage writes `validation_set_profile.nsys-rep` and `.sqlite` with the job's environment, home paths among them, so a seal refuses them; they are left out of the record (D-apmc5-638).

## 8. Acceptance Against The Protocol

- **Runs as recorded:** not met as written. The chain reaches its end from the recorded commit only with defects 1 to 4 added.
- **No private path or manual repair:** met on the sealed copy. No output was edited by hand. The seal's audit finds no home or scratch path outside the printed text of the executed-notebook PDFs under `exports/`, none in the package; the provenance check's one remaining path is the declared provenance attribute of section 6.
- **Reproduced:** met on the sealed copy. Nothing is missing but the staging record, no deterministic file differs, and the one provenance difference is reported with its lines.
- **Checks agree:** the acceptance report agrees with the published release; the named checks differ on `provenance` for the working paths, and `fault_truth` is not judged for Roman. The rendered buffers pass the frozen regression check against the published renders on 35 of 36 views, the 36th within the release's own between-job spread (section 5). GATE-08 and GATE-09 are not measured.
- **Claim kept narrow:** this is a same-workstation reproduction by a second account from the staged raw corpus. It is not a second-machine reproduction.

## 9. Limits

- **Worker counts differ from the publisher's:** validation ran one preset owner where the publisher ran three (`workers=3` in its job 13277 log).
- **Validation renders, not a GATE-10 capture:** the rendered buffers are judged against the published renders at the golden set's thresholds; the golden frames themselves are not a valid reference for validation renders (section 5). A GATE-10 capture of the rebuilt package would render the same deterministic scene files as published v4, whose gate runs of record judge it (request 230).
- **Nsight profiles:** not in the record (defect 12).
- **One rebuild:** a single full-mode run; no repeat on this account establishes the run-to-run variation of the buffers.

## 10. Evidence

- **Sealed attempt:** `records/runs/reuse_reproduction/target_build_v1__20261021T014909Z__sdaingade__001f91` (manifest `635707e2`), with `attempt/logs/gpu_plan.json`, `attempt/logs/dt_pipeline_24915.log`, `attempt/logs/dt_pipeline_24916.log`, `attempt/outputs/runs/ledger.csv`, the stage logs and the executed notebooks under `attempt/exports/`.
- **Proof set:** `docs/notebooks/roman_full_001f91`, the seven green stages' executed notebooks with HTML and PDF, collected with `tools/collect_notebook_exports.py`; the release gate exports no notebook because it is not green.
- **Scheduler:** `sacct -j 24915,24916,24962,24964,24966`: 24915 FAILED after 00:01:02 (step refused), 24916 FAILED after 05:30:23 (gate not green), 24962 the comparison, 24964 the render measurement, 24966 the raw-input hashes; `sacct -j 25118,25120,25121,25126` for the judgement of the sealed copy.
- **Release gate run:** `attempt/outputs/runs/20261021T064834Z_release_gate_v1_full` of the sealed attempt, with `reports/acceptance.json`, `reports/acceptance_report.json`, `reports/named_checks.json` and `package/roman_inspect_scene_v4`.
- **Working-copy comparison:** `attempt/outputs/comparisons/v4_vs_rebuild_24916/comparison.json` and `comparison.csv` of the sealed attempt.
- **Render measurement:** `attempt/outputs/comparisons/render_differences_v4/render_differences.json`, `render_differences.csv`, `measure_render_differences.py` and its log, in the sealed attempt.
- **Judgement of the sealed copy:** `records/runs/reuse_reproduction/roman_replay_drill_v1__20261021T232606Z__apmc5__980aae` (manifest `726529f9`): `attempt/outputs/comparison_sealed/comparison.json` and `comparison.csv` (job 25120), `attempt/outputs/provenance_sealed` (job 25121), `attempt/outputs/regression/<candidate>/<preset>/` and `attempt/outputs/regression_vs_published/rebuild_001f91/<preset>/` with `check_report.json` and `view_verdicts.csv`, `attempt/outputs/regression_summary/regression_summary.json` and `regression_views.csv`, the commands in `attempt/drill_regression.sh` (job 25118).
- **Raw inputs:** `records/runs/reuse_reproduction/roman_replay_drill_v1__20261021T234804Z__apmc5__f49245` (manifest `540fac70`), `attempt/outputs/reproduce_inputs/reproduce_inputs.csv` and `reproduce_inputs.json`, 22 of 22 matching (job 25126).
- **Golden set:** `/data/shared/assets/digital_twin/roman_render_regression_golden/versions/v2`.
- **Publisher's run:** `records/runs/reuse_reproduction/target_build_v1__20261011T012911Z__apmc5__9b9b89`, its `attempt/outputs/runs/ledger.csv` and stage logs.
- **Template:** request 200, `docs/findings/g1_19_jwst_replay_drill_finding.md`.
