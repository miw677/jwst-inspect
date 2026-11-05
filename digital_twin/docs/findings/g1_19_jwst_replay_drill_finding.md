# G1-19 JWST Replay Drill Finding

For G1-19 we rebuilt the published JWST scene v2 in full mode from a clean worktree at the commit its `REPRODUCE.json` names, under a member account that did not publish it, and compared the rebuilt package with the published one under protocol `jwst_replay_drill_v1` (V1.1). This finding states what reproduced, what the recorded command needed before it would run, how the rendered buffers measure against the G1-18 golden set, and how the sealed copy was judged.

## Contents

- [1. Answer](#1-answer)
- [2. The Run](#2-the-run)
- [3. Stage Timings](#3-stage-timings)
- [4. File Comparison](#4-file-comparison)
- [5. Rendered Buffers Against The Golden Set](#5-rendered-buffers-against-the-golden-set)
- [6. Release Checks On The Rebuild](#6-release-checks-on-the-rebuild)
- [7. Defect List](#7-defect-list)
- [8. Acceptance Against The Protocol](#8-acceptance-against-the-protocol)
- [9. Limits](#9-limits)
- [10. Evidence](#10-evidence)

## 1. Answer

The scene reproduces and the recorded command does not. All 16 deterministic scene files of v2 came out of the rebuild; 15 are byte-identical to the published files, the root among them, and the sixteenth, `layers/physics_v1.usda`, differs only in the two declared provenance lines. `tools/compare_rebuilt_package.py` returns `reproduced: true` on the sealed copy with nothing missing but the publisher's staging record. The 134 rendered buffers that differ pass the frozen G1-18 regression check against the published renders on all 36 validation views, labels unchanged, the worst view at 0.96 of its ceiling (section 5). The entry point in `REPRODUCE.json`, run as written, stops: it needed four additions to reach the end of the chain on a member's grant, and the run that built v2 had itself used settings the record does not carry, one of which, `DT_EXPORT_ONLY=1`, the drill also set so that its stage timings compare with the publisher's. This is the member drill that the merged receiving index (`docs/findings/g1_19_jwst_reconstruction_drill.md`, request 208) leaves to run; section 8 relates it to that index's drill command.

## 2. The Run

- **Release under drill:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2`, commit `1472c82fe9672b007c1f4391043ecd63ba6e76af`, publisher's run of record `target_build_v1__20260928T192814Z__apmc5__26d016` (jobs 8185 and 8189).
- **Checkout:** a detached worktree of the member's clone at that commit, clean before and after; no source file was edited.
- **Attempt:** `target_build_v1__20261011T130440Z__sbaral__e49d13`, full mode, batch partition, 6 slices of the team card, with a measured plan beside the attempt.
- **First job, 13389:** stages 1 to 5 green, then look-dev stopped on its own allocation check after 62 s: three capture owners require 24,312 MiB and 6 slices grant 17,580 MiB.
- **Second job, 13462:** resumed look-dev, validation renders and the release gate in the same attempt with the owner counts the grant admits. Look-dev and validation renders are green. The release gate ran every section and built the package. It is not green, so the launcher stopped the chain with exit 1 and the scheduler records the job as FAILED: GATE-04 records FAIL because the package is not staged and GATE-08 because no look-dev run was approved, both of which the protocol treats as not measured for a member's rebuild (section 6).
- **Settings:** both jobs ran with `DT_EXPORT_ONLY=1` and an exported `PLAYWRIGHT_BROWSERS_PATH`; job 13462 added `DT_LOOKDEV_RENDER_WORKERS=2` and `DT_RELEASE_CAPTURE_WORKERS=1`. The release gate ran its commit's default of one render owner (`RELEASE_RENDER_WORKERS=1`, source `default` in the gate run's `reports/resolved_config.yaml`).
- **Unnoticed failure:** job 13389 failed at 07:14 and was noticed at 09:46, because its watcher ended with the agent session (D-sbaral-038, 2 h 32 min lost).
- **Seal:** the attempt is sealed as `records/runs/reuse_reproduction/target_build_v1__20261011T130440Z__sbaral__e49d13` (5,443 files, manifest `58a77da7`), every subtree except the validation stage's two Nsight profiles (`validation_set_profile.nsys-rep` and `.sqlite`), which embed the job's environment, home paths included, and stay in the member's scratch.

## 3. Stage Timings

Elapsed seconds per stage from each attempt's `outputs/runs/ledger.csv`. The publisher ran stages 1 to 6 on 6 slices and stages 7 and 8 on 12; the drill ran all eight on 6.

- **calibrated_environment_v1:** publisher 67, drill 128.
- **geometry_rebuild_v1:** publisher 129, drill 309.
- **measured_materials_v1:** publisher 69, drill 69.
- **labels_and_zones_v1:** publisher 308, drill 368.
- **physics_overlay_v1:** publisher 127, drill 187.
- **lookdev_review_v1:** publisher 429, drill 551, both with two capture owners.
- **validation_renders_v1:** publisher 2,711 with three preset owners, drill 4,032 with one.
- **release_gate_v1:** publisher 851 with four release owners, drill 2,653 with one.
- **Sum:** publisher 4,691, drill 8,297.

## 4. File Comparison

`tools/compare_rebuilt_package.py`, the gate's unstaged package against the published manifest of 456 files, first on the working attempt at main `b6950465` and again on the sealed copy at main `30ed5c82` (job 25120), with the same counts.

- **Deterministic scene files:** 15 of 16 identical, the root `jwst_inspect_scene_v2.usda` included. `layers/physics_v1.usda` differs in two lines, `physics:massBudgetPath` and `physics:sourceScene`, both declared provenance attributes; the tool lists it under `provenance_differing` and reports no deterministic difference. On the sealed copy `physics:massBudgetPath` names the published group root, where the publication names `git:1472c82f...:digital_twin/config/targets/jwst/mass_budget.yaml`.
- **Missing:** `REPRODUCE.json` only, the record the publisher's staging writes.
- **Rendered buffers:** 214 of 348 identical and 134 differing. All 24 under `layers` are identical. Under `validation_renders`, 38 of 108 differ for `mirror_specular` and 48 of 108 for each of `grazing_relief` and `sunshield_backlit`. Section 5 measures them.
- **Run-bearing records:** 7 of 91 identical and 84 differing: 75 of the 81 sidecars and reports under `validation_renders`, 2 tables under `layers`, and 7 top-level records.
- **Controls:** the GATE-09 rebuild at main, attempt `target_build_v1__20261011T024340Z__apmc5__b9880e`, differs from v2 on 144 buffers and 87 records under the same tool, and the publishing account's drill from the documented command (attempt `6181fa`) on 110 buffers.

## 5. Rendered Buffers Against The Golden Set

The protocol judges rendered buffers with the frozen render regression check once a golden set exists; `render_regression_golden` v3 was published for v2 on October 20 (request 222). We ran `programs.regression_check` at main `30ed5c82` on the granted GPU (job 25116, 2 slices, under 15 s a preset) with v3's per-view thresholds, its repeat floor and its expected-change list, once against the golden frames and once against the published validation renders, for this rebuild, the publishing account's drill `6181fa` and, as the control, the published renders themselves.

- **The published release against its own golden frames:** 23 of 36 views pass. The 13 that fail are the published v2 validation renders, unchanged, judged against golden frames captured in another job; the worst, `sunshield_backlit/sunshield_top`, sits at 31.5 times its ceiling. This is the cross-job capture difference that GATE-10 avoids by re-rendering every candidate with the golden set's own capture (`release_gate_v1.py` section 7.2), the same effect D-apmc5-634 measured for Roman. Validation renders therefore cannot be judged directly against the golden frames.
- **The rebuilds against the golden frames:** this rebuild and drill `6181fa` each pass the same 23 of 36 and fail the same 13 views as the published release, at the same margins (worst 31.5 times, every label unchanged).
- **The rebuilds against the published renders:** at the golden set's frozen thresholds, this rebuild passes 36 of 36 views, every label unchanged and the embedding checked; its worst view is `sunshield_backlit/sunshield_top` at 0.96 of the ceiling, its median view at 0.32, its largest mean absolute pixel difference 2.5e-05. Drill `6181fa` passes 36 of 36 with its worst view at 0.35.
- **Reading:** the 134 differing buffers are the run-to-run difference of a path-traced capture, within the thresholds G1-18 froze for an unchanged scene. The member rebuild sits closer to its ceilings than the publishing account's drill does, on one view near the line; both ran validation with one preset owner, and we do not isolate which run-time difference moves it.
- **No re-render:** a GATE-10 capture of the rebuilt package would render the same 15 deterministic scene files and the same provenance-only physics layer as the published package, whose GATE-10 capture passed 36 of 36 views with the canary refused (job 24515, D-apmc5-634), so we did not spend a capture on it.

## 6. Release Checks On The Rebuild

- **Release gate criteria:** GATE-01, 02, 03, 05, 06 and 07 pass. GATE-04 and GATE-08 are not measured for a member's rebuild under the protocol; the gate records them as FAIL, GATE-04 with `staged=False` and GATE-08 with `approved_run=none`. GATE-09 and GATE-10 do not exist at the recorded commit.
- **Acceptance report:** green, 9 of 9 dimensions, on the unstaged package.
- **Named checks from main `7e331cd3`:** 4 of 5 pass on the unstaged working package. `target_adapter`, `telemetry_schema`, `fault_truth` and `mission_frames` pass; `provenance` fails one row, `paths_are_declared`, on 24 paths that name the working attempt or the worktree. The published v2 passes 5 of 5.
- **Provenance on the sealed package:** at main `30ed5c82` (job 25121), three rows pass and `paths_are_declared` finds one undeclared path where the working package had 24: `physics_v1.usda` naming `/data/groups/digital_twin/config/targets/jwst/mass_budget.yaml`, the attribute sealing writes as the published group root and staging writes as its `git:` pin (D-apmc5-636). Every other path is a sealed record or a published root.
- **Mission frames:** passes because the rebuilt root is the published root; the first GATE-09 rebuild at main failed this check on the root's identity.

## 7. Defect List

Departures from the recorded entry point that the run needed on a member's grant:

1. **Slices:** the launcher requests 4; look-dev's two capture owners need 16,208 MiB, so the job was submitted with 6.
2. **`PLAYWRIGHT_BROWSERS_PATH`:** the launcher at the recorded commit does not export it; it was passed in.
3. **`DT_LOOKDEV_RENDER_WORKERS=2`:** look-dev's default of three owners fits no grant a member can request. The publisher's look-dev run resolved this same value from the environment, and the record does not carry it.
4. **`DT_RELEASE_CAPTURE_WORKERS=1`:** validation's three preset owners need 34,806 MiB; the publisher ran them on 12 slices, twice the member ceiling.

What the record leaves out about the run that built v2:

5. **`DT_EXPORT_ONLY=1`:** not needed to run. At the recorded commit it defaults to 0, which runs each stage as a script and again as its executed notebook (`sbatch/run_pipeline.sbatch` lines 36 and 217); the publisher's attempt has only export logs, one per stage, so its run set it, and the drill set it too so that the stage timings compare.
6. **Two jobs and 12 slices:** stages 1 to 6 ran as job 8185 on 6 slices and stages 7 and 8 as job 8189 on 12.
7. **Gate settings from the environment:** `RELEASE_RENDER_WORKERS=4`, `RELEASE_RENDER_REQUIRED_MIB=8104` and `LOOKDEV_APPROVED_RUN`, read from that run's resolved configuration.
8. **The plan:** the entry point names `<plan.json>` and the record carries no plan and no sizing figures to write one from.

Other defects:

9. **Unstaged package names working paths:** 24 by the provenance check on the working copy, in `dp_g1_a_working_lod.json`, `acceptance_report.json`, `layers/physics_v1.usda` and the validation sidecars; one remains on the sealed copy (section 6).
10. **Validation renders and the golden set:** the release's own validation renders fail 13 of 36 views against the golden frames (section 5), so a drill that compares validation buffers needs the published renders as its reference, or a GATE-10 capture of the rebuild.
11. **Gate not reachable in test mode on the interactive tier:** seven stages took 10,445 s in the test-mode pass (job 12980), so the gate stage was cut off by the 3 h limit. That pass ran without `DT_EXPORT_ONLY`, so each stage ran as a script and again as its executed notebook (both logs per stage in its `logs/`), and the ledger's elapsed time covers both, which is why it exceeds the same seven stages in full mode.
12. **LFS pointers:** all 414 LFS-tracked files of the worktree were pointers during the run, which predates the October 11 restoration (D-apmc5-605). The chain ran to its end, so no LFS object is an input of the JWST target build at the recorded commit.
13. **Nsight profiles name the job environment:** the validation stage writes `validation_set_profile.nsys-rep` and `.sqlite` with the job's environment, home paths and a session socket among them, so a seal refuses them; they are left out of the record.

## 8. Acceptance Against The Protocol

- **Runs as recorded:** not met as written. The chain reaches its end from the recorded commit only with defects 1 to 4 added; all are listed, and defect 5 was set to match the publisher's run.
- **No private path or manual repair:** met on the sealed copy. No output was edited by hand. The seal's audit finds no home or scratch path outside the printed text of the eight executed-notebook PDFs under `exports/`, none in the package; the provenance check's one remaining path is the declared provenance attribute of section 6.
- **Reproduced:** met on the sealed copy. Nothing is missing but the staging record, no deterministic file differs, and the one provenance difference is reported with its lines.
- **Checks agree:** the acceptance report agrees with the published release. The named checks agree on four and differ on `provenance` for the working paths alone. The rendered buffers pass the frozen regression check against the published renders on 36 of 36 views. GATE-08 is not measured, and GATE-09 and GATE-10 do not exist at the recorded commit.
- **Relation to the receiving index:** the receiving index's section 7 command asks a member account that did not publish v2 to rebuild it at `1472c82f` on 6 slices from a clean worktree. Since October 19 it exports `DT_LOOKDEV_RENDER_WORKERS=2` and `DT_RELEASE_CAPTURE_WORKERS=1` (D-apmc5-624), after its first run stopped in look-dev (job 22011) as job 13389 did here. This attempt ran with those settings and defects 1 and 2, so it is a rebuild by a second account with the documented command's settings plus `DT_EXPORT_ONLY=1` (defect 5). The publishing account's drill from that command (its section 8, attempt `target_build_v1__20261019T183626Z__apmc5__6181fa`) reproduced on its sealed copy with the same 15 of 16 deterministic files identical and the same two provenance lines, and kept 238 of 348 rendered files identical where this rebuild kept 214.
- **Claim kept narrow:** this is a same-workstation reproduction by a second account from the staged raw corpus. It is not a second-machine reproduction.

## 9. Limits

- **Worker counts differ from the publisher's:** validation and the gate ran one owner where the publisher ran three and four; the gate's one is its commit default, the publisher's four came from its environment (defect 7). Frames, resolution and sample counts are the recorded ones.
- **Validation renders, not a GATE-10 capture:** the rendered buffers are judged against the published renders at the golden set's thresholds; the golden frames themselves are not a valid reference for validation renders (section 5).
- **One rebuild:** a single full-mode run; no repeat establishes run-to-run variation of the buffers on this account.
- **Nsight profiles:** not in the record (defect 13).

## 10. Evidence

- **Sealed attempt:** `records/runs/reuse_reproduction/target_build_v1__20261011T130440Z__sbaral__e49d13` (manifest `58a77da7`), with `attempt/plan.json`, `attempt/outputs/runs/ledger.csv`, `attempt/outputs/reports/sizing_13389.json` and `sizing_13462.json`, the stage logs and the executed notebooks under `attempt/exports/`.
- **Release gate run:** `attempt/outputs/runs/20261011T180407Z_release_gate_v1_full` of the sealed attempt, with `reports/acceptance.json`, `reports/acceptance_report.json` and `package/jwst_inspect_scene_v2`.
- **Judgement of the sealed copy:** `records/runs/reuse_reproduction/jwst_replay_drill_v1__20261021T232552Z__apmc5__f9af74` (manifest `f050a916`): `attempt/outputs/comparison_sealed/comparison.json` and `comparison.csv` (job 25120), `attempt/outputs/provenance_sealed` (job 25121), `attempt/outputs/regression/<candidate>/<preset>/check_report.json` and `view_verdicts.csv` against the golden frames, `attempt/outputs/regression_vs_published/` against the published renders, `attempt/outputs/regression_summary/regression_summary.json` and `regression_views.csv`, the commands in `attempt/drill_regression.sh` and the logs (job 25116, sizing probe job 25115).
- **Proof set:** `docs/notebooks/jwst_full_e49d13`, the eight stages' executed notebooks with HTML and PDF, collected with `tools/collect_notebook_exports.py` (look-dev, validation renders and the release gate from job 13462, the other five from job 13389).
- **Scheduler:** `sacct -j 13389,13462` (FAILED after 00:18:45 and 02:00:38, 6 slices each): 13389 on look-dev's allocation check, 13462 because the release gate stage was not green (section 2); `sacct -j 25115,25116,25120,25121` for the judgement.
- **Tools pinned:** `tools/compare_rebuilt_package.py` at main `b6950465` on the working copy and `30ed5c82` on the sealed copy; the named checks at main `7e331cd3`; `programs.regression_check` and `programs.provenance_check` at main `30ed5c82`.
- **Golden set:** `/data/shared/assets/digital_twin/render_regression_golden/versions/v3`.
- **Working-copy comparison and named checks:** the October 11 outputs under the member's private scratch, `g119/drill_20261011/comparison_main_b6950465/` and `named_checks_rebuilt.json`, superseded for judgement by the sealed copy's.
- **Publisher's run:** `records/runs/reuse_reproduction/target_build_v1__20260928T192814Z__apmc5__26d016`, its `attempt/outputs/runs/ledger.csv` and each stage's `reports/resolved_config.yaml`.
- **Test-mode pass:** `records/runs/reuse_reproduction/target_build_v1__20261010T104316Z__sbaral__36449a` (manifest `355d1d33`), job 12980.
- **Controls:** `records/runs/reuse_reproduction/snapshots_20261011/g1_19_comparison_controls_v2`.
