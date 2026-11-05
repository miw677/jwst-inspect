# G1-19 JWST Receiving Index And Drill Readiness

- **For:** Seema Kavatkar (`skavatkar`, G1-19 reviewer), receiving the JWST replay under handoff H-01 on October 16, and the Benchmark and Autonomous Inspection groups, who consume `jwst_inspect_scene` v2.
- **From:** Swapnil Daingade (`sdaingade`, G1-19 owner since October 14, D-sdaingade-004), receiving test and index; corrected in review by Arthur Perotti (`apmc5`), with the receiving check of October 14.
- **Date:** October 14, 2026.
- **Records:** the reconstruction indexed, `records/runs/reuse_reproduction/target_build_v1__20261011T024340Z__apmc5__b9880e`; its comparison controls, `records/runs/reuse_reproduction/snapshots_20261011/g1_19_comparison_controls_v2`; the receiving check, `records/runs/reuse_reproduction/snapshots_20261014/g1_19_receiving_check`.

## Contents

- [1. What This Establishes](#1-what-this-establishes)
- [2. The Reconstruction Indexed](#2-the-reconstruction-indexed)
- [3. Reproduction Against Published V2](#3-reproduction-against-published-v2)
- [4. Contract And Gate Verdicts](#4-contract-and-gate-verdicts)
- [5. Receiving Check](#5-receiving-check)
- [6. The Recorded Command And Its Defects](#6-the-recorded-command-and-its-defects)
- [7. Drill Command For The Card Owner](#7-drill-command-for-the-card-owner)
- [8. The Drill From The Documented Command](#8-the-drill-from-the-documented-command)
- [9. Claim Boundary](#9-claim-boundary)
- [10. Evidence](#10-evidence)

## 1. What This Establishes

The published JWST scene v2 rebuilds from its declared raw inputs on this workstation: the administrator's GATE-09 reconstruction at canonical main reproduces the published root byte for byte, every deterministic file but one is identical, and that one differs only on the two declared provenance lines. This finding indexes that reconstruction, adds a receiving test any consumer can run, and records a receiving check of October 14.

It is not the drill. The drill protocol (`research/studies/reuse_reproduction/protocols/jwst_replay_drill_v1.md`) asks a member account that did not publish the release to rebuild it from a clean checkout at the commit `REPRODUCE.json` records, with the recorded command; it lists the reconstruction indexed here among its controls. The drill is still to run (experiment `jwst_replay_drill_v1`, `defined_not_executed`), and section 7 gives the command the gate now accepts for it.

## 2. The Reconstruction Indexed

- **Attempt:** `target_build_v1__20261011T024340Z__apmc5__b9880e`, allocated from the published group root at canonical main `4e3c3bc7` with a clean tree (`attempt/attempt.json`), by the account that published v2, with `DT_SUBTREE_OVERLAY_FILE=component_subtrees.usda` (D-apmc5-599, D-apmc5-602).
- **Jobs:** 13249, the seven upstream stages, 06:39:11 on 14 admin slices; 13285, the release gate, 01:08:15 on 9 admin slices (`attempt/outputs/reports/sizing_13249.json`, `sizing_13285.json`; admin partition per D-apmc5-574).
- **Stage ledger:** `calibrated_environment_v1` 127 s, `geometry_rebuild_v1` 249 s, `measured_materials_v1` 129 s, `labels_and_zones_v1` 8,109 s, `physics_overlay_v1` 187 s, `lookdev_review_v1` 1,569 s, `validation_renders_v1` 13,579 s, `release_gate_v1` 4,095 s; 28,044 s in total, every stage exit 0 and green (`attempt/outputs/runs/ledger.csv`).
- **Device:** peak memory 7.13 GiB and 8.40 GiB, median SM activity 100 and 0 percent, mean power 149.5 W and 90.3 W under a 150 W cap (`attempt/outputs/reports/probe_13249.json`, `probe_13285.json`).
- **Raw inputs:** the four inputs `REPRODUCE.json` pins (the 16k starmap, NASA's Model A `nasa-jwst-model-a.usdc`, its shading network and the `color_0C0C0C.exr` texture under `/data/shared/raw`); the receiving test re-hashes each against its declared sha256. Model A is NASA's delivered conversion, a documented input, not a reconstruction stage.

## 3. Reproduction Against Published V2

Compared by `tools/compare_rebuilt_package.py` against the 456 files of the published manifest (`snapshots_20261011/g1_19_comparison_controls_v2/directory/v2_vs_b9880e_staged/comparison.json`):

- **Deterministic:** 15 of 16 files identical, the root `jwst_inspect_scene_v2.usda` among them (sha256 `e62838b7`); `layers/physics_v1.usda` differs on exactly two lines, `physics:massBudgetPath` (the commit pin, `1472c82f` published against `4e3c3bc7` rebuilt) and `physics:sourceScene` (the building attempt's input scene), the provenance attributes the protocol declares, so the record reports `reproduced: true` with no unexplained deterministic difference.
- **Without the declared provenance rule:** the positional record reports the same 15 and 1 and `reproduced: false` (`snapshots_20261011/gate09_jwst_v2_text_overlay_g1_19_tool/directory/comparison.json`).
- **Counted, not judged:** 204 rendered buffers identical and 144 differing, 4 run-bearing records identical and 87 differing, the publisher's staging record differing, and three `capture_report.close.json` files present only in the rebuild, written by the newer capture harness.

## 4. Contract And Gate Verdicts

- **Release gate:** GATE-01 to GATE-09 pass and the acceptance report passes 9 of 9 dimensions (`attempt/outputs/runs/20261011T092321Z_release_gate_v1_full/reports/acceptance.json`, `acceptance_report.json`).
- **Named checks:** 5 of 5 pass: `target_adapter` (9 rows), `telemetry_schema` (6), `fault_truth` (113), `mission_frames` (6) and `provenance` (4) (`reports/named_checks.json`).
- **Contract:** the checks were judged under mission contract v1.2 on October 11; v1.3, frozen the same day, changes only the Roman entries, and its JWST target entry equals v1.2's, so the verdicts stand under the current contract.
- **Mass:** 6,161.0 kg, the as-measured observatory mass of Menzel et al. 2023 Table 4 that `config/targets/jwst/mass_budget.yaml` carries.

## 5. Receiving Check

Run on October 14 and sealed as `snapshots_20261014/g1_19_receiving_check`:

- **Receiving test:** `tests/test_jwst_reconstruction_drill.py` passes 4 of 4 in 4.09 s in job 15487 on the `cpu` partition (`directory/receiving_test_15487.log`; the author's run, job 14166, left its log in a private folder): the declared raw inputs re-hash, both comparison records read as above, the manifest row count and root digest agree with the sealed record and the calibration, and the five named checks pass live on the published release, `fault_truth` on the representative scene `crater_c3_seg01` and the sealed record's 113 rows.
- **Clean clone:** a fresh clone of canonical main `13d3f301` (job 15486) materializes all 209 Git LFS files of the digital twin package with none left as a pointer (`directory/clean_clone_lfs_census.json`), so the October 11 gap of 378 absent objects, restored by D-apmc5-605, no longer blocks a clean checkout.
- **Submission:** the recorded entry point, submitted as `run_pipeline.sbatch` at `1472c82f` without a plan comment, is refused by the GPU plan gate (`directory/gate_as_recorded_without_comment.txt`); the same script on 6 member slices of the batch partition with the plan of section 7 is accepted (`directory/gate_member_drill_with_plan.txt`, a test-only submission that creates no job).

## 6. The Recorded Command And Its Defects

`REPRODUCE.json` records:

```bash
git-temu clone && cd jwst_inspect/digital_twin && git checkout 1472c82fe9672b007c1f4391043ecd63ba6e76af && ROOT=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment target_build_v1 | tail -1) && DT_ATTEMPT_ROOT="$ROOT" DT_TARGET=jwst DT_RELEASE_NAME=jwst_inspect_scene_v2 sbatch --comment="$(jwst-gpu-plan comment <plan.json>)" sbatch/run_pipeline.sbatch
```

It does not run as written. The defects, each a departure the drill records rather than repairs in the checkout:

- **Plan placeholder:** `<plan.json>` names no file, and without a measured plan the scheduler refuses the GPU job at submission (section 5).
- **Slices:** the launcher at `1472c82f` asks for 4 slices; look-dev's two capture owners need 6, as the test-mode pass at that commit found (job 12980, 6 user slices).
- **Browser path:** `run_pipeline.sbatch` at `1472c82f` does not export `PLAYWRIGHT_BROWSERS_PATH`, which the PDF export needs; main exports it since `7eaf592f`.
- **Overlay encoding at later commits:** a rebuild at a commit after `a5755698` writes the crate overlay unless `DT_SUBTREE_OVERLAY_FILE=component_subtrees.usda` is set, and its root then names `component_subtrees.usdc` and is no longer v2's root byte for byte (D-apmc5-594, D-apmc5-599); at `1472c82f` the text overlay is the default, so the drill needs no flag.
- **Clean clone:** resolved, as section 5 shows.

## 7. Drill Command For The Card Owner

From the card owner's own clone, with the recorded commit checked out in a worktree and nothing in it edited:

```bash
cd ~/jwst_inspect && git fetch canonical && git worktree add ../jwst_drill_1472c82f 1472c82fe9672b007c1f4391043ecd63ba6e76af
cd ../jwst_drill_1472c82f/digital_twin
ROOT=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment target_build_v1 | tail -1)
cp /data/groups/digital_twin/records/runs/reuse_reproduction/snapshots_20261014/g1_19_receiving_check/directory/jwst_replay_drill_v1.plan.json "$ROOT/logs/gpu_plan.json"
jwst-gpu-plan check "$ROOT/logs/gpu_plan.json"
export PLAYWRIGHT_BROWSERS_PATH=/data/shared/env/playwright-browsers
export DT_LOOKDEV_RENDER_WORKERS=2 DT_RELEASE_CAPTURE_WORKERS=1
DT_ATTEMPT_ROOT="$ROOT" DT_TARGET=jwst DT_RELEASE_NAME=jwst_inspect_scene_v2 sbatch -p batch --gres=shard:user:6 --comment="$(jwst-gpu-plan comment "$ROOT/logs/gpu_plan.json")" sbatch/run_pipeline.sbatch
```

- **Workers:** added on October 19 after the command as first written stopped at look-dev (job 22011): at this commit look-dev starts three capture owners needing 24,312 MiB and the lighting pass of `validation_renders_v1` three workers needing 34,806 MiB, against the 17,580 MiB of six slices; two look-dev owners and one lighting worker fit (D-apmc5-624). The same command is section 4.1 of `docs/guides/reproduce_shared_assets.md`.
- **Plan:** one ordered chain on 6 slices, one worker, 8,598 MiB peak and 28,044 s from b9880e's probes and ledger, bottleneck `ordered_dependency`; the pipeline's own probe writes the drill's fresh single-worker measurement into `sizing_<job>.json` at the start of the run, as b9880e's did. Six member slices admit fewer render owners than b9880e's fourteen, so expect a longer run.
- **After the run:** compare the gate's unstaged package with `tools/compare_rebuilt_package.py` on the sealed copy, report GATE-08 and GATE-09 as not measured unless the look-dev run is approved (protocol section 2), and write the defect list with every addition above.

## 8. The Drill From The Documented Command

Run on October 20 with the section 7 command exactly as written, in its overnight window (D-apmc5-626): job 23028, attempt `target_build_v1__20261019T183626Z__apmc5__6181fa`, commit `1472c82f`.

- **Chain:** all seven stages before the gate closed green, look-dev with its two capture owners in 1,512 s and the validation renders in 6,128 s; the release gate closed 6 of 8. GATE-04 did not stage a publication and GATE-08 found no approved look-dev run, the two criteria section 7 reports as not measured for an unapproved rebuild; the pipeline therefore stopped with a nonzero exit and Slurm records the job as failed.
- **Interruption:** at 01:13 our own interactive job took node memory and Slurm preempted the drill after 73 minutes (D-apmc5-632); it requeued itself and resumed from its finished stages without any change to the command.
- **Reproduction:** `tools/compare_rebuilt_package.py` on the sealed copy against the 456 files of published v2 reports it reproduced: no file missing, 15 of 16 deterministic files byte-identical, and `layers/physics_v1.usda` differing in its two provenance lines, the mass-budget path, which publication staging rewrites to its `git:<commit>` form; 238 of 348 rendered files identical; `REPRODUCE.json` absent, as publication writes it.
- **Additions:** none beyond the command as documented here and in section 4.1 of `docs/guides/reproduce_shared_assets.md`.

## 9. Claim Boundary

- **Same workstation:** every result here is a reproduction on this workstation; no second machine has rebuilt v2, and none is claimed.
- **Second account:** the reconstruction indexed and the drill of section 8 were both run by the publishing account; the member drill of `docs/findings/g1_19_jwst_replay_drill_finding.md` (request 200, attempt `e49d13`) is the second account's rebuild, with the section 7 settings plus `DT_EXPORT_ONLY=1`, and reproduces v2 on its sealed copy.
- **Renders:** judged in that finding's section 5 with the frozen G1-18 check against `render_regression_golden` v3: the validation renders of published v2 themselves fail 13 of 36 views against the golden frames, and both drills pass 36 of 36 against the published renders.

## 10. Evidence

- **Reconstruction:** `records/runs/reuse_reproduction/target_build_v1__20261011T024340Z__apmc5__b9880e` (`attempt/outputs/runs/ledger.csv`, `attempt/outputs/reports/probe_13249.json`, `probe_13285.json`, `sizing_13249.json`, `sizing_13285.json`, and `attempt/outputs/runs/20261011T092321Z_release_gate_v1_full/reports/`).
- **Comparison:** `records/runs/reuse_reproduction/snapshots_20261011/g1_19_comparison_controls_v2` and `snapshots_20261011/gate09_jwst_v2_text_overlay_g1_19_tool`.
- **Receiving check:** `records/runs/reuse_reproduction/snapshots_20261014/g1_19_receiving_check` (jobs 15486 and 15487, the gate submissions, the drill plan, and `run_pipeline.sbatch` as it stands at `1472c82f`).
- **Receiving test:** `tests/test_jwst_reconstruction_drill.py`.
- **Decisions:** D-sdaingade-004 (ownership), D-apmc5-574 (admin partition for long runs), D-apmc5-594 (the crate-overlay rebuild and its root mismatch), D-apmc5-599 and D-apmc5-602 (the text-overlay rebuild that reproduces v2), D-apmc5-605 (LFS objects restored).
- **Drill of section 8:** `records/runs/reuse_reproduction/target_build_v1__20261019T183626Z__apmc5__6181fa` (job 23028, manifest `e1fcf659`; every stage's reports and logs and the release gate run without its working renders) and `records/runs/reuse_reproduction/snapshots_20261020/g1_19_drill_23028_comparison` (manifest `c05657bb`; `sealed_copy/comparison.json` and `comparison.csv`).
