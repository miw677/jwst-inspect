# Stage Cache Key Finding

For G1-06 we found that the pipeline's notebook export re-rendered every capture its script run had just finished, and fixed the cause for the validation stage. We also found that every sizing record named the member card's grant whatever the job held, and fixed that.

## Contents

- [1. Answer](#1-answer)
- [2. Cause](#2-cause)
- [3. Proof](#3-proof)
- [4. Sizing Records](#4-sizing-records)
- [5. What Remains](#5-what-remains)
- [6. Evidence](#6-evidence)

## 1. Answer

The capture cache keys every launch on the bytes of the layers its stage composes, and the validation stage wrote its wrapper stages with absolute paths into its own run folder, so no later run could hit an earlier run's capture. With sibling layers written as relative paths, the export of a test-mode validation stage reports all 13 of its captures cached and executes in 121 s, where its script run rendered them in 1,801 s; in the GATE-09 JWST run the same defect had cost a second render of the full validation set, 12,135 s (D-apmc5-590).

## 2. Cause

- **Key:** `renderstage.capture` hashes every used layer of the stage by content (`stage_inputs`), the views, the Kit contract, the argv with paths reduced to basenames, the image and the capture programs.
- **Defect:** `validation_sun.wrap` and the notebook's `preset_scene` wrote `scene_v1_1_validation.usda`, the filmstrip stages and the lighting stages with absolute sublayer paths into `outputs/runs/<run>/usd/`, so the wrapper's bytes, and with them every key, changed with the run folder.
- **Fix:** `validation_sun.sublayer_path` writes a layer under the stage's directory as `./<path>` and leaves an upstream layer absolute, which is the same path in every run of an attempt.

## 3. Proof

- **Before:** GATE-09 JWST job 13041 rendered the validation stage for 11,486 s and its export rendered the same captures again for 12,135 s (D-apmc5-590).
- **After:** on attempt `target_build_v1__20261010T235923Z__apmc5__dc3259` at 22397964, script job 13188 rendered the test-mode validation stage's 13 captures in 1,801 s; export-only job 13214 executed the notebook in 121 s with 13 of 13 captures `CACHED`, the validation set 0.41 h old. The stage itself is not green in test mode because one of its three views lands outside the exposure band (REN-04), as the reduced view set allows; full mode passed REN-04 on all 12 views in job 13041.
- **Full mode:** on the GATE-09 JWST run of record, attempt `target_build_v1__20261011T024340Z__apmc5__b9880e` at canonical main 4e3c3bc7, job 13249's validation script run rendered all 12 views and their lighting and filmstrip sets in 13,329 s, and its export executed in 250 s, every REN criterion green in both.
- **Test:** `tests/test_wrapper_cache_identity.py` builds two runs of one scene and asserts identical wrapper bytes and an identical cache key; it fails on the previous code.

## 4. Sizing Records

- **Defect:** thirteen batch scripts passed `--gres shard:user` to `jwst-gpu-preflight record`, so a job on the admin card recorded the member card's grant (job 13043's record names `shard:user`).
- **Fix:** each script reads the grant from its own allocation's `TresPerNode` and refuses to write a sizing record without one.
- **Proof:** render-throughput job 13231 on the admin card records `shard:admin`.

## 5. What Remains

- **Look-dev and the release gate:** both exports still re-render, because `dtlib.candidate` composes the release candidate root with absolute paths to its run's interface layers; in jobs 13249 and 13285 look-dev's export took 789 s after a 780 s script run and the gate's 1,813 s after 2,282 s. `scene.compose_root` also serves the release gate's packaging, whose staged root GATE-09 compares with the publication byte for byte, so its fix needs a gate run that still reproduces the root (D-apmc5-598, D-apmc5-603).
- **Labels and zones:** its export took 4,028 s after a 4,081 s script run, so the stage recomputes in full on export; the cause is not yet traced (D-apmc5-603).

## 6. Evidence

- **Proof attempt:** `records/runs/reuse_reproduction/target_build_v1__20261010T235923Z__apmc5__dc3259` (script run `20261011T003231Z_validation_renders_v1_test`, export `exports/validation_renders_v1/validation_renders_v1.ipynb`, logs `dt_validation_renders_v1_13188.log` and `dt_validation_renders_v1_export_13214.log`); its Nsight exports are withheld for the D-apmc5-595 reason.
- **GATE-09 runs:** before, `records/runs/reuse_reproduction/target_build_v1__20261009T005714Z__apmc5__7feefc`; after, `records/runs/reuse_reproduction/target_build_v1__20261011T024340Z__apmc5__b9880e` (logs `attempt/logs/dt_*_13249.log`, `attempt/logs/dt_release_gate_v1_*13285.log`).
- **Sizing record:** `records/runs/render_fidelity_regression/render_throughput_v1__20261011T015408Z__apmc5__98a34b` (`outputs/reports/sizing_13231.json`).
- **Decisions:** D-apmc5-575, D-apmc5-590, D-apmc5-595, D-apmc5-598, D-apmc5-603.
