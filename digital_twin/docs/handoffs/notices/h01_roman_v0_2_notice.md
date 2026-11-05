# H-01 Change Notice: Relocatable Roman And Flight Stages v4

Our Group 1 change notice for handoff H-01 (scene and target adapter, task cards G1-07 and G1-25). Our first receiving checks found that Roman v0.1, and `flight_stages_v3` that composes it, reach geometry in a private scratch tree. The replacements, `roman_inspect_scene_v0_2` and `flight_stages_v4`, were published on September 25. Our consumer-view receiving load has been re-run against them and accepts both handoffs with no open issues. What remains is the receiving test on the Group 2 and Group 3 side and a receipt from each.

## Contents

- [1. Recipients](#1-recipients)
- [2. What Changed](#2-what-changed)
- [3. Current Packages](#3-current-packages)
- [4. Our Receiving Load](#4-our-receiving-load)
- [5. Receiving Test For Groups 2 And 3](#5-receiving-test-for-groups-2-and-3)
- [6. Limitations](#6-limitations)
- [7. Status Of The Merge Requests](#7-status-of-the-merge-requests)

## 1. Recipients

- **Group 2, Benchmark:** Crystal Huang (G1-07 consumer owner) and Arturo M. Gamboa (G1-25).
- **Group 3, Autonomous Inspection:** David W. Trott (G1-07 consumer owner) and Justin Wei (G1-25).
- **Window:** the alignment document asks the receiving package to run its specification test within two working days of publication and to record an accepted or rejected receipt with the failure output.

## 2. What Changed

- **Withdrawn:** `/data/shared/assets/digital_twin/roman_inspect_scene_v0_1/` and `/data/shared/assets/digital_twin/flight_stages_v3/`. Two copied layers of Roman v0.1 referenced the demuxed geometry at an absolute path in the publisher's private scratch, so a consumer lost the geometry under 30 prims. Both stay published and unaltered for the record; do not build on them.
- **Replacement geometry:** Roman v0.2 is the same geometry and appearance rebuilt through the full-mode chain (attempt 211a9a) with every copied layer relocated into the package. Its 36 shipped frames are pixel-identical to v0.1 rendered in the same job (D-apmc5-050).
- **Release gate:** GATE-01 now fails any package that depends on anything outside itself and the shared raw tree (D-apmc5-042, corrected by D-apmc5-057), so the same defect cannot pass the gate again.
- **Unchanged:** JWST scene v1.1 and the inspector package are the same bytes the earlier receipts named.

## 3. Current Packages

Point an experiment at the root together with the digest below, never at a name alone.

- **Roman scene v0.2:** `/data/shared/assets/digital_twin/roman_inspect_scene_v0_2/`, request `20260925T030128Z-digital_twin-roman_inspect_scene_v0_2-6663356b`, 432 files, `PUBLICATION_MANIFEST.csv` sha256 `7b3a6fdf3ed74f0a88bb73b1995b08486be57ace8482f9989b60dcdf84313faa`.
- **Flight stages v4:** `/data/shared/assets/digital_twin/flight_stages_v4/`, request `20260925T032355Z-digital_twin-flight_stages_v4-34116f29`, 9 files, `PUBLICATION_MANIFEST.csv` sha256 `a26b4841c0cbfcd76f550143139541dbb87354f0a8901e22c19e91383a4ef031`. It composes Roman v0.2 and JWST v1.1.
- **JWST scene v1.1:** `/data/shared/assets/jwst_inspect_scene_v1_1/`, published before the asset-publication record existed; its pointer is `asset_manifest.csv` sha256 `e0be0e34c1f6ee359cb8c65e363475b2a50a51a7228d39ceccf26e2928211cf4`.
- **Target-swap benchmark:** `/data/shared/assets/digital_twin/target_swap_benchmark_20260909/`, request `20260910T032730Z-digital_twin-target_swap_benchmark_20260909-c63e4f7b`, `PUBLICATION_MANIFEST.csv` sha256 `04d7f9c28340bed1ab8de612882e6852f6a6aabcfa50d822bc850b41593d79b7`.
- **Inspector:** `/data/shared/assets/digital_twin/inspector_microsat_v2/`, v6, request `20260924T214203Z-digital_twin-inspector_microsat_v2-0367f447`, `PUBLICATION_MANIFEST.csv` sha256 `4270bfefce1cfe8e0cdb85820240b1b566c9da3049b769d358549becb55e739f`. See the H-03 notice beside this file.
- **Handoff bundle:** `/data/shared/assets/digital_twin/group1_handoff_20260925_r4/`, request `20260925T132623Z-digital_twin-group1_handoff_20260925_r4-44e01a63`, `PUBLICATION_MANIFEST.csv` sha256 `444d5f8e6fbb90ae540ef85e80a36d037122ef669d84dcd1fea54987faa8bcb4`. It carries the receipts, the frozen adapter schema and the consumption recipe in `telescope_packages/README.md`, byte-identical to revision 2 (request `20260925T114837Z-digital_twin-group1_handoff_20260925_r2-220f247c`); revision 5, which carries this notice, carries them unchanged.

## 4. Our Receiving Load

- **Run:** `telescope_package_handoff_v1__20260925T032408Z__apmc5__74abd3`, Slurm job 7091, proof set `docs/notebooks/telescope_package_handoff_v1_full_74abd3` (in review on request 76).
- **Consumer view:** `src/programs/receiving_load.py` inside the pinned Isaac Sim 6.1.0 container, USD 0.25.11, with only `/data/shared`, the clone and the attempt root mounted, so a file in a private tree cannot resolve.
- **G1-07 receipt:** `telescope_packages/receipts/g1-07_receipt.json`, result accepted, no open issues: `jwst_inspect_scene_v1_1.usda`, `flight_stage_jwst.usda`, `flight_stage_roman.usda` and `inspector_microsat_v2.usd` each pass units, axis, default prim, composition, dependencies, published roots and labels against the package's own label set, with no reference outside the published roots.
- **G1-25 receipt:** `telescope_packages/receipts/g1-25_receipt.json`, result accepted, no open issues: `roman_inspect_scene_v0_2.usda` and both flight stages pass the same checks.
- **What our receipts do not cover:** colliders, camera placement in the consumer's own scene, and the target swap inside the consumer's pipeline. Those are the parts of the H-01 receiving test only the consumer can run.

## 5. Receiving Test For Groups 2 And 3

The H-01 receiving test in `project_alignment.md` section 7 is: load the target; verify labels, frames, colliders, cameras and manifest; swap JWST and Roman through configuration.

- **Load:** open each stage standalone, then reference it under your own mount prim as in `telescope_packages/README.md` section 2. Every stage is metres, Z up, default prim `/World`.
- **Manifest:** verify each file you read against `PUBLICATION_MANIFEST.csv` of its package, and compare the manifest digest with section 3 of this notice.
- **Labels:** every labelled prim carries a class of the package's `semantic_labels_v1.json`; an undeclared class is a failure.
- **Frames:** each package's `coordinate_frames.md` states the target frame; the flight stages carry the epoch frame in `flight_state_jwst.json` and `flight_state_roman.json`.
- **Colliders and cameras:** check with your own physics and camera configuration; report any collider or camera that does not resolve on Roman v0.2 or `flight_stages_v4`.
- **Swap through configuration:** the target is selected by its layer `config/targets/<target>/target.yaml` under the frozen `interface/v2/target_adapter_schema_v1.yaml`; `tests/test_target_adapter_schema.py` in our package checks both targets against it. A swap that needs a code change, a hidden JWST count or a path to Roman v0.1 is a failure to report.
- **Receipt:** record accepted or rejected with the failure output in your own tree, naming the manifest digests above. A rejection names the stage, the check and the output; we answer with an owner and disposition.

## 6. Limitations

- **Roman views and glare:** the canonical camera rig and lighting presets were authored on JWST, so they see the Roman primary mirror in only two views and light it in one preset. Roman views that frame the mirror follow with the October 9 integrated pilot on the G1-25 card.
- **Scale:** the v1.1 fit to published dimensions and the sunshield length gap are stated in the package's `coordinate_frames.md`; Roman's outreach-model deviations are in `findings/roman_source_discrepancy_card.md` of the bundle (D-164).
- **Epoch stages:** `flight_stage_jwst_epoch.usda` and `flight_stage_roman_epoch.usda` ship in `flight_stages_v4` but are not among the stages our receiving load checked.

## 7. Status Of The Merge Requests

As read from GitTemu at the start of our session of 2026-09-25 (agent log `2026-09-25T050043-0700__apmc5__cursor__g1-handoff-closeout.md`), the source behind these packages is on open requests: 76 (`WIP: G1-21 G1-23 G1-24 G1-25 September 25 freeze`), 72 (`WIP: G1-29 Handoff review follow-ups`) and 78 (`WIP: G1-03 Frozen label and zone contract with swept clearance`). Each merges into `main` without conflict and waits on a non-author approval. The published packages above do not depend on those merges; the receiving test can run now.
