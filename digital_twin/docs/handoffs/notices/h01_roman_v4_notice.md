# H-01 Change Notice: Roman Inspect Scene V4 Is Current

Our Group 1 change notice for handoff H-01 (scene and target adapter, task card G1-25). On October 11 we published `roman_inspect_scene` v4 and moved the Roman current pointer to it. v4 is rebuilt by the same `target_build_v1` chain on NASA's commissioning model V004, through the published `roman_reference_model` v1, and replaces v3, which was built on NASA's 2015 model A with parametric flight parts. Mission contract v1.3 names v4. This notice lists what a consumer of v3 has to change and what stays as it was.

## Contents

- [1. Recipients](#1-recipients)
- [2. What Changed](#2-what-changed)
- [3. Current Packages](#3-current-packages)
- [4. What Changes For A Consumer](#4-what-changes-for-a-consumer)
- [5. What Does Not Change](#5-what-does-not-change)
- [6. Receiving Test For Groups 2 And 3](#6-receiving-test-for-groups-2-and-3)
- [7. Evidence](#7-evidence)

## 1. Recipients

- **Group 2, Benchmark:** Crystal Huang, Arturo M. Gamboa and Chloe Seo, the G1-25 transfer-ready recipients.
- **Group 3, Autonomous Inspection:** David W. Trott and Justin Wei.
- **Window:** the alignment document asks the receiving package to run its specification test within two working days of publication and to record an accepted or rejected receipt with the failure output.

## 2. What Changed

- **Source model:** v4's geometry is NASA's `RST_Model_V004` as converted, scaled and aligned in `roman_reference_model` v1, which v4 references rather than copies. Every surface, material and dimension of v3 is replaced.
- **Release gate:** v4 passed 9 of 9 gates in job 13388 with no tolerance changed. Its glare ratio sits 1.25 stops below v3, as a declared expected change (D-apmc5-577), because V004 replaces the mirror, barrel and bus and their source materials.
- **Mission contract:** `interface/v2/mission_contract_v1_3.yaml` (D-apmc5-604) names v4 for the Roman release, coordinate frames and transfer scenario, and adds v3 to the excluded transfer targets. Nothing else in it changes from v1.2.
- **Mission-frame calibration:** `data/calibration/mission_frames_roman.json` is re-derived from the v4 root and pins its sha256.
- **Retired, not withdrawn:** v3 stays published and unaltered for the record. Do not build new work on it.

## 3. Current Packages

Point an experiment at the pinned version path together with the digest below, never at a name or at `current/` alone.

- **Roman scene v4:** `/data/shared/assets/digital_twin/roman_inspect_scene/versions/v4/`, request `20261011T142005Z-digital_twin-roman_inspect_scene-v4-f3b46d47`, 454 files, `PUBLICATION_MANIFEST.csv` sha256 `4f2498a9917ead1fed77c4ccae0e3b23383b34029ad36ffa7794807dedfeee1c`, root `roman_inspect_scene_v4.usda` sha256 `da12c1363d88eee5411b31dcd93bd6de48f7c0fb2f4ebe3bc5f0d91d8c0f5a25`.
- **Roman reference model v1:** `/data/shared/assets/digital_twin/roman_reference_model/versions/v1/`, 77 files, `PUBLICATION_MANIFEST.csv` sha256 `966bb234d68f0285e2828fed4fe63d12ffaf9fc4fd2dd146fac40b196a838e2f`. v4 composes its geometry, technical-metadata and flight-track layers by pinned path, so both packages must be readable.
- **Side by side:** `roman_side_by_side` v3, with v4 in the comparison stills, v4 orbit loops in clean-room and space light, and v4 rendered at the reference package's fitted SVS 14971 cameras, request `20261011T173712Z-digital_twin-roman_side_by_side-v3-fe7cd033`, 25 files, from `roman_release_gallery_v1` job 13463; it lands at `/data/shared/assets/digital_twin/roman_side_by_side/versions/v3/` once the request that carries this notice merges.

## 4. What Changes For A Consumer

- **Path:** replace `roman_inspect_scene/versions/v3/roman_inspect_scene_v3.usda` with `roman_inspect_scene/versions/v4/roman_inspect_scene_v4.usda`.
- **Extent and centre:** v4 spans 12.700 by 6.037 by 6.770 m and is centred on the origin; v3 spanned 12.700 by 4.476 by 4.402 m with its centre 0.208 m off along x. The 6.77 m is V004's deployed sun shield against the 4.4 m width NASA quotes, recorded on the discrepancy card rather than rescaled away.
- **Mass:** 9,155.5 kg in the physics layer, from `config/targets/roman/mass_budget.yaml`, which v3 carried as 8,000 kg.
- **Asset frame:** the Roman asset frame of the published frame graph reads its rotation and centre of mass from the new calibration: raw sunward-to-boresight angle 94.55 degrees (v3 82.16) and the centre of mass at the origin within 0.63 m. A flight replay or dynamics run on Roman changes on its next execution.
- **Appearance:** materials follow V004's own families through the measured-materials stage, so a perception model tuned on v3 renders sees different surfaces; the look-dev review approved them against the KSC photograph (run 20261011T031833Z).

## 5. What Does Not Change

- **Convention:** metres, Z up, default prim `/World`, as the frames document states.
- **Labels:** the same 15 semantic classes as v3, in `semantic_labels_v1.json`, and the five inspection zones.
- **Interfaces:** the target adapter schema v1.2, the telemetry schema and the measurement specification v1.1 are unchanged; the Roman target layer still swaps in through configuration.
- **JWST:** the JWST release and its calibration are the same bytes as before.

## 6. Receiving Test For Groups 2 And 3

The H-01 receiving test in `project_alignment.md` section 7 is: load the target; verify labels, frames, colliders, cameras and manifest; swap JWST and Roman through configuration.

- **Load:** open `roman_inspect_scene_v4.usda` standalone and under your own mount prim; it resolves only inside its version folder, the reference model's pinned version and `/data/shared/raw`.
- **Manifest:** verify each file you read against `PUBLICATION_MANIFEST.csv` and compare its digest with section 3.
- **Labels and colliders:** every labelled prim carries a class of the package's label set; all 49 meshes carry colliders and masses.
- **Swap through configuration:** select the target by `config/targets/<target>/target.yaml` under the frozen adapter schema; a swap that needs a code change or a path to v3 is a failure to report.
- **Receipt:** record accepted or rejected with the failure output in your own tree, naming the digests above. A rejection names the stage, the check and the output; we answer with an owner and disposition.

## 7. Evidence

- **Release:** sealed record `records/runs/reuse_reproduction/target_build_v1__20261011T012911Z__apmc5__9b9b89`, proof set `docs/notebooks/roman_full_9b9b89`, merged with request 197.
- **Calibration:** sealed record `records/runs/scene_reconstruction/mission_frames_v1__20261011T123714Z__apmc5__9a55c4`, proof set `docs/notebooks/mission_frames_v1_full_9a55c4`.
- **Tests:** `tests/test_mission_frames_check.py`, `tests/test_frozen_contracts.py` and `tests/test_mission_contract.py` pass on the published v4 bytes, with the transfer scenario instantiable.
