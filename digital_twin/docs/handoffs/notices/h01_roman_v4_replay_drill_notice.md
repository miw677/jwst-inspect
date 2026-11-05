# H-01 Notice: Roman Scene V4 Replay Drill

Our Group 1 notice under handoff H-01 for task card G1-19: what consumers of `roman_inspect_scene` v4 can now rely on about its reconstruction, what differs in a rebuild, and what is still open. The full finding is `docs/findings/g1_19_roman_replay_drill_finding.md`.

## Contents

- [1. Recipients](#1-recipients)
- [2. Package And Digest Pins](#2-package-and-digest-pins)
- [3. What Is Established](#3-what-is-established)
- [4. What Consumers Should Know](#4-what-consumers-should-know)
- [5. What Is Still Open](#5-what-is-still-open)

## 1. Recipients

- **Consumers:** Crystal Huang and David W. Trott, receiving the Roman replay on October 23.
- **Card reviewer:** Seema Kavatkar (`skavatkar`).
- **Disposition:** Arthur Perotti (`apmc5`), delivery owner.
- **Author:** Swapnil Daingade (`sdaingade`), G1-19 owner (D-sdaingade-004).

## 2. Package And Digest Pins

- **Release:** `/data/shared/assets/digital_twin/roman_inspect_scene/versions/v4/`, root `roman_inspect_scene_v4.usda`, sha256 `da12c1363d88eee5411b31dcd93bd6de48f7c0fb2f4ebe3bc5f0d91d8c0f5a25`; `asset_manifest.csv` lists 453 files.
- **Raw inputs:** the 22 inputs pinned by sha256 in the release's `REPRODUCE.json`, all re-hashed to their recorded values on October 21.

## 3. What Is Established

- **Rebuild by a second account:** v4 rebuilt in full mode at the recorded commit `7ff0fc93` by an account that did not publish it reproduces the root byte for byte; 15 of 16 deterministic files are identical and `layers/physics_v1.usda` differs only on its two declared provenance lines.
- **Rendered outputs:** depth, normals, instance segmentation and textures are identical. Semantic segmentation is identical once ids are mapped through each run's `labels.json`. RGB differs by at most 5 of 255 levels on a small fraction of pixels (lowest PSNR 68.2 dB).
- **Regression check:** against the published renders at the frozen thresholds of `roman_render_regression_golden` v2, the rebuild passes 35 of 36 views with every label unchanged; the one view over its ceiling, `grazing_relief/array_antenna_side`, is over it by less than the published release's own renders are against the golden frames on that view.
- **Sealed:** the rebuild is `records/runs/reuse_reproduction/target_build_v1__20261021T014909Z__sdaingade__001f91`; its comparison, provenance and regression check were repeated on that sealed copy (`records/runs/reuse_reproduction/roman_replay_drill_v1__20261021T232606Z__apmc5__980aae`).
- **Working-detail decision:** the rebuild selects the same level, `lod_r0100` at 1024 samples.
- **Scope:** a same-workstation reproduction; not a second-machine result.

## 4. What Consumers Should Know

- **Semantic ids:** the integer ids in semantic segmentation buffers are not stable between runs; always map them through the `labels.json` beside each view rather than comparing raw ids.
- **Black renders:** the primary renders black under `mirror_specular` and `grazing_relief` (D-apmc5-631); this is a property of the release, not of the rebuild.
- **Comparing renders:** renders of unchanged v4 differ between jobs (D-apmc5-634), and the release's own validation renders fail 2 of 36 views against the golden frames; compare a rebuild's validation buffers with the published renders, or re-render with the golden capture as GATE-10 does.
- **Rebuilding it yourself:** the recorded command needs 6 slices, `DT_LOOKDEV_RENDER_WORKERS=2`, `DT_RELEASE_CAPTURE_WORKERS=1` and a measured plan on a member's grant, and has to be submitted from a login shell rather than from inside another job; the finding's section 7 lists every addition.

## 5. What Is Still Open

- **Second machine:** no machine other than this workstation has rebuilt v4.
- **Record accuracy:** `REPRODUCE.json` names one commit, while the published v4 was built across four (finding, defect 5); the next release's record should carry the stage commits, slices and worker settings.
