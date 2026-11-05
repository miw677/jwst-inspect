# Telescope Package Handoff

The existing-release handoffs of G1-07 (JWST scene v1.1) and G1-25 (the relocatable Roman scene v0.2 and the target-swap benchmark), with the flight stages and the inspector package both consumers compose. Each handoff has a receipt written by the `telescope_package_handoff_v1` run: fixity of every file each package lists, and a consumer-side receiving load of every stage inside the pinned Isaac Sim container.

## Contents

- [1. What Was Handed Off](#1-what-was-handed-off)
- [2. Consumption Recipe](#2-consumption-recipe)
- [3. Immutable Pointers](#3-immutable-pointers)
- [4. Receipts](#4-receipts)
- [5. Limitations & Compatibility](#5-limitations--compatibility)
- [6. Evidence](#6-evidence)

## 1. What Was Handed Off

- **G1-07, JWST scene v1.1:** `/data/shared/assets/jwst_inspect_scene_v1_1/`, with `flight_stages_v4` and `inspector_microsat_v2`, to Crystal Huang and David W. Trott, due September 18. The package predates the asset-publication record, so its pointer is the digest of its own `asset_manifest.csv`.
- **G1-25, Roman scene v0.2:** `/data/shared/assets/digital_twin/roman_inspect_scene_v0_2/` (request `20260925T030128Z-digital_twin-roman_inspect_scene_v0_2-6663356b`) with `target_swap_benchmark_20260909` and `flight_stages_v4` (request `20260925T032355Z-digital_twin-flight_stages_v4-34116f29`), to Arturo M. Gamboa and Justin Wei, due September 18; re-delivered September 25 after v0.1 was found not to load fully for a consumer.
- **Release status:** v1.1 stays the stable comparison and bootstrapping asset and is not altered; findings against it go to a v2 backlog.

## 2. Consumption Recipe

Open the stage standalone, then reference it under the consumer's own mount prim, the way an Isaac Lab scene composes an asset. Every stage is metres and Z up with `/World` as its default prim. Every delivered stage, the Roman v0.2 and both flight stages included, resolves every dependency from the published roots except the material modules the renderer ships. Do not use Roman v0.1: see the Roman entry under Limitations.

```python
from pxr import Usd, UsdGeom

consumer = Usd.Stage.CreateInMemory()
UsdGeom.SetStageUpAxis(consumer, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(consumer, 1.0)
mount = consumer.DefinePrim("/World/envs/env_0/JWST", "Xform")
mount.GetReferences().AddReference("/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda")
```

The receiving load that produced the receipts is `src/programs/receiving_load.py`, run inside a headless Isaac Sim application in the pinned container with a consumer's view of the host: only `/data/shared`, the clone and the run's attempt root are mounted, so a file in a private tree does not resolve for it whoever submits the run. Every dependency is also checked against the published roots, `/data/shared/assets` and `/data/shared/raw`, and the renderer's own install inside the image, where the material modules resolve. The load resolves a renderer module named by its bare file name itself, so every reference it leaves unresolved is a real miss: in run fcd82e, at the final head, a module named through a directory (`Base/OmniPBR.mdl`), by a private absolute path or by an `omniverse://` URI stayed unresolved and fails the rule, and rendering the same stage showed the renderer unable to load any of the three, the `omniverse://` one after about 210 s spent on the URI against about 100 s for each other case (job 7699, all six cases rendered as concurrent launches, `outputs/analysis/dependency_render/dependency_render.json` of that attempt). Each receipt records its exact command.

## 3. Immutable Pointers

Point an experiment at a published root together with the digest in its receipt, never at a name alone: a package republished under the same name replaces the root in place, as the inspector was on September 22 and again on September 24.

- **Package digests:** each receipt's `producer` block carries the root, the publication request where one exists, and `manifest_file_sha256`, the digest of the manifest the run verified file by file. Where a publication record exists, the run checks that the two agree.
- **Sealed M2 evidence:** `records/milestones/m2_weeks_01_06/closure_001/seal.json` under the group root, and the git tag `g1-m2-v1.1`.
- **Original acceptance:** `/data/shared/assets/jwst_inspect_scene_v1_1/acceptance_report.json`.
- **Ten-frame labelled sample:** `records/milestones/m2_weeks_01_06/closure_001/runs/20260905T194650Z_week_06_full/sample/jwst_inspect_scene_v1_1_mirror_specular/`, with `frames.json` and `episode_metadata.json`.
- **Scripted-load evidence:** the receipts below, and the M2 downstream smoke records at `records/milestones/m2_weeks_01_06/execution/interface/downstream_smoke_records.json`.

## 4. Receipts

- **G1-07:** `receipts/g1-07_receipt.json`.
- **G1-25:** `receipts/g1-25_receipt.json`.

Each receipt names the producer packages, the consumer environment (container image identity, USD version, job and the host trees the load could see), the inputs verified, every stage's checks (units, axis, default prim, composition, dependencies, published roots, labels against the package's own label set) with its stage digest, every reference site outside the published roots, the dependency lock (each resolved file outside the stage's own package, with its bytes and sha256), the command, the result, the open issues and what follows. A receipt says accepted only when every file and every stage it delivers passes.

## 5. Limitations & Compatibility

- **Scale and the sunshield:** the v1.1 asset's fit to published dimensions, and the gap between the delivered membranes and the published deployed length, are stated in the package's `coordinate_frames.md` under Scale Against Published Dimensions.
- **Glare consistency:** the release gate's gold-to-aluminium check and its margin are covered in section 10 of `docs/reports/open_risk_and_issues.md`; the measured-optics comparison (G1-11S) sets the tolerance.
- **Render lanes:** RaytracedLighting is selectable on the pinned build once `--/persistent/rtx/modes/rt/enabled=true` is set at launch; without it the request falls back to RealTimePathTracing with no log line (D-apmc5-048, correcting D-342). The paired lanes that use it are request 75's `paired_render_v1`.
- **Roman v0.1 is superseded:** two of its layers referenced the demuxed geometry at an absolute path in the publisher's private scratch, so a consumer lost the geometry under 30 prims, and `flight_stages_v3` composed it. Roman v0.2 is the same geometry and appearance rebuilt through the full-mode chain (attempt 211a9a) with every copied layer relocated to the package; the release gate now fails a package that depends on anything outside itself and the shared raw tree (D-apmc5-042), and its 36 shipped frames are pixel-identical to v0.1 rendered in the same job (D-apmc5-050). v0.1 and v3 stay published and unaltered.
- **Roman views and glare:** the canonical camera rig and lighting presets were authored on JWST, so they see the Roman primary mirror, 5.2 m inside its barrel, in only two views and light it in one preset. The glare estimator cannot measure Roman on those views; the gate certified v0.2 on frame identity with v0.1 instead (D-apmc5-050). Roman views that frame the mirror follow with the October 9 integrated pilot on the G1-25 card.
- **Roman origin:** v0.1 came from the reuse benchmark's test chain, attempt 9578c2, as its `PUBLICATION.json` states; v0.2 is the full-mode chain attempt 211a9a (proof set `docs/notebooks/roman_full_211a9a`).
- **Source against model:** `docs/findings/roman_source_discrepancy_card.md` and `docs/findings/jwst_source_discrepancy_card.md`, each generated by `tools/build_discrepancy_card.py` from its target's `reference_dimensions.yaml`.
- **Inspector:** published three times under one name, the second and third replacing the package before them in place on September 22 and September 24, most recently as v6 (request `20260924T214203Z-digital_twin-inspector_microsat_v2-0367f447`); each receipt's producer block names the manifest digest it verified. The benchmark group's `inspector_sensor_reference_v1.json` pins the candidate_04 inspector sheet; every field it copies is unchanged in the v6 sheet, so only its pinned digest is stale (`docs/methods/observatory/inspector_microsat_v2.md`, Publication History).
- **Physical qualification:** simulation assets only, with no flight or thermal qualification; each JWST material names its optical-constant table and surface source in the package's `material_library_v1.json`.

## 6. Evidence

- **Proof set:** `docs/notebooks/telescope_package_handoff_v1_full_f9eb56/`, the consumer-view run of the September 25 freeze merged with main (job 7710) against Roman v0.2 and `flight_stages_v4`, green on all eight criteria with both receipts accepted and no issues.
- **Superseded proof sets:** `telescope_package_handoff_v1_full_74abd3/` (job 7091, the same packages before the native-module rule), `telescope_package_handoff_v1_full_fcd82e/` (job 7693, Roman v0.1 stages), `telescope_package_handoff_v1_full_00c0c1/` (job 7503), and `telescope_package_handoff_v1_full_c83503/` (job 6893), whose receipts carried result issues for the Roman v0.1 stages.
- **Protocol:** `research/studies/reuse_reproduction/protocols/telescope_package_handoff_v1.md`.
- **Experiment record:** `research/studies/reuse_reproduction/experiments/telescope_package_handoff_v1.yaml`.
