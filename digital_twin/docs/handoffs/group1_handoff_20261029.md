# Group 1 Consolidated Handoff Bundle, October 29

Our consolidated Group 1 Digital Twin handoff for Crystal Huang (Group 2 delivery owner) and David W. Trott (Group 3 delivery owner) under task card G1-29. It records every Group 1 shared version current on October 29, 2026, how each loads and reproduces for a consumer, which versions still lack a reproduction record and why, what changed after the October 23 content candidate, and how a member rebuilds the two current target scenes. Swapnil Daingade prepared it as G1-29 owner (D-sdaingade-008); Arthur Perotti reviewed and completed it on request 275.

## Contents

- [1. What Changed From The October 11 Bundle](#1-what-changed-from-the-october-11-bundle)
- [2. Consumer Load Check](#2-consumer-load-check)
- [3. Publication Records](#3-publication-records)
- [4. Versions Without A Reproduction Record](#4-versions-without-a-reproduction-record)
- [5. Impact Register](#5-impact-register)
- [6. Runbook And Rebuild Drills](#6-runbook-and-rebuild-drills)
- [7. Fidelity And Use Limits](#7-fidelity-and-use-limits)
- [8. Companions](#8-companions)
- [9. Reading Earlier READMEs](#9-reading-earlier-readmes)
- [10. Status](#10-status)

## 1. What Changed From The October 11 Bundle

- **Supersedes:** `group1_handoff/versions/20261011` as the consolidated entry point; earlier bundles stay published and unaltered.
- **Companions:** the scene, inspector, mission, observatory, flight-stage, contract, regression and anomaly companions move to their current versions, and five current deliverables join (section 8).
- **Evidence:** a consumer load check of all 35 current versions, the publication record of each, the triage of the 8 without a reproduction record, the impact register through October 29, and member-sized rebuild drills of JWST scene v4 and Roman scene v5, each from a sealed record.
- **Fidelity notice:** the G1-21 fidelity and use limits notice travels with the bundle.

## 2. Consumer Load Check

`tools/reproduce_shared_asset.py load` checked every version listed in `/data/shared/assets/CURRENT.csv` as a consumer would, on October 29 from a clean clone at commit `2babcc9f` (job 28885, one slice on the interactive tier): `evidence/load_check/reproduce_digital_twin_20261029T192541Z.csv` and its sidecar, sealed as `records/runs/reuse_reproduction/reproduce_shared_assets_v1__20261029T192317Z__apmc5__2c8b89`.

- **Loads:** all 35 versions; all 19,433 files match their manifests and all 12 top-level USD stages compose (46,881 prims) with no unresolved reference.
- **REPRODUCIBLE:** 25 versions name a commit on main, inputs that still match and a run record a member can read.
- **LOADS:** 10 versions load but do not reproduce: the 8 with no record (section 4), `frame_reference` v1, two of whose six pinned inputs changed after it was published, and `solar_system_observatory` v7_r2, whose run record is a publishing-session job that ended CANCELLED.
- **FAILS:** none.
- **Earlier check:** Swapnil Daingade's check of October 28 (sealed as `records/runs/reuse_reproduction/reproduce_shared_assets_v1__20261028T105429Z__sdaingade__56556c`, 24 REPRODUCIBLE and 10 LOADS of 34) is superseded: four versions became current after it, and it ran on a clone with uncommitted changes.
- **Inspector v3:** its `REPRODUCE.json` cites the `attempt/` folder of its sealed record rather than the seal root; the check now reads a folder a seal covers as that sealed record, so the version reproduces without republishing it.

## 3. Publication Records

`publication_records/group1_publication_records_20261029.csv` holds one record per current version: published path, version, manifest digest, recorded commit and whether it is on main, entry point, environment, run record and whether a member can read it, load verdict and known limitations. `group1_publication_records_20261029.md` lists the same records grouped by verdict. `tools/build_publication_records.py` writes both from the load check and refuses a check that does not cover exactly the current versions.

## 4. Versions Without A Reproduction Record

Eight current versions were published before reproduction records were required: `factory_parallelism` v1, `flight_demos` v2, `jwst_glare_baseline` v1_1, `jwst_side_by_side` v1, `render_regression_suite_validation` v2, `side_by_side_renders` v1, `twin_render_gallery` v1 and `weeks1_6_evidence` v1. None is consumed by Group 2 or Group 3. `triage/group1_unrecorded_versions_triage_20261029.md` names each one's consumers, governing decisions and recommended disposition (retire, rebuild with a record, or supersede by a planned rebuild), and the remedies for `frame_reference` v1 and `solar_system_observatory` v7_r2.

## 5. Impact Register

`impact_register/group1_impact_register_20261029.md` records each scene, label and observation change after the October 23 content candidate (D-apmc5-680 to D-apmc5-838) with its decisions, affected versions and downstream impact. Since the October 11 bundle the current JWST scene became v4 (black Kapton mirror frill and centre wrap, D-apmc5-826), the observatory v7_r2 and the thermal states v2. `flight_stages` v6 still composes JWST v3's root layer, so its frill and centre wrap stay silver and observatory v7_r2's dependency closure carries that layer; `rasterized_arm` v2_r1 is certified on JWST v3. Where no decision or record states a downstream effect on trained models, the register says unknown.

## 6. Runbook And Rebuild Drills

`guides/reproduce_shared_assets.md` is the member's procedure for checking, rebuilding and comparing any version. Its sections 4.1 and 4.2 give the JWST v4 and Roman v5 entry points as their `REPRODUCE.json` records them, run on twelve slices, the member per-job ceiling, on the interactive tier:

- **JWST v4:** job 28870 at `b8041088`, 7 min 0 s; the rebuilt package has all 459 manifest files with every deterministic file identical, and its view comparison equals the publisher's (`evidence/rebuild_drills/jwst_inspect_scene_v4/`; sealed record `scene_derived_release_v1__20261029T182522Z__apmc5__be531e`).
- **Roman v5:** job 28871 at `2f237afa`, 13 min 50 s; all 453 manifest files present with every deterministic file identical; the material-tag change matches the publisher's run, but five of twelve views show a derived-against-source depth difference of up to 0.0514 m on under 1 percent of pixels that the publisher's run did not (`evidence/rebuild_drills/roman_inspect_scene_v5/`; sealed record `scene_derived_release_v1__20261029T182523Z__apmc5__d476e6`).
- **Submission:** submit from a login shell with an empty `SLURM_JOB_ID`; a batch job submitted from inside another allocation inherits its CPU binding and its container steps are refused.

## 7. Fidelity And Use Limits

[notices/g1_21_fidelity_and_use_limits_notice.md](notices/g1_21_fidelity_and_use_limits_notice.md) states what rests on real data and what is assumed, the unresolved and explained rendering effects, the geometry, appearance and model limits, the use limits and how to report a result.

## 8. Companions

`provenance.json` records every companion by its version path and publication request:

- **Targets:** `jwst_inspect_scene/versions/v4`, `roman_inspect_scene/versions/v5`.
- **Inspector and mission:** `inspector_microsat/versions/v3`, `mission_scene/versions/v3`, `mission_scene_validation/versions/v1`, `flight_stages/versions/v6`, `dynamics_reference/versions/v1`, `frame_reference/versions/v1`, `solar_system_observatory/versions/v7_r2`.
- **Labels, faults and thermal:** `label_zone_contract/versions/v2`, `jwst_anomaly_scenes/versions/v3`, `fault_pack/versions/v3`, `fault_pack_core/versions/v2`, `thermal_model/versions/v1`, `surface_thermal_states/versions/v2`.
- **Rendering and regression:** `rasterized_arm/versions/v2_r1`, `render_regression_golden/versions/v3`, `roman_render_regression_golden/versions/v2`, `render_regression_suite_validation/versions/v2`, `resnet50_imagenet1k_weights/versions/v2`.

## 9. Reading Earlier READMEs

- **`README_20261011.md`:** the October 11 GATE-09 closure, with the JWST v2 run of record.
- **`README_20261010.md`:** the October 10 freeze of contract v1.2 and specification v1.1.
- **Earlier revisions:** `README_r4.md` to `README_r10.md`, carried byte for byte from the earlier bundles.

## 10. Status

- **Built by:** `python digital_twin/tools/build_handoff_bundle.py @digital_twin/docs/handoffs/group1_handoff_20261029.args --out <empty directory>` from canonical `main` after request 275 merged; `REPRODUCE.json` names that commit and the sealed load check as its run record.
- **Frozen:** this revision is immutable once published; a correction is a new revision.
