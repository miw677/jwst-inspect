# Group 1 Unrecorded Asset Versions Triage

Our triage of the 8 current Group 1 shared versions that carry no `REPRODUCE.json` because they were published before reproduction records were required. A published version is immutable, so a missing record cannot be added to it; each entry names the version's consumers on canonical `main` (including the Group 2 Benchmark and Group 3 Autonomous trees), the governing decisions, and a disposition: rebuild with a record, superseded by a named planned version, or retire. Retirement and rebuild are administrator and owner actions; this triage recommends, it does not retire.

## Contents

- [1. Summary](#1-summary)
- [2. Versions Carrying Records](#2-versions-carrying-records)
- [3. Detailed Triage Notes](#3-detailed-triage-notes)

## 1. Summary

- **`factory_parallelism` v1:** retire; no Group 2 or 3 consumer; the owner approved retirement, which waits on the custody tool retiring the last version of a deliverable (D-apmc5-259).
- **`flight_demos` v2:** retire; no Group 2 or 3 consumer; same tool limit (D-apmc5-259).
- **`jwst_glare_baseline` v1_1:** rebuild with a record if a release gate needs it, otherwise keep as the historical baseline; pinned by the G1-11S evidence (D-apmc5-015, D-apmc5-559).
- **`jwst_side_by_side` v1:** superseded by the planned rebuild (D-apmc5-258); Group 1 presentation configs only.
- **`render_regression_suite_validation` v2:** rebuild with a record against the current golden sets; G1-18 evidence and a handoff companion; no governing decision.
- **`side_by_side_renders` v1:** superseded by the planned rebuild (D-apmc5-247, D-apmc5-258); presentation config only.
- **`twin_render_gallery` v1:** superseded by the planned rebuild (D-apmc5-247, D-apmc5-258); presentation config only.
- **`weeks1_6_evidence` v1:** retire or keep as the frozen M2 milestone asset; historical audit records only.

## 2. Versions Carrying Records

When `inspector_microsat` v2 and `label_zone_contract` v1_r4 were current, 10 current versions carried no record. Their successors both carry one, so 8 of the 35 versions current on October 29 remain unrecorded.

- **`inspector_microsat` v3:** current (D-apmc5-718, manifest `552e996e`); its `REPRODUCE.json` cites commit `5977b230e6ff` on main and the `attempt/` folder of the sealed record `records/runs/inspector_physics/inspector_v3_build_v2__20261026T001139Z__apmc5__e6d175`. The load check now reads a folder its seal covers as that sealed record (`sealed_subfolder_readable`), so the version is REPRODUCIBLE with no change to the published bytes.
- **`label_zone_contract` v2:** current (D-apmc5-733, manifest `896964c9`); re-derived on inspector v3 (D-apmc5-716, D-apmc5-724) with its sealed run of record `7e52c6`; REPRODUCIBLE.
- **`solar_system_observatory` v7_r2:** carries a record but only LOADS, because its run record is the publishing session job 28555, which ended CANCELLED when the session was stopped after its proofs; its sealed release evidence is `records/runs/reuse_reproduction/snapshots_20261029/observatory_v7r2_release_evidence_f1b08c80`. A revision whose `REPRODUCE.json` names that record makes it reproducible; that is an administrator publication.
- **`frame_reference` v1:** carries a record but only LOADS, because 2 of its 6 pinned inputs changed after its September 30 publication (`inspector_microsat/versions/v2/frame_graph.json`, updated in place on October 2 under D-apmc5-288, and the append-only `/data/shared/raw/manifest.csv`, which gained rows retrieved on nine later dates through October 28); a v2 pinning immutable inputs is the remedy.

## 3. Detailed Triage Notes

### 3.1 `factory_parallelism` v1
- **Published path:** `/data/shared/assets/digital_twin/factory_parallelism/versions/v1`
- **Manifest SHA256:** `d1c3caef79d0271b9d7a5f8ae230da60b3c179b8dc17cbc253efe49d2a3e8d76`
- **Defects:** `private_path:30`
- **Consumers:** No active consumers in Group 2 (`benchmark/`) or Group 3 (`autonomous/`). Matches on `canonical/main` are limited to historical walkthrough documentation and weekly status reports.
- **Analysis:** Decision D-apmc5-259 notes: "The asset custody tool cannot retire the last current version of a deliverable... flight_demos v2 and factory_parallelism v1 stay current though the owner approved retiring them... both are tool changes for the administrator."
- **Disposition:** Retire when the administrator updates the custody tool.

### 3.2 `flight_demos` v2
- **Published path:** `/data/shared/assets/digital_twin/flight_demos/versions/v2`
- **Manifest SHA256:** `49dbc42de3e67a7c69cbbda6fb698b3cdd6e91d23cba1944bd798079d86c2eca`
- **Defects:** `private_path:6785;usd_legacy_alias:7`
- **Consumers:** Zero consumers in Group 2 or Group 3.
- **Analysis:** Retired by owner decision in D-apmc5-259; pending custody tool retirement support.
- **Disposition:** Retire.

### 3.3 `jwst_glare_baseline` v1_1
- **Published path:** `/data/shared/assets/digital_twin/jwst_glare_baseline/versions/v1_1`
- **Manifest SHA256:** `7dbf2b07dbe66ceb94115ecb41d65a28069bfed094a070d514268cf379c4fae2`
- **Defects:** `legacy_path_structured:2;private_path:38`
- **Consumers:** G1-11S evidence mapping in `digital_twin/config/evidence/task_card_map.yaml` and measured optics notebooks.
- **Analysis:** D-apmc5-015 re-certified the baseline from the published package. D-apmc5-559 confirmed G1-11S runs against the pinned v1_1 path.
- **Disposition:** Rebuild with record using the release gate re-certification runner, or retain as historical baseline.

### 3.4 `jwst_side_by_side` v1
- **Published path:** `/data/shared/assets/digital_twin/jwst_side_by_side/versions/v1`
- **Manifest SHA256:** `525e759da9d570f6e1ca5038720b5a00f148eae12777e082325ec6b6f5f265f7`
- **Defects:** `legacy_path_structured:5;private_path:1;usd_legacy_alias:2`
- **Consumers:** Presentation config `digital_twin/config/presentation/side_by_side_renders_v1.json`.
- **Analysis:** D-apmc5-258 orders the side-by-side rebuild on JWST v2 and Roman v3, the targets current on September 30; both have since been superseded (JWST v4, Roman v5), so the rebuild composes the current targets.
- **Disposition:** Superseded by planned rebuild per D-apmc5-258.

### 3.5 `render_regression_suite_validation` v2
- **Published path:** `/data/shared/assets/digital_twin/render_regression_suite_validation/versions/v2`
- **Manifest SHA256:** `2f32cf9b320b34ea4d86fc887fd9093aecfeaedfd3f65cac8d3e52a130002fcf`
- **Defects:** `legacy_path_structured:130;private_path:237`
- **Consumers:** G1-18 task card evidence map; companion in handoff bundles.
- **Analysis:** Internal regression validation suite published on September 25, 2026 under request 66 (`20260925T050003Z-digital_twin-render_regression_suite_validation_v2-a8918d5d`) without a reproduction record. No governing decision exists in decisions.md.
- **Disposition:** Rebuild with record against current golden sets.

### 3.6 `side_by_side_renders` v1
- **Published path:** `/data/shared/assets/digital_twin/side_by_side_renders/versions/v1`
- **Manifest SHA256:** `c87294cabbddc7a738580caad816b8b6a866e053028ed20149610f595869a632`
- **Defects:** `legacy_path_structured:2;private_path:4`
- **Consumers:** Presentation configs only.
- **Analysis:** Superseded by planned rebuild per D-apmc5-258.
- **Disposition:** Superseded by planned version.

### 3.7 `twin_render_gallery` v1
- **Published path:** `/data/shared/assets/digital_twin/twin_render_gallery/versions/v1`
- **Manifest SHA256:** `3d8dd7896bf2093cf4d011e8334b13277cb043c11260f13818740416c5c7ac3c`
- **Defects:** `legacy_path_structured:4;private_path:16`
- **Consumers:** Presentation configs only.
- **Analysis:** Superseded by planned rebuild per D-apmc5-258.
- **Disposition:** Superseded by planned version.

### 3.8 `weeks1_6_evidence` v1
- **Published path:** `/data/shared/assets/digital_twin/weeks1_6_evidence/versions/v1`
- **Manifest SHA256:** `0d1292f1ab9a0a8b49932362793a2a875c82669127c5ed68ad1a4363405deb82`
- **Defects:** `legacy_path_structured:10`
- **Consumers:** Historical milestone M2 audit records only. Zero consumers in Group 2 or Group 3.
- **Analysis:** Historical closure artifact from milestone 2.
- **Disposition:** Retire (or retain as frozen historical milestone asset).
