# Problem Statement And Acceptance Tracker

Status as of November 2, 2026. The benchmark freeze is November 6 and final delivery is December 10. Generated from `tracker.yaml` by `build_tracker.py`; edit the YAML, never this page.

## Contents

- [1. How To Read This Tracker](#1-how-to-read-this-tracker)
- [2. Where Each Group Stands](#2-where-each-group-stands)
- [3. Digital Twin And Asset Benchmark](#3-digital-twin-and-asset-benchmark)
- [4. Synthetic Data And Perception Benchmark](#4-synthetic-data-and-perception-benchmark)
- [5. Autonomous Inspection Policy And R2P Evaluation](#5-autonomous-inspection-policy-and-r2p-evaluation)
- [6. Whole Project Deliverables](#6-whole-project-deliverables)
- [7. Dated Steps Past Due](#7-dated-steps-past-due)
- [8. Changes Since The Last Snapshot](#8-changes-since-the-last-snapshot)
- [9. Archived Submissions](#9-archived-submissions)

## 1. How To Read This Tracker

Every problem statement, research question, hypothesis and acceptance criterion the three teams committed to in their original proposals and in the sponsor review slides, with where each stands, the evidence behind it, what is missing and the next dated step. Updated weekly; each update is a new snapshot under history/.

- **Met:** The question is answered or the criterion holds, with evidence on a published or sealed path.
- **Partial:** Real evidence exists, but part of the question or criterion is still open.
- **In Progress:** Work is under way and its date has not passed.
- **Planned:** Scheduled on a task card, not started, date not passed.
- **Not Started:** Required, nothing done yet, date not passed.
- **Delayed:** Its dated step has passed without delivery.
- **Missing:** Required by the proposal, but no work and no plan or card covers it.

## 2. Where Each Group Stands

Completion counts each tracked item by its status: met 1, partial 0.5, in progress 0.25, delayed 0.25, planned 0, not started 0, missing 0 of an item. Items of kind delay and risk are listed but not counted, because they restate a dated step or a risk of an item already counted. Fully met is the share of counted items whose status is met; what is left is 100 percent minus completion.

- **Group 1, Digital Twin and Asset Benchmark:** 77 percent complete, 60 percent of 37 items fully met, 23 percent left; questions 50 percent of 5; criteria and deliverables 81 percent of 32; 1 of them delayed.
- **Group 2, Synthetic Data and Perception Benchmark:** 37 percent complete, 6 percent of 33 items fully met, 63 percent left; questions 34 percent of 16; criteria and deliverables 40 percent of 17; 3 of them delayed.
- **Group 3, Autonomous Inspection Policy and R2P Evaluation:** 45 percent complete, 12 percent of 24 items fully met, 55 percent left; questions 54 percent of 7; criteria and deliverables 41 percent of 17; 2 of them delayed.
- **Whole project:** 50 percent complete, 14 percent of 7 items fully met, 50 percent left; criteria and deliverables 50 percent of 7; 0 of them delayed.

- **Group 1, Digital Twin and Asset Benchmark, every listed item:** 41; 22 met, 12 partial, 1 in progress, 1 not started, 5 delayed.
- **Group 2, Synthetic Data and Perception Benchmark, every listed item:** 39; 2 met, 17 partial, 4 in progress, 6 not started, 9 delayed, 1 missing.
- **Group 3, Autonomous Inspection Policy and R2P Evaluation, every listed item:** 34; 3 met, 14 partial, 1 in progress, 4 not started, 10 delayed, 2 missing.
- **Whole project, every listed item:** 7; 1 met, 5 partial, 1 not started.

- **Group 1, Digital Twin and Asset Benchmark, problem statement (partial):** The asset half is delivered: JWST, Roman and the inspector are published as versioned scenes with labels, frames, safety zones, materials, damage variants and validation renders, and the current releases carry the passing acceptance of the builds they derive from. The benchmark half is mostly delivered: 35 current versions load as a consumer would load them and 25 reproduce from their records. What keeps it partial is the frozen final scene the benchmark is meant to freeze on, which has not started four days before the freeze, and regression references that do not yet cover the current scenes.
- **Group 2, Synthetic Data and Perception Benchmark, problem statement (partial):** The pipeline exists and has produced two 10,000-frame path-traced datasets on the Digital Twin scenes, segmentation baselines that clear the 0.60 floor, and early renderer-gap measurements. It is not yet a benchmark: production generation runs with lighting and material randomization off, results are on a frame-level split within one run, no anomaly detection metric exists, the 100,000-frame and full-scale datasets have not been produced, RGB does not regenerate byte for byte, and nothing is published as a shared asset.
- **Group 3, Autonomous Inspection Policy and R2P Evaluation, problem statement (partial):** One closed-loop measurement exists, on 19 starts with a frozen PPO policy and a detector trained on fast-renderer frames: every mission returned home in every arm, coverage did not differ (fast minus path-traced +0.001 [0.000, 0.003]), but the closest approach was smaller under path tracing (+0.086 m [0.043, 0.127]) and the worst navigation error larger. The detector's randomization drove the perception gap (+0.323 without it, +0.012 with it). It is below the protocol's 100 episodes per condition, its policy does not consume images, and its path-traced arm was flown off the workstation.

## 3. Digital Twin And Asset Benchmark

### 3.1 Problem Statement And Hypothesis

- **G1-PS (partial):** A dual challenge: the faithful, validated representation of the James Webb Space Telescope as a reusable simulation asset, encoding its geometry, materials, coordinate frames and safety regions with enough fidelity to serve as a credible inspection target; and a traceable, reproducible benchmark around that asset, whose provenance, semantic labels and validation renders let any consumer reproduce the scene and verify it against public references.
  - **Where it stands:** The asset half is delivered: JWST, Roman and the inspector are published as versioned scenes with labels, frames, safety zones, materials, damage variants and validation renders, and the current releases carry the passing acceptance of the builds they derive from. The benchmark half is mostly delivered: 35 current versions load as a consumer would load them and 25 reproduce from their records. What keeps it partial is the frozen final scene the benchmark is meant to freeze on, which has not started four days before the freeze, and regression references that do not yet cover the current scenes.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/acceptance_report.json` (nine acceptance dimensions pass (load, hierarchy, labels, frames, safety zones, materials, renders, manifest, appearance)); `/data/groups/digital_twin/docs/handoffs/group1_handoff_20261029.md` (35 current versions load, 25 reproduce, 8 published before records were required)
  - **Missing:** The final scene release (G1-13) and regression references for the current and final scenes (G1-18).
  - **Next:** Assemble the final scene on JWST v4, Roman v5, inspector v3 and the damaged scenes; freeze it with its references. Due Nov 06; owner Arthur Perotti, Swapnil Daingade, Sarthak Baral; cards G1-13 G1-18 G1-29.
- **G1-H (partial):** A JWST-centered OpenUSD scene in Omniverse, assembled from publicly available geometry, imagery and mission documentation, can be composed into a structured digital twin of sufficient fidelity to simulate key physical behaviors and support both synthetic data generation and quantitative evaluation of autonomous inspection trajectories.
  - **Where it stands:** Supported for the first two uses. The Benchmark team generated two 10,000-frame path-traced datasets on our scenes v1.1 and v2, and the Autonomous team's scripted controller passes its 100-flight gate on our JWST v2 composition. The redesigned inspector finds 15 of 17 drawn damage sites from 22 m. Not yet shown: a learned-policy evaluation on the frozen final scene, which is the Autonomous team's December result.
  - **Evidence:** `/data/shared/datasets/benchmark_scene_v2_10k_candidate_20261014` (10,000-frame dataset on our scene v2); `/data/groups/autonomous/runs/g3-02_gate95_main_9f2cc35/summary_jwst.txt` (scripted gate on our JWST v2 composition); `/data/groups/digital_twin/records/runs/inspector_physics/damage_detection_v2__20261025T170400Z__apmc5__d2ca5d/attempt/outputs/runs/20261025T170408Z_damage_detection_v2_full/tables/counts.csv` (15 of 17 sites found at 22 m by the new inspector, 0 by the previous one)
  - **Missing:** Evaluation of learned policies on the frozen final scene.
  - **Next:** Final scene release Nov 6, consumed by the other teams' final runs. Due Dec 10; owner Arthur Perotti; cards G1-13 G1-23.

### 3.2 Research Questions

- **G1-RQ1 (partial):** RQ1 Digital Twin Fidelity. What level of geometric, material, and lighting fidelity is sufficient for a reusable JWST OpenUSD inspection benchmark, given the constraints of public source data, graphics processing unit (GPU) rendering cost, and downstream reuse?
  - **Where it stands:** Geometry: the full model is sufficient and simplification is not worth it; three simplified detail levels leave every damage label identical over 27 damaged scenes but save no render time or memory, so the full model is the reference. Materials: the first library (v1.1) stays the frozen benchmark material; the measured-optics library changes mirror glare by 0.140 stops but rests on 15 design-value parameters, so it is proposed as an experiment. Lighting: against a NASA clean-room photograph, lighting closes 25.7 percent of the image distance and the matched gold a further 3.6 percent, while 70.7 percent remains unexplained (geometry and room content are the candidates); on two held-out photographs lighting closes about 31 percent and the matched gold transfers with 89 percent of its gain. Cost: a path-traced inspector frame takes 14.12 s, 255 frames per GPU-hour. Sensor sufficiency: at 22 m the redesigned inspector resolves 0.51 mm per pixel and finds 15 of 17 damage sites. Open: the evaluation exposure, and a single stated sufficiency rule per dimension.
  - **Evidence:** `/data/groups/digital_twin/docs/reports/g1_17_detail_sensitivity_report.md` (detail levels change no damage label and save no render time); `/data/groups/digital_twin/docs/reports/g1_11s_measured_optics_comparison.md` (measured optics proposed as an experiment, v1.1 frozen); `/data/groups/digital_twin/research/studies/lighting_epochs/findings/sim_to_real_gap_analysis.md` (25.7, 3.6 and 70.7 percent of the distance to the photograph; 89 percent transfer); `/data/groups/digital_twin/docs/reports/g1_27_render_cost.md` (14.12 s per inspector frame, 255 frames per GPU-hour)
  - **Missing:** The evaluation exposure decision, the optics inclusion decision, and a one-paragraph sufficiency statement per fidelity dimension for the paper.
  - **Next:** Exposure and final renderer settings by Nov 6; optics decision by Nov 3. Due Nov 06; owner Sarthak Baral, Michal Maciejewski, Arthur Perotti; cards G1-04 G1-11S G1-17 G1-27 G1-23.
- **G1-RQ2 (partial):** RQ2 Benchmark Validity. How can the JWST OpenUSD scene be validated for component completeness, semantic consistency, coordinate-frame correctness, safety-zone correctness, and render realism?
  - **Where it stands:** By an automated release check of nine dimensions that every release must pass before publication, a scene contract fixed before the scene, a label and zone contract, 36 sidecar-complete validation renders per scene, and rebuilds by a second member that reproduce every deterministic file. Completeness, labels, frames and zones are validated; render realism is measured against NASA photographs (RQ1). Open: the image-regression references cover JWST v2 and Roman v4 rather than the current scenes and the production settings, the inner survey zones have no recorded flights, and the current scenes carry their parent builds' acceptance rather than a fresh run.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/acceptance_report.json` (hierarchy 8 of 8, labels, frames 3 of 3, safety zones 5 of 5 checks pass); `/data/shared/assets/digital_twin/label_zone_contract/versions/v2/PUBLICATION.json` (label and zone contract v2 published Oct 26); `/data/groups/digital_twin/docs/findings/g1_19_roman_replay_drill_finding.md` (independent Roman rebuild); `/data/groups/digital_twin/docs/reports/g1_18_render_regression_status.md` (regression check status and its re-lock plan)
  - **Missing:** Regression references re-locked under the production settings and for the final scene; the two recorded encounters near the inner survey zones.
  - **Next:** Re-lock within two days of the settings merge; encounters by Nov 5. Due Nov 06; owner Sarthak Baral, Chenchen Shen; cards G1-06 G1-03 G1-14 G1-18 G1-19.
- **G1-RQ3 (partial):** RQ3 Reproducible Asset Interface. How can the JWST digital twin be packaged, versioned, tested, and published so that Groups 2 and 3 can consume it through stable interfaces without depending on Group 1's unfinished work?
  - **Where it stands:** By publishing each deliverable as immutable versions with one current pointer, a reproduction record naming the commit, entry point, environment and inputs, and a manifest of every file, behind a gate that refuses private paths. The consolidated bundle shows 35 current versions load and 25 reproduce from their records, and JWST and Roman rebuild on a member's grant. The interface works, but neither downstream team consumes the current releases: the Benchmark generator still reads the legacy JWST v1.1 path and the Autonomous team gates on JWST v2 and inspector v2, while JWST v4, Roman v5 and inspector v3 are current. The Roman transfer-ready package is late: its settings were measured against the current releases as a preview on Nov 1 but the package is not built, and the licence clearance is open.
  - **Evidence:** `/data/shared/assets/digital_twin/group1_handoff/versions/20261029` (consolidated bundle with load check, publication records and rebuild drills); `/data/groups/benchmark/source/src/generation/prepare_group1_shared_run.py` (generator pins the legacy flat JWST v1.1 path instead of a versioned release); `/data/groups/autonomous/decisions.md` (Autonomous gates on the pinned JWST v2 composition (Oct 4)); `/data/groups/digital_twin/config/targets/roman/eval_untouched.yaml` (Roman evaluation settings still point at Roman v4 and JWST v2)
  - **Missing:** The final scene release, the Roman transfer-ready package, licence decisions per source, and a consumer note telling each team which pinned version to move to.
  - **Next:** Final release and consumer note Nov 6; Roman package by Nov 6. Due Nov 06; owner Swapnil Daingade, Seema Kavatkar, Arthur Perotti; cards G1-13 G1-25 G1-28 G1-29.

### 3.3 Acceptance Criteria From The Proposal

- **G1-AC-ACCURACY (partial):** Scene accuracy, measured as an RMSE value against references.
  - **Where it stands:** Measured as image distance and silhouette overlap against NASA photographs rather than RMSE: the rendered mirror outline overlaps the photograph at 0.959, and lighting plus gold close 29.3 percent of the release's image distance, leaving 70.7 percent.
  - **Evidence:** `/data/groups/digital_twin/research/studies/lighting_epochs/findings/sim_to_real_gap_analysis.md` (rendered IoU 0.9590; distance shares)
  - **Missing:** A stated pass condition; the proposal's RMSE wording is replaced by these measures, which should be recorded as the criterion.
  - **Next:** Record the accuracy criterion as the photograph distance and overlap in the final release notes. Due Nov 06; owner Michal Maciejewski; cards G1-04.
- **G1-AC-GEOMETRY (met):** All required JWST and inspector components exist as named USD prims.
  - **Where it stands:** The release check's hierarchy dimension passes 8 of 8 checks on the current JWST scene's build.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/acceptance_report.json` (hierarchy 8 of 8)
- **G1-AC-MIRROR (met):** 18 mirror segments remain individually labeled.
  - **Where it stands:** The scene contract requires 18 primary-mirror segments and the hierarchy check enforces it.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/scene_contract_v1.yaml` (component count 18)
- **G1-AC-SUNSHIELD (met):** Five sunshield layers exist as separate labeled components.
  - **Where it stands:** The scene contract requires five sunshield layers and the hierarchy check enforces it.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/scene_contract_v1.yaml` (component count 5)
- **G1-AC-FRAMES (met):** Units, up-axis, origin and the JWST V1/V2/V3 convention are documented.
  - **Where it stands:** coordinate_frames.md ships in every scene version and the frames dimension passes 3 of 3 checks.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/coordinate_frames.md` (frames document)
- **G1-AC-SEMANTICS (met):** Every required component has a semantic class.
  - **Where it stands:** semantic_labels_v1.json ships with the scene and the labels dimension passes.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/semantic_labels_v1.json` (frozen label set)
- **G1-AC-ZONES (met):** Required safety-region primitives (keep-out, approach corridor, standoff target) exist and load.
  - **Where it stands:** The safety-zone dimension passes 5 of 5 checks and the label and zone contract v2 is published; flights near the inner survey zones are tracked under G1-RQ2.
  - **Evidence:** `/data/shared/assets/digital_twin/label_zone_contract/versions/v2/PUBLICATION.json` (zone contract v2)
- **G1-AC-MATERIALS (met):** All MDL files and textures resolve without missing references.
  - **Where it stands:** 107 materials with none lacking a surface source, and 1,600 of 1,600 active meshes bound.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/acceptance_report.json` (materials_resolve dimension)
- **G1-AC-RENDERS (met):** All required fixed-camera path-traced renders complete with metadata.
  - **Where it stands:** 36 sidecar-complete validation renders against a floor of 12, none incomplete.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/validation_renders` (three lighting presets of validation renders)
- **G1-AC-PROVENANCE (partial):** Every source and derived asset has source, license, byte count, sha256 and timestamp.
  - **Where it stands:** Every file is listed with source, bytes, sha256 and retrieval time, but 458 of the 459 rows of the current JWST manifest still carry a pending licence review for the environment lighting sources.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/asset_manifest.csv` (licence column, env_lighting pending); `/data/groups/digital_twin/docs/findings/g1_28_listing_and_licence_checks_finding.md` (listing and licence checks)
  - **Missing:** The solar spectrum provider's terms and the owner's answer on non-commercial use of the star maps.
  - **Next:** Licence decision per source by Nov 4. Due Nov 06; owner Seema Kavatkar; cards G1-28.
- **G1-AC-REUSE (met):** The scene loads from /data/shared/assets/ without private-path dependencies.
  - **Where it stands:** The consumer load check composes all 12 top-level stages with no unresolved reference, and the publication gate refuses private paths.
  - **Evidence:** `/data/groups/digital_twin/docs/handoffs/group1_handoff_20261029.md` (consumer load check)

### 3.4 Published Interface Promised In The Proposal

- **G1-ART-STUB (met):** jwst_digital_twin_stub.usd
  - **Where it stands:** Delivered in weeks 1 to 6 and archived; superseded by the versioned JWST releases.
  - **Evidence:** `/data/groups/digital_twin/archive/m2_weeks_01_06` (weeks 1 to 6 frozen source)
- **G1-ART-SCENE (met):** jwst_inspect_scene_v1.usd
  - **Where it stands:** Published as jwst_inspect_scene, now at v4 (Oct 28), with Roman at v5.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/PUBLICATION.json` (current JWST release); `/data/shared/assets/digital_twin/roman_inspect_scene/versions/v5/PUBLICATION.json` (current Roman release)
- **G1-ART-INSPECTOR (met):** inspector_microsat.usd
  - **Where it stands:** Published as inspector_microsat, now at v3 (Oct 25) with telephoto cameras, strobes, thermal cameras and star trackers.
  - **Evidence:** `/data/shared/assets/digital_twin/inspector_microsat/versions/v3/PUBLICATION.json` (current inspector release)
- **G1-ART-LABELS (met):** semantic_labels_v0.json
  - **Where it stands:** Ships as semantic_labels_v1.json inside each scene version.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/semantic_labels_v1.json` (label set)
- **G1-ART-FRAMES (met):** coordinate_frames.md
  - **Where it stands:** Ships inside each scene version.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/coordinate_frames.md` (frames document)
- **G1-ART-MANIFEST (partial):** asset_manifest.csv
  - **Where it stands:** Ships inside each scene version; its licence column waits on the licence decisions (G1-AC-PROVENANCE).
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/asset_manifest.csv` (manifest)
  - **Missing:** Licence decision per source.
  - **Next:** Republish with the decided licences in the final release. Due Nov 06; owner Seema Kavatkar; cards G1-28.
- **G1-ART-RENDERS (met):** validation_renders/
  - **Where it stands:** Ships inside each scene version under three lighting presets.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/validation_renders` (validation renders)
- **G1-ART-FINAL (not started):** A frozen final scene release the benchmark builds its final data and evaluations on.
  - **Where it stands:** Not started; the mission scene the other teams fly still composes JWST v2, Roman v4 and inspector v2.
  - **Evidence:** `/data/shared/assets/digital_twin/mission_scene/versions/v3` (mission scene on retired versions)
  - **Missing:** The assembled scene on the current releases, its release check, references and validation set.
  - **Next:** Assemble by Nov 3, check and render by Nov 5, freeze Nov 6. Due Nov 06; owner Arthur Perotti, Swapnil Daingade, Sarthak Baral; cards G1-13.

### 3.5 Sponsor Slide Success Criteria

- **G1-SC-SCENE (met):** The scene can be loaded, rendered, labeled, and reused.
  - **Where it stands:** Holds for the current releases (load, render, label and manifest dimensions pass; 35 versions load from shared paths); the final frozen scene is tracked as G1-ART-FINAL.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/acceptance_report.json` (acceptance dimensions)
- **G1-SC-DELIVERABLE (met):** Target, inspector, sensors, labels, materials, lighting variants, and safety zones.
  - **Where it stands:** All seven are published: JWST and Roman targets, inspector v3 with its sensors, labels, the v1.1 material library, three lighting presets and the safety zones.
  - **Evidence:** `/data/shared/assets/digital_twin/inspector_microsat/versions/v3/engineering_v3.json` (inspector sensors); `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/material_library_v1.json` (material library)

### 3.6 Ethics Review

- **G1-ETH-S1 (met):** Released updated JWST and Roman simulation assets.
  - **Where it stands:** JWST v4 and Roman v5 are current.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/PUBLICATION.json` (JWST v4)
- **G1-ETH-S2 (partial):** Corrected damage-rendering artifacts and validated label consistency.
  - **Where it stands:** Label consistency holds, but the film patch around each perforation and tear still shades differently from undamaged film; the detection rule discounts it, the scenes are not rebuilt.
  - **Evidence:** `/data/groups/digital_twin/docs/findings/g1_24_core_fault_pack_v2_finding.md` (patch shading named as a scene defect)
  - **Missing:** Rebuild the damaged scenes or record the limitation.
  - **Next:** Decision by Nov 3; fault pack freeze Nov 6. Due Nov 06; owner Arthur Perotti, Chenchen Shen; cards G1-12S G1-24.
- **G1-ETH-S3 (met):** Clarified that the observatory demonstration is a trajectory replay, not autonomous navigation.
  - **Where it stands:** Stated as a use limit in the fidelity notice.
  - **Evidence:** `/data/groups/digital_twin/docs/handoffs/notices/g1_21_fidelity_and_use_limits_notice.md` (use limits, the observatory is a replay)
- **G1-ETH-S4 (met):** Documented simulation assumptions and physical limitations.
  - **Where it stands:** The fidelity notice separates real data from assumptions; of the mission contract's 42 numbers, 5 come from real references, 23 are engineering assumptions, 3 are drawn from stated ranges and 11 are configuration choices.
  - **Evidence:** `/data/groups/digital_twin/docs/handoffs/notices/g1_21_fidelity_and_use_limits_notice.md` (what rests on real data and what is assumed)
- **G1-ETH-C1 (partial):** Visual realism versus physical accuracy.
  - **Where it stands:** Realism is measured against NASA photographs (70.7 percent of the image distance unexplained) and the notice states which properties are measured and which assumed; the final release notes must repeat it for the frozen scene.
  - **Evidence:** `/data/groups/digital_twin/research/studies/lighting_epochs/findings/sim_to_real_gap_analysis.md` (residual distance to the photograph)
  - **Missing:** The statement carried in the final release notes.
  - **Next:** Final release notes Nov 6. Due Nov 06; owner Arthur Perotti; cards G1-04 G1-21.
- **G1-ETH-C2 (delayed, 4 days late):** Incomplete image-regression validation; complete regression tests for current JWST and Roman scenes.
  - **Where it stands:** The regression references cover JWST v2 and Roman v4 under the old noise-filter setting; their re-lock for the production settings was due Oct 29 and has not happened.
  - **Evidence:** `/data/groups/digital_twin/docs/reports/g1_18_render_regression_status.md` (regression status)
  - **Missing:** References for JWST v4, Roman v5 and the final scene under the production settings.
  - **Next:** Re-lock within two days of the settings merge; final scene references with the release. Due Oct 29; owner Sarthak Baral; cards G1-18.
- **G1-ETH-C3 (partial):** Unexplained lighting differences affecting rendered imagery.
  - **Where it stands:** The firefly-filter loss and the floodlight darkening are explained; the evaluation exposure is open (the dark views are unlit, not underexposed); Roman's between-job render differences and the 5 cm depth difference in the Roman v5 rebuild are unexplained.
  - **Evidence:** `/data/groups/digital_twin/docs/handoffs/notices/g1_21_fidelity_and_use_limits_notice.md` (unresolved and explained rendering effects); `/data/groups/digital_twin/docs/handoffs/group1_handoff_20261029.md` (Roman v5 rebuild depth difference)
  - **Missing:** The exposure decision and an explanation or bound for the two Roman differences.
  - **Next:** Exposure by Nov 3, merged by Nov 6. Due Nov 06; owner Sarthak Baral, Michal Maciejewski; cards G1-27 G1-19.
- **G1-ETH-C4 (in progress):** Risk of downstream teams treating approximate simulation assets as validated physical models.
  - **Where it stands:** The fidelity notice travels inside the handoff bundle; no existing notice or guide links it yet and the mission contract is not refrozen.
  - **Evidence:** `/data/shared/assets/digital_twin/group1_handoff/versions/20261029` (bundle carries the notice)
  - **Missing:** Links from every notice and guide; contract refrozen with the final scene.
  - **Next:** Links by Nov 2; refreeze Nov 6. Due Nov 02; owner Seema Kavatkar, Arthur Perotti; cards G1-21 G1-16.
- **G1-ETH-R2 (partial):** Document fidelity limits and unresolved rendering effects.
  - **Where it stands:** Documented in the Oct 22 notice, but the notice names the releases current then (JWST v2, Roman v4, inspector v2), not today's.
  - **Evidence:** `/data/groups/digital_twin/docs/handoffs/notices/g1_21_fidelity_and_use_limits_notice.md` (releases covered)
  - **Missing:** The notice revised for the current and final releases.
  - **Next:** Revise with the final release Nov 6. Due Nov 06; owner Arthur Perotti; cards G1-21.
- **G1-ETH-R3 (met):** Communicate validated versus assumed physical properties.
  - **Where it stands:** The notice lists what rests on real data and what is assumed, number by number.
  - **Evidence:** `/data/groups/digital_twin/docs/handoffs/notices/g1_21_fidelity_and_use_limits_notice.md` (real data and assumptions)
- **G1-ETH-R4 (met):** Clearly distinguish simulation results from real spacecraft performance.
  - **Where it stands:** Stated as a use limit (simulation only, no flight, hardware or capture claim) and repeated in the executive brief.
  - **Evidence:** `/data/groups/digital_twin/docs/handoffs/notices/g1_21_fidelity_and_use_limits_notice.md` (use limits)

### 3.7 Dated Steps Past Due

- **G1-DL-TRANSFER (delayed, 10 days late):** Held-out Roman transfer-ready version to the other teams, due Oct 23.
  - **Where it stands:** The Oct 13 evaluation settings still point at retired scenes; on Nov 1 their move to JWST v4, Roman v5 and inspector v3 was measured as an unsealed preview (17 identity values change, no physical value), and the package waits on a frozen contract naming the current releases, a Roman zone decision and a source of Roman damage.
  - **Evidence:** `/data/groups/digital_twin/config/targets/roman/eval_untouched.yaml` (evaluation settings pin Roman v4 and JWST v2); `/data/groups/digital_twin/agent_logs/2026-11-01T212342-0800__sdaingade__claude-code__g1-25-transfer-ready-package.md` (Nov 1 preview of the move to the current releases)
  - **Next:** Publish from the evaluation settings and the current Roman release by Nov 6, or reset the date with the delivery owner. Due Oct 23; owner Swapnil Daingade; cards G1-25.
- **G1-DL-EVIDENCE (delayed, 10 days late):** Figure and claim design to the paper lead, due Oct 23.
  - **Where it stands:** No work on it since the claims registry of Sep 30.
  - **Next:** To David W. Trott by Nov 6. Due Oct 23; owner Seema Kavatkar; cards G1-30.
- **G1-DL-EPOCH (delayed, 10 days late):** Roman flight stage revision using the commissioning model's flight solution, due Oct 23.
  - **Where it stands:** Flight stages were republished Oct 26 on the detail-map-corrected scenes; the Roman revision is not done.
  - **Evidence:** `/data/shared/assets/digital_twin/flight_stages/versions/v6/PUBLICATION.json` (flight stages v6)
  - **Next:** Publish or reset the date by Nov 6. Due Oct 23; owner Michal Maciejewski; cards G1-10S.
- **G1-DL-ZONES (delayed, 5 days late):** Two recorded inspector encounters near the inner survey zones, due Oct 28.
  - **Where it stands:** No work on the encounters for three weeks.
  - **Next:** Record both on the new inspector by Nov 5. Due Oct 28; owner Chenchen Shen; cards G1-03.

## 4. Synthetic Data And Perception Benchmark

### 4.1 Problem Statement And Subproblems

- **G2-PS (partial):** How a reproducible synthetic data generation pipeline can be designed to produce standardized perception datasets that support consistent benchmarking and downstream evaluation of autonomous spacecraft inspection systems, using the JWST digital twin, with labeled multimodal datasets under controlled domain randomization, metadata, documentation and perception baselines.
  - **Where it stands:** The pipeline exists and has produced two 10,000-frame path-traced datasets on the Digital Twin scenes, segmentation baselines that clear the 0.60 floor, and early renderer-gap measurements. It is not yet a benchmark: production generation runs with lighting and material randomization off, results are on a frame-level split within one run, no anomaly detection metric exists, the 100,000-frame and full-scale datasets have not been produced, RGB does not regenerate byte for byte, and nothing is published as a shared asset.
  - **Evidence:** `/data/shared/datasets/benchmark_scene_v2_10k_candidate_20261014` (10,000 frames on scene v2); `/data/groups/benchmark/records/g2_v2_coverage_report_14891/randomization_check.json` (no randomized lights or materials in production frames)
  - **Missing:** Randomized production data, frozen family-held-out splits, anomaly metrics, the v1.0 dataset, a data card and quality report, asset publication.
  - **Next:** v1.0 dataset by Nov 6; data card and release by Dec 10. Due Nov 06; owner Arturo M. Gamboa, Crystal Huang; cards G2-08 G2-14.
- **G2-SP1 (delayed, 31 days late):** Synthetic Dataset Generation. To what extent can controlled domain randomization generate diverse, labeled multimodal datasets that represent realistic spacecraft inspection scenarios?
  - **Where it stands:** Labeled datasets exist (v1 MVP 9,973 frames, 92.6 GB; v2 candidate 10,000 frames, 94.8 GB), but the generator sets material and light randomization off, so the diversity half of the question is untested; the randomization card was due Oct 2.
  - **Evidence:** `/data/shared/datasets/benchmark_scene_v1_mvp_20261003/verification.json` (9,973 frames, split 7,038/1,455/1,480); `/data/groups/benchmark/source/src/generation/prepare_group1_shared_run.py` (materials and lights randomization disabled)
  - **Missing:** Randomized lighting, materials and specularity in production; anomaly and temporal episodes at scale.
  - **Next:** Turn randomization on with a coverage report (G2-05); v1.0 at full scale (G2-08, Nov 6). Due Oct 02; owner Arturo M. Gamboa; cards G2-05 G2-07 G2-08.
- **G2-SP2 (delayed, 38 days late):** Perception Benchmarking. What baseline perception tasks and evaluation metrics are required to establish a standardized benchmark?
  - **Where it stands:** Segmentation is defined and scored (core mIoU with a frame bootstrap, validation-only checkpoint selection); the benchmark protocol with units, denominators, power calculation and the final run matrix was due Sep 25 and is missing, as are anomaly and calibration metrics.
  - **Evidence:** `/data/groups/benchmark/source/releases/scene_v1_mvp/scoring.json` (frozen scoring profile)
  - **Missing:** The G2-26 protocol and run matrix; anomaly and calibration metrics.
  - **Next:** G2-26 protocol; G2-10 anomaly suite by Nov 20. Due Sep 25; owner Yi-wei Liu, Yaimara Gonzalez Pineiro; cards G2-26 G2-10.
- **G2-SP3 (in progress):** Robustness Evaluation. How does variation in environmental and sensor conditions (lighting, material properties, sensor noise, viewing geometry) affect perception model performance?
  - **Where it stands:** Early effects measured, not controlled sweeps. Frozen scene v1.1 models fall from 0.379 to 0.189 core mIoU on scene v2 renders at identical poses, a drop of 0.19 [0.17, 0.21]; models trained on the fast real-time renderer lose 0.03 to 0.14 on path-traced frames; rear-low views with 12 to 18 training frames collapse for every class.
  - **Evidence:** `/data/groups/benchmark/records/d1_cross_version_eval_11567` (cross-version drop); `/data/groups/benchmark/records/g2_v2_paired_tiers_pt_18795` (real-time to path-traced drop)
  - **Missing:** Controlled sweeps of lighting, material, sensor noise and geometry.
  - **Next:** Robustness and ablation matrix (G2-12) by Nov 27. Due Nov 27; owner Yi-wei Liu; cards G2-12 G2-24.
- **G2-SP4 (partial):** Reproducibility. To what extent can the synthetic benchmark be consistently regenerated and reused?
  - **Where it stands:** Two independent 1,000-frame pilots reproduce segmentation, depth and class tables byte for byte on 1,000 of 1,000 frames, but RGB matches on 0 of 1,000 in both renderers, and no clean-clone drill has run.
  - **Evidence:** `/data/groups/benchmark/source/docs/b1_pilot_evidence.md` (pilot reproduction results); `/data/groups/benchmark/source/docs/rgb_reproducibility_findings.md` (RGB not byte-identical)
  - **Missing:** A recorded decision on the RGB criterion, a clean-clone regeneration by another member, asset publication.
  - **Next:** Evidence packaging and reproduction audit (G2-28) by Dec 9. Due Dec 09; owner Crystal Huang; cards G2-28 G2-14.

### 4.2 Research Questions

- **G2-RQ1 (partial):** How can a reproducible pipeline in NVIDIA Omniverse Replicator generate standardized multimodal datasets from the JWST benchmark scene?
  - **Where it stands:** Through the canonical generation factory with a Slurm launcher, a launch-rejection test and checkpoint resume; the production frames carry RGB, depth and semantic labels but not instance segmentation, inspector state, anomaly masks, task labels or episode seeds, and the renderer wedges after 89 to 918 frames per process.
  - **Evidence:** `/data/groups/benchmark/source/docs/a2_launch_rejection.md` (launch rejection test); `/data/shared/datasets/benchmark_scene_v2_10k_candidate_20261014/dataset/frame_0000.json` (per-frame record without the missing outputs)
  - **Missing:** The missing output channels and a stable long-running renderer.
  - **Next:** v1.0 at full scale (G2-08). Due Nov 06; owner Arturo M. Gamboa; cards G2-02 G2-08.
- **G2-RQ2 (partial):** What data schema, metadata fields and annotation formats are required to ensure consistent and reproducible dataset generation?
  - **Where it stands:** Schema v2, a measurement register, a field privilege register and an observation contract are defined and were handed to the Autonomous team; annotation formats for anomaly and episode data are not yet in the production sets.
  - **Evidence:** `/data/groups/benchmark/source/interface/measurement_register_v2.json` (measurement register); `/data/groups/benchmark/records/g2_16_review_001` (sealed measurement handoff)
  - **Missing:** Anomaly and episode annotations in produced data.
  - **Next:** Carried in v1.0 (G2-08). Due Nov 06; owner Crystal Huang, Chi Chun Siu; cards G2-01 G2-16 G2-18.
- **G2-RQ3 (partial):** How effectively do fixed seeds, metadata manifests and a data card support regeneration and auditability by other project teams?
  - **Where it stands:** Seed 50 with frame-indexed reseeding and per-file manifests; the Autonomous team loads the segmentation package and gets a pixel-identical mask. No final data card exists and no other member has regenerated the data from a clean clone.
  - **Evidence:** `/data/groups/benchmark/records/g2_e2_walkthrough_20261022` (pixel-identical consumer load)
  - **Missing:** Final data card, clean-clone regeneration by another member, durable storage of the flight-capture record.
  - **Next:** Data card and reproduction audit by Dec 4. Due Dec 04; owner Crystal Huang; cards G2-14 G2-28.
- **G2-RQ4 (in progress):** What measurable change in perception performance occurs when matched scenes are evaluated under rasterized versus RTX path-traced rendering, with scene structure and seed held constant?
  - **Where it stands:** Measured for segmentation only, in development. Rasterized-trained models with one seed drop on path-traced frames (0.515 to 0.403 for the smaller model, 0.751 to 0.450 for the pretrained one); on the Autonomous team's flight captures the direction reverses. No change in detection F1 or depth error has been measured, and nothing is on frozen models or a held-out split.
  - **Evidence:** `/data/groups/benchmark/records/g2_raster_arm_r2p_23626_23617` (rasterized arm results); `/data/groups/benchmark/records/g2_r2p_optionB_raster_24878_24881/eval/raster_em_vs_pt/report.md` (flight-capture comparison)
  - **Missing:** Three seeds per arm, frozen models, the hidden split, the F1 and depth deltas.
  - **Next:** Final paired perception results (G2-24) by Nov 20. Due Nov 20; owner Yi-wei Liu; cards G2-24.
- **G2-RQ5 (not started):** Which scene factors, particularly material specularity and sun-angle lighting (including extreme glints), contribute most to the observed R2P gap?
  - **Where it stands:** Only per-class localization exists: losses sit in structure, bus and blankets while the gold mirror holds under path tracing; no specularity or sun-angle sweep has run.
  - **Evidence:** `/data/groups/benchmark/records/g2_v2_paired_tiers_pt_18795` (per-class losses)
  - **Missing:** Specularity and sun-angle sweeps.
  - **Next:** Attribution in G2-24 (Nov 20) and G2-12 (Nov 27). Due Nov 20; owner Yi-wei Liu; cards G2-24 G2-12.
- **G2-RQ6 (not started):** To what extent does controlled domain randomization across lighting, viewpoint, material specularity and sensor effects improve segmentation, depth estimation and anomaly detection performance?
  - **Where it stands:** Not tested; no randomized-versus-fixed training comparison exists because production randomization is off, and the randomization card is 31 days past its date.
  - **Evidence:** `/data/groups/benchmark/source/src/generation/prepare_group1_shared_run.py` (randomization disabled)
  - **Missing:** Randomized data and the comparison.
  - **Next:** G2-05 then G2-12 by Nov 27. Due Nov 27; owner Arturo M. Gamboa, Yi-wei Liu; cards G2-05 G2-12.
- **G2-RQ7 (partial):** Under a fixed compute budget, does randomization diversity improve robustness more than simply generating a larger volume of images?
  - **Where it stands:** The volume half is measured and flat: core mIoU 0.816 at 7,038 frames, 0.837 at 3,519 and 0.802 at 1,763. The diversity half is untested.
  - **Evidence:** `/data/groups/benchmark/records/g2_v2_required_15195` (data-size curve)
  - **Missing:** The diversity arm.
  - **Next:** G2-12 and G2-22 by Nov 27. Due Nov 27; owner Yi-wei Liu, Chloe Seo; cards G2-12 G2-22.

### 4.3 Hypotheses

- **G2-H1 (partial):** Models trained on fast, simplified renders will not perform optimally when tested on physically realistic renders.
  - **Where it stands:** Early support on the matched test split (drops of 0.11 and 0.30 core mIoU for one seed) but not on the Autonomous team's flights, where path-traced frames score higher; not registered.
  - **Evidence:** `/data/groups/benchmark/records/g2_raster_arm_r2p_23626_23617` (rasterized arm drop)
  - **Missing:** A registered test on frozen models and a held-out split.
  - **Next:** G2-24 by Nov 20. Due Nov 20; owner Yi-wei Liu; cards G2-24.
- **G2-H2 (partial):** The drop is driven mainly by highly reflective surfaces (gold mirrors, thermal blankets) and extreme lighting angles.
  - **Where it stands:** The evidence so far partly cuts against it: the gold mirror holds under path tracing and the losses are in structure, bus and blankets; sun angle is untested.
  - **Evidence:** `/data/groups/benchmark/records/g2_v2_paired_tiers_pt_18795` (per-class results)
  - **Next:** Sun-angle and specularity attribution (G2-24, G2-12). Due Nov 27; owner Yi-wei Liu; cards G2-24 G2-12.
- **G2-H3 (partial):** Wider variety of visual conditions influences robustness more than more images of the same kind.
  - **Where it stands:** More images of the same kind did not help (flat data-size curve); variety is untested.
  - **Evidence:** `/data/groups/benchmark/records/g2_v2_required_15195` (data-size curve)
  - **Next:** Diversity arm in G2-12. Due Nov 27; owner Yi-wei Liu; cards G2-12.
- **G2-H4 (not started):** A reproducible synthetic benchmark with standardized datasets and metadata improves the consistency and repeatability of perception evaluation.
  - **Where it stands:** No comparative test exists; scene state regenerates byte for byte, RGB does not.
  - **Evidence:** `/data/groups/benchmark/source/docs/rgb_reproducibility_findings.md` (RGB non-determinism)
  - **Next:** Reproduction audit (G2-28). Due Dec 09; owner Crystal Huang; cards G2-28.

### 4.4 Promised Metrics And Modes

- **G2-M-SEG (met):** Part-aware segmentation mIoU and per-class IoU.
  - **Where it stands:** Reported for two model tiers over three seeds on scene v2; the pretrained tier reaches 0.816 mean core mIoU (sd 0.022), the from-scratch tier 0.622 (sd 0.019).
  - **Evidence:** `/data/groups/benchmark/source/releases/scene_v2_deeplab/release.json` (pretrained tier results); `/data/groups/benchmark/records/g2_v2_unet_recipe_17717` (from-scratch tier results)
- **G2-M-ANOMALY (not started):** Anomaly detection precision, recall, F1 and average precision.
  - **Where it stands:** No value exists; the current detector puts its peak inside the damage mask on 0 of 41 observable pairs, and each damage family has one physical realization against the three required.
  - **Evidence:** `/data/groups/benchmark/records/patch_memory_v3_twins_v1_26293/manifest.json` (0 of 41 observable pairs); `/data/groups/benchmark/records/taxonomy_v3_reconciliation_v1_26277` (classes blocked by realizations)
  - **Missing:** A detector that localizes damage and enough realizations per family.
  - **Next:** Anomaly suite (G2-10) by Nov 20. Due Nov 20; owner Yaimara Gonzalez Pineiro; cards G2-10 G2-19.
- **G2-M-DEPTH (missing):** Depth and distance estimation mean absolute error.
  - **Where it stands:** Only sensor-fixture depth checks exist; no task card schedules a learned depth model.
  - **Evidence:** `/data/groups/benchmark/source/docs/g2_03_sensor_validation.md` (sensor depth checks)
  - **Missing:** A depth model and its error, or a recorded scope decision dropping it.
  - **Next:** Decide in G2-26 whether depth error stays in the benchmark. Due Nov 06; owner Yi-wei Liu; cards G2-26.
- **G2-M-R2P (in progress):** Renderer transfer gap (change in mIoU, F1 and depth error).
  - **Where it stands:** See G2-RQ4; segmentation only so far.
  - **Evidence:** `/data/groups/benchmark/records/g2_raster_arm_r2p_23626_23617` (rasterized arm)
  - **Next:** G2-24 by Nov 20. Due Nov 20; owner Yi-wei Liu; cards G2-24.
- **G2-M-THROUGHPUT (partial):** Pipeline throughput in frames generated per GPU-hour.
  - **Where it stands:** 11.2 to 12.2 s per paired 1080p frame and 661 frames per hour checkpoint rate are measured but not normalized per GPU-hour; the fidelity budget due Oct 16 is not found.
  - **Evidence:** `/data/groups/benchmark/source/evidence/group1_v2_10k_20261006/README.md` (checkpoint rate)
  - **Next:** Measured training campaign (G2-22) by Nov 13. Due Nov 13; owner Chloe Seo; cards G2-22.
- **G2-M-STORAGE (partial):** Storage footprint in GB against workstation data budgets.
  - **Where it stands:** 92.6 GB for 9,973 frames (v1 MVP) and 94.8 GB for 10,000 frames (v2) are measured; the v1.0 floor of 200 GB is not reached.
  - **Evidence:** `/data/shared/datasets/benchmark_scene_v1_mvp_20261003/verification.json` (bytes and frames)
  - **Next:** v1.0 (G2-08) by Nov 6. Due Nov 06; owner Arturo M. Gamboa; cards G2-08.
- **G2-MODE-STANDALONE (partial):** Standalone benchmark on an internally maintained stub scene, the minimum guaranteed deliverable.
  - **Where it stands:** A 1,000-frame stub dataset with randomized lighting and materials exists but has no reported baseline and is below the 10,000-frame bar; effectively replaced by the Digital Twin scenes.
  - **Evidence:** `/data/shared/datasets/jwst_synth_v0.1/coverage_report.json` (stub dataset coverage)
  - **Missing:** A baseline on the stub or a recorded decision retiring the standalone mode.
  - **Next:** Record the decision in G2-26. Due Nov 06; owner Arturo M. Gamboa; cards G2-04.
- **G2-MODE-INTEGRATED (in progress):** Integrated benchmark on the Digital Twin's high-fidelity scene behind the same interface contract.
  - **Where it stands:** Datasets use Digital Twin scenes v1.1 and v2; the generator still reads the legacy v1.1 path while JWST v4, inspector v3 and the damaged scenes v3 are current.
  - **Evidence:** `/data/groups/benchmark/source/src/generation/prepare_group1_shared_run.py` (legacy scene path)
  - **Missing:** Generation on the current releases, then on the frozen final scene.
  - **Next:** v1.0 on current assets (G2-08). Due Nov 06; owner Arturo M. Gamboa; cards G2-08.

### 4.5 Sponsor Slide Criteria And Promised Interface

- **G2-SC-SAMPLE (partial):** A documented sample dataset can be regenerated with fixed seeds.
  - **Where it stands:** Scene state, segmentation and depth regenerate under seed 50; RGB does not, and no small documented sample with a regeneration command and drill exists.
  - **Evidence:** `/data/groups/benchmark/source/docs/b1_pilot_evidence.md` (pilot regeneration)
  - **Missing:** The documented sample and its regeneration drill.
  - **Next:** Sample release with the data card (G2-14). Due Dec 10; owner Crystal Huang; cards G2-14 G2-28.
- **G2-SC-DELIVERABLE (partial):** Small regenerated sample, schema, data card, labels, and fixed episode seeds.
  - **Where it stands:** Schema v2, development data cards, semantic labels and frame seeds exist; episode seeds, anomaly labels and the small regenerated sample do not.
  - **Evidence:** `/data/groups/benchmark/source/releases/scene_v1_mvp/data_card.md` (development data card)
  - **Missing:** Sample, episode seeds, anomaly labels, final data card.
  - **Next:** G2-14 release. Due Dec 10; owner Crystal Huang; cards G2-14.
- **G2-AC-BYTES (delayed, 40 days late):** Regeneration from a clean clone reproduces the sample byte for byte under the same seeds.
  - **Where it stands:** RGB matches on 0 of 1,000 frames; the exact-byte gate of the pipeline card was due Sep 23 and no criterion change is recorded.
  - **Evidence:** `/data/groups/benchmark/source/docs/b1_pilot_evidence.md` (0 of 1,000 RGB frames identical)
  - **Missing:** Either a deterministic RGB path or a recorded criterion change, then a clean-clone drill.
  - **Next:** Decision and drill (G2-28). Due Sep 23; owner Arturo M. Gamboa, Crystal Huang; cards G2-02 G2-28.
- **G2-AC-PUBLISHED (not started):** The dataset, schema and data card are published.
  - **Where it stands:** Datasets are copies under the shared datasets folder, not asset publications; the shared asset folder holds only an access readme.
  - **Evidence:** `/data/shared/assets/benchmark/cosmos3_access_readme` (only benchmark asset)
  - **Missing:** Publication through the asset gate, without private paths in frame records.
  - **Next:** Release (G2-14). Due Dec 10; owner Crystal Huang; cards G2-14.
- **G2-ART-SCHEMA (met):** synthetic_schema_v0.json
  - **Where it stands:** Superseded by synthetic_schema_v2.json in the interface folder.
  - **Evidence:** `/data/groups/benchmark/source/interface/synthetic_schema_v0.json` (original schema)
- **G2-ART-GENERATOR (partial):** replicator_generate.py
  - **Where it stands:** Retired to the legacy folder; the generation factory is the canonical entry point and must be named as such in the release.
  - **Evidence:** `/data/groups/benchmark/source/src/generation/legacy/replicator_generate.py` (legacy generator)
  - **Next:** Name the canonical entry point in the release notes. Due Dec 10; owner Arturo M. Gamboa, Crystal Huang; cards G2-02 G2-14.
- **G2-ART-SAMPLE (not started):** sample_dataset_fixed_seed/
  - **Where it stands:** Not produced.
  - **Next:** Release (G2-14). Due Dec 10; owner Crystal Huang; cards G2-14.
- **G2-ART-CARD (partial):** data_card.md
  - **Where it stands:** A historical card and development cards exist; no final card or data-quality report.
  - **Evidence:** `/data/groups/benchmark/source/interface/data_card.md` (historical card)
  - **Next:** Final card and quality report (G2-14). Due Dec 04; owner Crystal Huang; cards G2-14.
- **G2-ART-REPORT (partial):** perception_baseline_report.md
  - **Where it stands:** Per-run reports exist; no consolidated published report.
  - **Evidence:** `/data/groups/benchmark/records/g2_v2_retrain_12556_12955/seeds/seed_1/perception_baseline_report.md` (per-run report)
  - **Next:** Consolidated report with the release. Due Dec 04; owner Crystal Huang, Yi-wei Liu; cards G2-14 G2-24.

### 4.6 Dated Steps Past Due

- **G2-DL-RANDOMIZATION (delayed, 31 days late):** Domain randomization as physical parameters with coverage and held-out range maps, due Oct 2.
  - **Where it stands:** Randomization is off in production generation.
  - **Next:** Turn lighting and material randomization on with a coverage report before the v1.0 generation of Nov 6. Due Oct 02; owner Arturo M. Gamboa; cards G2-05.
- **G2-DL-PROTOCOL (delayed, 38 days late):** Benchmark specification, metrics and statistics protocol, due Sep 25, with the final run matrix due Oct 23.
  - **Where it stands:** Protocol, power calculation and run matrix missing.
  - **Next:** Write the protocol and power calculation and freeze the run matrix before the final perception runs of Nov 20. Due Sep 25; owner Yi-wei Liu; cards G2-26.
- **G2-DL-SPLITS (delayed, 38 days late):** Leakage-resistant family splits and dataset lineage, due Sep 25.
  - **Where it stands:** Registry merged Sep 26, policy still proposed, results still on frame-level splits.
  - **Next:** Adopt the family-held-out policy and freeze the hidden evaluation split before v1.0. Due Sep 25; owner Crystal Huang; cards G2-17.
- **G2-DL-TAXONOMY (delayed, 31 days late):** Damage taxonomy, severity and observability owner reconciliation, due Oct 2.
  - **Where it stands:** Reconciliation request unmerged; mandatory classes blocked at one realization per family.
  - **Next:** Merge the owner reconciliation and request at least three realizations per damage family from the Digital Twin team. Due Oct 02; owner Yaimara Gonzalez Pineiro; cards G2-19.
- **G2-DL-DATASET02 (delayed, 10 days late):** Dataset v0.2 on scene v2 at the planned scale, due Oct 23.
  - **Where it stands:** 10,000 frames delivered against a 100,000 target, without event labels or an anomaly audit.
  - **Next:** Fold the missing scale, event labels and anomaly audit into v1.0 (G2-08) or record a scale change. Due Oct 23; owner Arturo M. Gamboa; cards G2-07.
- **G2-DL-INTERIM (delayed, 17 days late):** Interim handoffs due Oct 9 to Oct 16 (diagnosis adapter, alert semantics, fidelity budget, interface tests, mission-report schema).
  - **Where it stands:** Not found, or held on unmerged requests.
  - **Next:** Merge the held requests and deliver the missing handoffs with the Nov 13 learned-model cards. Due Oct 16; owner Yaimara Gonzalez Pineiro, Yi-wei Liu, Chloe Seo, Chi Chun Siu; cards G2-20 G2-21 G2-22 G2-23 G2-27.

## 5. Autonomous Inspection Policy And R2P Evaluation

### 5.1 Main Research Question And Hypothesis

- **G3-RQ1 (partial):** To what extent do autonomous spacecraft inspection policies trained in rasterized simulation maintain reliability, measured by coverage, standoff error, safety-constraint compliance, relative velocity, and abort behavior, when evaluated under path-traced rendering, and which factors most strongly drive any observed degradation?
  - **Where it stands:** One closed-loop measurement exists, on 19 starts with a frozen PPO policy and a detector trained on fast-renderer frames: every mission returned home in every arm, coverage did not differ (fast minus path-traced +0.001 [0.000, 0.003]), but the closest approach was smaller under path tracing (+0.086 m [0.043, 0.127]) and the worst navigation error larger. The detector's randomization drove the perception gap (+0.323 without it, +0.012 with it). It is below the protocol's 100 episodes per condition, its policy does not consume images, and its path-traced arm was flown off the workstation.
  - **Evidence:** `/data/groups/autonomous/runs/r2p-study-20261031/analysis/stats.txt` (paired fast versus path-traced outcomes, n=19); `/data/groups/autonomous/source/src/camera_nav/configs/study/PREREGISTRATION.md` (pre-registered metrics)
  - **Missing:** The full evaluation at 100 held-out episodes per policy and condition with an image-consuming learned policy, run on the workstation.
  - **Next:** Full R2P evaluation (G3-12) Nov 16 to 27. Due Nov 27; owner Justin Wei; cards G3-12 G3-09.
- **G3-H1 (partial):** Policies trained under rasterized rendering will show a measurable degradation in at least one safety-relevant or coverage metric under path-traced rendering (H1); otherwise metrics are statistically indistinguishable for matched seeds (H0).
  - **Where it stands:** The 19-start study shows a non-zero safety-relevant gap in minimum clearance while success and coverage are indistinguishable; the registered harness's null control shows exactly zero gap by design. No registered test at the protocol's sample size exists.
  - **Evidence:** `/data/groups/autonomous/runs/r2p-study-20261031/analysis/stats.txt` (clearance interval excludes zero); `/data/groups/autonomous/runs/g3-09_r01_a43d878/README.md` (null control)
  - **Next:** G3-12 at the floor. Due Nov 27; owner Justin Wei; cards G3-12.
- **G3-STATS (delayed, 10 days late):** Per-seed paired differences, median and interquartile mean with bootstrap confidence intervals, Wilcoxon signed-rank at alpha 0.05, metrics declared before evaluation.
  - **Where it stands:** Paired differences and bootstrap intervals are in use and metrics were pre-declared for the camera study; the median and interquartile-mean summaries and the Wilcoxon test are not implemented, and the evaluation registry that freezes the matrix was due Oct 23 and is still a draft.
  - **Evidence:** `/data/groups/autonomous/runs/g3-09_r01_a43d878/README.md` (bootstrap intervals in the harness)
  - **Missing:** Wilcoxon and interquartile-mean summaries; the frozen registry; a statistics verifier (the named one is inactive).
  - **Next:** Freeze the registry and name a new verifier. Due Oct 23; owner Justin Wei; cards G3-09.

### 5.2 Research Questions

- **G3-RQ2 (delayed, 38 days late):** How can the JWST inspection task be formulated as a measurable policy environment with explicit observations, actions, rewards, standoff constraints, keep-out zones, and abort conditions?
  - **Where it stands:** As an Isaac Lab environment with 18 observations, 6 actions and reward terms, with corridor, keep-out, standoff and abort enforced in the gate; the frozen mission contract that defines it was due Sep 25 and is not frozen.
  - **Evidence:** `/data/groups/autonomous/source/src/jwst_code/interface/isaac/isaac_physx_bridge.py` (inspection environment); `/data/groups/autonomous/source/src/r2p_harness/docs/g3_08_r2p_paired_harness.md` (harness waits for the frozen contract)
  - **Missing:** The frozen mission contract.
  - **Next:** Freeze the contract (G3-16). Due Sep 25; owner Haibin Zhang, Christian Coffrant; cards G3-16 G3-01.
- **G3-RQ3 (met):** What scripted controller establishes safe reference behavior under rasterized rendering?
  - **Where it stands:** The scripted controller passes the 100-flight gate on the team's pinned JWST v2 composition (80 of 80 nominal flights at coverage 0.95 or more, standoff error mean 0.0508 m against a 1.370 m limit, closest approach 26.91 m, 20 of 20 aborts, zero violations), re-flown byte-identical on Oct 21. It reads true state, and with the Digital Twin's valve thruster model its coverage falls to 0.114.
  - **Evidence:** `/data/groups/autonomous/runs/g3-02_gate95_main_9f2cc35/summary_jwst.txt` (scripted gate results); `/data/groups/autonomous/runs/qualify/8f0e083_campaign-valves` (valve model campaign)
- **G3-RQ4 (partial):** Can learned policies, including behavior cloning and PPO, match or exceed the scripted baseline while maintaining standoff, avoiding keep-out zones, and completing useful coverage when trained under rasterized rendering?
  - **Where it stands:** On state observations, yes. A five-seed PPO viewpoint chooser reaches 0.9997 of the scripted coverage with no keep-out or contact events, 20 of 20 aborts, and reaches 0.95 coverage 122 s sooner; a single behavior-cloning model passes the same 100-seed exam. Neither is trained on rendered observations, behavior cloning has one model instead of five seeds, and both are unmerged and unpublished.
  - **Evidence:** `/data/groups/autonomous/runs/g3-07_ppo_chooser_20261101/gate/estimated-cloned-5seed/gate_summary_jwst.md` (five-seed PPO gate); `/data/groups/autonomous/runs/bc_team_409842c/README.md` (behavior cloning pipeline)
  - **Missing:** Policies trained on rendered observations; five behavior-cloning seeds; frozen published checkpoints.
  - **Next:** Frozen five-seed checkpoints (G3-06, G3-07) by Nov 13. Due Nov 13; owner Gwen Sarapata, Christian Coffrant; cards G3-06 G3-07.
- **G3-RQ5 (partial):** How much does policy performance change when the same policy is evaluated under path-traced rendering rather than rasterized rendering, and what failure modes explain the change?
  - **Where it stands:** In the 19-start study path-traced missions ran longer and had larger worst-case navigation error; no failure taxonomy exists and the interface file is a template.
  - **Evidence:** `/data/groups/autonomous/runs/r2p-study-20261031/analysis/stats.txt` (per-outcome paired differences)
  - **Missing:** The failure taxonomy and the full evaluation.
  - **Next:** Taxonomy and comparison report (G3-13) by Dec 4. Due Dec 04; owner unassigned (card owner inactive); cards G3-12 G3-13.
- **G3-RQ6 (partial):** Does specular-aware domain randomization reduce the measured R2P gap by making policies more robust to lighting, glare, reflection and sensor-noise variation?
  - **Where it stands:** At perception level, yes: a detector trained with randomization of environment reflections, roughness and metallic cut the perception gap from +0.323 to +0.012, and decisions that changed between renderers fell from 753 to 52 of 2,239. No policy has been trained with randomization.
  - **Evidence:** `/data/groups/autonomous/runs/r2p-study-20261031/analysis` (perception and decision replay tables)
  - **Missing:** A PPO policy trained with specular-aware randomization and its mission-level comparison.
  - **Next:** Stretch tier, after G3-12. Due Dec 10; owner Gwen Sarapata; cards G3-10S.

### 5.3 Scope Tiers

- **G3-MVP-ENV (met):** 6-DoF inspection environment in Isaac Sim and Isaac Lab for Approach-and-Hold-Standoff with standoff constraints, keep-out zones and abort logic.
  - **Where it stands:** Runs headless under Slurm; the camera study flies a separate simplified rigid-body plant rather than this environment.
  - **Evidence:** `/data/groups/autonomous/source/src/jwst_code/interface/isaac/isaac_physx_bridge.py` (environment)
- **G3-MVP-SCRIPTED (met):** A scripted safety baseline validated under rasterized rendering.
  - **Where it stands:** See G3-RQ3; the scripted controller reads state, not images.
  - **Evidence:** `/data/groups/autonomous/runs/g3-02_gate95_main_9f2cc35/summary_jwst.txt` (gate)
- **G3-MVP-BC (partial):** A learned policy (behavior cloning) trained on rendered observations.
  - **Where it stands:** Behavior cloning is trained on 44 state features, not images.
  - **Evidence:** `/data/groups/autonomous/runs/bc_team_409842c/README.md` (behavior cloning)
  - **Missing:** A learned policy on rendered observations.
  - **Next:** G3-06 by Nov 13. Due Nov 13; owner Gwen Sarapata; cards G3-06.
- **G3-MVP-PAIRED (partial):** Paired rasterized-versus-path-traced evaluation pipeline reporting coverage, standoff error, safety violations, abort rate, relative velocity, task completion and the R2P gap.
  - **Where it stands:** The registered harness plans only the state-only scripted policy, so its paired results are null by construction; the camera stack's harness cell and its filled results file are on unmerged branches.
  - **Evidence:** `/data/groups/autonomous/runs/g3-09_r01_a43d878/README.md` (harness null control)
  - **Missing:** The image-policy cell merged and run at the floor.
  - **Next:** G3-12 Nov 16 to 27. Due Nov 27; owner Justin Wei; cards G3-08 G3-12.
- **G3-TARGET (in progress):** PPO completing the scripted versus behavior cloning versus PPO comparison, with confidence intervals and a failure-mode taxonomy.
  - **Where it stands:** Pairwise gates exist; no three-way renderer comparison and no taxonomy.
  - **Next:** G3-12 and G3-13. Due Dec 04; owner Justin Wei, David W. Trott; cards G3-12 G3-13.
- **G3-STRETCH (partial):** PPO with specular-aware domain randomization; additional tasks such as a sunshield survey.
  - **Where it stands:** A scripted sunshield survey ran 100 flights at mean coverage 0.545, never reaching 0.95; randomized PPO not started.
  - **Evidence:** `/data/groups/autonomous/runs/qualify/8f0e083_campaign-segment-sunshield` (sunshield survey campaign)
  - **Next:** After G3-12. Due Dec 10; owner Gwen Sarapata; cards G3-10S.

### 5.4 Sponsor Slide Criteria, Gates And Promised Interface

- **G3-SC-RESULTS (partial):** Results report coverage, standoff error, safety violations, and renderer-transfer performance gap.
  - **Where it stands:** The numbers exist for the 19-start study but in no report.
  - **Evidence:** `/data/groups/autonomous/runs/r2p-study-20261031/analysis/stats.txt` (study outcomes)
  - **Next:** Policy evaluation report (G3-13). Due Dec 04; owner unassigned (card owner inactive); cards G3-13.
- **G3-SC-DELIVERABLE (not started):** Scripted and learned baselines compared under rasterized and path-traced settings.
  - **Where it stands:** No report; the comparison exists only for the 19-start camera study and the three-pair gated pilot.
  - **Next:** G3-13 Nov 16 to Dec 4. Due Dec 04; owner unassigned (card owner inactive); cards G3-13.
- **G3-GATE-SCRIPTED (partial):** The scripted baseline respects approach corridor, standoff, keep-out and abort on the real scene before any learned-policy headline claim.
  - **Where it stands:** Passes on the pinned JWST v2 composition; not re-flown on the current or final scene, and it fails with the published valve thruster model.
  - **Evidence:** `/data/groups/autonomous/runs/qualify/8f0e083_campaign-all-constraints-with-valves` (valve-model failure)
  - **Missing:** Gate on the frozen final scene and inspector; a recorded decision on the valve model.
  - **Next:** Final-scene regression by Nov 13. Due Nov 13; owner Jonathan Cirone; cards G3-02.
- **G3-GATE-FLOORS (partial):** Learned policies meet coverage, standoff and safety floors on held-out seeds.
  - **Where it stands:** The state-based PPO chooser meets the floors on five seeds; the image-consuming policy has no at-floor evaluation and breaks the proposed 5 m shape rule in 12 to 13 of 19 study missions.
  - **Evidence:** `/data/groups/autonomous/runs/g3-07_ppo_chooser_20261101/gate/estimated-cloned-5seed/gate_summary_jwst.md` (PPO floors)
  - **Next:** G3-12 at the floor. Due Nov 27; owner Christian Coffrant, Justin Wei; cards G3-07 G3-12.
- **G3-ART-ENV (not started):** isaac_env_stub/
  - **Where it stands:** Only the July starter README; the real environment is not packaged.
  - **Evidence:** `/data/groups/autonomous/source/isaac_env_stub` (starter folder)
  - **Next:** Package with the final release. Due Dec 10; owner David W. Trott; cards G3-23.
- **G3-ART-SCRIPTED (partial):** scripted_policy.py
  - **Where it stands:** The starter is unchanged; the working controller lives in the team package.
  - **Evidence:** `/data/groups/autonomous/source/src/jwst_code/autonomous/controllers/scripted_controller.py` (working controller)
  - **Next:** Publish as the interface file. Due Dec 10; owner Jonathan Cirone, David W. Trott; cards G3-02 G3-23.
- **G3-ART-CHECKPOINT (partial):** ppo_policy_checkpoint.pt
  - **Where it stands:** Candidates exist in team runs; a first-iteration publication request waits; the shared checkpoints folder is empty.
  - **Evidence:** `/data/groups/autonomous/runs/g3-07_ppo_chooser_20261101/REPRODUCE.json` (PPO bundles)
  - **Next:** Frozen checkpoints by Nov 13. Due Nov 13; owner Christian Coffrant; cards G3-07.
- **G3-ART-CSV (partial):** raster_vs_path_traced_eval.csv
  - **Where it stands:** A header-only template on main; 38 filled rows on an unmerged branch.
  - **Evidence:** `/data/groups/autonomous/source/interface` (template interface files)
  - **Next:** Filled by G3-12. Due Nov 27; owner Justin Wei; cards G3-12.
- **G3-ART-TAXONOMY (not started):** failure_taxonomy.md
  - **Where it stands:** Template only.
  - **Next:** G3-13. Due Dec 04; owner unassigned (card owner inactive); cards G3-13.
- **G3-ART-REPORT (not started):** policy_eval_report.md
  - **Where it stands:** Not written.
  - **Next:** G3-13. Due Dec 04; owner unassigned (card owner inactive); cards G3-13.
- **G3-RISK-OWNER (missing):** Cards G3-13, G3-15, G3-23 and G3-24 and the statistics verification are owned by a member whose account is inactive since Oct 30.
  - **Where it stands:** No reassignment recorded.
  - **Next:** Reassign the cards and the statistics sign-off. Due Nov 06; owner Group 3 co-leads; cards G3-13 G3-15 G3-23 G3-24.
- **G3-RISK-CUSTODY (missing):** Most Group 3 work is merged on the team's external repository of record and on unmerged branches; nothing is sealed or published on the workstation.
  - **Where it stands:** The published source reflects only part of what was flown; no records folder exists for the team.
  - **Evidence:** `/data/groups/autonomous/decisions.md` (repository of record decision)
  - **Next:** Merge to canonical main and seal the study, null control, pilot and exam evidence before the freeze. Due Nov 06; owner Group 3 co-leads; cards G3-22 G3-23.

### 5.5 Dated Steps Past Due

- **G3-DL-CONTRACT (delayed, 38 days late):** Frozen mission contract, due Sep 25.
  - **Where it stands:** Not frozen.
  - **Next:** Freeze the mission contract before the full evaluation starts Nov 16. Due Sep 25; owner Haibin Zhang; cards G3-16.
- **G3-DL-METRICS (delayed, 38 days late):** Frozen metrics and metric dictionary, due Sep 25.
  - **Where it stands:** Not frozen.
  - **Next:** Freeze the metric dictionary with the evaluation registry. Due Sep 25; owner Haibin Zhang; cards G3-03.
- **G3-DL-CONSTRAINTS (delayed, 31 days late):** Validated constraints module with the gate green, due Oct 2.
  - **Where it stands:** The gate fails with the valve model.
  - **Next:** Record whether the valve thruster model is inside the gate envelope and re-run the gate. Due Oct 02; owner Jonathan Cirone; cards G3-04.
- **G3-DL-BC (delayed, 17 days late):** Behavior cloning five-seed package, due Oct 16.
  - **Where it stands:** One model exists.
  - **Next:** Five behavior-cloning seeds frozen by Nov 13. Due Oct 16; owner Gwen Sarapata; cards G3-06.
- **G3-DL-CORPUS (delayed, 17 days late):** 1,000-mission demonstration corpus, due Oct 16.
  - **Where it stands:** 192 demonstrations exist.
  - **Next:** Size the demonstration corpus to the five-seed package by Nov 13 or record the reduced corpus. Due Oct 16; owner Gwen Sarapata; cards G3-18.
- **G3-DL-REGISTRY (delayed, 10 days late):** Locked evaluation matrix and registry, due Oct 23.
  - **Where it stands:** Draft only.
  - **Next:** Freeze the registry and name the image-consuming learned policy before Nov 16. Due Oct 23; owner Justin Wei; cards G3-09.
- **G3-DL-FAULTS (delayed, 10 days late):** Frozen fault-injection catalog, due Oct 23.
  - **Where it stands:** Not frozen.
  - **Next:** Freeze the fault catalog before the full evaluation. Due Oct 23; owner Jonathan Cirone; cards G3-20.
- **G3-DL-ROMAN (delayed, 10 days late):** Roman zero-shot protocol, due Oct 23.
  - **Where it stands:** Not found; the scripted Roman campaign is green.
  - **Next:** Write the zero-shot protocol for the frozen policy by Nov 27. Due Oct 23; owner Haibin Zhang; cards G3-21.

## 6. Whole Project Deliverables

- **P-01 (partial):** Setup instructions, scene references, data-generation scripts, evaluation scripts, and run configurations.
  - **Where it stands:** The monorepo carries all three packages and the Digital Twin rebuilds from it; the Autonomous team's repository of record is external and much of its evaluation is unmerged, and the Benchmark generator still names a legacy scene path.
  - **Evidence:** `/data/groups/digital_twin/docs/handoffs/group1_handoff_20261029.md` (Digital Twin rebuild drills); `/data/groups/autonomous/decisions.md` (external repository of record)
  - **Next:** Every team's evaluation and generation code on canonical main before the freeze. Due Nov 06; owner all three teams; cards none.
- **P-02 (partial):** Source links, license notes, provenance, and intended use.
  - **Where it stands:** Every Digital Twin version carries a manifest with source, licence, provenance and intended use, but the licence of the lighting sources is pending; the other teams have published nothing through the asset gate.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/asset_manifest.csv` (manifest columns)
  - **Next:** Licence decisions Nov 4; Benchmark and Autonomous publications. Due Nov 06; owner Seema Kavatkar, team delivery owners; cards none.
- **P-03 (met):** Target, inspector, sensors, labels, materials, lighting variants, and safety zones.
  - **Where it stands:** See G1-SC-DELIVERABLE; the frozen final scene is G1-ART-FINAL.
  - **Evidence:** `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v4/PUBLICATION.json` (current release)
- **P-04 (partial):** Small regenerated sample, schema, data card, labels, and fixed episode seeds.
  - **Where it stands:** See G2-SC-DELIVERABLE.
  - **Next:** G2-14 release. Due Dec 10; owner Group 2; cards none.
- **P-05 (not started):** Scripted and learned baselines compared under rasterized and path-traced settings.
  - **Where it stands:** See G3-SC-DELIVERABLE.
  - **Next:** G3-13. Due Dec 04; owner Group 3; cards none.
- **P-06 (partial):** Slides, technical paper, and a 60 to 90 second research video tied to benchmark metrics.
  - **Where it stands:** An executive brief with six films and photograph comparisons is published; the paper's figure and claim design is 10 days late, and the hero render, research video and final slides are not produced.
  - **Evidence:** `/data/shared/assets/digital_twin/sponsor_brief/versions/v3_r2/PUBLICATION.json` (executive brief and films)
  - **Next:** Evidence design by Nov 6; hero render shot plan Nov 2; paper text Dec 4. Due Dec 04; owner Seema Kavatkar, Sarthak Baral; cards none.
- **P-FINAL (partial):** Anyone can load the scene, regenerate a sample dataset, run baselines, and reproduce the benchmark comparison.
  - **Where it stands:** Loading the scene holds today. Regenerating a sample dataset holds for labels and depth but not RGB. Running the baselines works inside team folders but nothing is published. The benchmark comparison does not exist yet in registered form.
  - **Evidence:** `/data/groups/digital_twin/docs/handoffs/group1_handoff_20261029.md` (scene load check)
  - **Next:** Final scene Nov 6; Benchmark release Dec 10; Autonomous evaluation report Dec 4; clean reproduction Dec 7 to 9. Due Dec 10; owner all three teams; cards none.

## 7. Dated Steps Past Due

- **G2-AC-BYTES (40 days, due Sep 23):** Regeneration from a clean clone reproduces the sample byte for byte under the same seeds. Owner Arturo M. Gamboa, Crystal Huang.
- **G2-SP2 (38 days, due Sep 25):** Perception Benchmarking. What baseline perception tasks and evaluation metrics are required to establish a standardized benchmark? Owner Yi-wei Liu, Yaimara Gonzalez Pineiro.
- **G2-DL-PROTOCOL (38 days, due Sep 25):** Benchmark specification, metrics and statistics protocol, due Sep 25, with the final run matrix due Oct 23. Owner Yi-wei Liu.
- **G2-DL-SPLITS (38 days, due Sep 25):** Leakage-resistant family splits and dataset lineage, due Sep 25. Owner Crystal Huang.
- **G3-RQ2 (38 days, due Sep 25):** How can the JWST inspection task be formulated as a measurable policy environment with explicit observations, actions, rewards, standoff constraints, keep-out zones, and abort conditions? Owner Haibin Zhang, Christian Coffrant.
- **G3-DL-CONTRACT (38 days, due Sep 25):** Frozen mission contract, due Sep 25. Owner Haibin Zhang.
- **G3-DL-METRICS (38 days, due Sep 25):** Frozen metrics and metric dictionary, due Sep 25. Owner Haibin Zhang.
- **G2-SP1 (31 days, due Oct 02):** Synthetic Dataset Generation. To what extent can controlled domain randomization generate diverse, labeled multimodal datasets that represent realistic spacecraft inspection scenarios? Owner Arturo M. Gamboa.
- **G2-DL-RANDOMIZATION (31 days, due Oct 02):** Domain randomization as physical parameters with coverage and held-out range maps, due Oct 2. Owner Arturo M. Gamboa.
- **G2-DL-TAXONOMY (31 days, due Oct 02):** Damage taxonomy, severity and observability owner reconciliation, due Oct 2. Owner Yaimara Gonzalez Pineiro.
- **G3-DL-CONSTRAINTS (31 days, due Oct 02):** Validated constraints module with the gate green, due Oct 2. Owner Jonathan Cirone.
- **G2-DL-INTERIM (17 days, due Oct 16):** Interim handoffs due Oct 9 to Oct 16 (diagnosis adapter, alert semantics, fidelity budget, interface tests, mission-report schema). Owner Yaimara Gonzalez Pineiro, Yi-wei Liu, Chloe Seo, Chi Chun Siu.
- **G3-DL-BC (17 days, due Oct 16):** Behavior cloning five-seed package, due Oct 16. Owner Gwen Sarapata.
- **G3-DL-CORPUS (17 days, due Oct 16):** 1,000-mission demonstration corpus, due Oct 16. Owner Gwen Sarapata.
- **G1-DL-TRANSFER (10 days, due Oct 23):** Held-out Roman transfer-ready version to the other teams, due Oct 23. Owner Swapnil Daingade.
- **G1-DL-EVIDENCE (10 days, due Oct 23):** Figure and claim design to the paper lead, due Oct 23. Owner Seema Kavatkar.
- **G1-DL-EPOCH (10 days, due Oct 23):** Roman flight stage revision using the commissioning model's flight solution, due Oct 23. Owner Michal Maciejewski.
- **G2-DL-DATASET02 (10 days, due Oct 23):** Dataset v0.2 on scene v2 at the planned scale, due Oct 23. Owner Arturo M. Gamboa.
- **G3-STATS (10 days, due Oct 23):** Per-seed paired differences, median and interquartile mean with bootstrap confidence intervals, Wilcoxon signed-rank at alpha 0.05, metrics declared before evaluation. Owner Justin Wei.
- **G3-DL-REGISTRY (10 days, due Oct 23):** Locked evaluation matrix and registry, due Oct 23. Owner Justin Wei.
- **G3-DL-FAULTS (10 days, due Oct 23):** Frozen fault-injection catalog, due Oct 23. Owner Jonathan Cirone.
- **G3-DL-ROMAN (10 days, due Oct 23):** Roman zero-shot protocol, due Oct 23. Owner Haibin Zhang.
- **G1-DL-ZONES (5 days, due Oct 28):** Two recorded inspector encounters near the inner survey zones, due Oct 28. Owner Chenchen Shen.
- **G1-ETH-C2 (4 days, due Oct 29):** Incomplete image-regression validation; complete regression tests for current JWST and Roman scenes. Owner Sarthak Baral.

## 8. Changes Since The Last Snapshot

First snapshot; later snapshots list every status, due date or owner that changed against this one.

## 9. Archived Submissions

- **NVIDIA-Sponsored Digital Twin Capstone Proposal (Group 1, Digital Twin and Asset Benchmark):** `submissions/g1_digital_twin_proposal.pdf`, 907,068 bytes, sha256 `f9927b2fc2c56a01cdfa50910ea61cc37b17ab57dd5863636feebcd6909e3595`.
- **DS Capstone NVIDIA Benchmark Team Final Proposal (Group 2, Synthetic Data and Perception Benchmark):** `submissions/g2_benchmark_proposal.pdf`, 3,568,722 bytes, sha256 `6a3c8ffb84ef428dcba1db34d2498e688d44d521f7fc4188738e18044438d500`.
- **Autonomous Inspection Evaluation and Policy for JWST (Group 3, Autonomous Inspection and R2P Evaluation):** `submissions/g3_autonomous_proposal.pdf`, 5,166,992 bytes, sha256 `c9cbe255ee71044396a8390f1ea923c888fdc1d2a04f95b2fc340f6b1deee329`.
- **Team 8 ethics review slide (ethical strengths, remaining considerations, recommendations):** `submissions/slide_team8_ethics_review.png`, 125,389 bytes, sha256 `f60b85cc87ccae194eaf0db6ff3a3de14ca8a1554e4c3c436ba8d9dd7a1c2d76`.
- **Deliverables slide (final proposal artifacts and final success criteria):** `submissions/slide_deliverables.jpg`, 40,032 bytes, sha256 `ffccca712f304dfc49cd751219ce72c2585e306eaacc46840c8bca93dc6e3117`.
- **Outputs slide (benchmark package with reproducible success criteria):** `submissions/slide_outputs.jpg`, 42,034 bytes, sha256 `144db716522117eff0aaed135205ce47bdd5e04f035484fea42952ff3e4d0abe`.
