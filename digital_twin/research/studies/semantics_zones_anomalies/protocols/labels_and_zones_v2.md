# Labels And Zones Protocol V2

We extend G1-03 with a CPU audit of the published composed scene and its rendered masks. The v1 proof set and its manifest remain historical evidence; v2 writes its candidates into a new private attempt and changes no published interface.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Inputs](#3-inputs)
- [4. Metrics](#4-metrics)
- [5. Acceptance](#5-acceptance)
- [6. Execution](#6-execution)
- [7. Evidence](#7-evidence)
- [8. Revisions](#8-revisions)

## 1. Hypothesis

Every target mesh in the published release carries a taxonomy class, the safety and survey zones author as target-relative spheres that nest in order and survive a reload and a rigid frame change, and every renderer instance in the published validation masks binds to a scene mesh of the class its pixels carry, or is a declared exception whose pixels carry exactly one class.

## 2. Conditions

- **Release:** the published scene named by the exceptions file, its `semantic_labels_v1.json`, and every `validation_renders/*/*.labels.json` with its full-resolution semantic and instance arrays, each verified against the release `asset_manifest.csv` before use.
- **Components:** `config/targets/jwst/scene_components.yaml` supplies the zones, their envelope ratios and the required subtrees.
- **Declared exceptions:** `config/targets/jwst/label_exceptions.yaml` names the release, the optional classes and the renderer instance exceptions. The preparation step refuses an optional class that labels any mesh in the scene and an instance exception that no published label leaves unresolved, so a declaration cannot outlive the data it describes.
- **Compute:** one scheduled CPU allocation; the audit opens no GPU context and renders nothing.
- **Identifiers:** existing class IDs are preserved. Instance IDs are mesh paths and component IDs are label-owner paths, scoped to the input scene hash; cross-revision migration remains a separate versioned interface task.

## 3. Inputs

- **Manifest:** `DT_V2_INPUTS` names a JSON file satisfying `labels_and_zones_v2.inputs.schema.json` beside the notebook source; `tools/prepare_labels_and_zones_v2.py` writes it into the attempt. Relative paths resolve against that file, and scientific selections live in the manifest, not in Python.
- **Scene:** `scene` names the fully composed USD and `target_prim` the target geometry frame, excluding the inspector and unrelated objects. Every referenced layer must be readable, target and inspector geometry must be static meshes, and target and body frames must be rigid.
- **Taxonomy:** `taxonomy` names a JSON document with `classes`, `background_id` and `label_attribute`, each class carrying its integer `id` and `subtree`. `required_subtrees`, `optional_classes` and `extra_subtrees` carry explicit reasons; required classes must occur in geometry and across the masks.
- **Instance exceptions:** `instance_exceptions` lists renderer IDs, each with the one taxonomy class its pixels must carry and a reason. A listed instance passes a view only when every foreground pixel under it carries that class; it binds to no mesh, is reported by name in `instance_exceptions.csv`, and a listed instance that no view needs fails its own gate.
- **Zones:** `zones` maps valid USD identifiers to a `role` (`keep_out`, `standoff`, `approach` or `survey`), a positive `envelope_ratio` and a documented `assumption`, with optional `contains` naming strictly smaller zones. These are spherical envelopes, including the approach envelope, not directional corridors. The candidate subtree `InspectionZonesV2` sits beneath the target and leaves the published zones intact; consumers select it explicitly.
- **Survey regions:** `survey_regions` maps names to taxonomy `classes` and an `optical_criteria` description. The registry holds actual mesh paths and component bounds; optical visibility is not evaluated by this audit.
- **Inspector and trajectory:** `inspector` supplies `scene` and `body_prim`, and `trajectory` a CSV of `time_s,x_m,y_m,z_m` at the body origin in the target frame, piecewise linear. Both may be null, and clearance then stays BLOCKED. The inspector's geometry is its meshes; a renderer light's emitter (a UsdLux boundable light, such as a floodlight's sphere light) is not collision geometry but its extent is counted toward the enclosing radius, which only tightens the check, and any other non-mesh geometry is refused until converted.
- **Encounter trajectory:** `tools/encounter_trajectory_target_frame.py` writes the trajectory from a recorded observatory encounter's interval records, one row per recorded solver step, with a manifest beside it. It refuses the trajectory unless the release scene carried through the recorded alignment reproduces the solver's target bounds, the published inspector geometry lies inside the solver's body box, and the solver's recorded clearance bound recomputes from the same steps, each within `DT_TRAJECTORY_FRAME_TOL_M` or `DT_TRAJECTORY_CLEARANCE_TOL_M` (default 1e-6 m). The array backend is pinned with `--backend` or `DT_TRAJECTORY_BACKEND` (default numpy, the backend the published revision 4 manifest records), because the CSV's last printed digit depends on the backend's reduction order; a re-derivation passes the backend its manifest records, and `cupy` refuses rather than falling back when no device is visible (OI-15).
- **Policy clearance:** `clearance_source` names the declared minimum surface clearance the margin is read from (`DT_V2_CLEARANCE_SOURCE`, default the JWST encounter's `parameters.minimum_surface_clearance_m`, 5.0 m, which the encounter aborts below); without an inspector the legacy keep-out margin stays in the manifest, unused.
- **Clearance:** `clearance_m` and `clearance_evidence` declare the policy margin and its source. The check expands every target mesh box by the inspector's enclosing radius, the margin and the numerical tolerance, and tests whole segments against them. A pass certifies conservative separation under these assumptions; a possible hit calls for finer collision analysis, not a claim of contact.
- **Path scope:** the run states what the swept verdict covers, physically and in the gate's own terms. It records the path's distance from the zone centre and its steps inside or on each zone shell. It records the enclosing sphere's clearance, the Euclidean distance from each step to the nearest mesh box less the inspector radius, and the gate's closest approach, the per-axis distance to the nearest box, since the gate expands each box by the margin along every axis, with its headroom over the margin. It also records the reach of the expanded boxes from the zone centre, beyond which the gate cannot fail, and the share of each zone shell inside an expanded box over `DT_V2_SHELL_DIRECTIONS` seeded directions. Both distances are written for every segment's start in `swept_clearance.csv`. `standoff_shell_clearance_bound` requires that the clearance any path outside the standoff shell keeps by construction (the standoff radius less the target bounding radius and the inspector radius) exceed the policy clearance, and that the expanded boxes reach no farther than the standoff shell.
- **Controls:** the same sweep runs four more times on the real target boxes, on the recorded path scaled radially about the zone centre. With its closest approach at `DT_V2_NEGATIVE_CONTROL_RATIO` of the keep-out radius it must fail and name the meshes it meets (`swept_clearance_negative_control`). On the keep-out shell and on the outer survey shell its outcome is recorded, not required. On the standoff shell it must clear (`swept_clearance_standoff_control`). They are geometric controls of the check, not flown trajectories.
- **Masks:** `masks` lists `view`, `semantic`, `instance` and `mapping` paths. Each mapping carries `scene_sha256`, `semantic_ids`, `instance_ids` (renderer ID to `class`, `mesh_path` and `component_id`), `semantic_background_ids` and `instance_background_ids`, all derived from the published renderer metadata. No instance is remapped by inference.

## 4. Metrics

- **Taxonomy:** unique non-negative class IDs distinct from background, and every subtree required or explained.
- **Geometry labels:** labels absent from the taxonomy, and required classes absent from the target meshes.
- **Zones:** reloaded centre and radius against the authored values, keep-out containment of the target bounding sphere, strict nesting, and inside, boundary and outside fixtures along six axes before and after a seeded rigid frame change.
- **Survey regions:** meshes associated with each region.
- **Clearance:** segments whose swept envelope may touch a target mesh box.
- **Path scope and controls:** the scope record `path_scope.json` and the control table `clearance_controls.csv`.
- **Masks:** per-view issues, required classes absent from every view, and the views and pixels each declared exception covers.

## 5. Acceptance

- **Verdicts:** each check records PASS, FAIL or BLOCKED; BLOCKED means the evidence the check needs was not supplied and is never counted as a pass.
- **Run verdict:** PASS when every check passed, PASS_WITH_BLOCKED when the only non-passing checks are blocked, FAIL otherwise; a FAIL stops the notebook after its evidence is written.
- **Green:** a full-mode run with no FAIL. Blocked checks stay listed in `reports/acceptance.json` as open items, and the clearance check stays blocked until an inspector and a trajectory in the target frame are supplied.

## 6. Execution

- **Attempt:** `python tools/allocate_attempt.py --study semantics_zones_anomalies --experiment labels_and_zones_v2` from the personal clone's `digital_twin` package.
- **Run:** `DT_ATTEMPT_ROOT=<attempt> sbatch sbatch/run_labels_and_zones_v2.sbatch` prepares the manifest inside the job, builds the notebook with `jwst-nb`, executes it on the pinned `jwst-dt` kernel under a stall window, and exports HTML and PDF from the executed notebook.
- **Knobs:** `DT_RUN_MODE`, `DT_SEED`, `DT_V2_TOL_M`, `DT_V2_BOUNDARY_OFFSET_M`, `DT_V2_FIGURE_DPI`, `DT_V2_PLOT_POINTS`, `DT_V2_HEARTBEAT_S`, `DT_V2_NEGATIVE_CONTROL_RATIO`, `DT_V2_DISTANCE_CHUNK` and `DT_V2_SHELL_DIRECTIONS` carry documented defaults in the notebook source; `DT_V2_RELEASE`, `DT_V2_COMPONENTS`, `DT_V2_EXCEPTIONS`, `DT_V2_ENCOUNTER`, `DT_V2_ENCOUNTER_BRANCH`, `DT_V2_INSPECTOR`, `DT_V2_INSPECTOR_BODY`, `DT_V2_CLEARANCE_SOURCE` and `DT_V2_STALL_WINDOW_S` in the batch script. Plot resolution changes the diagnostic circles only.
- **Boundaries:** published trees and the team workstream `/data/groups/digital_twin` are read-only inputs, never execution directories; the notebook refuses an existing output directory and never overwrites a prior audit.

## 7. Evidence

- **Attempt:** the run directory under `outputs/runs/` holds the candidate zone layer and composed candidate scene, mesh and instance registry, taxonomy audit, boundary fixtures, survey registry, mask coverage, declared-exception table, acceptance table, input hashes, configuration, telemetry and an artifact manifest, with `reports/run_summary.json` and `reports/acceptance.json`.
- **Proof set:** the executed notebook, its HTML and PDF, and the collector's manifest under `docs/notebooks/labels_and_zones_v2_full_<suffix>/`.
- **Record:** sealed under `records/runs/semantics_zones_anomalies/<attempt_id>/`; changed geometry needs fresh downstream rendering and scripted-baseline validation before any consumer uses it.

## 8. Revisions

- **September 25, 2026, after run 17d4f5 (CPU job 6988) and before the clearance run:** the run of record left `swept_clearance` BLOCKED for want of an inspector and a trajectory. The clearance run supplies the published VERITAS inspector (`inspector_microsat_v2`, v6), a body-origin trajectory from the v6 JWST survey encounter's recorded solver steps, and the encounter's declared 5.0 m minimum surface clearance in place of the 2.57 m keep-out margin, which is the stricter of the two. The first attempt (CPU job 7216) stopped on the inspector's four floodlight sphere lights under the non-mesh refusal; their emitter extents now count toward the enclosing radius. No other gate, criterion or knob changes.
- **September 25, 2026, after run 499808 (CPU job 7222):** review found that the recorded v6 survey path never enters any zone the contract defines, because the survey flies at its 25 m surface clearance, so the swept PASS could not have failed and says nothing of the standoff regime the policy holds. The run now records the path's scope, bounds the clearance any path outside the standoff shell keeps, and runs a negative and a standoff control of the same sweep on the real target boxes (three new checks). The criteria of the earlier checks do not change.
- **September 25, 2026, after run 05534f (CPU job 7269):** review found that the scope stated the path's headroom as a Euclidean distance while the gate works per axis, so the gate's own closest approach and headroom are smaller than the Euclidean figures. The run now records both distances for every segment, the gate's reach and the share of each zone shell inside an expanded box. The bound check also requires the reach to stay inside the standoff shell, and the keep-out and survey shell placements are recorded beside the two gated controls. No earlier criterion loosens.
