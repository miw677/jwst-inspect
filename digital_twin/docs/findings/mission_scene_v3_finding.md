# Mission Scene V3 Finding

- **For:** Arthur Perotti (`apmc5`), release owner, and the Benchmark and Autonomous Inspection groups, who consume the scene.
- **From:** our team (Digital Twin), task card G1-09, with G1-25 for the Roman target; request 194 (Swapnil Daingade's candidate, reviewed and corrected).
- **Run of record:** `mission_scene_assembly_v1`, Slurm job 13570, sealed at `/data/groups/digital_twin/records/runs/reuse_reproduction/mission_scene_assembly_v1__20261011T233518Z__apmc5__e9b6ea`.

## Contents

- [1. Finding](#1-finding)
- [2. What Changed From V2](#2-what-changed-from-v2)
- [3. Integration Checks](#3-integration-checks)
- [4. The Request 194 Candidate](#4-the-request-194-candidate)
- [5. Consumers](#5-consumers)
- [6. Evidence](#6-evidence)

## 1. Finding

`mission_scene_v3.usda` composes the releases mission contract v1.3 names, so a consumer selecting `target=roman` now flies the V004 Roman build the contract certifies instead of v3, which v1.3 excludes from transfer (D-apmc5-604). All eight target and scenario combinations compose one telescope, with no composition error and the inspector on the target's standoff shell outside its keep-out shell. Every normal input on both targets reads a tangent-space map.

## 2. What Changed From V2

- **Roman target:** `roman_inspect_scene` v4 replaces v3. It brings 6 normal inputs, where v3 had none; v4's primary-mirror bound centre lies 0.973 m from the shell centre, where v3's lay 0.08 m from it, so the placement line runs to a different point on the shell.
- **Scenarios:** the labeled roots now come from `jwst_anomaly_scenes` v2, whose cut films carry the host normals and pass the leak gate (D-apmc5-583). The configuration's rule selects the same six variants with the same drawn counts as v2: `perforation_b_jwst_perforation_once_per_100_years_p90`, `tear_a` arrested and recorded, `crater_c3_seg01`, `figure_c3`, and `combined_full` with 19 drawn damages.
- **Unchanged:** `jwst_inspect_scene` v2, `inspector_microsat` v2, the lighting presets and every consumer path (`/World/Target`, `/World/Environment`, `/World/Zones`, `/World/Inspector`).
- **Tooling:** the assembly launcher takes its release configuration as `DT_MISSION_CONFIG` (default `config/releases/mission_scene_v3.yaml`), writes the output folder after the configured root, and runs the normal-map audit on the target roots the configuration composes. The root's documentation names the configuration it was assembled from; v2's root named the v2 file whatever the input.

## 3. Integration Checks

Each combination was reopened with its selection on the session layer and scored by `tools/assemble_mission_scene_v2.py`. All eight pass MS-01 to MS-04 of the protocol.

- **Composition:** 0 errors and exactly one `PrimaryMirror` root in every combination. The JWST combinations hold 6,196 to 6,540 prims and Roman 972.
- **Inspector:** 27.395 m from the JWST shell centre (keep-out 19.690 m) and 12.485 m from the Roman centre (keep-out 8.974 m), each on the shell radius to one part per million.
- **Scenarios:** every scenario composes layers from its own scene folder, 4 to 6 layers for a single scene and 51 for `combined_full`.
- **Normals:** 37 of 37 normal inputs on every JWST combination and 6 of 6 on Roman decode as tangent-space maps. The audit of the two target releases agrees.
- **Determinism:** a trial assembly before the run of record, in interactive job 13569, wrote the same root byte for byte (sha256 `10a7a8f8f993`).

## 4. The Request 194 Candidate

Request 194 re-submitted the October 6 candidate (`28f90255`, merged up to `b14c8311`) as the G1-09 release, after v2 had already been published with that candidate's defects corrected (`docs/findings/mission_scene_v2_finding.md`, section 5). We rebuilt it with its own tool and composed every selection beside v2's.

- **Two telescopes in every scenario:** each of its four scenarios references a complete anomaly scene's `/World` under `/World/Anomalies`. That adds 1,601 to 1,640 meshes and a second `PrimaryMirror`, taking the JWST stage from 1,987 meshes to 3,588 to 3,627.
- **No Roman target:** its root sublayers every JWST v2 layer outside the variant. Selecting `target=roman` therefore keeps all 1,987 JWST meshes and adds Roman's 6 under `/World/Target`, while `target=jwst` puts no mesh at all under `/World/Target`.
- **Self-certified checks:** the load report writes `composition_errors: 0` without measuring it and passes on more than 5,000 prims. Its eight-dimension figures for the manifest and renders were the published `jwst_inspect_scene` v2's, not the candidate's.
- **Gate regressions:** the `check_manifest` edit overwrote its `custody_files` argument and failed `tests/test_gate_rejects.py`. The `contract_rules` edit accepted any `gltf/*.mdl` path as resolved without resolving it. No published scene release (JWST v2, Roman v3 and v4, mission scene v2) names a `gltf/` module. Only the source conversion inside `roman_reference_model` v1 does, and Roman v4, which composes it, passed its contract's reference check under main's rule (request 197).
- **Kept:** the candidate's end-to-end test of the materials dimension on a preview network (`tests/test_acceptance_materials.py`). It refuses a grayscale bump map wired into a normal input and passes a tangent-space map, against main's `dtlib.normal_maps` gate.
- **Dropped:** `tools/assemble_scene_v2.py` and both source edits. `tools/assemble_mission_scene_v2.py` already builds the scene the candidate aimed at, and this request builds v3 with it.

## 5. Consumers

- **Pin:** cite `/data/shared/assets/digital_twin/mission_scene/versions/v3/mission_scene_v3.usda` with its `PUBLICATION_MANIFEST.csv` digest. v2 stays published for runs that pinned it.
- **Stage metadata:** a consumer that sublayers the root must restate its `metersPerUnit`, `upAxis` and default prim in its own session layer, as `docs/findings/mission_scene_v2_finding.md` section 6 records. USD reads them from the root layer only.
- **Consumer pilot:** `mission_scene_consumer_v1` flew v3 from the published package (job 13584, sealed `mission_scene_consumer_v1__20261012T002427Z__apmc5__ff26ed`, proof set `docs/notebooks/mission_scene_consumer_v1_full_ff26ed`, merged with request 184). MC-01 to MC-06 pass:
  - **Composition:** all 8 combinations recompose, and 5 of 5 path-traced launches report `MEASURED`.
  - **Replay:** 12 frames per target sit within 1.1e-14 m of their telemetry rows.
  - **Depth:** median target depth is 22.9 to 23.0 m at 25.7 m range on JWST and 8.13 to 8.15 m at 10.8 m on Roman v4, inside the keep-out band.
  - **Roman rig:** the twelve V004 rig views include three mirror views, which show the primary mirror on 3.8 to 6.0 percent of their pixels.
- **What the pilot needed for Roman v4:**
  - **Exposure bracket:** each target's launches take the exposure bracket its target layer declares, and Roman's V004 layer reaches 32 s, where the arc settles at 2.0 s.
  - **Operator camera:** it now sits 1.35 standoff radii behind the inspector instead of 0.15. At 0.15 the inspector's 1.689 m bound filled the camera's whole 11.8 degree half-field on Roman, and its back is unlit there, so no exposure reached the band (jobs 13572 and 13578, sealed beside the run of record). The Roman operator view now settles at 0.25 s.

## 6. Evidence

- **Assembly:** the sealed record above, `attempt/outputs/mission_scene_v3/{mission_scene_v3.usda,CHECKS.csv,CHECKS.json,SCENARIOS.csv}` (root sha256 `10a7a8f8f993cf65`), and `attempt/outputs/normal_map_audit/` with JWST v2's 37 and Roman v4's 6 tangent-space inputs; the measured GPU plan in `attempt/logs/gpu_plan.json`.
- **Candidate measurement:** `/data/groups/digital_twin/records/runs/reuse_reproduction/snapshots_20261011/g1_09_request_194_candidate_measurement` (manifest sha256 prefix `75722bb9ff97c922`): the candidate rebuilt with its own tool at `b14c8311`, `measurement/selections.csv` for its ten selections and v2's eight, and the v3 trial assembly.
- **Decisions:** D-apmc5-604 (contract v1.3 names Roman v4), D-apmc5-583 (anomaly scenes v2), D-sdaingade-001 and D-sdaingade-002 (the candidate's gate check and its `gltf` rule).
