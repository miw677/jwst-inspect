# Mission Scene V2 Finding

- **For:** Arthur Perotti (`apmc5`), release owner, and the Benchmark and Autonomous Inspection groups, who consume the scene.
- **From:** our team (Digital Twin), task cards G1-09, G1-25 and G1-29, open items OI-11 and OI-16.
- **Run of record:** `mission_scene_assembly_v1`, Slurm job 12557, sealed at `/data/groups/digital_twin/records/runs/reuse_reproduction/mission_scene_assembly_v1__20261009T022822Z__apmc5__1003e3`.

## Contents

- [1. Finding](#1-finding)
- [2. What The Scene Composes](#2-what-the-scene-composes)
- [3. Integration Checks](#3-integration-checks)
- [4. Normal-Map Gate](#4-normal-map-gate)
- [5. What Changed From The Member Candidate](#5-what-changed-from-the-member-candidate)
- [6. Consumer Pilot](#6-consumer-pilot)
- [7. Evidence](#7-evidence)

## 1. Finding

One root, `mission_scene_v2.usda`, selects either published target, six drawn damage scenarios and the three lighting presets through variant sets alone, and every one of its eight target and scenario combinations composes one telescope with the inspector on the target's standoff shell and outside its keep-out shell, with no composition error. The release gate now refuses any normal input that does not read a tangent-space map, preview networks included: on the published releases it refuses all 39 preview normal inputs of the retired JWST v1.1 and passes all 37 of JWST v2.

## 2. What The Scene Composes

- **Targets:** `jwst_inspect_scene` v2 and `roman_inspect_scene` v3, each referenced on `/World` inside its `target` variant, so consumers keep the paths `/World/Target`, `/World/Environment` and `/World/Zones` they already read.
- **Inspector:** `inspector_microsat` v2 at `/World/Inspector`, placed per target on `/World/Zones/StandoffShell` along the line from the shell centre to the bound centre of `/World/PrimaryMirror`: 27.395 m from the JWST centre (keep-out 19.690 m) and 12.465 m from the Roman centre (keep-out 8.959 m). On Roman the mirror's bound centre lies 0.08 m from the shell centre, so the line leaves the optical axis by about 13 degrees.
- **Scenarios:** a nested `scenario` set under the JWST target. The rule in `config/releases/mission_scene_v2.yaml` takes, per drawn family, the single scene holding its largest drawn damage, and the combined scene with the most drawn damages: `perforation_b_jwst_perforation_once_per_100_years_p90`, `tear_a` in its arrested and recorded states, `crater_c3_seg01`, `figure_c3` and `combined_full` with 19 drawn damages, plus `healthy`.
- **Lighting:** each release's own `lighting` set on `/World/Environment`, with `grazing_relief`, `mirror_specular` and `sunshield_backlit` on both targets.
- **Versions:** every reference names a pinned `versions/<id>/` path; nothing goes through `current/`, a candidate or a legacy alias.

## 3. Integration Checks

Each combination was reopened with its selection on the session layer and scored. All eight pass.

- **Composition:** 0 errors and exactly one `PrimaryMirror` root in every combination; JWST combinations hold 6,196 to 6,540 prims, Roman 979.
- **Inspector:** five children composed in every combination, at the shell radius to a relative tolerance of one part per million.
- **Scenarios:** every scenario composes layers from its own scene folder.
- **Normals:** 37 of 37 normal inputs on every JWST combination decode as tangent-space maps; Roman has none.

## 4. Normal-Map Gate

- **Check:** `src/dtlib/normal_maps.py` walks every shader whose normal input is connected to a texture, resolves the file through the stage's own resolver (an unresolved file is a defect, never a guessed path) and judges it with the appearance audit's `normal_map_check`, at the release gate's `AUDIT_GRAYSCALE_SPREAD_MAX` (0.02) and `AUDIT_BELOW_SURFACE_MAX` (0.01). The materials dimension of `src/programs/acceptance_report.py` now fails on any such defect.
- **Fixture:** `tests/test_normal_maps.py` refuses a grayscale bump map, a map pointing into the surface and a missing file, and passes a tangent-space map.
- **Published releases:** JWST v1.1, 39 inputs, all refused with zero median channel spread; JWST v2, 37 inputs, all pass; Roman v3, none. Recorded as D-apmc5-539.

## 5. What Changed From The Member Candidate

Swapnil Daingade's candidate of October 6 (`28f90255`, D-sdaingade-001) set out the variant sets and the normal check this release keeps. Four defects in it are corrected here.

- **Two telescopes:** its root sublayered every JWST v2 layer unconditionally, so the Roman variant composed both targets, and its JWST variant referenced the raw source model a second time.
- **Duplicate scenes:** each scenario referenced a complete anomaly scene's `/World` under `/World/Anomalies`, a second full telescope beside the first.
- **A mislabelled scenario:** `mli_missing` pointed at a perforation scene; it is dropped, and the scenarios now come from the release's own table by rule.
- **Literals:** the inspector stood at a typed position that ignored the target centre and the contract standoff, the root was a string literal in source, and the normal check carried inline thresholds and guessed texture paths. His edit to the frozen weekly status items is not carried.

## 6. Consumer Pilot

`mission_scene_consumer_v1` reads the published root the way Groups 2 and 3 will: it selects a target, the `combined_full` scenario and the `mirror_specular` preset through variant sets, flies a survey arc on each target's standoff shell, renders it under RTX path tracing and replays the frames against their telemetry. The run of record (job 12607, 6 of 6 criteria) passes on both targets.

- **Recomposition:** the root matches its recorded digest and all eight combinations recompose as the assembly found them.
- **Sensor replay:** 12 frames per target, every camera within 1.1e-14 m of its telemetry row and every time step equal to the 5 s capture period.
- **Depth:** every frame's median target depth lies between its range to the shell centre less and plus the keep-out radius, 22.9 to 23.0 m at 25.7 m range on JWST and 7.6 to 10.5 m at 10.8 m on Roman, and every capture renders at the root's 1 m per scene unit.
- **Roman rig:** the twelve views of `config/targets/roman/camera_rig.yaml` render through the package, and the three mirror views show the primary mirror on 5.7 to 8.1 percent of their pixels.
- **Roman exposure:** the standoff point on Roman's mirror axis looks into the dark aperture, so the arc's exposure ladder settles at 2.0 s, while the operator view behind the inspector needs 0.125 s and JWST 4.9e-4 s; a consumer must calibrate the Roman sensor view on its own geometry rather than reuse the release exposure.
- **A trap for consumers, found by this pilot:** the first run (job 12579) passed all five criteria then in force while every depth read about 0.23 m. Its session layer sublayered the root without restating the root's stage metadata, and USD reads `metersPerUnit` and `upAxis` from the root layer only, so Kit opened the scene at the 0.01 m fallback. The pilot now writes the root's units, up axis and default prim into its session layer, bounds depth from both sides and checks the units of every capture (MC-06). Any consumer that sublayers `mission_scene_v2.usda` must do the same.

## 7. Evidence

- **Consumer pilot:** `/data/groups/digital_twin/records/runs/reuse_reproduction/mission_scene_consumer_v1__20261009T055433Z__apmc5__4f40a4`, run `20261009T060943Z_mission_scene_consumer_v1_full`: `tables/{integration_recheck,telemetry,launches,replay,roman_rig}.csv` and `reports/acceptance.json`; the superseded run 726b3d of job 12579 is sealed beside it.
- **Root and checks:** `attempt/outputs/mission_scene_v2/{mission_scene_v2.usda,CHECKS.csv,CHECKS.json,SCENARIOS.csv}` in the sealed record; root sha256 prefix `78dd4d7cc8ab`.
- **Normal-map audit:** `attempt/outputs/normal_map_audit/{normal_map_audit.csv,normal_map_audit.json}` in the same record.
- **Earlier measurement:** `docs/findings/oi16_preview_detail_normals_options.md`, whose count of 37 tangent-space library inputs on v2 this run reproduces.
