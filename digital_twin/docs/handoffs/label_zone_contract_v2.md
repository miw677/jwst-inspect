# G1-03 Label And Zone Contract Version 2

Version 2 of the frozen G1-03 label and zone contract, of October 26, 2026, with the run of record it rests on (labels_and_zones_v2 attempt 7e52c6, CPU job 26614 at `5e55ef7`, 57 of 57 gates), for Yaimara Gonzalez Pineiro (G2-10) and Jonathan Cirone and Haibin (G3-02 to G3-04). It keeps every class id, zone, survey region and the clearance rule of version 1, and re-derives the swept clearance for the current inspector, inspector_microsat v3.

## Contents

- [1. Why A New Version](#1-why-a-new-version)
- [2. What Changed From Version 1](#2-what-changed-from-version-1)
- [3. What The Bundle Holds](#3-what-the-bundle-holds)
- [4. Limits](#4-limits)

## 1. Why A New Version

- **Moved inspector bytes:** version 1's run of record read the inspector at `inspector_microsat_v2/inspector_microsat_v2.usd` as 15,898,305 bytes with sha256 prefix `75b28c1b`; that path now holds 16,497,480 bytes with prefix `2f63bb69`, so its clearance cannot be re-checked against today's asset and stays history.
- **Current inspector:** inspector_microsat v3 is the current inspector, and its payload cameras are analytic shapes the version 1 audit refused; this version counts them.
- **Header rule:** version 1's header says a change after its request merged is a new version, so this is version 2 rather than revision 5.

## 2. What Changed From Version 1

- **Inspector:** pinned by version path, file sha256 and version manifest sha256; 391 meshes, 33 analytic shapes by the corners of their computed extents and 8 lamp extents give a 1.5506 m radius about the body origin, where version 1 recorded 1.4343 m.
- **Trajectory:** the v3-inspector JWST survey encounter (session `1503e4a6`, encounter `3226fd00`), 6,137 interval records sealed read-only, 3,068,000 steps over 30,680 s; the release frame reproduces the solver's target bounds to 2.7e-15 m, the inspector's meshes and shapes lie inside the solver's body box, and the solver's clearance recomputes to 5.1e-7 m.
- **Verdict:** PASS on all 3,067,999 segments, flown 43.34 to 83.58 m from the zone centre and outside every zone; the enclosing sphere keeps 27.40 m from every mesh box, and the gate's closest approach is 21.25 m against its 6.55 m margin.
- **Bound and reach:** the standoff bound is 8.46 m and the gate's reach 26.53 m, so a flown ring on the standoff shell reaches the gate only if it dips more than 0.16 m inside it.
- **Pinned paths:** the release and taxonomy are cited by their version path, `jwst_inspect_scene/versions/v1_1`, instead of the legacy alias; the bytes are the same.
- **Unchanged:** `zones.csv`, `surface_registry_v2.json`, `taxonomy_audit.csv`, `mask_class_coverage.csv`, `component_instances_v2.json`, `boundary_fixtures.csv`, `instance_exceptions.csv` and `zones_v2.usda` of the run of record are version 1's byte for byte.

## 3. What The Bundle Holds

- **Contract:** `label_zone_contract_v2.yaml`, byte-identical to the committed file.
- **Zones and surfaces:** `run/zones_v2.usda` is the candidate zone layer, `run/scene_zones_v2_candidate.usda` composes it over the published release, and `run/surface_registry_v2.json` and `run/component_instances_v2.json` give the mesh paths each region and component owns.
- **Clearance:** `run/swept_clearance.csv` holds one row per trajectory segment, `run/path_scope.json` where the path flies against the zones and the mesh boxes, and `run/clearance_controls.csv` the four placements of the same sweep. `trajectory/encounter_trajectory.csv` is the inspector body-origin path in the release target frame, and its manifest records the frame checks it passed.
- **Acceptance:** `run/acceptance.json` and `run/acceptance.csv`.
- **Reproduction:** `REPRODUCE.json` names the commit, the clean-clone command, the pinned release and inspector versions and the sealed run of record; `provenance.json` lists every file with its size, sha256 and source in that record.

## 4. Limits

- **Geometry:** conservative boxes and a full-body sphere, a static target and a rigid inspector in its published pose.
- **Trajectory:** one recorded development encounter flown outside every zone; no clearance is claimed inside the standoff shell.
- **Visibility:** optical visibility is documented as criteria and not evaluated.
