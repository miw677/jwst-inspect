# G1-03 Label And Zone Contract v1, Revision 4

The frozen G1-03 label and zone contract of September 25, 2026, after its last review round, with the run of record it rests on (labels_and_zones_v2 attempt 4c8339, CPU job 7292 at `19dcaf5`, 57 of 57 gates), for Yaimara Gonzalez Pineiro (G2-10) and Jonathan Cirone and Haibin (G3-02 to G3-04). It replaces `label_zone_contract_v1_r3`, `label_zone_contract_v1_r2` and `label_zone_contract_v1` for every consumer.

## Contents

- [1. What Changed From Revision 3](#1-what-changed-from-revision-3)
- [2. What The Bundle Holds](#2-what-the-bundle-holds)
- [3. Limits](#3-limits)

## 1. What Changed From Revision 3

- **Verdict:** named by distance. The PASS covers flight 43.2 to 83.3 m from the zone centre, outside every zone, where revision 3 said "the survey regime".
- **Standoff:** clearance at the standoff shell rests on the geometric bound, and the scaled-path standoff control confirms it; it does not rest on a flown standoff encounter.
- **Follow-ups:** `clearance.follow_up` names both flown encounters: a survey ring on the standoff shell, which reaches the gate only if it dips more than 0.36 m inside the shell, and a ring at the 22.52 m survey radius inside the 26.33 m reach, so the gate meets flown steps.
- **Footprint note:** the frozen G1-23 table `pixel_footprint_v1.csv` has the same range, IFOV, footprint and resolvable values as the v0 table the contract reads, and differs only in `range_source` on the 5, 25 and 60 m rows.
- **Revision and lineage:** the contract carries `revision: 4` and a `supersedes` list with the asset and sha256 of revisions 1 to 3.
- **Interval records:** `clearance.trajectory.interval_records` names the sealed, read-only copy of the 5,797 interval records the trajectory is derived from, so the re-derivation runs from the records tree instead of the publisher's scratch.
- **Unchanged:** the zones, classes, surfaces, clearance rule, every number, the run of record and the trajectory. The `run/` and `trajectory/` folders are revision 3's byte for byte.

## 2. What The Bundle Holds

- **Contract:** `label_zone_contract_v1.yaml`, byte-identical to the committed file on its request.
- **Zones and surfaces:** `run/zones_v2.usda` is the candidate zone layer, `run/scene_zones_v2_candidate.usda` composes it over the published release, and `run/surface_registry_v2.json` and `run/component_instances_v2.json` give the mesh paths each region and component owns.
- **Clearance:** `run/swept_clearance.csv` holds one row per trajectory segment, `run/path_scope.json` where the path flies against the zones and the mesh boxes with the standoff bound, the gate's reach and the share of each zone shell inside an expanded box, and `run/clearance_controls.csv` the four placements of the same sweep, two gated and two recorded. `trajectory/encounter_trajectory.csv` is the inspector body-origin path in the release target frame from the v6 JWST survey's recorded solver steps, and its manifest records the three frame checks it passed.
- **Acceptance:** `run/acceptance.json` and `run/acceptance.csv`.
- **Provenance:** `provenance.json` lists every file with its size and sha256, the commit the bundle was built at (`code_commit`) and the commit the run of record executed at (`run_code_commit`).

## 3. Limits

- **Geometry:** conservative boxes and a full-body sphere, a static target and a rigid inspector.
- **Trajectory:** one recorded development encounter flown outside every zone; no clearance is claimed inside the standoff shell.
- **Visibility:** optical visibility is documented as criteria and not evaluated.
