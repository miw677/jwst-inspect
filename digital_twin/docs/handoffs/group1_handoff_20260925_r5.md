# Group 1 Handoff Bundle, September 25 Freeze, Revision 5

The Group 1 Digital Twin handoff of September 25 with three additions for our consumers: the G1-05 material randomization ranges measured endpoint by endpoint, the H-01 change notice for the relocatable Roman release, and the H-03 change notice from the September 21 inspector to v6. Every file of `group1_handoff_20260925_r4` is carried byte for byte; `provenance.json` names the branch, commit or run, size and sha256 of each file and marks what is new. It replaces `group1_handoff_20260925_r4` for every consumer.

## Contents

- [1. What Changed From Revision 4](#1-what-changed-from-revision-4)
- [2. Material Ranges](#2-material-ranges)
- [3. Change Notices](#3-change-notices)
- [4. Mission Contract v1.1](#4-mission-contract-v11)
- [5. Validating](#5-validating)
- [6. Status](#6-status)

## 1. What Changed From Revision 4

- **New, G1-05:** `materials/` holds both targets' range specifications, the measured-materials specifications they resolve against, the adopted ranges and endpoint verdicts of the run of record, and the effect figure with its sidecar; `validators/material_ranges.py` is the reference copy of the resolver, validator and sampler.
- **New, G1-21:** `interface_v2/mission_contract_v1_1.yaml`, v1 plus the ranges as randomized entries; v1 is carried unchanged.
- **New, H-01 and H-03:** `notices/h01_roman_v0_2_notice.md` and `notices/h03_inspector_v6_notice.md`, with `evidence/inspector_diff.json` and `evidence/inspector_diff.csv` behind the second.
- **Unchanged:** every file of revision 4.

## 2. Material Ranges

- **Recipients:** Arturo M. Gamboa and Yi-wei Liu (G1-05), for Group 2 domain randomization.
- **What a range is:** each family of `config/targets/<target>/measured_materials.yaml` draws its roughness (and the JWST sunshield its wrinkle-map strength) log-uniformly at a multiplicative spread about the value the release authored, clipped to the shader hard range, and its colour uniformly among the measured n and k tables of its element. Roughness and strength are design assumptions, because no measured roughness exists for the flight surfaces; the tables are measured. Each rule, source and rationale is in the specification.
- **Measured:** `materials/endpoint_verdicts.csv` and `materials/adopted_ranges_<target>.json` carry, per endpoint, the glare change per preset stratum and the change of the family's own class luminance against the repeat floor, and the render check against the clipping ceiling. A bound whose endpoint failed the render check is narrowed in the adopted record with its reason; the specification files are the rule.
- **Narrowed by the run of record:** the JWST aluminised Kapton and MLI foil roughness upper bounds, whose endpoints each pushed the `mirror_specular/approach` view over the clipping ceiling and whose midpoint rungs passed, and the Roman solar-cell roughness lower bound, whose endpoint and midpoint the release exposure probe refused, so it collapses to the nominal. The adopted values and reasons are in `materials/adopted_ranges_<target>.json`; every other bound is the rule bound and passed.
- **Sampling:** `sample(resolved, seed, episode_id)` draws one episode reproducibly from the project seed, the episode id and the target; `materials/sample_draws.csv` holds the run's 64 draws per target from the adopted ranges for comparison with a consumer's sampler.

## 3. Change Notices

- **H-01:** Roman v0.1 and `flight_stages_v3` are withdrawn for a consumer; the notice gives the current roots, digests, our receiving-load receipts and the receiving test Groups 2 and 3 run.
- **H-03:** Group 2's reference pins the September 21 inspector; the notice gives the v6 identity, the fields that changed and the switching steps. None of the 84 specification fields the reference copies changed.

## 4. Mission Contract v1.1

- **Change:** the roughness process row becomes randomized with the run of record as its verification, a measured table selection row is added, and three randomized quantities cite the specifications' spread defaults; every other entry is v1's.
- **Consumers:** files that cite v1 by name keep citing it; v1.1 is the contract that names the ranges.

## 5. Validating

- **Ranges:** from the `digital_twin` package root of a clone, `PYTHONPATH=src python -m dtlib.material_ranges --spec config/targets/<target>/material_ranges_v1.yaml --adopted <bundle>/materials/adopted_ranges_<target>.json --check-stage --sample 4` prints each adopted range with its bound source, four seeded draws and the problem count, and exits nonzero on any problem. It refuses an adopted record measured on other specification bytes or another target; without `--adopted` it prints the rule ranges.
- **Contract:** `dtlib.mission_contract.validate(load(path), root)` on `interface/v2/mission_contract_v1_1.yaml`.
- **Everything of revision 4:** section 8 of its README, carried as `README_r4.md`.

## 6. Status

- **Branch:** the G1-05 files and the notices are on `apmc5/g1-05-material-ranges`, stacked on the freeze branch of request 76; the frozen files of revision 4 stay on the requests that carry them.
- **Immutable:** this directory is a snapshot; revision 4 and the earlier bundles stay published and unaltered.
