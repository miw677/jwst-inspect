# H-03 Change Notice: Mission Contract V1.2, Specification V1.1 And The G1-08 Acceptance

Our Group 1 change notice for the instrument, observation and mission interfaces (task cards G1-21, G1-23 and G1-08). On October 8 we froze the mission contract v1.2 and the measurement specification v1.1, and recorded the G1-08 acceptance of the inspector Group 3 already holds. This notice lists what a consumer reading the September 25 files has to change, and what stays as it was.

## Contents

- [1. Recipients](#1-recipients)
- [2. What Is Frozen](#2-what-is-frozen)
- [3. What Changes For A Consumer](#3-what-changes-for-a-consumer)
- [4. What Does Not Change](#4-what-does-not-change)
- [5. Evidence](#5-evidence)

## 1. Recipients

- **Group 3, Autonomous:** Jonathan Cirone and Haibin, consumers of the inspector package and the mission contract (G3-04, G3-05).
- **Group 2, Benchmark:** Chi Chun Siu, the G1-23 measurement recipient and reviewer, and Crystal Huang (G2-03).
- **Window:** the receiving package runs its contract and specification tests within two working days and records an accepted or rejected receipt with the failure output.

## 2. What Is Frozen

- **Mission contract:** `interface/v2/mission_contract_v1_2.yaml`, frozen October 8 and superseding v1.1, which stays unaltered.
- **Measurement specification:** `interface/v2/inspector_spec_v1_1.yaml`, frozen in place October 8 and superseding v1. It extends the published inspector sheet `inspector_microsat/versions/v2/inspector_spec.yaml`, sha256 `efebf5ab09cc0862`.
- **Inspector acceptance:** `docs/findings/inspector_microsat_v2_v6_acceptance.md` accepts the published inspector (`inspector_microsat/versions/v2`, candidate 10) on all five G1-08 items.

## 3. What Changes For A Consumer

- **Pinned paths:** the contract names `jwst_inspect_scene/versions/v2`, `roman_inspect_scene/versions/v3` and `inspector_microsat/versions/v2`. The retired flat aliases are gone from it.
- **Battery capacity:** 1720 Wh, the value `config/observatory/encounter_jwst.json` states. v1 and v1.1 carried 430 Wh, which no longer matches its source.
- **Damaged target:** a damaged-target episode composes a scene of the published `jwst_anomaly_scenes` v1, each with its truth document, labels and masks. The fault pack v1 injector named in v1 is not a source, because that pack was retracted as non-physical (D-apmc5-300).
- **Thermal camera and star tracker:** both are new sensors in specification v1.1. A consumer that ignores them reads the v1 sensor contract unchanged.
- **VERITAS transfer:** the contract excludes transfer navigation. The observatory demo flies the transfer legs and burns as a replay of archived trajectories, not as a navigation solution.

## 4. What Does Not Change

- **Visible camera and frames:** the navigation camera, its mounts, the body frame and the observable and truth-only field lists match the sheet Group 3 received on October 2.
- **Footprint:** in `pixel_footprint_v1_1.csv`, regenerated from v1.1, the five visible-camera columns equal v1's row for row. The added columns describe the thermal camera.

## 5. Evidence

- **Contract and specification tests:** `tests/test_frozen_contracts.py`, `tests/test_mission_contract.py` and `tests/test_inspector_spec.py` validate the newest frozen files against the published sources. The contract shows 0 problems with 4 of 4 scenarios instantiable, and the specification shows 0 problems.
- **Inspector runs of record:** the G1-08 records `inspector_microsat_v2__20261002T143020Z__apmc5__9c496b` and `inspector_mount_clearance_v1__20261009T002509Z__apmc5__f0ce81`, under `/data/groups/digital_twin/records/runs/`.
- **Decision:** D-apmc5-537, the refreeze by the delivery owner.
