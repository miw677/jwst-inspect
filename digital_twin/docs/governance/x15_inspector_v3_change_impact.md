# X-15 Change Impact: Inspector V3

We record here the change impact of the inspector v3 payload upgrade (G1-23, with G1-08, G1-14, G1-24 and G1-27) under X-15, Scientific Freeze & Change Impact. It is a scope change after the October 23 content candidate, so it carries this record, entries in `decisions.md`, and the measured impact matrix. Every value cited below lives in the artifacts named in section 5.

## Contents

- [1. Change](#1-change)
- [2. Affected Hashes](#2-affected-hashes)
- [3. Consumers And Required Reruns](#3-consumers-and-required-reruns)
- [4. Adoption Gate](#4-adoption-gate)
- [5. Evidence](#5-evidence)

## 1. Change

- **What:** a new inspector version, `inspector_microsat/versions/v3`, that references the published v2 body unchanged and adds two 150 mm telephoto cameras, an LWIR pair, two star trackers, an onboard processor, temperature points and four strobed spot heads, with measurement sheet v1.2, a mission contract v1.4 draft and v3 fault families.
- **What does not change:** the v2 version is never amended; the navigation camera block of the sheet is carried into v1.2 unchanged; no semantic class is added, so every consumer label map holds.
- **Correction offered on its own:** the Phase 0 aim and exposure fix (floodlights aimed at what the camera sees, and the shadow exposure the floodlight requirement derives) applies to v2 as well and is offered as its own impact-assessed correction, independent of the v3 decision.

## 2. Affected Hashes

- **Asset bytes:** the v3 asset is a new file; the v2 asset, textures and records keep their published digests.
- **Mass properties:** dry mass, centre of mass and inertia move with the payload lumps; the v2 dynamics reference stays valid for v2 only.
- **Sheet and contract:** v1.2 adds keys beside every v1.1 key and value; contract v1.3 stays the contract of record until the gate freezes v1.4.

## 3. Consumers And Required Reruns

The consumer map `config/observatory/inspector_v3_consumers.yaml` names every consumer, the file through which it pins the inspector and the aspects it depends on; `tools/observatory/inspector_v3_impact.py` reads each file, records its digest and pins, and marks which dependencies v3 actually changes.

- **Group 1:** the mission scene (a v4 composing v3), golden sets with the inspector, the dynamics reference (a v2 from the v3 mass properties), the frame reference, the inspector fault families, the lane fixtures (spot calibration), the Observatory encounter configurations (strobe load and mass in the battery basis), the evidence map, and the sheet and contract once frozen.
- **Group 2:** the navigation camera stream and its sensor configuration are untouched; the telephoto is a new data stream needing new capture code, proposed as register entries rather than waited on; the dynamics reference and handover re-pin when Group 1 publishes them.
- **Group 3:** a new asset lock and profile; the lock's hash refusal and the behaviour-cloning teacher's contract-hash refusal both trip, so the scripted gate reruns for a new baseline. The L0 fill lights are retired for evaluation under the brief's lighting policy and kept as a named legacy state; the vision models trained under L0 are scored on paired L0 and v3 frames before any retraining is decided.
- **Upstream:** the staged datasheets are landed in `/data/shared/raw` by the administrator, and the trade's reproduction cites them there.

## 4. Adoption Gate

- **Rule:** adopt v3 at the November 6 baseline only if the power validation and the shadow proof pass and the impact cost fits before the November 13 model freeze; otherwise v3 publishes as a validated upgrade and a paper finding, and v2 stays the benchmark vehicle.
- **Decision (D-apmc5-664):** v3 is not adopted at the November 6 baseline. It publishes as a new version with the current pointer kept on v2, which stays the benchmark vehicle: the power validation passes, but the shadow proof fails its pre-registered resolvability target (D-apmc5-662) and the Group 3 refusals, gate rerun and perception review cannot close before the November 13 freeze.
- **Correction offered on its own:** the aim and shadow-exposure fix reaches v2 consumers through the mission scene aim candidate, impact-assessed separately.
- **Before any re-gate:** the spot output or the inspection standoff is resized from the measured shadow-side albedo of JWST, which the spot sizing had assumed at mid-grey.

## 5. Evidence

- **Impact matrix:** `impact_matrix.csv` and `impact_matrix.aspects.json` written by the impact tool from the v3 build package.
- **Runs:** the `inspector_physics` attempts of `payload_trade_v1`, `inspector_v3_build_v1`, `power_validation_v1` and `shadow_proof_v1`, cited by their sealed records once sealed.
- **Decisions:** D-apmc5-652 to D-apmc5-664.
