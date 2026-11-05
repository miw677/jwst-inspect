# G1-04 Notice: Flight-Reachable Evaluation Lighting

Our Digital Twin notice on the evaluation lighting of task cards G1-04 and G1-27, closing open item OI-20. It names, per telescope, the one lighting preset of the current release that flight can reach under the mission contract, and the regime every other preset puts the craft in. The production renderer settings candidate `config/render/production_settings_v1.yaml` cites this notice for its evaluation lighting.

## Contents

- [1. Recipients](#1-recipients)
- [2. Evaluation Lighting Per Telescope](#2-evaluation-lighting-per-telescope)
- [3. How It Was Measured](#3-how-it-was-measured)
- [4. What Changes For Consumers](#4-what-changes-for-consumers)
- [5. Claim Boundary](#5-claim-boundary)
- [6. Evidence](#6-evidence)

## 1. Recipients

- **Group 3, Autonomous Inspection:** Justin Wei (paired R2P harness, DP-4), Arturo M. Gamboa, David W. Trott.
- **Group 2, Benchmark:** Chi Chun Siu (sensor booking), Yi-wei Liu, Crystal Huang (delivery owner).
- **Group 1, Digital Twin:** Michal Maciejewski (G1-04 owner, who measured the geometry on October 14), Sarthak Baral (G1-27 owner), Arthur Perotti (`apmc5`, delivery owner).

## 2. Evaluation Lighting Per Telescope

- **JWST, `jwst_inspect_scene` v2:** evaluate under `sunshield_backlit`, the only flight-reachable preset, with the Sun 39.89 deg from the sunward axis. `grazing_relief` (96.72 deg) and `mirror_specular` (154.91 deg) put the Sun on the cold side and light the optics, which the observatory never allows in flight.
- **Roman, `roman_inspect_scene` v4:** evaluate under `grazing_relief`, the only flight-reachable preset, with the Sun 9.41 deg from the sunward axis. `mirror_specular` (75.97 deg) is past the ceiling on the sunward hemisphere, and `sunshield_backlit` (108.88 deg) puts the Sun on the cold side.
- **One name, two regimes:** the presets carry the same Sun azimuth and elevation on both targets, so a preset name does not name a lighting situation. Read the regime per target from `data/calibration/evaluation_lighting_<target>.json` (`flight_attitude`, `off_attitude_sunward`, `cold_side_sunlit`), never from the preset name.
- **The other presets stay:** they remain controlled variations and stress cases for glare and shadow, labelled by regime, and are not evaluation conditions.

## 3. How It Was Measured

- **Quantity:** the angle between the craft's sunward body axis and the direction to each preset's Sun, read from the published root with each lighting variant selected, against the mission contract's ceiling `shield_sun_angle_max` (45.0 deg, `interface/v2/mission_contract_v1_3.yaml`).
- **Sunward axis:** `sunward_asset` of each target's mission frames record (`data/calibration/mission_frames_<target>.json`), which was computed on the same package; the tool refuses a record whose package digest differs from the stage measured.
- **Tool:** `tools/preset_sun_geometry.py`, run on the pinned roots `jwst_inspect_scene/versions/v2` (sha256 `e62838b7`) and `roman_inspect_scene/versions/v4` (sha256 `da12c136`), writing the two records named above.
- **Agreement:** the JWST angles equal Michal's measurement of October 14 to the reported precision, and Roman v4 gives the angles he measured on v3.

## 4. What Changes For Consumers

- **Evaluation runs:** Group 3's paired R2P evaluation and any Group 2 evaluation split use the flight-reachable preset of each target as the evaluation lighting.
- **Training and stress tests:** the other presets remain available; a result reported on them names its regime.
- **Preset ids are unchanged:** the variant names inside the published scenes and their validation sets stay as published, so no consumer path or dataset breaks; the regime is carried by the per-target records instead of a rename.

## 5. Claim Boundary

- **Geometry only:** the verdict is the Sun's angle to the sunward axis under the contract's engineering ceiling; it makes no claim about thermal limits beyond that ceiling.
- **Current releases:** the records describe JWST v2 and Roman v4; a release that moves the Sun or the sunward axis is re-measured with the same tool.

## 6. Evidence

- **Records:** `data/calibration/evaluation_lighting_jwst.json`, `data/calibration/evaluation_lighting_roman.json`.
- **Ceiling:** `interface/v2/mission_contract_v1_3.yaml`, entry `shield_sun_angle_max`.
- **Production settings citing this notice:** `config/render/production_settings_v1.yaml`.
- **Decisions:** the decision recording that the preset ids stay and the regime travels per target (`decisions.md`).
