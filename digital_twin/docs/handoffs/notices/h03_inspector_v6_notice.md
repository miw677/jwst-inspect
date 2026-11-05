# H-03 Change Notice: Inspector v6 Replaces The September 21 Package

Our Group 1 change notice for handoff H-03 (instrument and observation schema, task cards G1-23 and G1-08). Group 3 received the v6 inspector on September 24. Group 2's committed reference, `benchmark/interface/inspector_sensor_reference_v1.json`, still pins the first inspector publication of September 21. The September 25 freeze publishes v6 as the only current package, and the frozen G1-23 measurement specification extends v6. This notice lists what changed, so the switch is a reviewed change and not a silent one.

## Contents

- [1. Recipients](#1-recipients)
- [2. The Two Versions](#2-the-two-versions)
- [3. What The Group 2 Reference Reads](#3-what-the-group-2-reference-reads)
- [4. What Changed In v6](#4-what-changed-in-v6)
- [5. Switching To v6](#5-switching-to-v6)
- [6. Evidence](#6-evidence)

## 1. Recipients

- **Group 2, Benchmark:** Chi Chun Siu (G1-23 measurement recipient and reviewer), Crystal Huang (author of the pinned reference, H-01 to H-06 integration receipts) and Yi-wei Liu.
- **Copy:** Jonathan Cirone and Gwen Sarapata of Group 3, who already hold v6.
- **Window:** the receiving package runs its specification test within two working days and records an accepted or rejected receipt with the failure output.

## 2. The Two Versions

- **Pinned by Group 2:** publication `20260921T231253Z-digital_twin-inspector_microsat_v2-1cb13848`, 602 files, `PUBLICATION_MANIFEST.csv` sha256 `a8f70d9c8e6b78a0ba7710f1ded358afe360965bba67cfd36aca71c48ba81bc1`, `inspector_spec.yaml` sha256 `abc89ed2f263d18ca16e970ca43871ef094e57f45f2e4cc228c61205bf1b7d35`. It was replaced in place on September 22 and is kept readable at `/data/shared/assets/digital_twin/.inspector_microsat_v2.retired_20260922T054256Z/`.
- **Intermediate:** v4, publication `20260922T054230Z-digital_twin-inspector_microsat_v2-f4cd4e79`, retired on September 24 and kept at `.inspector_microsat_v2.retired_20260924T215627Z/`.
- **Current:** v6, publication `20260924T214203Z-digital_twin-inspector_microsat_v2-0367f447`, 660 files, `PUBLICATION_MANIFEST.csv` sha256 `4270bfefce1cfe8e0cdb85820240b1b566c9da3049b769d358549becb55e739f`, `inspector_spec.yaml` sha256 `e498af83749e288d742cc3f4301aa94afbf957fd14cec8e837b08164feda52c1`, at `/data/shared/assets/digital_twin/inspector_microsat_v2/` (D-apmc5-037).
- **Frozen measurement specification:** `interface/v2/inspector_spec_v1.yaml` (G1-23, D-apmc5-047), sha256 `430636b374d022220d55075ccf816ce11be1d9b79c5fec21583ae9265bd1593f` in `group1_handoff_20260925_r2/interface_v2/`. Its `extends` block names the v6 sheet by digest and lists both earlier digests as superseded.

## 3. What The Group 2 Reference Reads

Our diff classified every field the reference copies under its `spec` key against the v6 sheet.

- **Fields read:** 84, from the `schema`, `qualification`, `frame`, `camera`, `observable_fields` and `truth_only_fields` sections.
- **Changed in v6:** none. The camera hardware, resolution, pixel pitch, focal length, rate, exposure settings, intrinsics, fields of view and both navigation camera mounts (`PortNavigation` and `StarboardNavigation` under `/World/VeritasH/CenterBusPivot/Bus/Sensors/`) carry the same values.
- **Missing in v6:** none.
- **Consequence:** the optics smoke of September 21 (job 6241) remains valid for those fields. The reference's `source_sha256` and the package root it names are what go stale.

## 4. What Changed In v6

The difference lies in sections the reference does not copy, and in the geometry the camera sees.

- **Mass and inertia (`inspector_spec.yaml`, `engineering.json`, `frame_graph.json`):** dry mass 53.23 to 74.13 kg, initial wet mass 118.23 to 144.13 kg, hydrazine load 63 to 68 kg; wet inertia about the centre of mass on the diagonal 9.31, 19.48, 13.91 to 29.72, 47.66, 22.52 kg m2; wet centre of mass along +Y -0.0620 to -0.0572 m.
- **Thrusters:** four of the axial thrusters (sheet indices 6, 13, 20 and 27; frame-graph nodes 12, 19, 26 and 33) move from x = ±0.696 m to ±0.873 m at the arm ends and tilt their exhaust 30 degrees outboard, with the wrench matrix recomputed. Group 3 owns runtime actuation; the change matters to Group 2 only where temperature or plume imagery is generated.
- **Engineering record:** `engineering.json` gains 900 leaves of provenance for articulation, floodlights, plume clearance, axial exhausts, power and envelope; 424 existing leaves change with the component list.
- **Labels (`semantic_labels.json`):** a new class `floodlight` for `LeftArmPivot/Arm/Floodlights` and `RightArmPivot/Arm/Floodlights`, and `CenterBusPivot/Bus/RearArrays` added to `solar_array`. Classes are carried by name in `semantic:class` (Group 2 attribute `semanticClass`), sorted alphabetically, so the insertion moves every later class one position down the list. A mapping keyed by class name is unaffected; one keyed by list position is not.
- **Geometry:** four pan-tilt floodlights (seven emitters each, 91.47 W on the battery power model) and the arm-end thrusters with side exhausts appear in the stage, `inspector_microsat_v2.usd` sha256 `75b28c1b145fe082...`. Any render that includes the inspector body, and any mask of it, differs from one made on the September 21 package.

## 5. Switching To v6

These steps belong to Group 2 and change files in the Group 2 tree only; we do not edit it.

- **Re-pin:** set the reference's source to `/data/shared/assets/digital_twin/inspector_microsat_v2/inspector_spec.yaml` with `source_sha256` `e498af83749e288d742cc3f4301aa94afbf957fd14cec8e837b08164feda52c1`, and record the package manifest digest `4270bfef...` beside it; the 84 copied fields need no value change.
- **Adopt the frozen specification:** read the measurement fields, noise models, validity flags and timestamps from `interface/v2/inspector_spec_v1.yaml`, and the footprint from `pixel_footprint_v1.csv`. Validate with `PYTHONPATH=src python -m dtlib.inspector_spec --spec interface/v2/inspector_spec_v1.yaml` from the `digital_twin` package root of a clone; it prints its problem count and exits nonzero on any problem. It printed `problems=0` on the freeze branch at `cae2bc5`.
- **Labels:** confirm that class handling is keyed by name, and add `floodlight` to any class allowlist.
- **Receiving test:** the H-03 test in `project_alignment.md` section 7 checks calibration, rates, timing, noise, validity and allowed observations, and requires the deployment adapter to reject truth fields; record the receipt against the v6 digests above.

## 6. Evidence

- **Run:** attempt `inspector_change_notice_v1__20260925T120528Z__apmc5__5d5fe0` under `${DT_PRIVATE_SCRATCH}/digital_twin/executions/`, protocol `research/studies/reuse_reproduction/protocols/inspector_change_notice_v1.md`, program `tools/inspector_package_diff.py`, 1,405 difference rows.
- **Reports:** `outputs/reports/inspector_diff.json` (per-file counts, digests of every compared file, the consumer classification) and `outputs/reports/inspector_diff.csv` (every changed, added and removed leaf with its old and new value).
- **Group 3 receipt on v6:** the receiving load in the Isaac Sim 6.1.0 container, 633 prims and 0 composition errors, job 6870, as recorded in the v6 `PUBLICATION.json`; the G1-07 receipt of job 7091 also passes `inspector_microsat_v2.usd`.
