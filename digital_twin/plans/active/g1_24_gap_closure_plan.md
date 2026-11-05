# G1-24 Gap Closure Plan

Card [G1-24](http://jwst-ws:3970/gittemu/task/G1-24) froze its core pack as `fault_pack_core` v2 with 7 visual and 9 temporal cells filled and 9 cells named as gaps (`/data/shared/assets/digital_twin/fault_pack_core/versions/v2/core_completeness.json`). This plan closes or settles each gap before the Nov 6 freeze without long GPU campaigns: every step reuses a model we already ran, measures cost on a bounded probe before any long job, and never fills a cell with a construction, rate or energy that no source gives.

## Contents

- [1. The Nine Gaps](#1-the-nine-gaps)
- [2. Tear Bands](#2-tear-bands)
- [3. Crater Bands](#3-crater-bands)
- [4. MLI Damage](#4-mli-damage)
- [5. Thermal Spot](#5-thermal-spot)
- [6. Leak Plume](#6-leak-plume)
- [7. GPU Budget](#7-gpu-budget)
- [8. Order And Acceptance](#8-order-and-acceptance)

## 1. The Nine Gaps

- **Crater bands:** `mirror_crater` once per 1, 10 and 100 years (7.62 to 13.4 J, 52.6 to 89.3 J, 331 to 552 J); the family ships at the C3 energy only (D-apmc5-488).
- **Tear bands:** `membrane_tear` once per 1, 10 and 100 years; an impact in each band perforates without tearing (smallest Griffith margins 641, 464 and 354 over the design tension, tear energy map `tear_energy_map_v1__20261025T195119Z__apmc5__87ad0e`).
- **MLI:** `mli_damage`, all cells; the JWST and Roman blanket constructions are unsourced.
- **Thermal spot:** `thermal_spot`, all cells; the pack has no `thermal_lwir` camera channel.
- **Leak plume:** `leak_plume`, all cells; no source gives a target-side leak location or rate, and `leak_plume_v2` models the inspector's own cold-gas jet.

## 2. Tear Bands

The three tear gaps are not missing work. The tear energy map already measured that no impact in these bands tears the sunshield, so the honest cell is a measured no-fault cell, not an empty one.

- **Change:** the completeness check gains a cell kind `measured_empty` that counts as filled when it cites the run that measured the absence and its margin; the three `membrane_tear` band cells carry the 87ad0e margins and render as healthy controls with a perforation-only truth record.
- **Evidence:** the tear map record above; no new run.
- **GPU:** none.

## 3. Crater Bands

The C3 crater case sets resolution in particles per impactor diameter inside a graded domain (`DT_SPH_C3_ACROSS`, `DT_SPH_C3_FINE_D`, `DT_SPH_C3_RADIUS_MM`), so a larger impactor costs about one C3 case once the domain radius contains its crater. The case of record `c3_a20` took 9,901 s on the GPU with 5,838,316 particles (`records/runs/semantics_zones_anomalies/sph_crater_cp1b__20261003T145851Z__apmc5__b96d3b/attempt/outputs/tables/gpu_cost.csv`).

- **Prediction first:** fit crater depth, bowl diameter and rim from the C3 case with a sourced point-source scaling exponent for the beryllium and coating materials, and predict each band's crater and the domain radius it needs; zero GPU.
- **Probe:** run each band's case for a bounded number of steps on the same code path to read particle count, step time and VRAM, then size the job from that record (sizing preflight).
- **Runs:** one SPH case per band at the C3 impactor resolution, concurrent on the team card inside the member slice ceiling; a neighbouring resolution runs only for a band whose result misses its scaling prediction or the resolution gate.
- **Output:** each band's crater profile becomes a displaced-mirror variant rendered through the persistent Kit session, with the same masks, observability labels and healthy controls as the C3 cell.

## 4. MLI Damage

`mli_damage_v3` is calibrated on the Hubble Bay 5 blanket (raw sources `damage_physics/v1/hst_mli_bay5_2019.pdf` and `hst_mli19_2015.pdf`) and runs in 17 s (job 10340). What is missing is a target construction, and inventing one is the failure this gap guards against.

- **Roman placement is sourced:** NTRS 20250001802 (Stewart, Woronowicz and Hawk, ICES 2025, retrieved 2026-10-26, sha256 prefix `602b0c805dd77615`) places MLI on the observatory side of the six Solar Array Sunshield panels, 4 to 6 m² each, and reports edge, X-cut and perforated vents tested on them.
- **Roman layer stack is not:** the same paper's lay-up figure is a typical blanket cited from a cryogenics reference, not the Roman stack; NTRS 20240008994 (the poster of the same study) is the next source to read.
- **JWST:** NTRS searches on 2026-10-26 for JWST and Webb blanket, MLI and insulation returned no construction source; JWST stays a named gap unless one arrives.
- **Step:** ingest both Roman items through the raw-data pipeline with a manifest, extract every construction field they state, and run `mli_damage_v3` only on stated fields; if the stack stays generic, Seema decides on provenance whether a typical-lay-up bracket is admissible, and the cell is labeled as a bracket if it is.
- **GPU:** the model is CPU-scale; renders are minutes in the Kit session.

## 5. Thermal Spot

The physics exists: `sunshield_thermal_v1` gives the temperature field (job 10270, 5 min 22 s), and the LWIR camera exists as `dtlib.lwir` (scene band radiance) with `dtlib.lwir_sensor` (microbolometer model on NVIDIA Warp), already used by `damage_detection_v2`'s LWIR scene. The gap is that the pack's visual stage never asks for that channel.

- **Change:** the pack's visual stage renders `thermal_lwir` for thermal families from the same temperature field and sensor model, with the noise terms from `lwir_noise_audit_v1`, and writes per-channel observability labels so a spot below the sensor's noise-equivalent temperature is labeled unresolved.
- **GPU:** minutes; the radiance and sensor model are array work on G-buffers already rendered.

## 6. Leak Plume

The scene carries a `Propulsion` subtree (semantic class `propulsion_component`, elements from the NASA geometry), so a leak site attaches to existing geometry. No source gives a leak rate, so the pack does not claim one.

- **Site:** leak origins on the `propulsion_component` elements, with the propellant species from a sourced JWST propulsion description ingested with a manifest; until that source is ingested the family stays a gap.
- **Rate:** a detectability ladder instead of a rate; log-spaced rates between the measured sensor floor and the full flow of the sourced thruster, each cell labeled by its rate, and the finding is the smallest rate each view resolves.
- **Model:** the free-molecular plume of `leak_plume_v2` (its stage probe ran 55 min 32 s on 2 slices, job 10395), placed at the target site.
- **GPU:** a few hours across the ladder, sized from a probe of one rate.

## 7. GPU Budget

Estimates come from the cited job costs and are replaced by probe measurements before submission.

- **Tear bands:** 0 GPU hours.
- **Crater bands:** about 8 GPU hours for three C3-resolution cases, about 17 if every band needs a neighbouring resolution.
- **MLI:** under 1 GPU hour.
- **Thermal spot:** under 1 GPU hour.
- **Leak plume:** about 4 to 5 GPU hours for a five-rate ladder.
- **Total:** about 14 to 24 GPU hours.

## 8. Order And Acceptance

- [ ] **Tear bands:** `measured_empty` cell kind and the three cells; pack completeness counts them with their evidence.
- [ ] **Thermal spot:** `thermal_lwir` channel in the visual stage; one thermal cell rendered and labeled.
- [ ] **Crater prediction and probes:** scaling prediction table, three probes, sizing records.
- [ ] **Crater runs:** three band cases, gates, variants and renders.
- [ ] **MLI sources:** Roman items ingested; construction fields extracted; provenance decision recorded.
- [ ] **Leak plume:** propulsion source ingested; one-rate probe; ladder runs; detectability table.
- [ ] **Pack v3:** rebuilt from these runs, completeness re-checked, published before the Nov 6 freeze, with any cell still unsourced kept as a named gap.
