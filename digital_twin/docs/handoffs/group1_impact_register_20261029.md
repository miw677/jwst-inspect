# Group 1 Critical-Repair Impact Register

Our register of every scene, label and observation change Group 1 authored or approved after the October 23, 2026 content candidate, through the versions current on October 29 (decisions D-apmc5-680 to D-apmc5-838). Each entry names the change, its governing decisions, the versions it affects and its downstream impact on consumer data, models, perception benchmarks and policy checkpoints. Every stated impact comes from a cited decision, publication record or sealed record; where none states an effect, the impact is recorded as unknown.

## Contents

- [1. G1-24 Core Pack V2](#1-g1-24-core-pack-v2)
- [2. Inspector Microsatellite V3](#2-inspector-microsatellite-v3)
- [3. Rasterized Arm V2 R1 Encoding](#3-rasterized-arm-v2-r1-encoding)
- [4. Normal-Map Raw Tagging](#4-normal-map-raw-tagging)
- [5. Label And Zone Contract V2](#5-label-and-zone-contract-v2)
- [6. Flight Stages V6](#6-flight-stages-v6)
- [7. Solar System Observatory V5 To V6 R1](#7-solar-system-observatory-v5-to-v6-r1)
- [8. G1-11S Optics Reopened On JWST V3](#8-g1-11s-optics-reopened-on-jwst-v3)
- [9. Surface Thermal States V1](#9-surface-thermal-states-v1)
- [10. JWST Scene V4 Black Frill](#10-jwst-scene-v4-black-frill)
- [11. Surface Thermal States V2](#11-surface-thermal-states-v2)
- [12. Solar System Observatory V7 To V7 R2](#12-solar-system-observatory-v7-to-v7-r2)
- [13. Versions Still Composing A Retired Scene](#13-versions-still-composing-a-retired-scene)

## 1. G1-24 Core Pack V2

- **Governing decisions:** D-apmc5-680, D-apmc5-682, D-apmc5-683, D-apmc5-684, D-apmc5-685, D-apmc5-686, D-apmc5-688, D-apmc5-693, D-apmc5-705.
- **Versions:** `fault_pack_core` v2 (current) supersedes v1 (request `20261023T220308Z-digital_twin-fault_pack_core-v1-f7f8a680`, approved for the record and retired); the shared deliverable `fault_pack` stays at v3.
- **Change:** the visual half is built on `jwst_anomaly_scenes` v3 physics under fault registry v3, the temporal half on Chenchen Shen's run `g1_24_core_fault_episodes_v1__20261022T234747Z__cshen__d31689`. The C3 crater event ran at 7.0 J, below the annual recurrence band of 7.62 to 13.36 J, so all three crater recurrence bands remain declared gaps (D-apmc5-488); the Griffith analysis showed every impact band perforates without tearing (margins 354 to 1,469 over the design tension). Damage detection v2 detected every active family at 22 m with thermal zoom (DD-01 to DD-11, job 26085).
- **Downstream:** Group 2 reads the 2,704 matched twin files at `records/runs/inspector_physics/snapshots_20261025/damage_detection_v2_twins` (manifest `14f4f4f09646649b`) without re-rendering (D-apmc5-693). Impact on trained models and checkpoints: unknown.

## 2. Inspector Microsatellite V3

- **Governing decisions:** D-apmc5-664, D-apmc5-665, D-apmc5-694, D-apmc5-698, D-apmc5-713, D-apmc5-718.
- **Versions:** `inspector_microsat` v3 (manifest `552e996e`, commit `5977b230`) is current; v2 is retired.
- **Change:** physical telephoto and Boson LWIR camera housings at datasheet sizes, spot beam profiles and sensor geometry; republished in place as v3 (old bytes at `versions/v3.replaced_20261026T004610Z`). Planned v4 was dropped, so no version restores the preview material variant (D-apmc5-718).
- **Downstream:** the rasterized arm renders v3's vehicle as recorded clay (D-apmc5-718). Its `REPRODUCE.json` cites the `attempt/` folder of its sealed record; the load check now reads that as the sealed record (`sealed_subfolder_readable`). Impact on perception models and policy checkpoints: unknown.

## 3. Rasterized Arm V2 R1 Encoding

- **Governing decisions:** D-apmc5-691, D-apmc5-696, D-apmc5-698, D-apmc5-704, D-apmc5-714.
- **Versions:** `rasterized_arm` v2_r1 (current).
- **Change:** display and raster trade-off frames follow the RGB encoding each RTX capture records, sRGB since HdrColor renders on its own product and linear before (D-apmc5-696); re-run on the republished inspector v3 as attempt `bb721d` (D-apmc5-698); the certificate reads the camera through inspector v3's specification (D-apmc5-714).
- **Downstream:** arm frames compared with current RTX RGB need the sRGB transfer (D-apmc5-696). Impact on policy checkpoints: unknown.

## 4. Normal-Map Raw Tagging

- **Governing decisions:** D-apmc5-699, D-apmc5-702, D-apmc5-704, D-apmc5-730, D-apmc5-735.
- **Versions:** `jwst_inspect_scene` v3 (since superseded by v4, entry 10) and `roman_inspect_scene` v5 (current), derived from v2 and v4.
- **Change:** release MDL detail normal maps are tagged raw, so RTX no longer decodes them as sRGB, which had shifted frames by 4.2 levels globally and up to 13.3 levels on the sunshield against a 0.0001 repeat floor (Group 3 item 7, request 240).
- **Downstream:** the rasterized arm was re-certified on JWST v3 and Roman v5 (D-apmc5-699); observatory v6 retargeted to them (D-apmc5-735). Impact on perception checkpoints and feature extractors: unknown.

## 5. Label And Zone Contract V2

- **Governing decisions:** D-apmc5-715, D-apmc5-716, D-apmc5-721, D-apmc5-724, D-apmc5-726, D-apmc5-731, D-apmc5-732, D-apmc5-733.
- **Versions:** `label_zone_contract` v2 (current, request `20261026T185725Z-digital_twin-label_zone_contract-v2-ed863a7c`, main `30103d6d`, run of record `7e52c6`); v1_r4 is retired, not withdrawn.
- **Change:** the swept clearance is re-derived for inspector v3; class ids, zones, surfaces and labels reproduce version 1's byte for byte (D-apmc5-724).
- **Downstream:** consumers that read only zones keep reading v1_r4; new work starts on v2 (D-apmc5-733). Impact on policy checkpoints: unknown.

## 6. Flight Stages V6

- **Governing decisions:** D-apmc5-735, D-apmc5-738, D-apmc5-739.
- **Versions:** `flight_stages` v6 (current, run of record `8e3259`, commit `3075df10`); v5 is retired.
- **Change:** rebuilt by `flight_epoch_replay` on JWST v3 and Roman v5, with Roman's GeometryAlignment taken from v5 instead of the v3-era alignment (D-apmc5-738).
- **Downstream:** the observatory repinned onto it (D-apmc5-739). JWST v3 has since been superseded by v4, which this version does not compose (entry 13). Impact on policy checkpoints: unknown.

## 7. Solar System Observatory V5 To V6 R1

- **Governing decisions:** D-apmc5-708, D-apmc5-709, D-apmc5-710, D-apmc5-723, D-apmc5-728, D-apmc5-730, D-apmc5-735, D-apmc5-736, D-apmc5-745, D-apmc5-748, D-apmc5-749, D-apmc5-750, D-apmc5-752.
- **Versions:** v5, v6 and v6_r1, all since superseded by v7_r2 (entry 12).
- **Change:** target collision schemas stripped in the session layer before kinematic actors are declared (D-apmc5-708); director views for the telephoto mounts (D-apmc5-709); v6 built only on then-current deliverables and adds the live LWIR Sensor window fed by `surface_thermal_states` v1 (D-apmc5-735, D-apmc5-736, D-apmc5-750); Mercury from the USGS MESSENGER MDIS 166 m mosaic (D-apmc5-745); v6_r1 carries the thermal states in its launch closure (D-apmc5-752).
- **Downstream:** the LWIR window runs at 30 Hz for the UpperLWIR, LowerLWIR and ZoomLWIR cameras (D-apmc5-750). Impact on autonomous inspection agents: unknown.

## 8. G1-11S Optics Reopened On JWST V3

- **Governing decisions:** D-apmc5-734, D-apmc5-740, D-apmc5-741, D-apmc5-742, D-apmc5-743.
- **Versions:** experimental study `measured_optics_jwst_v3_v1`, attempt `56225e` (job 26662); no shared version.
- **Change:** v2 material families carried onto JWST v3 through a class-to-family map; the 25 nm overcoat fit is confirmed and the assumed 5 cm rip-stop width is replaced by a photo-measured 4.06 cm upper bound. The release-gate glare tolerance stays 2.013e-3 stops pending the owner's decision (D-apmc5-741).
- **Downstream:** inclusion is pending the owner's decision (D-apmc5-740); downstream impact: unknown.

## 9. Surface Thermal States V1

- **Governing decisions:** D-apmc5-736, D-apmc5-746, D-apmc5-747, D-apmc5-748, D-apmc5-752, D-apmc5-756.
- **Versions:** `surface_thermal_states` v1 (request `20261027T021340Z-digital_twin-surface_thermal_states-v1-1ac5b0`, commit `67f23dce`), since superseded by v2 (entry 11).
- **Change:** a new deliverable of simulator-truth equilibrium temperatures and directional emissivities for JWST and Roman, solved by Jacobi-preconditioned GMRES to a 1e-12 residual with sealed internal cavities (D-apmc5-748).
- **Downstream:** fault registries v4 cite it as the simulator-truth temperature and emissivity source for the LWIR channel (D-apmc5-756). Impact on autonomous inspection agents: unknown.

## 10. JWST Scene V4 Black Frill

- **Governing decision:** D-apmc5-826; publication request `20261029T031945Z-digital_twin-jwst_inspect_scene-v4-fad1d86b`.
- **Versions:** `jwst_inspect_scene` v4 (current, commit `b8041088`, request 281); v3 is retired.
- **Change:** the primary-mirror frill pieces (wing1, wing2, topfrill, bttmfrill) and the centre wrap are rebound from silver MLI to black Kapton MLI (`config/targets/jwst/derived_frill_black_v1.yaml`), matching NASA's photographs of the assembled mirror; every other byte is v3's, with geometry and prims unchanged, by the derived-release recipe of record `scene_derived_release_v1__20261029T025218Z__apmc5__f35915`.
- **Downstream:** frames that show the mirror frill or centre wrap are darker on v4 than on v3; geometry, prims, labels, zones and every other material are unchanged, so semantic masks, depth and zones are unaffected. Impact on perception checkpoints trained on v3 frames of those surfaces: unknown.

## 11. Surface Thermal States V2

- **Governing record:** publication request `20261029T033933Z-digital_twin-surface_thermal_states-v2-a6fe2dfe`, run of record `surface_thermal_states_v1` `62fa6d` at `fbb7f7d6` (request 282).
- **Versions:** `surface_thermal_states` v2 (current); v1 is retired.
- **Change:** JWST is rebuilt on scene v4, whose thermal-relevant roots equal v2's, so every JWST value equals v1's; Roman is solved again on scene v5.
- **Downstream:** consumers of JWST thermal values see no change; Roman thermal values follow scene v5. Impact on autonomous inspection agents: unknown.

## 12. Solar System Observatory V7 To V7 R2

- **Governing decisions:** D-apmc5-771, D-apmc5-791, D-apmc5-822, D-apmc5-834, D-apmc5-838.
- **Versions:** `solar_system_observatory` v7_r2 (current, runtime at `ee278d1a`); v7 and v7_r1 are retired.
- **Change:** v7 changes only runtime code (tracking, pulse modulation, the Sensor Wall, zones and performance) and publishes without survey sweeps (D-apmc5-771, D-apmc5-791); v7_r1 carries the demo fixes of requests 278 and 279 (D-apmc5-822); v7_r2 is v7_r1's runtime on an observatory rebuilt on JWST scene v4 with thermal states v2 and the HMI photosphere bound, after a publishing session whose Sun fell back to its placeholder was set aside (D-apmc5-834, D-apmc5-838).
- **Downstream:** the observatory now shows the black frill and binds the photosphere; the v6_r1 survey sweep stays published with v6_r1 and was recorded under the pre-tracking pointing law (D-apmc5-771). Impact on autonomous inspection agents: unknown.

## 13. Versions Still Composing A Retired Scene

- **`flight_stages` v6:** `flight_stage_jwst.usda` references JWST v3's root layer (`jwst_inspect_scene_v3.usda</World>`) and sublayers its `environment_epoch.usda`, so its JWST frill and centre wrap are silver.
- **`solar_system_observatory` v7_r2:** its `handoff/publication.json` lists 32 JWST v4 files and 3 JWST v3 files among its external dependencies; the v3 root layer arrives through `flight_stages` v6, and the other two (`layers/environment_epoch.usda`, `layers/measured_materials_v1.usda`) are byte-identical in v3 and v4. Which observatory views draw the flight-stage JWST rather than the v4 target is not established here.
- **`rasterized_arm` v2_r1:** its certificate and publication record cite JWST v3, on which it was certified (D-apmc5-699); it has not been re-certified on v4.
- **Action:** a `flight_stages` v7 rebuilt on JWST v4 removes the v3 root from both the stages and the observatory closure; until then a consumer comparing flight-stage frames with v4 sees silver frill pieces and centre wrap.
- **Scope:** found by searching the USD, JSON, YAML and CSV files of every version current on October 29 for `jwst_inspect_scene/versions/v3`; `jwst_inspect_scene` v4 names v3 only as the source it was derived from.
