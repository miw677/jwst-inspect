# Fault Pack V2 And JWST Anomaly Scenes Finding

Fault pack v1 was retracted because its damage was not physical (D-apmc5-300). For G1-24 and G1-12S we rebuilt every damage family from NASA flight, test and environment data with GPU physics codes, then composed the results onto the pinned JWST v2 scene as `jwst_anomaly_scenes` v1, carrying labels a supervised model can train on. This finding states what the release contains, what the inspector camera can and cannot see in it, and what the pack's gates say about the physics behind it. Every number comes from a sealed record or a committed table named in section 8.

## Contents

- [1. Answer](#1-answer)
- [2. What The Release Holds](#2-what-the-release-holds)
- [3. What The Inspector Can See](#3-what-the-inspector-can-see)
- [4. Physics Behind The Damage](#4-physics-behind-the-damage)
- [5. The Pack And Its Gates](#5-the-pack-and-its-gates)
- [6. Named Gaps](#6-named-gaps)
- [7. Conclusion And Path Forward](#7-conclusion-and-path-forward)
- [8. Evidence](#8-evidence)

## 1. Answer

- **The scene exists at true scale with complete labels.** `jwst_anomaly_scenes` v1 assembles 16 full-mode scene runs into 26 scenes over the pinned JWST v2 scene: 55 drawn damages and 15 records of families the scenes carry without drawing, each with its reason. Every drawn damage carries a USD label overlay, a row keyed to the append-only label map `interface/v2/damage_label_map_v1.yaml`, masks and per-view observability.
- **Most real damage is below the inspector camera's resolution, and the labels say so.** At the 5 m close-up clearance the inspector pixel covers 1.08 mm, so 2.16 mm is the smallest resolvable size; at the 25 m survey clearance it is 10.8 mm. In the flagship scene the inspector resolves the relief of 4 of 7 craters at 5 m and none of the 9 perforations or 3 tears; the magnified diagnostic views resolve all 7 craters' relief and 8 of 9 perforation holes. We never scaled damage up to make it visible (D-apmc5-502).
- **The physics checkpoints passed with named gaps, and the pack records them.** The pack run of record covers 31 families and passes 179 of 182 gates. The three gating misses are the sunshield layer 5 temperature bracket (D-apmc5-372) and the MLI conductance sign gate (D-apmc5-379), both approved as named gaps.

## 2. What The Release Holds

- **Flagship:** `combined_full` composes 19 damages on one scene: 7 micrometeoroid craters on primary mirror segments (5 at the JWST C3 energy, 2 at laboratory energy), 9 film perforations on the Si-coated sun face of sunshield layer 1 at the once-per-1, 10 and 100-year impact energies, and 3 tears in sunshield layer 1. `combined_p50` and `combined_p90` hold the 50th and 90th-percentile draws.
- **Single-damage scenes:** 7 crater scenes on Segments 01, 05, 06, 13 and 17, 12 perforation scenes (two sites, three recurrence bands, two percentiles), 3 tear scenes, and the C3 segment figure scene. A single scene isolates one damage for controlled pairs.
- **Sizes:** crater damage diameters from 2.3 um to 1.25 mm, with relief discs to 2.49 mm; perforation holes from 0.64 to 2.75 mm; tears from 100 to 289 mm; the segment figure spans 788 mm.
- **Labels:** `labels/damage_labels.csv` and `.parquet` give one row per damage: stable `label_id` (`<deliverable>@<version>:<scene>:<key>`), damage and part ids, host prim and human location (segment by flight label, sunshield layer and face), world position and normal, size, physical quantities, severity band, impact energy, source physics run with its sealed record, approval state, gaps, and best observability per footprint for the inspector and diagnostic views. `labels/masks.csv` lists 885 masks with footprint, preset, view and pixel count.
- **USD:** each scene root has a `*_labeled.usda` that sublayers it and applies `semantics:labels:damage`, `:damage_part` and `:anomaly` to every drawn damage subtree; the assembler opens each one and confirms every subtree carries its three labels and no other prim gained one.
- **Atlas:** annotated overview renders of the whole observatory with an arrow and caption at every site, a primary-mirror plan with segment outlines, a panel per site (healthy, damaged, difference and zoom with the mask outlined, at survey and close-up range), LWIR panels with each frame's own scale, the whole telescope healthy against damaged in visible and LWIR under both LWIR rules, the inspector LWIR camera's whole-telescope frames, and a detection matrix of every damage against every channel and range.

## 3. What The Inspector Can See

- **Craters:** the coating-loss disc of a C3-energy crater is 1.25 mm, below the 2.16 mm resolvable at 5 m, in every view and preset. Its relief disc is 2.49 mm, so its relief reaches observable contrast at 5 m under the specular preset on 4 of the 5 C3-energy craters in the flagship; the fifth (Segment_06) stays unresolved. The 2.3 um laboratory-energy craters are below resolution in every inspector view. The single crater scenes score one footprint at the 1.25 mm damage diameter, so they read below resolution where the flagship's separate relief footprint reads visible; the labels carry each footprint by name.
- **Perforations:** holes of 0.64 to 2.75 mm stay below resolution or unresolved for the inspector at 5 m. The diagnostic views resolve 8 of the 9 flagship holes. The deposit around each hole is below resolution or occluded in the inspector views and outside the diagnostic frame.
- **Tears:** the three 100 mm tears are larger than a pixel at every range but stay unresolved in every view: in frame and large enough, yet no opening pixel is seen or its change against the surround stays under the contrast threshold under the published lighting presets.
- **LWIR, two rules:** the inspector's LWIR camera has a 4.29 mm pixel at 5 m. The release rebuilds the flagship's LWIR scene from its sealed record and the CP3 run of record and re-renders all 38 recorded windows: under the run of record's own rule (each damage micro-triangle at its own CP3 cell, a window unsourced when any pixel lacks a temperature) it reproduces every frame to 0.0 K and every contrast, threshold and status. Under that rule 2 of the 12 perforation and tear windows at 5 m are observable, A0514 at 4.45 K and A0515 at 2.26 K against thresholds of 0.45 and 1.46 K, and the other 10 are unsourced. The leaf rule on this branch, in no run of record yet (each micro-triangle at its replaced host triangle's temperature, unsourced when most of the window lacks one), changes 27 of the 38 windows: all three tears become observable at 5 m (19.2 to 23.4 K against 0.117 to 0.120 K) and at 25 m (15.1 to 24.1 K against 0.121 to 0.195 K); A0508 and A0509 become observable at 5 m (0.59 and 7.19 K) and A0509 at 25 m (1.40 K against 0.88 K); A0514 and A0515 fall below their thresholds (0.11 and 1.05 K). The rules disagree most on the perforations, so every LWIR verdict in the release names its rule.
- **LWIR, whole telescope:** the inspector LWIR camera on each overview's line of sight, backed off to 41.6 m so its narrower field covers what the RGB overview covers at 18.79 m, sees from the Sun side under the leaf rule tear A0517 at 4.58 K against 0.145 K and A0519 at 9.93 K against 0.132 K; A0518 changes 5.61 K but its surround is noisy, for a 50.2 K threshold; no perforation changes more than 0.011 K. Under the run-of-record rule the tears are unsourced and A0513 reads observable at 3.84 K against 0.191 K. From the telescope side the cold outer layer hides every sunshield damage: no site changes, except A0511 at 0.33 K in an unsourced window. Craters are unsourced under either rule, because the mirror carries no CP3 temperature in this version.
- **Difference images are not labels:** the release's difference audit counts, per flagship damage and view, pixels whose RGB changes by more than 2 of 255 levels or whose normals change, inside and outside the mask dilated by 8 pixels. Crater diagnostic views are clean: at most 50 RGB pixels and no normals change outside their masks. Every perforation and tear close-up changes RGB outside its mask of 0 to 4 pixels, by up to 372,011 pixels (A0519). A0516's diagnostic view changes 1,972,006 RGB pixels outside its mask with no normal changed outside it, which is sampling noise between two path-traced frames. A0517's diagnostic view changes normals at 97,025 pixels around a tear whose 7.7 um opening has no pixel in that view: the cut film shades differently from the healthy film, a meshing defect named in section 6. In the combined scene other damages can share a frame, so a change outside one mask can also be another damage.
- **What the labels mean:** below resolution means the projected footprint is under the resolvable size; unresolved means it is large enough and in frame, but no damage pixel is seen or the change against its surround stays under the contrast threshold; only visible is an observable positive for an image-only detector.

## 4. Physics Behind The Damage

- **Craters:** SPH impacts at the C3 energy and at laboratory energy, calibrated against the test-condition crater (CP1 and CP1b runs of record).
- **Perforations:** SPH film impacts with the Neish-Kibe ratios inside tolerance at the refined resolution and the Kent conflict a named gap (CP2, D-apmc5-367); severity from the impact environment run, whose clean rerun reproduces it with 21 of 21 science outputs byte-identical (D-apmc5-521).
- **Tears:** the peridynamic tear run of record (D-apmc5-390).
- **Thermal:** the CP3 sunshield thermal run of record, approved with the layer 5 maximum a named gap (D-apmc5-372).
- **Sources:** every family cites the damage-source catalogs built from NASA flight, test and environment records; registries v3 band severity by impact energy and give every parameter its source.

## 5. The Pack And Its Gates

- **Families:** 31 rows across JWST and Roman. JWST has 19: 11 assembled, 6 stopped with their reasons, 1 not applicable and 1 with no run. Roman has 12, all not applicable, because Roman ships as damage profile and rebuild recipe only (D-apmc5-489).
- **Gates:** 179 of 182 pass. Gating misses: published layer 5 maximum 221 K outside the model bracket of 135 to 196 K, published layer 5 minimum 36 K outside 24 to 32 K, and MLI G3 `kappa_positive`. Six leak-plume shape gates miss as reported, not gating.
- **Outputs:** 1,884 spatial masks and 376 healthy and anomalous pairs, event truth, per-channel observability, the plausibility report and media.
- **Walkthrough:** the walkthrough run of record (job 10906) checks every stage card against its sealed record and every recorded digest: 22 stages, 55 runs and 155 digests with 0 mismatches, and 7 of 7 gates pass. 82 of the digests match through the seal manifest's source digest, because the seal rewrote private paths in those files; each match holds only while the file still hashes to the manifest's sealed digest.
- **Reproducing the pack:** the 2,599 render buffers the pack reduces (24.0 GB), which the scene seals left out, are now sealed as five directory snapshots under `snapshots_20261008/<run>__buffers`, and `dtlib.fault_pack.buffer_root` reads them through `DT_FAULT_PACK_BUFFER_RECORDS`. The rerun from sealed records (job 12546, attempt 27662c) reproduces e9d130: 31 families, 179 of 182 gates with the same verdicts, 1,884 masks and 376 pairs whose every buffer digest matches. The tables differ only where the inputs moved: `record_root` names the snapshots that hold the bytes, the stage runs are now sealed, so their unsealed gaps are gone, and 24 table digests follow the sealed copies and the current registry.

## 6. Named Gaps

- **Not modelled:** UV, because the inspector specification defines no UV camera and no material in the scene has UV optical constants; leak plumes and MLI loss are carried as not-drawn records with their reasons; inspector faults stay in the pack's temporal families.
- **Crater LWIR:** unsourced under either LWIR rule, because only the sunshield carries a CP3 temperature; craters need sourced mirror temperatures.
- **LWIR rule of record:** the flagship's run of record predates the leaf rule; the release renders both and labels the leaf-rule numbers as such until a combined rerun under it becomes the record.
- **Render repeatability:** a clean re-render of the flagship (D-apmc5-519) matched 381 of 384 scene files byte for byte (REPRODUCE, manifest and truth values differ) and 82 of 346 RGB buffers; observability verdicts agreed 315 of 315, LWIR 38 of 38 and channels 1,468 of 1,469. Path-traced renders are not bit-reproducible here, so a label at a threshold carries render-noise uncertainty.
- **Tear film shading:** the cut film around each tear shades differently from the healthy film over a patch much larger than the opening; the masks mark only the opening, so a detector trained on difference images would learn the meshing defect. A v2 carries the healthy film's normals onto the cut film.
- **Owner reviews:** CP4, CP5 and CP6 remain with the owner; the administrator's approval of the asset request on October 5 enacted the CP5b review and published the release (D-apmc5-520).

## 7. Conclusion And Path Forward

- **Conclusion:** our group's deliverable is the scene, not a detector (D-apmc5-502). We have a true-scale damaged JWST whose labels tell a model which damages an image can show at each range and which it cannot, so Group 2 can train on observable positives and keep the rest as hard negatives, and Group 3 can choose cameras and distances against measured footprints.
- **Next:** rerun the flagship under the leaf rule so its LWIR verdicts become the run of record, and source mirror and bus temperatures for crater LWIR; source a UV signature or keep UV out of scope; add a v2 of the release when CP4 and CP5b reviews change any family. A new version keeps every label id and appends new names, so consumers swap versions by path.

## 8. Evidence

- **Release spec:** `config/targets/jwst/anomaly_scenes_release_v1.yaml`; assembler `tools/assemble_anomaly_scenes.py`; guide `docs/handoffs/jwst_anomaly_scenes/README.md`.
- **Release tables:** `labels/damage_labels.csv`, `labels/masks.csv`, `labels/difference_audit.csv`, `labels/lwir_port_check.csv`, `labels/lwir_whole_telescope.csv`, `labels/detection_matrix.csv`, `atlas/lwir_overview.sidecar.json`, `atlas/lwir_whole_<lighting>.sidecar.json` and `atlas/lwir_inspector_whole_<lighting>.sidecar.json` in the release, which the assembler regenerates from the sealed records.
- **Label map:** `interface/v2/damage_label_map_v1.yaml`.
- **Pixel footprint:** `interface/v2/pixel_footprint_v1_1.csv`, rows at 5 m and 25 m.
- **Scene runs:** the 16 attempts named in the release spec, sealed under `/data/groups/digital_twin/records/runs/semantics_zones_anomalies/`, with proof sets in `docs/notebooks/anomaly_scene_*_full_*` and `docs/notebooks/c3_segment_figure_v1_full_15cc0f`.
- **Pack:** the run of record on the pack stage card `config/fault_pack_v2/stages/pack.yaml`, its tables `outputs/fault_pack/tables/validation_gates.csv` and `fault_families.csv`, sealed under the same study.
- **Physics:** the stage cards in `config/fault_pack_v2/stages/` name each run of record, its sealed record and its digests.
- **Asset:** `/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v1/`, published October 5 from commit be51c7be, with `RELEASE.json`, `REPRODUCE.json` and `DELIVERABLE_MANIFEST.csv`.
