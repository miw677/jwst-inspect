# JWST Anomaly Scenes Guide

This guide travels with every version of `digital_twin/jwst_anomaly_scenes` as `GUIDE.md`. It explains what the scenes contain, what they leave out, what each damage is and where it sits, how each one can be detected and with which sensor, how to train on the labels, and what we plan to improve. Every number lives in the version itself: `README.md`, `labels/`, `atlas/` sidecars and each scene's `truth/simulator_truth.json`.

## Contents

- [1. Purpose](#1-purpose)
- [2. What Is Included](#2-what-is-included)
- [3. What Is Left Out](#3-what-is-left-out)
- [4. The Damages](#4-the-damages)
- [5. Detecting The Damages](#5-detecting-the-damages)
- [6. Training On The Labels](#6-training-on-the-labels)
- [7. Images](#7-images)
- [8. Realism And Fidelity Improvements](#8-realism-and-fidelity-improvements)
- [9. Versions And Swapping](#9-versions-and-swapping)
- [10. Reproducing A Version](#10-reproducing-a-version)

## 1. Purpose

- **For Group 2:** render training and evaluation data from damaged and healthy JWST scenes with labels that say what each damage is, where it is and whether a given image can show it.
- **For Group 3:** inspect the same scenes; the inspector chooses cameras, zoom and approach, and finds out from which range and in which channel each damage becomes detectable.
- **What we do not do:** Group 1 builds the scene. We never scale damage up to make it visible, and we do not tune lighting or cameras for detection; observability measured here describes the scenes, not a detector.

## 2. What Is Included

- **Base:** the pinned `digital_twin/jwst_inspect_scene` version each scene sublayers, unchanged; damage lives only in added layers, so a healthy and a damaged scene differ only where the damage is.
- **Mirror craters:** micrometeoroid craters on primary mirror segments at two energies: the C3-class impact on the segment the 2022 strike hit, repeated on seeded sites of other segments, and laboratory-energy microcraters far below any camera's resolution.
- **Sunshield perforations:** through-holes in the Sun-facing membrane with the debris spray they leave on the layer behind, drawn from the impact environment at recurrence bands of once per year, decade and century, at the median and the 90th percentile.
- **Sunshield tears:** a recorded deployment tear and the same tear arrested at a rip-stop, at several sites of the outer layer.
- **Segment figure:** the C3 segment's flight wavefront change applied as a surface figure, in its own scene.
- **Thermal hot spots:** sunlight passing through each perforation heats the next layer; the LWIR channel reads it from the thermal layer of each perforation scene.
- **Truth and labels:** per damage, its type, site, size, physical quantities, source run, approval state, gaps and per-capture observability, plus masks for every declared view and labeled USD roots for any other view.
- **Images:** whole-observatory views and plan maps with every site arrowed and labeled, per-site visible and LWIR panels, whole-telescope visible and LWIR comparisons of the healthy and damaged scene, a matrix of which channel detects each damage at which range, and each run's own validation figures.
- **Entry stage and launcher:** `jwst_anomaly_scenes.usda` at the version root opens the flagship with its labels; the workstation's `digital-twin-demo` launcher lists it as JWST with damage.

## 3. What Is Left Out

- **Ultraviolet:** there is no UV view. The inspector specification defines no UV camera, and the scene materials are fitted for the visible band while the LWIR chain uses emittances; no UV reflectance, absorption or fluorescence model exists for gold, beryllium, Kapton or the coatings. A UV channel needs UV optical constants for each material and a UV camera in the specification.
- **Blanket loss (MLI):** not drawn. No JWST blanket construction is sourced, so our blanket model stops at an empirical fit for Hubble-like blankets and is not applied to JWST.
- **Leak plume:** carried as truth only. The nitrogen plume of the leak run has no visible or LWIR signature, so it is not drawn.
- **Inspector faults:** star tracker loss of track, valve faults, seal leaks and battery fade are temporal faults of the inspector, not damage on the telescope; they live in the fault pack and its registries, not in these scenes.
- **Crater energies:** only the C3-class and laboratory energies are simulated; energies between them are not drawn in this version, the crater rim is not converged, and penetration of the mirror facesheet is not modelled.
- **Perforation envelope:** every perforation draw lies outside the speed, film thickness and incidence range our membrane model was checked against, so perforations are test content until that range is extended; polyimide phase change at the highest shock pressures is not modelled.
- **Combined scene conflicts:** the segment figure and the C3-class crater share one segment, so the figure ships only in its own scene; perforation and tear draws whose holes would share host faces with an earlier damage are dropped and kept as not-drawn truth rows with the reason. Version 2's combined scenes were built without the figure as a source, so they carry no not-drawn row for it; the figure's own scene and label are unchanged.
- **LWIR of damage geometry:** two rules exist. The cell rule gives each damage micro-triangle the CP3 temperature of its own cell and calls a window unsourced when any pixel lacks a temperature; the leaf rule gives each micro-triangle the temperature of the host triangle it replaces and calls a window unsourced only when most of it lacks one. Every release re-renders each recorded LWIR window under both, refuses unless the rule the flagship's run of record used reproduces every window, and shows both side by side (`labels/lwir_port_check.csv`, `atlas/detection_matrix.png`); `REPRODUCE.json` names the rule of record.
- **LWIR outside the sunshield:** the bus and telescope-side bodies take one end of the CP3 thermal bracket, recorded per run in `lwir_boundary_case.json`; the flagship runs the high end and `combined_full_low` the low end. The solar array, antenna, booms, blankets, deployment tower and secondary support carry no sourced temperature, and a window mostly filled by them reads unsourced.
- **Other targets:** this deliverable is JWST only; the same pipeline builds a Roman set from configuration, but the Roman mirror damage model is not validated.

## 4. The Damages

- **Micrometeoroid crater:** a crater excavated by a GPU hydrocode impact on beryllium under the gold coating, written as a displacement map with per-cell classes for lost coating, exposed substrate, spall and impactor residue, each class with its measured optical constants. It sits on a primary mirror segment named by its flight label. The record carries diameter, depth, rim height, the impact case, and the run it came from.
- **Laboratory-energy microcrater:** the same physics at laboratory energy, micrometres across, placed on other segments as damage no inspector camera resolves at any range; it is a hard negative and a truth row, never an image positive.
- **Film perforation:** an impactor drawn from the impact environment inside a recurrence band, a hole sized by the hydrocode perforation ladder at that impactor's projectile-to-film ratio, and the debris spray of the nearest hydrocode spray case. The hole has three parts: the hole face on the coated film, the hole through the companion film along the inspector's line of sight, and the debris deposit on the layer behind. Its record carries the hole diameter, the band and percentile, the impactor, the impact energy, the extrapolation flags and the hot spot it causes.
- **Membrane tear:** the largest recorded deployment tear, cut through both the film and its coated face, in a recorded state and in a state arrested at a rip-stop. A peridynamic fracture model of the film tests it and finds it does not grow under the design membrane stress, and measures how a rip-stop raises the force a growing tear needs to pass it.
- **Segment figure:** the measured change of the C3 segment's wavefront across the 2022 strike, applied to the segment surface; it changes the mirror figure by nanometres and has no visible or range signature.
- **Where they are:** every record gives the host prim, a location in flight names (for example a mirror segment's flight label or a sunshield layer and face), the world centroid and surface normal in metres, and the parts' prim paths; `atlas/plan_primary_mirror.png` and `atlas/plan_sunshield.png` show every site.

## 5. Detecting The Damages

- **Inspector views and diagnostic views:** each damage has survey and close-up views from the inspector's own camera at the clearances of the mission envelope, and a diagnostic view whose focal length is chosen so the footprint spans many pixels. The diagnostic view proves the damage is drawn and shaded; it is not an inspector camera and its observability says nothing about detection.
- **Visible camera:** the inspector RGB camera sees coating loss and relief through contrast against the gold or the membrane, strongest under specular or grazing light. C3-class craters can reach observable contrast at the close-up clearance under some lighting; microcraters, perforations and tears stay below resolution or below contrast in the inspector views of this version.
- **Camera exposure:** the camera channels at one stop under, at, and over the nominal exposure show how glare and shadow move the same damage in and out of contrast; lighting presets change pixels but never a label.
- **Range:** the range channel sees depth changes; a perforation can show as range reaching the layer behind through the hole at close range, while crater relief and tear openings stay below the range noise.
- **LWIR camera:** the thermal camera sees the hot spot sunlight makes on the layer behind a perforation and the film a tear lays open, each change compared against three times the camera's measured noise around it. Under the leaf rule the tears are the clearest LWIR damage from close-up, survey range and the whole-telescope view on the Sun side; perforations are detectable from close-up in favourable cases, and their hot spot falls below the threshold beyond survey range. From the telescope side the cold outer layer hides every sunshield damage. Craters have a sourced LWIR verdict at both ends of the thermal bracket and stay below threshold at both. The two rules judge the same windows differently, so cite the rule with any LWIR verdict.
- **Which channel shows what:** `atlas/detection_matrix.png` and `labels/detection_matrix.csv` set every flagship damage against every channel and range: the RGB survey, close-up and diagnostic views, the LWIR survey and close-up windows under both rules, and the inspector LWIR camera's whole-telescope frame on each overview's line of sight.
- **Wavefront sensing:** the segment figure is detectable only by the telescope's own wavefront sensing, not by an inspector camera; we carry it so a policy can be scored on knowing what it cannot see.
- **Measured numbers:** `labels/damage_labels.csv` carries the best label per footprint and channel summary for every damage; each scene's `truth/simulator_truth.json` holds the full per-capture, per-channel record, and the flagship run's own observability tables travel with its sealed record.

## 6. Training On The Labels

- **Rows and ids:** `labels/damage_labels.csv` and `.parquet` give one row per damage with a stable `label_id`, a `damage_id` from the frozen label map, and its location, size, physical quantities, source runs, approval state and gaps. A `label_id` names one damage for good: a later version keeps it only for a row describing the same damage (same family, host, location, size and centroid, or the same not-drawn conflict), even when the damage's key changes, and lists every earlier id it does not keep in `labels/retired_label_ids.csv`. Treat the id as an opaque string; the key inside it is the key the damage had when the id was minted.
- **Marginal labels:** a damage repeated across renders of one configuration is `marginal` in a view when its state differs between renders or its contrast count sits within two repeat standard deviations of the threshold; `labels/repeat_verdicts.csv` gives each repeated footprint's states and counts. A marginal damage is neither an image-only positive nor a negative. Visible crater close-ups at 3 or 4 contrast pixels against a 2-pixel floor are edge positives whose state depends on the threshold rather than on render noise.
- **Masks for the declared views:** `labels/masks.csv` indexes every mask by scene, damage, footprint, lighting preset and view; the masks match the scene's own `views.json` cameras.
- **Masks for any view:** open the scene's `*_labeled.usda` root; it sublayers the scene and applies `semantics:labels:damage`, `semantics:labels:damage_part` and `semantics:labels:anomaly` to every damage subtree, beside the host's own `semantics:labels:class`. A Replicator semantic segmentation annotator asked for the type `damage` then returns damage pixels from any camera; asking for `class` keeps the host classes.
- **Through-holes:** a hole has no geometry of its own; its pixels show what lies behind. Use the hole masks of the declared views, or the hole face and deposit labels, rather than expecting hole pixels to carry a damage label.
- **Positives and negatives:** a damage labeled below resolution, unresolved, occluded or out of frame in a view is present but is not an observable positive in that image. Train image-only detectors on observable positives and keep the rest as hard negatives or for range-aware evaluation.
- **Do not label from difference images:** a healthy and a damaged frame are path traced separately, so their difference carries sampling noise far from any damage, and the renderer's own choices can differ between the two scenes even where geometry is identical. `labels/difference_audit.csv` counts, per flagship damage and view, the RGB and normals pixels that change inside and outside the dilated mask: a change outside the mask with unchanged normals is noise, changed normals outside it are geometry, which in the combined scene can also be another damage in the same frame. Train on the masks and the USD labels, not on thresholded differences.
- **Truth access:** truth is for supervision and evaluation; no truth field may reach a sensor-conditioned policy input.

## 7. Images

- **Whole observatory:** `atlas/overview_<lighting>.png` marks every damage site on the path-traced whole-observatory view; a solid ring is in view, a dashed ring sits behind geometry.
- **Plan maps:** `atlas/plan_primary_mirror.png` maps every mirror damage on the segments seen from the front with flight labels, and `atlas/plan_sunshield.png` maps every perforation and tear on the sunshield seen from the Sun side.
- **Per site:** `atlas/sites/site_<key>.png` shows each damage in the survey and close-up inspector views, healthy, damaged and their difference with the mask outlined, and the LWIR frames where they were rendered.
- **Damage gallery:** `atlas/damage_gallery.png` shows the first damage of each drawn family in its magnified diagnostic view, healthy and damaged on one shared display stretch with the mask outlined; a damage whose mask has no pixel in that view, such as a tear opening, is shown on the whole frame with its site ringed.
- **LWIR:** `atlas/lwir_overview.png` shows the noise-free LWIR change at every site rendered in LWIR, with its contrast against the detection threshold and its status.
- **Whole telescope, healthy against damaged:** `atlas/lwir_whole_<lighting>.png` shows the whole observatory from each overview pose in rows of visible, LWIR under the cell rule and LWIR under the leaf rule, each healthy, damaged and changed and the run of record's rule marked, with a zoom on the sunshield damage and every site's verdict; grey marks surfaces with no sourced temperature. `atlas/lwir_inspector_whole_<lighting>.png` is the inspector LWIR camera's own frame on the same line of sight, backed off until its narrower field covers the overview, with noise, and is where the verdicts come from. The maps and frames ship as arrays in `atlas/lwir_whole/`.
- **Display:** atlas frames are the camera's fixed-exposure renders with a display-only contrast stretch; labels and arrows are drawn from truth. Each figure's sidecar records what it shows.

## 8. Realism And Fidelity Improvements

- **LWIR of the occluders:** source temperatures for the solar array, antenna, booms, blankets, tower and secondary support, so the windows they fill read measured.
- **Crater energy ladder:** simulate energies between the laboratory and C3 cases so mission-age crater populations can be drawn instead of two scales.
- **Crater convergence:** a finer, larger-domain C3 run to settle the crater diameter and rim, the facesheet penetration case, and the coating calibration at the coating's own thickness.
- **Perforation envelope:** extend the membrane model's checked range in speed, thickness and incidence, and add a polyimide equation of state valid at the highest shock pressures, so perforations leave test content.
- **Thermal model:** source the blanket and deployed tower temperatures so the healthy telescope-side layer matches the published temperatures, and use the approved thermal run for every hot spot.
- **Micro-roughness and contamination:** surface roughness, particulate contamination and coating ageing on the mirror and membranes, sourced from flight and laboratory measurements.
- **Ultraviolet:** UV optical constants for each material and a UV camera in the inspector specification, so a UV view can be rendered rather than assumed.
- **Blanket damage:** a sourced JWST blanket construction so blanket loss can be drawn on JWST.
- **Combined conflicts:** compose the segment figure and a crater on one segment, and resolve deposit overlaps by re-drawing a site instead of dropping it.
- **Render noise:** the flagship's three launches share the renderer's default sampling sequence, so they measure launch-to-launch change; repeats at different sampling seeds would put a band on sampling noise itself.

## 9. Versions And Swapping

- **Layout:** each version lives at `/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/<version>/` with its `PUBLICATION.json` and manifest; `current` points at the newest.
- **Pin, do not follow:** build on `current`, then record the resolved `versions/<version>/` path and its `manifest_sha256` in every run, so a dataset always names the scene it came from.
- **What stays stable:** scene labels in `SCENES.csv`, each `label_id` for as long as its damage exists, the columns of `labels/`, and the label map (`interface/v2/damage_label_map_v1_1.yaml` from version 2), whose ids are only ever appended.
- **What a new version changes:** its README lists the changes against the previous version; the previous version stays readable under `versions/` so earlier datasets remain reproducible.

## 10. Reproducing A Version

- **Release spec:** `config/targets/jwst/anomaly_scenes_release_v<version>.yaml` names every scene run of record.
- **Assembly:** `python tools/assemble_anomaly_scenes.py --release <spec> --out <dir>`, inside a scheduled allocation, reads each run from its sealed record under `records/runs/semantics_zones_anomalies/` and rebuilds the version; `REPRODUCE.json` names the commit and the sealed records.
- **Scene runs:** each scene's own `REPRODUCE.json` names the notebook, commit and job that produced it; rerunning that entry point regenerates the scene from the same inputs.
