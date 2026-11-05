# Damage Detection V2

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Sites & Poses](#3-sites--poses)
- [4. Conditions](#4-conditions)
- [5. Scoring](#5-scoring)
- [6. Pre-Registered Target](#6-pre-registered-target)
- [7. Acceptance](#7-acceptance)
- [8. Vehicle Sheet](#8-vehicle-sheet)
- [9. Limits](#9-limits)

## 1. Question

Whether the redesigned inspector v3, carrying the thermal zoom thermal_zoom_sweep_v1 selected and flown to one fixed range from every mapped damage site, confirms JWST damage that the published v2 inspector cannot, in every damage family, judged by the fault pack's own observability rules (task cards G1-23, G1-24 and G1-27). damage_detection_v1 (job 25912) answered this for the visible band at the standoff shell and missed its target in the tear family, which the pack labels unresolved in RGB at every range (D-apmc5-676); the owner chose to redesign with an instrument that confirms what v3 could not (D-apmc5-678). Everything below is fixed before any frame of this experiment renders.

## 2. Inputs

- **Scene, truth, lines of sight and LWIR record:** as damage_detection_v1 Section 2, unchanged.
- **Inspectors:** the published v2 inspector the mission scene composes, and the v3 package of `inspector_v3_build_v2` with the thermal zoom.
- **Site range:** the common range from every site that thermal_zoom_sweep_v1 selected (`DD_SITE_RANGE_M`, read from the sealed sweep's `selection.json`), and the contract's keep-out shell.
- **Survey ring:** the recorded survey ring of damage_detection_v1, kept as a finding.

## 3. Sites & Poses

- **Sites:** every drawn record of the flagship scene, the negative controls as in damage_detection_v1.
- **Site-range pose:** for each site, the inspector sits at the site range from the site along the pack's declared survey line of sight, tilted off specular to at least `DD_MIN_OFF_SPECULAR_DEG` when needed and rotated about the outward normal in `DD_AZIMUTH_STEP_DEG` steps until the pose lies outside the keep-out shell and the segment to the site is clear (`observatory.damage_poses.range_pose`, cast on the device with NVIDIA Warp). The camera of each condition is aimed as in damage_detection_v1: the telephoto or navigation boresight on the site centroid.
- **Survey ring:** the damage_detection_v1 sphere rule, unchanged.

## 4. Conditions

The visible-band conditions A, B, Z, C and D are those of damage_detection_v1 Section 4, unchanged. Two thermal conditions:

- **L:** v3's wide LWIR camera (`LowerLWIR`) from its own mount at the same pose, through the pack's LWIR scene under its rule of record, as in damage_detection_v1.
- **T:** v3's thermal zoom (`ZoomLWIR`) from its own mount at the same pose along its toed-in axis, its lens focused at the site range, through the same chain.

## 5. Scoring

- **Visible-band rule:** `programs.anomaly_visibility.measure_pair`, unchanged.
- **Thermal rule:** the pack's LWIR verdict under its rule of record for both L and T: the peak change in the site's window against `DT_LWIR_DETECT_SIGMA` times the noise measured on sourced pixels in the surrounding annulus; a site is confirmed when its status is measured and the change reaches the threshold. The pack's rule has no optical footprint minimum: a hot spot seen through a hole narrower than one thermal pixel is confirmed by its contrast, as the pack's own close-up verdicts are.
- **Best of a vehicle:** v2's best is visible in A or B. v3's best is visible or confirmed in Z, C, D, L or T. v3's visible-band best (Z, C or D) is reported beside it.
- **Counts:** per family, distance and preset, the number of non-control sites each condition and each best finds.

## 6. Pre-Registered Target

At the site range, under each site's family preset, in each family `f` with `N_f` non-control sites, v3's best must find at least `min(N_f, v2_f + DD_TARGET_GAIN)` sites, where `v2_f` is the number v2's best finds and `DD_TARGET_GAIN` is 1. A family that v2 already finds completely must be found completely by v3. The target is met only when it is met in every family; otherwise the report recommends dropping or redesigning v3 again. The survey ring, the shadow preset, the visible-band-only counts and the wide-lens-only counts are findings reported beside the target, not part of it.

## 7. Acceptance

- **DD-01 to DD-10:** as damage_detection_v1 Section 7, with the site range in place of the standoff shell and both thermal conditions in DD-08.
- **DD-11:** the thermal zoom in the v3 package is the lens thermal_zoom_sweep_v1 selected, focused at the site range, and every site lies in its frame at every site-range pose.

The detection counts and the target are findings, not criteria.

## 8. Vehicle Sheet

As damage_detection_v1 Section 8, with the thermal zoom called out among the new parts.

## 9. Limits

- **Pose rule:** follows the pack's declared line of sight; a site seen from another side may score differently.
- **One render per pair:** the pack's repeat-marginal rule is not applied.
- **Thermal chain:** the pack's Warp sensor model, not a path-traced thermal render; diffraction enters only through each lens's datasheet MTF at Nyquist (gap G-LWIR-04).
- **Range holding:** the inspector is placed exactly at the site range; the zoom's depth of focus about it is not exercised.
- **Scope:** the ranges, lighting, temperatures and damage are simulation states; no flight claim.
