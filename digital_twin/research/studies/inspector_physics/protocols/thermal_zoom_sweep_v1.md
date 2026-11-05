# Thermal Zoom Sweep V1

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Sites, Ranges & Poses](#3-sites-ranges--poses)
- [4. Lenses](#4-lenses)
- [5. Scoring](#5-scoring)
- [6. Pre-Registered Selection Rule](#6-pre-registered-selection-rule)
- [7. Acceptance](#7-acceptance)
- [8. Limits](#8-limits)

## 1. Question

Which thermal lens, flown to which fixed range from every mapped damage site, lets the inspector confirm the damage v3 could not in damage_detection_v1 (task cards G1-23, G1-24 and G1-27)? In that run v3 found no tear and 3 of 9 perforations in the visible band. The fault pack records that a tear lays open film the thermal camera sees, and that each perforation exposes a hot spot on the layer behind it. The thermal pixel of v3's 14 mm lens spans 17 to 26 mm at the standoff shell, so a spot of a few millimetres is diluted far below the camera's noise. This experiment measures, for every site, the coarsest thermal pixel that still confirms it, and selects the lens and range the inspector should carry and fly.

## 2. Inputs

- **Fault pack:** the current flagship scene `jwst_anomaly_scenes` v3 `combined/combined_full`: truth, label table, views and its LWIR record (`REPRODUCE.json` lwir: the sealed CP3 thermal record, rule of record and boundary case), the same inputs damage_detection_v1 read.
- **Thermal camera:** the v3 package's inspector sheet (`inspector_spec_v1_2.yaml`) for the Boson 640 core: format, pitch, band, NEDT grade, line noise, time constant and focus circle of confusion. Only the lens and the focus distance change per rung.
- **Lens facts:** the Boson datasheet's Table 11 VGA lens rows, read from the sealed catalog run `damage_sources_v1__20261025T141654Z__apmc5__c586d3` facts table.
- **Contract:** the keep-out shell and centre of `interface/v2/label_zone_contract_v1.yaml`.
- **Run of record checked against:** damage_detection_v1 (job 25912), whose sealed `stages/poses.csv` the refactored sphere pose rule must reproduce.

## 3. Sites, Ranges & Poses

- **Sites:** every drawn site of the flagship scene; sites below `TZ_CONTROL_SIZE_M` are negative controls, scored and never allowed to be confirmed.
- **Fixed-range pose:** for a site and a range R, the inspector sits at range R from the site along the pack's declared survey line of sight, tilted off specular to at least `TZ_MIN_OFF_SPECULAR_DEG` when needed and rotated about the surface normal in `TZ_AZIMUTH_STEP_DEG` steps until the eye lies outside the keep-out shell and the segment to the site is clear of the healthy scene, cast on the device with NVIDIA Warp (`observatory.damage_poses.range_pose`).
- **Minimum feasible range:** each site's shortest range on the ascending ladder `TZ_FEASIBILITY_RANGES_M` with a feasible pose.
- **Common range:** the inspector flies one range to every site so a lens focused once on the ground stays sharp at all of them. A common range is admissible when it is at or beyond every site's minimum feasible range; the sweep ladder `TZ_RANGES_M` lists the candidates.
- **Camera:** the thermal camera sits at the pose eye on the line to the site, co-boresighted with the telephoto it would ride beside, the scene's up axis projected square to the line.

## 4. Lenses

- **Ladder:** the VGA lenses `TZ_LENSES` of the Boson datasheet Table 11, from the 14 mm lens v3 carries to the 72.8 mm lens: focal length, f-number, transmission, on-axis MTF at Nyquist and the near focus after refocus, each read from the sealed facts table.
- **Focus:** each lens is refocused once on the ground to the common range R; a lens whose refocused near focus exceeds R is inadmissible at that R.
- **Optics:** the pack's sensor chain unchanged: transmission and f-number gain, the separable MTF kernel matched to the lens's Nyquist MTF, the range defocus disc (zero at the focus range), the bolometer lag, the datasheet temporal, column and row noise scaled by the lens, and the apparent-temperature inversion.

## 5. Scoring

- **Verdict:** the pack's LWIR verdict under its rule of record (`dtlib.lwir_scene.LwirScene.verdict`): the healthy and damaged frames at the same pose, the peak change inside the site's window against `DT_LWIR_DETECT_SIGMA` times the noise measured on sourced pixels in the surrounding annulus; a site is confirmed when its status is measured and the change reaches the threshold.
- **Margin:** contrast over threshold, reported for every rung.
- **Required pixel scale:** for each site and range, the coarsest admissible thermal pixel (shortest focal length) at which it is confirmed, and that lens.

## 6. Pre-Registered Selection Rule

Among admissible (lens, R) pairs, select the pair that confirms the most non-control sites across all families. Ties go to the shorter focal length, which Table 12 lists as the lighter camera, then to the longer range, which keeps more keep-out margin. The selected lens is the thermal zoom built into v3 and the selected range is the site range of damage_detection_v2. The counts per family at the selected pair are findings, reported beside the sites no admissible pair confirms with the pixel scale each would need.

## 7. Acceptance

- **TZ-01:** the refactored sphere pose rule reproduces every damage_detection_v1 standoff and survey pose within `TZ_POSE_REPRODUCE_TOL_M`.
- **TZ-02:** every site has a minimum feasible range on the ladder, and every selected-range pose lies outside the keep-out shell with a clear line of sight.
- **TZ-03:** every lens row equals its sealed catalog fact.
- **TZ-04:** every site has a verdict at every admissible (lens, R) rung.
- **TZ-05:** no negative control is confirmed at any rung.
- **TZ-06:** the granted card's uncorrected ECC count did not rise during the run.

The confirmed counts and the selection are findings, not criteria.

## 8. Limits

- **Diffraction:** the chain carries diffraction only through each lens's datasheet MTF at Nyquist (gap G-LWIR-04); the through-focus MTF is not modelled.
- **Thermal state:** one boundary case of the pack's CP3 record; the temperatures are simulation states, with no flight claim.
- **Range holding:** the inspector is placed exactly at R; the range channel's centimetre noise is far inside every admissible lens's depth of focus and is not applied.
- **Co-boresight:** the thermal camera is placed at the pose eye; its mount offset of about a decimetre beside the telephoto is not modelled in the sweep and is modelled in damage_detection_v2.
