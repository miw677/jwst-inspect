# Damage Detection V1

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

Whether the inspector v3 payload finds JWST damage that the published v2 inspector cannot, at the distances the inspector actually works from, judged by the fault pack's own observability rule (task cards G1-23, G1-24 and G1-27). The earlier shadow proof answered whether light reaches a surface; this experiment answers whether real authored damage becomes visible. The sites, distances, pose rule, conditions, scoring rule and target below are fixed before any frame of this experiment renders.

## 2. Inputs

- **Scene:** the published mission scene v3 with JWST selected. Two scenario variants are added on `/World` by the aim candidates: the current fault pack's (`jwst_anomaly_scenes` v3) flagship `combined_full` healthy root and its labelled damaged root. Both compose the current JWST release (`jwst_inspect_scene` v2) the pack pins.
- **Truth:** `combined/combined_full/truth/simulator_truth.json` of the pack, one record per drawn site with its centroid, surface frame, host prim, anomaly prim and size. Every record's position and size is checked against its row in the pack's `labels/damage_labels.csv` before use.
- **Lines of sight:** the pack's own declared survey view of each site (`views.json`, `<site>_survey`), which fixes the side the family capture is seen from and its angle to the surface.
- **Inspectors:** the published v2 inspector the mission scene composes, and the v3 build package of `inspector_v3_build_v1` (job 25882), the package publication request `46bf578f` carries.
- **Distances:** the contract's standoff shell and keep-out shell (`interface/v2/label_zone_contract_v1.yaml`), and the recorded survey ring: the mean range of the recorded JWST survey poses of the native encounter about their own target centre.
- **LWIR:** the pack's LWIR record (`REPRODUCE.json`): the sealed CP3 thermal record, the rule of record and the boundary case, from which `dtlib.lwir_scene.LwirScene` rebuilds the pack's LWIR scene; the v3 package's inspector sheet supplies the LWIR camera.

## 3. Sites & Poses

- **Sites:** every drawn record of the flagship scene: 7 micrometeoroid craters on primary mirror segments, 9 perforations of sunshield layer 1 and 3 tears of sunshield layer 1. Sites smaller than `DD_CONTROL_SIZE_M` (the two 2.3 micrometre craters) are negative controls: rendered and scored like the rest, never counted as findings, and required never to be visible.
- **Distances:**
  - the survey ring: the inspector on the sphere of the recorded survey range about the survey poses' target centre;
  - the standoff shell: the inspector on the contract's standoff sphere about the contract's centre.
- **Pose rule:**
  - For each site and distance, the inspector body sits where the pack's declared survey line of sight from the site crosses that sphere.
  - Its camera's boresight is on the site centroid, so the damage is at the centre of the frame.
  - If the angle between the line of sight and the site's outward normal (the side the line lies on) is below `DD_MIN_OFF_SPECULAR_DEG`, the line is tilted to that angle so the strobe glint from a mirror misses the lens.
  - The segment from the pose to the site is ray cast on the device with NVIDIA Warp against every visible surface triangle of the healthy scene, zone volumes excluded. It is clear when its first hit lies within `DD_LOS_TOLERANCE_M` of the site.
  - A blocked line rotates about the outward normal, keeping its angle, in steps of `DD_AZIMUTH_STEP_DEG` alternately to either side, until a clear line is found. A site with no clear line at a distance is recorded as occluded there, with the first hit's prim and distance as evidence.
  - Every pose lies outside the contract keep-out shell.

## 4. Conditions

Each site renders in its family capture preset from the pack's `lighting_presets.json`: `mirror_specular` for craters, `sunshield_backlit` for perforations and tears. Craters also render under `DD_SHADOW_PRESET` (`sunshield_backlit`), the pack's shadow confounder, the flight state in which the sunshield shades the mirror.

- **A:** v2 navigation camera, floods off, daylight exposure.
- **B:** v2 navigation camera, floods on and aimed at the site, shadow exposure.
- **Z:** v3 telephoto, floods and strobes off, the daylight-equivalent exposure at the telephoto's aperture: the zoom without its own light.
- **C:** v3 telephoto, floods off, strobes on, the strobe-limited exposure.
- **D:** v3 telephoto, as C, the HDR bracket from the daylight-equivalent exposure up to C's in steps of at most `DD_HDR_STEP_STOPS`. D is visible when any of its frames, or C, is visible.
- **L:** v3 LWIR camera from its own mount at the same pose, through the pack's LWIR scene under its rule of record.

Every visible-band view renders twice, healthy and damaged, with an identical camera, exposure and lighting, at the full native sensor of 2464 by 2056, path traced at the published 128 samples with the release contract's denoiser on (`RENDER_DENOISER` of the common pipeline layer), the state of the fault pack's own scored renders.

## 5. Scoring

- **Visible-band rule:** `programs.anomaly_visibility.measure_pair` runs unchanged on each healthy and damaged pair with the site's truth record. It refuses unmatched pairs, measures the true footprint, and classifies each capture as `visible`, `below_resolution` (projected footprint under 2 px), `unresolved`, `occluded` or `out_of_frame`. This is the rule the fault pack's atlas uses.
- **LWIR rule:** the pack's LWIR verdict (contrast against the measured noise at `DT_LWIR_DETECT_SIGMA`, unsourced and sampling-capped windows reported as such).
- **Best of a vehicle:** v2's best is visible in A or B; v3's best visible-band is visible in Z, C or D. LWIR is reported beside them and does not enter the target.
- **Counts:** per family, distance and preset, the number of non-control sites each condition and each vehicle's best finds.

## 6. Pre-Registered Target

At the standoff shell, under each site's family preset, in each family `f` with `N_f` non-control sites, v3's best must find at least `min(N_f, v2_f + DD_TARGET_GAIN)` sites, where `v2_f` is the number v2's best finds and `DD_TARGET_GAIN` is 1. A family that v2 already finds completely must be found completely by v3. The target is met only when it is met in every family; otherwise the report recommends dropping or redesigning v3. The survey ring, the shadow preset and the LWIR channel are findings reported with their counts, not part of the target.

## 7. Acceptance

- **DD-01:** every frame rendered path traced at the declared samples, every declared view present.
- **DD-02:** both aim candidates hold the camera aim within tolerance at every pose.
- **DD-03:** every frame matches its declared pose and variant selections, the scenario being the only difference within a pair.
- **DD-04:** every pair of every site, distance, preset and visible-band condition has a `measure_pair` verdict.
- **DD-05:** every site is in frame for every camera at both distances, or is recorded as occluded with its ray evidence.
- **DD-06:** every pose lies outside the keep-out shell and carries its line-of-sight record.
- **DD-07:** no negative control is visible in any condition, distance or preset.
- **DD-08:** every non-control site has an LWIR verdict at both distances.
- **DD-09:** both vehicle-sheet renders are path traced at the declared samples.
- **DD-10:** the granted card's uncorrected ECC count did not rise during the run.

The detection counts and the target are findings, not criteria.

## 8. Vehicle Sheet

In its last launch, the experiment renders v2 and v3 from the same front three-quarter view at the full sensor. The vehicle fills the frame (`DD_SHEET_FILL` over its bound sphere). Lighting is the mission Sun over the camera's shoulder plus a dome fill carrying `DD_SHEET_FILL_FRACTION` of the Sun's illuminance, labelled presentation lighting and used only for this sheet. The vehicle's own lamps are off. The engineering record places every new part's callout by projecting its mount through the rendered camera.

## 9. Limits

- The pose rule follows the pack's declared line of sight; a site seen from another side may score differently.
- One render per pair; the repeat-marginal rule of the pack is not applied, so a visible verdict near the contrast threshold is reported as measured, not as marginal.
- The LWIR chain is the pack's Warp sensor model, not a path-traced thermal render.
- The ranges and the lighting are simulation states; no flight claim.
