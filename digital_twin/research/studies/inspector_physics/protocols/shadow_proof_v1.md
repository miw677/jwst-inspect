# Shadow Proof V1

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Conditions](#3-conditions)
- [4. Measurements](#4-measurements)
- [5. Acceptance](#5-acceptance)
- [6. Limits](#6-limits)
- [7. Amendment: Section Survey](#7-amendment-section-survey)

## 1. Question

Whether the inspector v3 payload images the shadowed side of JWST and Roman better than the published v2 inspector, and better than Group 3's L0 lighting state applied to v2, on the same recorded survey poses and the same surface (inspector v3 plan, Phase 4), task cards G1-23, G1-14 and G1-27. The conditions, metrics and comparisons below are fixed before any frame of this experiment renders.

## 2. Inputs

- **Scene:** the published mission scene v3. JWST renders the current fault pack's `combined_full` scene (`jwst_anomaly_scenes` v3, added by the aim candidates as a scenario variant, since the mission scene v3 composes v2) so the authored damage is in the frames; Roman renders its published target.
- **Poses:** the six shadow-side survey poses per target from `inspector_v2_baseline_v1` (JWST `sunshield_backlit`, Roman `grazing_relief`). Each JWST pose points at the centroid of the authored crater, perforation and tear sites that the same pose's navigation frame in the v2 baseline run sees, inside its frame and at its depth, so the damage that pose can see is inside the telephoto field; a pose that sees none, and every Roman pose, points at the bound centre. The structural test showed the crater centroid hidden behind thermal blanket from the first pose, which is why the pointing follows what each pose sees.
- **Aim candidates:** two layers written by `tools/observatory/mission_scene_aim_candidate.py`: the published v2 inspector with its navigation camera on the target point and a `lighting_state` variant carrying Group 3's L0 fills, Sun, StarDome and lamp power copied from Group 3's own files; and the v3 build's asset with its port telephoto camera on the same point and a `spots` variant.
- **Payload:** the v3 build's engineering record and the payload trade's selection (telephoto exposure, strobe pulse); the sensor's full well and dark noise from the pinned datasheet values.

## 3. Conditions

- **A:** v2 navigation camera, floods off, published lighting, daylight exposure.
- **B:** v2 navigation camera, floods on and aimed, published lighting, shadow exposure.
- **C:** v3 telephoto, floods off, strobed spots on, published lighting, the strobe-limited exposure at the telephoto's widest aperture.
- **D:** v3 telephoto, the same lighting as C, an HDR bracket from the daylight-equivalent exposure up to C's in steps of at most the declared stop spacing, merged in radiance.
- **E:** the LWIR channel and the flash lidar. The trade rejected the lidar (D-apmc5-656); the LWIR channel is not rendered in this run and is recorded as such.
- **F:** v2 navigation camera, Group 3's L0 lighting state (six fills at its session multipliers, Sun at 66,050 lux, StarDome at 2,000) with the floods on at Group 3's lamp power, daylight exposure.

## 4. Measurements

- **Region:** the target surface inside the telephoto frustum: on the navigation frames, the labelled pixels whose world points project inside the telephoto frame and agree with the telephoto's own depth there; on the telephoto frames, every labelled pixel.
- **Dark fraction:** share of region pixels below one eight-bit quantum; for D, share no bracket frame measures.
- **SNR:** median over the region of the shot and dark-noise SNR of the sensor signal, the linear frame value taken as a share of the full well; for D, the best unclipped bracket frame per pixel.
- **GSD:** median over the region of range times the native pixel pitch over the focal length.
- **Damage resolvability (JWST):** for every authored `combined_full` site with coordinates and a size: inside the frame, visible at the depth buffer, lit above the dark level and with SNR at least the declared floor, and at least the inspector specification's resolvable pixel count across at the native GSD.
- **Coverage cost:** telephoto frames needed to cover the solid angle of target one navigation frame sees.
- **Lighting state:** a hash of every composed light's visibility, intensity, power, exposure, colour and transform per view.
- **Intervals:** paired bootstrap over poses within each target, seeded with the project seed, for C, D, B and F against A and for C and D against B.
- **Proof rule:** the improvement of C or D over A is proven on a metric when its paired interval excludes zero in the improving direction and its mean meets the target set before rendering: a dark-fraction drop of at least 0.10 on each target and a gain of at least one resolvable JWST damage site per pose (`SP_TARGET_DARK_REDUCTION`, `SP_TARGET_RESOLVABLE_GAIN`). A failed target is reported as failed.

## 5. Acceptance

- **SP-01:** every frame rendered path traced at the declared samples.
- **SP-02:** both aim candidates hold the camera and lamp aim within tolerance for every pose.
- **SP-03:** every frame matches its declared pose and variant selections.
- **SP-04:** every pose has a non-empty region on the navigation and telephoto frames.
- **SP-05:** the spots emit in C: the telephoto region carries signal above the dark level with floods off.
- **SP-06:** every condition of every pose has dark-fraction, SNR and GSD readings, and the lighting-state hash differs between the condition lighting states.
- **SP-07:** every section survey frame rendered path traced at the declared samples from its declared pose and variant selections, and both section candidates hold their aim (Section 7).
- **SP-08:** every declared section is seen in its own navigation and telephoto frames (Section 7).

The comparisons are findings, not criteria.

## 6. Limits

- Frames render at half the sensor in each axis; GSD and resolvability use the native sensor.
- Sensor noise enters the SNR analytically from the frame value; the frames themselves carry no noise.
- Condition F keeps the v2 aim of this experiment; Group 3's own lamp aim and raster tone curve are not reproduced.
- The LWIR channel is not rendered here.

## 7. Amendment: Section Survey

Added on 2026-10-24 after the first full run (`shadow_proof_v1__20261024T223943Z__apmc5__0e209e`), before any section frame was rendered. The section survey is descriptive: it shows each labelled part of the targets through every camera and lighting state, and it does not enter the proof rule, the intervals or the verdicts.

- **Sections:** the declared semantic classes of each target (`SP_SECTIONS_JWST`, `SP_SECTIONS_ROMAN`): on JWST the primary mirror segments, secondary mirror, sunshield membranes, spacecraft bus, solar array and antenna dish; on Roman the primary mirror, solar array sunshield, high-gain antenna, spacecraft bus, instrument module and aperture cover.
- **Viewpoint:** for each section, the inspector sits at its target's mean survey range from the section's bound centre, along whichever of the six axes and eight diagonals sees the largest projected share of the section: area-weighted points on the section, each counted when a ray from the candidate eye reaches it unoccluded and weighted by how squarely the ray meets its face, cast on the device with Warp. The camera aims at the seen point nearest the line of sight through the bound centre.
- **Conditions:** A and B on the v2 navigation camera as in Section 3; Z, the v3 telephoto at its daylight-equivalent exposure with floods and spots off, the zoom without its own light; C and D as in Section 3.
- **Measurements:** on each frame the section's own labelled pixels, without the inspector: dark fraction, median SNR, the share at the SNR floor, GSD and clipped share, defined as in Section 4. The navigation frames also carry the telephoto field at the aim range.
- **Order:** the section frames render after the proof's comparisons, with the proof's frames released from the device first.
