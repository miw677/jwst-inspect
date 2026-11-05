# Inspector V2 Baseline V1

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Conditions](#3-conditions)
- [4. Measurements](#4-measurements)
- [5. Acceptance](#5-acceptance)
- [6. Limits](#6-limits)

## 1. Question

What the published v2 inspector actually sees on the shadow side of its targets through its own navigation camera, with its floodlights off and aimed, at the exposure its camera record declares for sunlit work and at the exposure its floodlight requirement derives for shadow work. This is the honest baseline any inspector v3 claim must beat (inspector v3 plan, Phase 0), task cards G1-23, G1-14 and G1-27.

## 2. Inputs

- **Scene:** the published mission scene v3, read through the aim candidate written by `tools/observatory/mission_scene_aim_candidate.py`, which adds an `inspector_pose` variant per pose (camera boresight on the target point, every lamp gimbal on the same point, verified on the composed stage) and a `lamps` variant (on, or every floodlight invisible).
- **Poses:** six survey-phase body positions per target from the recorded encounters, at least 120 degrees from the preset Sun as seen from the target centre, spaced evenly through the eligible steps (`tools/observatory/inspector_survey_poses.py`). JWST uses `sunshield_backlit`, Roman uses `grazing_relief`.
- **Camera:** the v2 navigation camera record (sensor, 16 mm lens, mount and pupil clearance), half resolution in each axis.

## 3. Conditions

Every pose renders four frames, paired on the same pose: lamps off and on, crossed with the daylight exposure (the camera record's resolved setting) and the shadow exposure (the floodlight requirement's widest aperture and blur-limited time). The launch f-number is fixed, so each setting renders as its equivalent exposure time.

## 4. Measurements

- **Per frame:** labelled-surface share, dark fraction (luma below one eight-bit quantum, the mission scene validation definition), lit fraction, clipped fraction, subject median, inspector share.
- **Paired:** for each pose and exposure the change in dark fraction from lamps off to on; the share of the daylight-dark surface that the shadow exposure with lamps on lifts above the dark level; the HdrColor lamp gain on that surface.
- **Intervals:** paired bootstrap over poses within each target at the declared confidence level, seeded with the project seed.

## 5. Acceptance

- **VB-01:** every frame rendered path traced at the declared samples.
- **VB-02:** the aim candidate's composed camera and lamp errors are within its tolerance for every pose.
- **VB-03:** every rendered pose matches its declared camera pose and variant selections.
- **VB-04:** the lamps emit in RTX: in the shadow exposure, lamps on raise HdrColor over at least the declared share of labelled surface in every pose.
- **VB-05:** every condition of every pose has a dark-fraction reading.

The dark fractions and the lamp effect are findings, not criteria.

## 6. Limits

- No sensor noise, read noise or motion blur model; the dark level is the quantization floor of the eight-bit linear buffer.
- The Roman poses come from an encounter flown against Roman scene v3 and render on scene v4, whose frame shares the origin; the release frames differ by the rebuilt geometry only.
- The v2 lamps render at the RTX intensity the published asset authors, which lamp_photometry_v1 measured at 0.32 of their rating.
