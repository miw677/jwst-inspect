# Mission Scene Consumer V1

Reuse and reproduction study, task cards G1-09 and G1-25.

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Method](#3-method)
- [4. Acceptance](#4-acceptance)

## 1. Question

Does the published mission scene, read as a consumer reads it, produce synchronized image and telemetry samples and a sensor-fed replay for both targets, and does the Roman camera rig render through it?

## 2. Inputs

- **Package:** the published `mission_scene` version named by `MISSION_PACKAGE`, never `current/`.
- **Kinematics:** `SURVEY_CAPTURE_RATE_HZ` from `config/common/mission_envelope.yaml` and `survey_speed_m_s` from each target's `config/observatory/encounter_<target>.json`, the sources the mission contract cites.
- **Rendering:** the resolution and samples of the published v2 validation renders, and the exposure each release measured for the preset in its `lighting_exposure_v1.json`.

## 3. Method

- **Integration:** every combination the package records is reopened through variant selection alone and rechecked.
- **Arc:** each target's sensor starts just outside the inspector's bound on its line to the shell centre and advances about the up axis by the angle the survey speed covers in one capture period; each frame has one telemetry row with time, position, velocity, range and lighting.
- **Render:** one Kit launch per target under RTX path tracing renders the arc, an operator view from behind the inspector and, for Roman, the twelve views of `config/targets/roman/camera_rig.yaml`.
- **Replay:** the frames are read back in telemetry order and matched to their sidecars.

## 4. Acceptance

- **MC-01:** the published root matches its recorded digest and every combination recomposes.
- **MC-02:** every launch reports `MEASURED`.
- **MC-03:** every frame's camera position matches its telemetry row within `MISSION_POSE_TOLERANCE_M` and every time step equals the capture period within `MISSION_TIME_TOLERANCE_S`.
- **MC-04:** every frame shows the target above `MISSION_MIN_TARGET_FRACTION` with a median target depth between the telemetry range to the shell centre less and plus the target's keep-out radius, since every target surface lies inside its keep-out shell.
- **MC-05:** every Roman rig view carries at least two classes and every mirror view shows the primary mirror.
- **MC-06:** every frame renders in the published root's metres per scene unit, within `MISSION_UNIT_RTOL`.
- **Revised October 9:** run 726b3d of job 12579 passed MC-01 to MC-05 while its session roots carried no stage metadata, so Kit opened them at the 0.01 metres per unit fallback and every depth read about 0.23 m against a 25.7 m range. The session root now restates the root's units, up axis and default prim, MC-04 bounds the depth from both sides and MC-06 checks the units each capture reports.
- **Revised October 11:** the consumer reads `mission_scene` v3 by default and finds each target's release root by name pattern. The arc and operator launches calibrate their exposure with a ladder on their own first view, bracketed by the target layer's `EXPOSURE_LADDER` where it declares one (Roman V004: a 32 s ceiling) and otherwise by the common one; the rig keeps the release's measured exposure. The first v3 runs failed MC-02 on Roman's operator view: its subject median was 0.0165 at the common 2 s ceiling (job 13572) and 0.0173 at a 32 s ceiling (job 13578), falling with each ladder step whatever the exposure, because the camera sat 1.87 m behind an inspector whose 1.689 m bound filled the whole field and whose back is unlit on Roman v4. The operator camera now sits 1.35 standoff radii behind the inspector (`MISSION_OPERATOR_BACKOFF`), which keeps the inspector within half the camera's half-field on both targets.
