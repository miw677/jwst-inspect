# Paired Replay V1

Render fidelity regression study, task card G1-27, the October 16 paired pilot.

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Method](#3-method)
- [4. Acceptance](#4-acceptance)

## 1. Question

When one fixed trajectory is replayed through the path tracer, RTX Real-Time and the nvdiffrast rasterizer, do the labels and the camera state agree frame by frame, and how far does each arm move against its own identical repeat?

## 2. Inputs

- **Trajectory:** the JWST survey arc of a sealed `mission_scene_consumer_v1` run: its telemetry rows, its session root over the published `mission_scene` v2 and the camera intrinsics of its sidecars.
- **Arms:** `pt_mdl`, `legacy` and `nvdiffrast_preview` from `config/lanes/raster_lanes_v1.yaml`, rendered through `dtlib.raster.capture_lane`.
- **Specification:** `interface/v2/inspector_spec_v1_1.yaml` for the shutter, camera exposure and sensor latency.

## 3. Method

- **Captures:** every arm renders every frame twice at the consumer run's resolution and samples.
- **Labels:** per frame, the share of the union of target pixels whose class name agrees between two frames.
- **Depth:** median and 95th-percentile absolute difference over pixels both frames see.
- **Camera state:** each arm's rendered camera position against the telemetry row.
- **Tolerances:** the repeat-against-repeat scores of each arm are its reproducibility tolerance.
- **Record:** the settings lock names every arm's declared lane, the stage digest, the frame and the exposure; the sensor record states the global shutter, derives the blur the survey speed makes at the camera exposure, and names the specification's latency.

## 4. Acceptance

- **PR-01:** every arm renders every frame twice.
- **PR-02:** every arm renders from the telemetry camera within `REPLAY_POSE_TOLERANCE_M`.
- **PR-03:** every arm's labels agree with the reference on at least `REPLAY_LABEL_AGREEMENT_MIN` of target pixels in every frame.
- **PR-04:** every arm's repeat yields a finite tolerance.
- **PR-05:** the settings lock and the sensor record are written.
