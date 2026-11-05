# Render Fidelity Regression

This study owns future experiments for one scientific question. Weeks are navigation, not payload owners.

## Contents

- [1. Question](#1-question)
- [2. Protocols](#2-protocols)
- [3. Experiments](#3-experiments)
- [4. Findings](#4-findings)

## 1. Question

State the next accepted question in a protocol before opening an attempt. Do not treat a calendar week as the question.

## 2. Protocols

Author protocols under `protocols/` as they are ratified. An empty protocol directory means no new protocol is accepted yet.

- **`protocols/golden_set_design_v1.md`:** G1-18, the regression design: golden views, image-difference and embedding thresholds, each a documented knob; experiment `experiments/golden_set_design.yaml`.
- **`protocols/paired_render_v1.md`:** G1-27, whether each RTX mode is held at launch and how the fast lanes pair with the reference; experiment `experiments/paired_render_v1.yaml`.
- **`protocols/lane_film_v1.md`:** one camera move through the path tracer and the RTX fast lanes; experiment `experiments/lane_film_v1.yaml`.
- **`protocols/raster_verdict_v1.md`:** G1-27, which lanes rasterize primary visibility, read from each lane's GPU work under controls; experiment `experiments/raster_verdict_v1.yaml`.
- **`protocols/lane_fixtures_v1.md`:** G1-27, every lane's edges and depth over the field of view at every published range against plan section 3.2's bars; experiment `experiments/lane_fixtures_v1.yaml`.
- **`protocols/raster_tradeoff_v1.md`:** G1-27, every lane's fidelity against the path tracer, split into material and renderer parts, and its cost; experiment `experiments/raster_tradeoff_v1.yaml`.
- **`protocols/lane_explainer_v1.md`:** G1-27 and G1-15S, how each of the seven main lanes finds what the camera sees on the current JWST release, shown in a pixel window, the rasterizers' buffers and build-up, the ray tracers' ladders, the traces, the fixture edges, a scorecard and a seven-lane film; experiment `experiments/lane_explainer_v1.yaml`.
- **`protocols/render_throughput_v1.md`:** plan section 8.2, valid frames per GPU-hour, memory, startup overhead and bytes per sensor sample for the proposed configurations; experiment `experiments/render_throughput_v1.yaml`.
- **`protocols/validation_renders_v1.md`:** the weeks 1 to 6 validation renders adapted as a stage of the target build; experiment `experiments/validation_renders_v1.yaml`.
- **`protocols/mission_scene_validation_v1.md`:** G1-14, the declared validation views of each target release rendered through the published mission scene for every recorded target and scenario combination, with sidecars, dispositions and scenario differences against a measured repeat; experiment `experiments/mission_scene_validation_v1.yaml`.
- **`protocols/floodlight_attribution_v1.md`:** G1-14, the inspector's floodlights switched on and off over healthy JWST's declared views under path-tracer setting arms, read on eight-bit and unclipped colour, to attribute the mission scene's darkening; experiment `experiments/floodlight_attribution_v1.yaml`.
- **`protocols/lod_anomaly_fidelity_v1.md`:** G1-17, every labeled root of `jwst_anomaly_scenes` v2 rendered under the reference and the three decimation overlays, with protected points, published-mask parity and per-anomaly mask IoU, deletion and resolvability against the reference; experiment `experiments/lod_anomaly_fidelity_v1.yaml`.

## 3. Experiments

Private attempts live under scratch. Accepted evidence is published into records, never into this README.

## 4. Findings

Findings cite stored artifacts. This file carries no measured values and no placeholder results.
