# Raster Tradeoff Protocol V1

G1-27 asks whether the project's fast lane is worth following given what it costs in accuracy and what it saves in time. raster_verdict_v1 established which lanes rasterize primary visibility and which trace it; this protocol measures, on the release scene and the retained views, how far each lane's frame is from the reference path tracer, which part of that distance is the material model and which is the renderer, what each Real-Time effect and each reconstruction setting contributes, and what each lane costs per valid frame.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

A rasterizing lane renders the release scene at a fraction of the reference's cost, and its distance from the reference on the inspection-relevant regions (the gold mirror, the sunshield and the bus) is separable into a material-model part, measured by the path tracer rendering the UsdPreviewSurface variant, and a renderer part, measured against that same variant. The Real-Time lanes sit between the two, and the effect ablation and reconstruction ladder name which of their passes buy which part of their fidelity at what cost.

## 2. Conditions

- **Scene and views:** the pinned release `jwst_inspect_scene` version v1_1 and its twelve retained validation views, under each of its three lighting presets with each preset's retained exposure, at the retained 1920 by 1080 frame.
- **Lanes:** the reference path tracer on the MDL materials; the path tracer on the UsdPreviewSurface variant; Real-Time 2.0; Real-Time Legacy as held, through its reconstruction ladder (Ray Reconstruction off, DLSS Quality, DLAA, anti-aliasing off with the limited-operation lock lifted, and both together) and through its effect ablation (reflections, translucency, indirect diffuse, ambient occlusion and shadows each off, and direct light alone); Minimal at full material evaluation; Hydra Storm and nvdiffrast on the UsdPreviewSurface variant.
- **Settling:** temporal lanes are captured after the settle frames raster_verdict_v1's settling table shows they need, at a still pose.
- **Noise floor:** the reference renders every view twice in separate launches, so a lane's distance is read against the reference's own repeat distance.
- **One preview material for every preview lane.** The release's `materialModel` preview variant wires its bump maps, grayscale height maps and one colour reflection map, into the UsdPreviewSurface `normal` input, which expects a tangent-space normal map; decoded as normals they point into the surface on the mirrors and tilt every other surface. Storm and nvdiffrast apply the input and the path tracer does not appear to, so every preview lane (the path tracer on preview, Storm and nvdiffrast) renders the variant with those connections dropped in its wrapper, and a diagnostic lane, the path tracer with them kept, measures what RTX does with them. The diagnostic lane is kept out of the decomposition and the trade-off.
- **One display transform.** RTX writes its frame linear in radiance under the Linear tonemap operator, at a ratio to the exposure-gain model that `lane_fixtures_v1` measures on Lambert targets of known albedo. Because this stage's presets use their own exposure times and f-number, the reference renders that stage's fixture stage at the nearest range once per preset exposure, and the ratio it shows there, cross-checked against the certificate's, multiplies each preset's model gain. The certificate must be for the same release and must read the reference as linear. Storm and nvdiffrast radiance is exposed with that gain and clamped to eight bits without an sRGB transfer, so a raster lane's distance from the reference is its rendering and not an exposure or encoding difference.
- **Cost:** every lane's renderer time per view and delivered time per view, its peak device memory and its first-use compile, with a card census, alone on the card; the renderer time is also measured at the sensor's 2464 by 2056.

## 3. Metrics

- **Appearance:** mean absolute pixel difference, structural similarity, worst-tile mean absolute difference and ResNet-50 embedding distance from the G1-18 regression suite, on the device, each lane against the reference and against the path tracer on the preview variant.
- **Regions:** mean absolute difference inside the reference's semantic regions for the primary mirror segments, the sunshield membrane and the spacecraft bus, the target and background split, and the saturated fraction.
- **Parity:** label agreement where a lane writes labels, coverage agreement and median and 99th-percentile depth difference against the reference.
- **Decomposition:** for each preview lane, the material part is the path tracer on preview against the reference; the renderer part is the lane against the path tracer on preview.
- **Cost:** seconds per view in the renderer and delivered, valid frames per GPU-hour, peak device memory and first-use compile per lane. A view preceded by exposure settle steps is left out of the timing medians, because an accumulating renderer samples through those steps and its timed render then misses part of the view's cost.

## 4. Acceptance

- Every lane renders every view under every preset, both reference repeats are present, and every buffer is retained.
- Every lane's appearance distance is reported beside the reference repeat floor; a lane whose distance is within that floor is indistinguishable from the reference at this sample count and is reported so, not as better.
- The trade-off table carries every lane with its fidelity and cost, and the Pareto figure is drawn from it with its sidecar; no lane is dropped from either.
- Where no bound preview material connects a normal input, the nvdiffrast drop and keep variants deliver bit-identical frames on every view; the two Storm variants rendered back to back deliver identical frames, with Storm's launch-to-launch variation measured by rendering each variant twice and reported beside the run's pair; and the path tracer's pair is reported beside the reference repeat floor. A pair outside those bounds stops any claim that the published lane ids carry the fixture certificate of the drop lanes.
- Every detail wrapper wires as many detail normal maps as the release's materials declare in `material:detailNormalMap`, and each detail lane is reported against its flat lane overall and inside the classes those materials dress.

## 5. Evidence

- Sealed under `records/runs/render_fidelity_regression/<attempt_id>/`: every capture report and buffer, the embeddings and their ledger, the per-view comparison table, the decomposition, the ablation and ladder tables, the cost table, the trade-off table and the figures with their sidecars.
- The executed proof set under `docs/notebooks/raster_tradeoff_v1_full_<attempt>`.

## 6. Revisions

- **v1, 2026-09-28:** first version.
- **v1, 2026-09-28, before any run:** the raster lanes' display follows RTX's measured linear frame and its gain measured on the fixtures at each preset's exposure, instead of an sRGB-encoded frame under the model gain, and the view after an exposure settle is left out of the timing medians; `lane_fixtures_v1` test job 8250 and job 8254 showed both, and its path tracer's first view timed 0.08 s against 6 to 10 s for the others.
- **v1, 2026-09-28, before any run of record:** the test run (job 8289) showed Storm and nvdiffrast rendering the sunlit gold mirror black where the path tracer on the same preview variant renders it bright; the backplane pixels face the sun (median N·L 0.53) and 234 of 256 rays toward the sun reach it (`work/sun_occlusion.json` of attempt `raster_tradeoff_v1__20260929T001847Z__apmc5__2dad5b`), and the variant's 39 UsdPreviewSurface normal inputs read bump maps whose decoded normals point into the surface on the mirrors. The preview lanes now drop those inputs and the diagnostic lane keeps them.
- **v1, 2026-09-29, JWST v2 and Roman v3:** the stage re-runs on the current versions, JWST v2 by default and Roman v3 (`/data/shared/assets/digital_twin/roman_inspect_scene/versions/v3/roman_inspect_scene_v3.usda`) through `DT_TRADEOFF_RELEASE_STAGE`, `DT_TRADEOFF_RENDERS_ROOT`, `DT_TRADEOFF_FIXTURE_CERTIFICATE`, `DT_TRADEOFF_REGION_CLASSES=primary_mirror,solar_array_sunshield,spacecraft_bus` (Roman has no segmented-mirror or sunshield-membrane class) and a lane list without the detail lanes. Every preview lane renders with its normal inputs dropped and kept, and the JWST v2 run adds three diagnostic lanes that wire each material's declared detail normal map into its preview normal input, for OI-16; section 6.6 of the notebook reports both. The v1.1 run of record (job 8328, attempt `raster_tradeoff_v1__20260929T004513Z__apmc5__03e48c`) stays the record for v1.1.
- **v1, 2026-09-29, after the JWST v2 run of record:** the equality bullet required every raster pair to be bit-identical, but Storm is not bit-deterministic between launches. The JWST v2 run of record (job 8488) showed the Storm drop and keep frames differing at isolated pixels on 20 of 36 views, while nvdiffrast's pair is bit-identical. Rendering each Storm variant twice on the sunshield-backlit preset (`analysis/storm_repeat_diagnostic.py`, job 8492, `outputs/diagnostics/storm_repeat/sunshield_backlit/storm_repeat.json` of attempt `raster_tradeoff_v1__20260929T171257Z__apmc5__6fff88`) gave 0 between the two variants launched back to back, 0 and 1 differing pixels between back-to-back repeats of one variant, 9 between a repeat and that variant's run-of-record capture, and 93 between the two variants' run-of-record captures. The normal inputs therefore change nothing in Storm, and the run's differences come from launch to launch. The bullet now holds nvdiffrast, the published arm, to bit identity on the run itself and Storm to identity when its variants are launched back to back.
