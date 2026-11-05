# G1-14 Render Cost And Configuration Update

- **For:** Justin Wei, who receives G1-14's scientific render-cost and configuration updates, G1-18's paired rendering evidence and G1-27's pilot evidence by October 16.
- **From:** our team (Digital Twin), task cards [G1-14](http://jwst-ws:3970/gittemu/task/G1-14), [G1-18](http://jwst-ws:3970/gittemu/task/G1-18) and [G1-27](http://jwst-ws:3970/gittemu/task/G1-27), owner Sarthak Baral.
- **As of:** the current releases (`jwst_inspect_scene` v2, `roman_inspect_scene` v4, `mission_scene` v3) and the mission scene validation run of record, job 14800 (October 14, 2026).

## Contents

- [1. Summary](#1-summary)
- [2. Validation Render Configuration](#2-validation-render-configuration)
- [3. Render Cost](#3-render-cost)
- [4. Configuration Changes Since October 10](#4-configuration-changes-since-october-10)
- [5. Paired Rendering And Pilot Evidence](#5-paired-rendering-and-pilot-evidence)
- [6. What This Does Not Cover](#6-what-this-does-not-cover)
- [7. Evidence](#7-evidence)

## 1. Summary

- **Contract:** every current release renders its validation set under one contract: 12 declared views per lighting preset, 1920 by 1080, 128 samples, path traced with the OptiX denoiser, linear tone mapping at a fixed exposure per preset, and five annotators. `mission_scene` v3 now has a set of its own, under the same contract.
- **Cost:** the per-GPU-hour figures for booking remain those of the G1-27 render cost report (`docs/reports/g1_27_render_cost.md`), 550.6 validation frames per GPU-hour on the admin card. On 6 slices of the team card, the mission scene set ran 540.8 valid frames per job-hour with two workers.
- **Changes since October 10:**
  - Frames rendered through the mission scene differ from the target release's frames while the inspector's floodlights are on.
  - A launch with a cold shader cache costs 249 to 310 s more and is not admissible.
  - A worker needs 8,400 MiB.

## 2. Validation Render Configuration

These values are read from each release's `validation_renders/<preset>/capture_report.json`, and for the mission scene from its run of record.

- **Frame:** 1920 by 1080, 128 samples per pixel in one Kit iteration, renderer `PathTracing`, OptiX denoiser on, multi-GPU off.
- **Tone mapping:** linear (tonemap op 1), film ISO 100, f-number 5.0, responsivity 1.0, sRGB-to-gamma on, histogram off. The exposure time is fixed per preset, calibrated by the release on its calibration view.
- **JWST v2 exposure:**
  - `grazing_relief`: 2.44e-4 s, calibrated on `secondary_instrument_side`.
  - `mirror_specular`: 9.77e-4 s, on `three_quarter_upper`.
  - `sunshield_backlit`: 9.77e-4 s, on `three_quarter_lower`.
- **Roman v4 exposure:**
  - `grazing_relief`: 4.88e-4 s, calibrated on `sunshield_closeup`.
  - `mirror_specular`: 4.88e-4 s, on `secondary_instrument_side`.
  - `sunshield_backlit`: 1.95e-3 s, on `mirror_face_on`.
- **Annotators:** `rgb`, `distance_to_camera`, `normals`, `semantic_segmentation`, `instance_segmentation`, one sidecar and labels file per frame.
- **Software:** Kit experience `isaacsim.exp.base.kit` in the pinned image `/data/shared/containers/isaac-sim-6.1.0.sqsh`; the lighting preset is a variant on `/World/Environment`.
- **Mission scene:** `mission_scene` v3 composes `jwst_inspect_scene` v2 and `roman_inspect_scene` v4 unchanged, adds the inspector, and selects target and scenario through variants. Its validation set renders each release's declared views under the same contract, with the release's exposure for each preset (`docs/findings/g1_14_mission_scene_validation_finding.md`).

## 3. Render Cost

- **For booking:** the G1-27 report's figures on the admin card:
  - 6.538 s per validation frame, 550.6 frames per GPU-hour, 41.2 s Kit start (job 13043).
  - 14.12 s and 255.0 frames per GPU-hour at the inspector sensor frame.
  - Both are set by the card's power governor, as that report explains.
- **Mission scene validation set (job 14800):**
  - Team card, 6 slices, two capture workers: 204 valid frames in 1,358.1 s of capture, 540.8 per job-hour.
  - Per frame: a median 4.6 s delivered and 3.8 s (JWST) or 4.0 s (Roman) in the renderer, per worker while the other ran.
  - Per launch of 12 views: 107 to 111 s median, including a 30 s Kit start.
- **Shipped release sets:** JWST v2's three launches took 193 to 200 s each, at a median 9.6 to 10.3 s per view, with four capture owners at once in the release gate. Roman v4's took 133 to 138 s, at 5.7 to 6.0 s per view.
- **Memory per Kit process:** JWST v2 7,355 MiB, Roman v4 5,863 MiB, and through the mission scene 8,367 MiB (JWST) and 8,009 MiB (Roman). A worker rendering through the mission scene therefore needs 8,400 MiB, so six slices hold two (D-sbaral-041).
- **Cold start:** a launch whose Kit shader cache is cold spent 249 to 310 s compiling before its first frame (job 13773). One cache warmed per worker lane and target brings that to 3 to 11 s (job 14800).

## 4. Configuration Changes Since October 10

- **Mission scene frames are not release frames:** with the inspector out of frame, healthy JWST rendered through the mission scene changes a median 17.7 percent of its pixels (up to 43.7 percent) against the JWST release root rendered in the same job, and Roman up to 48.5 percent. Deactivating only the inspector's four floodlights removes all but at most 3.2 percent; deactivating the inspector removes all of it. The release roots still match their shipped frames on all but 0.67 percent (JWST) and 0.002 percent (Roman) of pixels.
  - **The lamps:** each of the four is a sphere light authored with `inputs:intensity` 1 and `inputs:normalize` on, `photometric:power` 21,988 lm (248 W electrical) and a 22 degree cone.
  - **Why the frames darken:** a bias of the default 128-sample render, not the lamps' light (request 210, `docs/findings/g1_14_mission_scene_validation_finding.md` section 6). On the unclipped colour the lights move the target by -3.8 percent of its lit surface at 128 samples with the default settings, -0.6 percent at 512 samples, and -0.1 percent with the firefly filter and denoiser off (job 17296). A paired evaluation through the mission scene therefore carries this bias in any arm rendered with the defaults at 128 samples.
  - **For a paired evaluation:** render both arms through the same root with the same inspector light state, and do not treat mission-scene frames as the release's frames.
- **Warm shader caches are part of the configuration:** a cold-start launch moves pixels as well as costing minutes (D-apmc5-041). A paired run should warm each worker lane per target with a discarded launch and refuse a launch whose shader warm-up or stage load exceeds 60 s, as `mission_scene_validation_v1` does (D-apmc5-077).
- **The default firefly filter discards light:** with the floodlights off, the same JWST views rendered unclamped and undenoised are a median 38 percent brighter on the labelled surface than the default render (+0.3 to +263 percent across views), while 512 samples with the defaults add 1.6 percent (job 17296, unclipped colour). On the eight-bit colour, the firefly filter off alone brightens them by a median 13.8 percent and the denoiser off alone changes them by -1.8 percent (job 15329). This is a single unclamped 128-sample measurement, not a calibrated loss; it bears on the renderer settings G1-27 fixes on October 23, and every cost and appearance figure above is at the defaults.
- **128 samples are not converged in the glare ratio:** the G1-11S report measures the 512-sample anchor 0.061 to 0.121 stops from the 128-sample reference, against about 1e-5 stops between two 128-sample renders. Comparisons at one sample count are unaffected; a claim across sample counts carries that term (`docs/reports/g1_11s_measured_optics_comparison.md`, section 3).
- **Dark views are rendered views:** Roman's `mirror_face_on` and `mirror_closeup` under `grazing_relief` and `mirror_specular` are physically dark: under 0.5 percent of labelled surface is lit, while depth and labels are present. A consumer filtering on brightness should use the disposition in the set's `view_quality.csv`, not an all-zero test.

## 5. Paired Rendering And Pilot Evidence

G1-18 promises paired rendering evidence and G1-27 promises pilot evidence, both on October 16. Both are the paired pilot merged on October 9 with request 177, which we point to here rather than repeat.

- **Run of record:** `paired_replay_v1`, job 12616, sealed at `records/runs/render_fidelity_regression/paired_replay_v1__20261009T062702Z__apmc5__65eb46`; proof set `docs/notebooks/paired_replay_v1_full_65eb46`; finding `docs/findings/g1_27_paired_pilot_finding.md`.
- **What it shows:** one fixed 12-frame JWST survey arc, replayed twice each through the path tracer, RTX Real-Time and nvdiffrast:
  - Labels agree on every pixel between RTX Real-Time and the path tracer, and on at least 99.98 percent between nvdiffrast and the path tracer.
  - Depth agrees within 6 micrometres at the 95th percentile.
  - Each arm's repeat reproduces its own labels and depth exactly.
- **Settings lock:** the run's `reports/settings_lock.json` records per arm the backend, render mode, material model and the read-back launch, runtime and settle settings; `reports/sensor_record.json` records the global shutter, 5 ms exposure and 31.9 ms latency the replay assumes.
- **How it meets section 4:** the pilot's arms all render through one mission scene session root (`mission_scene` v2, `combined_full`, `mirror_specular`), so they share the inspector's light state. The pilot scores labels and physical state, not appearance, so the floodlight effect of section 4 does not enter its agreement figures; it does enter any appearance comparison made through the mission scene.

## 6. What This Does Not Cover

- **Sensor frame on the team card:** the 2464 by 2056 inspector sensor frame was measured only on the admin card (G1-27 report).
- **Closed loop:** the policy-in-the-loop sensor rate belongs to the G1-27 production settings of October 23.

## 7. Evidence

- **Release captures:**
  - `/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/validation_renders/*/capture_report.json`.
  - `/data/shared/assets/digital_twin/roman_inspect_scene/versions/v4/validation_renders/*/capture_report.json`.
  - The four owners of JWST v2's release gate: `RELEASE_RENDER_WORKERS` in `records/runs/reuse_reproduction/target_build_v1__20260928T192814Z__apmc5__26d016/attempt/outputs/runs/20260928T204040Z_release_gate_v1_full/reports/resolved_config.yaml`.
- **Cost report:** `docs/reports/g1_27_render_cost.md` and its run `records/runs/render_fidelity_regression/render_throughput_v1__20261010T162946Z__apmc5__52a8ff` (job 13043).
- **Mission scene validation:** request 210, the sealed run of record `records/runs/render_fidelity_regression/mission_scene_validation_v1__20261014T173557Z__sbaral__de500f` (job 14800) with its `tables/throughput.csv`, `tables/view_quality.csv` and `tables/against_shipped_frames.csv`, the proof set `docs/notebooks/mission_scene_validation_v1_full_de500f` and the finding `docs/findings/g1_14_mission_scene_validation_finding.md`.
- **Floodlight attribution:** the sealed records `records/runs/render_fidelity_regression/floodlight_attribution_v1__20261014T205829Z__sbaral__a1a1ec` (job 15329) and `floodlight_attribution_v1__20261015T164512Z__sbaral__6a8ced` (job 17296), read in section 4.
- **Paired pilot:** request 177, `docs/findings/g1_27_paired_pilot_finding.md`, the sealed run above and its proof set.
- **Decisions:** D-sbaral-040, D-sbaral-041, D-apmc5-041, D-apmc5-077.
