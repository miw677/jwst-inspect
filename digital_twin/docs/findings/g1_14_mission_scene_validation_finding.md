# G1-14 Mission Scene Validation Finding

For G1-14 we rendered a validation set for the published mission scene, `mission_scene` v3, which ships none of its own. The set uses the declared views of each target release, for every target and scenario combination the package records. This finding states what the set covers, how each frame was judged, and what the mission root does to a target's appearance that the target release alone does not.

## Contents

- [1. Answer](#1-answer)
- [2. The Run](#2-the-run)
- [3. The Set](#3-the-set)
- [4. Darkness And Dispositions](#4-darkness-and-dispositions)
- [5. Mission Root Against The Releases](#5-mission-root-against-the-releases)
- [6. Floodlight Mechanism](#6-floodlight-mechanism)
- [7. Damage Scenarios](#7-damage-scenarios)
- [8. Throughput And Configuration](#8-throughput-and-configuration)
- [9. Limits](#9-limits)
- [10. Evidence](#10-evidence)

## 1. Answer

The mission scene renders a complete validation set: 144 frames over its 8 combinations, every combination at its 12 declared views, 1920 by 1080 and 128 samples under path tracing. No sidecar or buffer is missing, and 6 views are recorded as physically dark rather than unrendered. Acceptance is 7 of 7.

The set also shows that the mission root does not render its targets as the releases do. With the inspector out of frame, the healthy JWST views change a median 17.7 percent of their pixels against the JWST release root rendered in the same job, and up to 43.7 percent in one view. The cause is the inspector's four floodlights: with only those lights deactivated, the difference falls to at most 3.2 percent of pixels (the inspector's shadow), and with the inspector deactivated it falls to the repeat level. The release root itself still matches the frames the release shipped, so this comes from the mission root, not from drift since publication. The darkening is a bias of the default 128-sample render, not light the lamps take away: read on the unclipped colour, it is -3.8 percent of the lit surface at 128 samples, -0.6 percent at 512, and gone with the firefly filter and denoiser off (section 6).

## 2. The Run

- **Package:** `/data/shared/assets/digital_twin/mission_scene/versions/v3`. It composes `jwst_inspect_scene` v2 and `roman_inspect_scene` v4. Its root digest matches the recorded one.
- **Attempt:** `mission_scene_validation_v1__20261014T173557Z__sbaral__de500f`, full mode, at commit `58802c0b`.
- **Job:** 14800 on the batch partition with a measured GPU plan: two capture workers on 6 slices, 27 min 11 s.
- **Protocol:** `research/studies/render_fidelity_regression/protocols/mission_scene_validation_v1.md`, revised four times before this run; each revision is recorded in its section 4.
- **Earlier jobs:**
  - **13773:** timed out at its own limit while each launch compiled shaders from a cold cache (D-sbaral-039, D-sbaral-040).
  - **14488:** stopped on a field-name error.
  - **14521 and 14594:** the two-worker and one-worker test ladder.
  - **14673:** full mode, failed MV-01 on an instrument error. Its frames are not reused.

## 3. The Set

- **Declared views:** each composed release's own validation views, read from its `validation_renders/<preset>/capture_report.json` with pose, lens and calibrated exposure. A CPU check showed the mission root keeps the releases' frame, so those poses apply unchanged.
- **Combinations and presets:**
  - Healthy JWST and Roman render under all three lighting presets.
  - The six JWST damage scenarios render under `mirror_specular`.
  - Together these make 12 launches and 144 frames.
- **Control launches:** 60 more frames came from five launches in the same job:
  - a repeat of healthy JWST;
  - each release root rendered by itself;
  - healthy JWST with the inspector deactivated;
  - healthy JWST with only the inspector's lights deactivated.
- **Per frame:**
  - **Sidecar:** renderer, samples reached, timing, device memory, exposure, camera and variant.
  - **Buffers:** colour, depth, normals and both segmentations.
  - **Labels file:** one per frame.
- **Per view:** a quality row in `tables/view_quality.csv` with the subject share, lit and dark shares, clipped share, class count, unlabelled share, inspector share and disposition.
- **Shader warm-up:** every launch shared a warmed shader cache per worker lane, after D-apmc5-077. Shader warm-up was 3.0 to 10.5 s and stage load 3.7 to 12.3 s, all under the 60 s ceiling, with no relaunch.
- **Sunlit and shadowed regions:** all 17 launches carry both. The labelled surface is 30 to 77 percent lit on average per launch (`tables/lit_and_dark_regions.csv`).

## 4. Darkness And Dispositions

- **Rule:**
  - A frame is `failed` when its colour buffer is all zero, its sidecar or a buffer is missing, its renderer or samples differ from the contract, or no labelled surface is in frame.
  - A rendered frame whose lit share of labelled surface is below 2 percent is `accepted_dark`.
- **Result:** 198 `accepted`, 6 `accepted_dark` and none `failed`.
- **The dark frames:** Roman's `mirror_face_on` and `mirror_closeup`, under `grazing_relief`, under `mirror_specular`, and in the release-root control. Their lit share is 0.0002 to 0.46 percent. Depth and labels place the mirror in frame, 70 and 85 percent of each frame, so the darkness is physical: the mirror faces away from the light. The release-root control renders them equally dark.

## 5. Mission Root Against The Releases

These are read from `tables/against_shipped_frames.csv`. No frozen tolerance exists for JWST v2 or Roman v4, so the differences are measured, not judged.

- **Release root against shipped frames:** JWST at most 0.67 percent of pixels changed, SSIM at least 0.99976. Roman at most 0.002 percent, SSIM at least 0.99996.
- **Mission against release root, same job:**
  - **JWST:** a median 17.7 percent of pixels changed, at most 43.7 percent, SSIM at least 0.978. All 12 views change at least 1.6 percent, and none has the inspector in frame.
  - **Roman:** a median 17.7 percent, at most 48.5 percent, SSIM at least 0.870. The inspector is in frame in 5 Roman views, at most 1.7 percent of a frame.
- **Attribution on healthy JWST:**
  - Without the inspector, the frames match the release root at most 0.001 percent of pixels changed. That is the repeat level: the repeat changes at most 31 pixels in a view.
  - Without only its four sphere lights, they match it at most 3.2 percent changed (`three_quarter_lower`), which is left to the inspector's geometry.
  - With the lights on, they change a median 17.7 percent.
- **Direction:**
  - On JWST the lights lower the lit share of labelled surface from 0.764 to 0.756 across the launch (`tables/lit_and_dark_regions.csv`).
  - On Roman the mission frames are lit more than the release root (0.614 against 0.569 under `mirror_specular`).
  - Each of the four lights is a sphere light authored with `inputs:intensity` 1 and `inputs:normalize` on, but with `photometric:power` 21,988 lm (248 W electrical) in a 22 degree cone, under `omni:rtx:usdluxVersion` 2505, so they are real lamps, not negligible ones; the Sun is calibrated to 132,100 lux. Added light can only brighten a physical scene, so a darkening is not expected from them. This run measures the effect, not its mechanism, and Roman has no ablation.
- **Consequence:** anyone rendering a target through the mission scene gets frames that differ from the release's on up to 48.5 percent of their pixels with the inspector out of view. The difference is the floodlights acting on the default render settings, not the target (section 6).

## 6. Floodlight Mechanism

Experiment `floodlight_attribution_v1` (protocol `research/studies/render_fidelity_regression/protocols/floodlight_attribution_v1.md`) rendered healthy JWST's 12 declared `mirror_specular` views with the inspector's lights on and off under several path-tracer settings, each held as declared and read back. The reading is the lights-on minus lights-off change of the labelled surface, relative to lights off, median over the views (`tables/attribution_summary.csv` of each run).

- **The settings alone do not remove it (job 15329, eight-bit colour):**
  - Default -4.4 percent, many-light sampling off -4.4, denoiser off -4.9.
  - Firefly filter off -0.9.
  - With both the firefly filter and the denoiser off it reads -3.7 (job 15364), but that arm's frames are noisy and the eight-bit colour clips at full white.
- **Read on the unclipped colour (job 17296, `HdrColor`):**
  - Default settings at 128 samples: -3.8 percent (-13.4 to -0.1), 90 percent of changed pixels darker.
  - Default settings at 512 samples, accumulated and read back at 512 on every frame: -0.6 percent (-3.1 to +0.8).
  - Firefly filter and denoiser off at 128 samples: -0.1 percent (-2.7 to +0.8), 55 percent of changed pixels darker, the share noise gives.
- **Reading:**
  - The lamps add at most about a percent of light where they reach.
  - The darkening appears only with the default firefly filter and denoiser at 128 samples, and shrinks about six-fold at 512 samples.
  - It is a sampling bias of the default render: four more lights leave fewer samples for the Sun, and the default clamp and denoiser turn the extra noise into a loss. It is not a property of the scene.
  - The two settings' separate shares are not measured on the unclipped colour.
- **What the default settings cost without the floodlights:** with the lights off, the unclamped, undenoised render of the same views is a median 38 percent brighter on the labelled surface than the default (+0.3 to +263 percent across views), while 512 samples with the defaults add 1.6 percent. The default settings therefore discard a large share of the target's light, and more samples do not recover it. On the eight-bit colour, turning the firefly filter off alone brightens the same frames by a median 13.8 percent and turning the denoiser off alone changes them by -1.8 percent (job 15329), so the filter carries most of the loss. One unclamped 128-sample render is unbiased but noisy, so this is a single measurement, not a calibrated loss. It bears on G1-27's production settings and on every comparison rendered with the defaults, and is reported there.

## 7. Damage Scenarios

Each scenario view is compared with healthy JWST under the same preset, against that view's repeat: on the mean difference, and on the count of pixels changed by at least one eight-bit quantum (`tables/scenario_differences.csv`).

- **`combined_full`:** shows in 9 of 12 views, up to 299 changed pixels.
- **`figure_c3`:** shows in 3 views, up to 111 pixels.
- **`tear_a__recorded`:** shows in 2 views, up to 28 pixels.
- **`crater_c3_seg01`:** shows in 1 view, up to 33 pixels.
- **`tear_a__arrested`:** shows in 1 view, up to 23 pixels.
- **`perforation_b_jwst_perforation_once_per_100_years_p90`:** shows in none, at most 21 changed pixels against a repeat of up to 31.
- **Reading:** under `mirror_specular` and the release views, the damage is small in every frame; `combined_full` changes at most 299 of 2,073,600 pixels. Every view counted as showing damage was counted on the pixel reading; the mean difference reached three times the repeat in one view only.

## 8. Throughput And Configuration

- **Rate:** 204 valid frames in 1,358.1 s of capture with two workers, 540.8 valid frames per hour (`reports/throughput_summary.json`).
- **Per launch:** Kit start 29 to 31 s. Per frame, a median 4.6 s delivered and 4.0 s in the renderer. Launch elapsed 87 to 120 s.
- **Memory:** peak Kit process memory 8,367 MiB, inside the 8,400 MiB per-worker budget the run asserts. Two workers hold 16,734 of the 17,580 MiB six slices grant (D-sbaral-041).
- **Shader cache:** a cold shader cache costs 249 to 310 s per launch (job 13773). One warmed cache per worker lane and target removes it, and is required, since a cold start moves pixels (D-apmc5-041).
- **Configuration of the set:**
  - Every frame: 1920 by 1080, 128 samples, denoiser on, fixed exposure per preset from the release's calibration, five annotators.
  - The per-preset lighting variant is selected on `/World/Environment`.
  - All of it is read from `config/experiments/mission_scene_validation_v1.yaml`.

## 9. Limits

- **Not judged against a tolerance:** the comparisons with shipped frames and release roots are reported, not passed or failed, because no frozen repeatability tolerance exists for these releases (G1-18).
- **One repeat:** the repeat floor is one second launch of one combination under one preset, applied only to that target and preset.
- **One preset for scenarios:** a scenario that shows in no view under `mirror_specular` is not shown to be invisible under other light.
- **Mechanism, measured narrowly:** the attribution is on healthy JWST under `mirror_specular` only; Roman, whose mission frames read brighter rather than darker, has no ablation. The separate roles of the firefly filter and the denoiser are not measured on the unclipped colour.

## 10. Evidence

- **Sealed run of record:** `records/runs/render_fidelity_regression/mission_scene_validation_v1__20261014T173557Z__sbaral__de500f` (seal manifest sha256 `2e47f07fb7b2`), with `plan.json`, run `20261014T173705Z_mission_scene_validation_v1_full`, its `tables/`, `reports/`, `figures/` and `renders/`. Every number in this finding is read from that record or from the floodlight records below.
- **Proof set:** `docs/notebooks/mission_scene_validation_v1_full_de500f` (executed notebook, HTML and PDF, with manifest).
- **Scheduler:** `sacct -j 14800`: COMPLETED in 00:27:11 with 23 steps; the test ladder is jobs 14594 and 14521.
- **Floodlight attribution:** sealed records `records/runs/render_fidelity_regression/floodlight_attribution_v1__20261014T205829Z__sbaral__a1a1ec` (job 15329), `floodlight_attribution_v1__20261014T213742Z__sbaral__6c2c26` (job 15364) and `floodlight_attribution_v1__20261015T164512Z__sbaral__6a8ced` (job 17296); proof sets `docs/notebooks/floodlight_attribution_v1_full_a1a1ec`, `_6c2c26` and `_6a8ced`; experiment record `research/studies/render_fidelity_regression/experiments/floodlight_attribution_v1.yaml`.
- **Decisions:** D-sbaral-039, D-sbaral-040, D-sbaral-041; D-apmc5-041 and D-apmc5-077 for the shader warm-up rule.
