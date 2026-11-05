# G1-21 Notice: Fidelity And Use Limits Of The Digital Twin Assets

Our Digital Twin notice answering the faculty ethics review of October 2026. For every current release it states what rests on real data, what is an engineering assumption, which rendering effects are open or only explained, and which claims a result built on our assets may and may not make. It summarizes the fidelity register, quantities and exclusions of the frozen mission contract `interface/v2/mission_contract_v1_3.yaml` (task card G1-21) and the open rendering issues of `docs/reports/open_risk_and_issues.md`; where the two differ, the contract governs scope and the issue register governs current status. We re-issue it with every release that changes a row below.

## Contents

- [1. Recipients](#1-recipients)
- [2. Releases Covered](#2-releases-covered)
- [3. What Rests On Real Data And What Is Assumed](#3-what-rests-on-real-data-and-what-is-assumed)
- [4. Unresolved And Explained Rendering Effects](#4-unresolved-and-explained-rendering-effects)
- [5. Geometry, Appearance And Model Limits](#5-geometry-appearance-and-model-limits)
- [6. Use Limits](#6-use-limits)
- [7. How To Report A Result](#7-how-to-report-a-result)
- [8. Evidence](#8-evidence)

## 1. Recipients

- **Group 3, Autonomous Inspection:** Justin Wei (paired R2P harness), Arturo M. Gamboa, David W. Trott.
- **Group 2, Benchmark:** Chi Chun Siu (sensor booking), Yi-wei Liu, Crystal Huang (delivery owner).
- **Group 1, Digital Twin:** Arthur Perotti (`apmc5`, delivery owner and G1-21 owner), Michal Maciejewski (contract reviewer, target physics), Sarthak Baral (renderer settings and regression check), Seema Kavatkar (documentation and licensing), Swapnil Daingade (rebuild drills), Chenchen Shen (fault taxonomy).

## 2. Releases Covered

- **Targets:** `jwst_inspect_scene` v2 and `roman_inspect_scene` v4, each rebuilt by a second member this week (`docs/findings/g1_19_jwst_replay_drill_finding.md`, `docs/findings/g1_19_roman_replay_drill_finding.md`).
- **Damage and mission scenes:** `jwst_anomaly_scenes` v3, `mission_scene` v3 and `mission_scene_validation` v1.
- **Regression references:** `render_regression_golden` v3 (JWST v2) and `roman_render_regression_golden` v2 (Roman v4).
- **Other published models:** `inspector_microsat` v2, `thermal_model` v1, `fault_pack` v3 and `solar_system_observatory` v4.
- **Contract reference to update:** the frozen contract's `damaged_target` scenario still names `jwst_anomaly_scenes` v1; v3 is current and carries every v1 and v2 label id, so build on v3. The contract is refrozen with the current releases at the G1-13 final scene release.

## 3. What Rests On Real Data And What Is Assumed

Validated here means compared against an independent measurement. The contract classifies each of its 12 modelled processes by basis; the third column says what the process has been checked against.

| Modelled process | Basis | Checked against |
| ----- | ----- | ----- |
| Target trajectory | Real data: JPL Horizons | Interpolation error against the Horizons grid |
| Target attitude | Assumption | Sun angle within the sunshield limit only; not mission telemetry |
| Inspector relative motion | Assumption | Independent reference integrator, converged to 7.07e-13 m over 3,600 s |
| Inspector thrusters | Assumption | Unit fixtures of a reference hardware envelope, not a qualified unit |
| Solar pressure on the inspector | Assumption | Target ratio band; the inspector's own coefficient is unaudited |
| Sunlight and star background | Real data: ephemeris and measured solar spectrum | Calibration run; the star dome is uncalibrated and adds no light |
| Optical camera | Assumption | Projection within 0.5 px; distortion and lens blur not modelled |
| Thermal camera | Assumption | Sensor fixtures from datasheet values |
| Surface optical constants | Real data: measured n and k tables | Measured-optics run |
| Surface roughness and detail | Randomized within stated ranges | None possible: no measured roughness exists for these surfaces |
| Choice among measured tables | Randomized among real tables | Spread of independent measurements of each metal |
| Thermal and power telemetry | Assumption | Fitted to two documented temperatures |

- **Mission quantities:** of the contract's 42 numbers, 5 come from real references, 23 are engineering assumptions, 3 are drawn at random from stated ranges and 11 are configuration choices; each names its source (`quantities` in the contract).
- **What the checks show:** the seven engineering assumptions are verified for internal consistency (numerical convergence, unit fixtures, projection geometry). That shows the simulator does what its model says; it does not show the model matches the spacecraft. No process is validated against flight data.
- **The one image-level comparison with a real telescope** is the clean-room photograph study (section 5); it is a ground photograph, not flight imagery.

## 4. Unresolved And Explained Rendering Effects

- **Evaluation exposure, open:** under the only lighting each telescope can meet in flight, at the calibrated exposure at least three quarters of the spacecraft's pixels are zero in 8 of JWST's 12 validation views and 7 of Roman's. The shaded optics are physically dark; the exposure for evaluation images is decided on October 23 with the production renderer settings (G1-27). Until then, do not brighten evaluation frames per image without declaring it, and never with a per-frame calibration that reads scene truth.
- **Renderer noise filter, explained:** the default firefly filter removes a median 57 percent of JWST's real spacecraft light under flight lighting at matched samples. The production candidate turns it off and keeps the denoiser at 128 samples per pixel. Images rendered with the default filter under-report light in shadowed regimes.
- **Inspector floodlights, explained, not removed:** switching the inspector's lights on changes a median 17.7 percent (up to 43.7 percent) of healthy JWST pixels, almost all slightly darker, which light cannot do. It is a bias of the default 128-sample render: -3.8 percent at 128 samples, -0.6 percent at 512 and -0.1 percent with the noise filters off (`mission_scene_validation` v1). Compare lights-on and lights-off images only at matched settings, and do not read the darkening as physics.
- **Roman between-job differences, unexplained:** launches inside one job match bit for bit, but renders of the unchanged Roman v4 in separate jobs differ by up to 6.75e-04 mean absolute pixel difference; the cause is not identified. The regression check's thresholds are pooled across jobs to absorb it (`docs/findings/g1_18_golden_sets_gate10_finding.md`). Pixel comparisons of Roman renders across jobs are not meaningful below that level.
- **Shipped validation images:** the validation renders a release ships were captured with different settings from the regression references, and the check refuses them on 13 of 36 JWST and 17 of 36 Roman views; it renders its own comparison images instead. Do not compare a release's shipped validation images pixel for pixel with new renders.
- **Colour capture defect, fixed:** capturing two colour outputs together silently delivered linear colour; the production candidate fixes it. Three earlier sealed runs captured both outputs and are re-checked under the exposure work.
- **Not bit-reproducible:** path-traced renders vary with sampling, so a label at its threshold carries render noise, which the damage labels name as `marginal`.

## 5. Geometry, Appearance And Model Limits

- **Realism against a real photograph:** through a camera fitted to a NASA clean-room photograph (mirror outline overlap 96 percent), our JWST render's distance to the photograph in a standard image-recognition network's features falls from 0.220 under release lighting to 0.163 under searched clean-room lighting and 0.155 with the gold tuned. 70.7 percent of the distance remains and neither search explains it; the candidates, not yet measured separately, are geometry (the photographed secondary mirror tower is folded, ours deployed) and the clean-room floor and equipment, which fill about three quarters of the frame (`research/studies/lighting_epochs/findings/sim_to_real_gap_analysis.md`). A good-looking render is not evidence of physical accuracy.
- **Roman dimensions:** v4 is NASA's December 2025 commissioning model scaled to the median of its published dimensions; at that scale the primary mirror is 2.12 m against the published 2.4 m and the deployed width 6.77 m against 4.4 m (`docs/findings/roman_source_discrepancy_card.md`). Pixel-footprint and fault-severity bounds that depend on Roman's mirror size carry this deviation until the corrected-geometry decision due October 23.
- **Materials:** the first material library (v1.1) is the frozen benchmark material. The measured-optics library is proposed to stay an experiment because its measurable glare change rests on 15 design-value parameters; the inclusion decision is due October 23.
- **Simplified models:** the three simplified JWST detail levels leave every damage label identical (mask overlap 1.0 over 27 damaged scenes) but save no render time, so the full model is the reference (`docs/handoffs/notices/g1_17_detail_recommendation_notice.md`).
- **Damage:** craters, perforations, tears and the segment figure error are physically sourced damage scenarios with truth records, not observed damage on the real telescope; MLI loss, leak plumes and UV are not drawn or modelled (`jwst_anomaly_scenes` v3 `GUIDE.md`).
- **Thermal:** a two-node lumped model whose areas, emissivities and capacities are engineering estimates, fitted to two documented temperatures; its inclusion is decided October 23 (`docs/methods/lumped_thermal_model_sheet.md`).

## 6. Use Limits

Every limit below is an exclusion of the frozen contract; a result that crosses one is out of scope.

- **Simulation only:** every result is a simulation result; no flight, hardware or capture claim.
- **The observatory is a replay:** the VERITAS transfer legs and burns are replays of archived trajectories, and the survey segments replay recorded development encounters; no navigation, guidance, transfer-propulsion or arrival-accuracy claim. Since `solar_system_observatory` v4 the overlay legend, the Director panel and the film's chapters say so on screen.
- **No propellant budget:** resources are reported as battery state only.
- **No real observation schedule:** the telescope's attitude is constructed pointing, not recovered telemetry.
- **No result for undrawn damage families:** MLI loss, leak plumes and UV.
- **No ground loop:** no result depends on a ground command; onboard delay is the modelled command delay.
- **Frozen rates:** results are reported at the frozen 5 Hz control rate, not the proposed 10 Hz.
- **Roman transfer arc:** the arc before the scored epoch is reported, not scored; Roman v0.1, v0.2 and v3 are not transfer targets.
- **Cooperative telemetry:** a result using cooperative target telemetry is reported separately and named as such.
- **Evaluation lighting:** evaluate under each telescope's flight-reachable preset (`docs/handoffs/notices/g1_04_evaluation_lighting_notice.md`); the other presets are stress cases labelled by regime.

## 7. How To Report A Result

- **Say where it happened:** state that the result is from simulation and name the release version and its manifest sha256, never the `current` pointer.
- **Name the render:** renderer mode (rasterized or path-traced), samples per pixel, noise filter and denoiser state, exposure, and lighting preset with its regime.
- **Name the basis:** describe our assets as engineering models grounded on the real data in section 3, not as validated physical models of JWST or Roman.
- **Keep performance in its place:** a policy's or detector's score on our assets is its performance in this simulator; how it would perform on a real spacecraft is untested.
- **Cite this notice** for the limits a result inherits, with the issue register for current status.

## 8. Evidence

- **Contract:** `interface/v2/mission_contract_v1_3.yaml` (`mission`, `fidelity_register`, `quantities`, `exclusions`).
- **Open issues:** `docs/reports/open_risk_and_issues.md` and `docs/reports/open_items.md`.
- **Regression check:** `docs/findings/g1_18_golden_sets_gate10_finding.md`, `docs/methods/render_regression_design_v1.md`.
- **Floodlights and exposure:** `/data/shared/assets/digital_twin/mission_scene_validation/versions/v1/`, `docs/findings/g1_14_mission_scene_validation_finding.md`, `config/render/production_settings_v1.yaml`.
- **Damage fixes and leak check:** `/data/shared/assets/digital_twin/jwst_anomaly_scenes/versions/v3/README.md` and `labels/leak_check.csv`.
- **Observatory disclosure:** `/data/shared/assets/digital_twin/solar_system_observatory/versions/v4/README.md`.
- **Photograph comparison:** `research/studies/lighting_epochs/findings/sim_to_real_gap_analysis.md`.
- **Weekly report:** the October 22 revision 2 status report, whose Ethics Review Response section maps each review item to this notice.
