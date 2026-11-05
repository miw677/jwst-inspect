# JWST-Inspect Digital Twin Sponsor Brief

Group 1 Digital Twin, task cards G1-15S, G1-16, G1-23 and G1-29. Every number cites a sealed record under `/data/groups/digital_twin/records/` or a published proof set under `docs/notebooks/`; the brief's figures, sidecars and logs are sealed in `records/runs/reuse_reproduction/sponsor_brief_v1__20261027T204132Z__apmc5__a3f0d8/attempt`, and the source paths below are relative to its `outputs/` unless they start with `logs/`.

## Contents

- [1. Summary And Measured Results](#1-summary-and-measured-results)
- [2. Photograph, Model And Reconstruction](#2-photograph-model-and-reconstruction)
- [3. Exploded Views And How The Twins Were Built](#3-exploded-views-and-how-the-twins-were-built)
- [4. Inspector V3 And The Inspector's View](#4-inspector-v3-and-the-inspectors-view)
- [5. Omniverse At Work](#5-omniverse-at-work)
- [6. Results, Progress And Next Steps](#6-results-progress-and-next-steps)

## 1. Summary And Measured Results

We built OpenUSD digital twins of the James Webb Space Telescope and the Nancy Grace Roman Space Telescope, an inspector spacecraft (VERITAS H) that flies 6-DoF encounters around them, and the Solar System Observatory that runs the whole encounter live on one RTX PRO 6000 workstation card. Version 7 adds closed-loop tracking of the selected inspection area, a Sensor Wall docked into the Director with all seven inspector sensors live, shadow-aware lamps, drawn safety zones and a performance monitor.

- **Release session:** v7 session `5a626cd0` on the RTX PRO 6000 Blackwell Workstation Edition passed the Director proof (15 of 15 steps) with zero Console errors, the component suites (1,748, 1,833 and 42 tests in the container, venv and MCP lanes) and the planet gate (10 of 10 bodies). Source: `records/runs/reuse_reproduction/snapshots_20261028/observatory_v7_release_evidence_5a626cd0`.
- **Tracking:** across the recorded tour the tracked area stayed in the field of view in every steady interval: JWST 4,870 and Roman 4,733 steady intervals, zero misses, median boresight error 33.0 px and 76.7 px against a 514 px limit. Source: `track_acceptance/summary.json` in the release seal and `figures/tracking_error.sidecar.json` in the brief seal.
- **Live performance:** 9.33 frames per second median with all seven sensor feeds live, 22 % GPU utilization, zero uncorrected ECC errors; the bottleneck is the main thread, not the card (D-apmc5-766).
- **Twins against reality:** our JWST reconstruction overlaps NASA's photograph at silhouette IoU 0.8837 from the fitted camera.
- **Published:** `solar_system_observatory` v7, `jwst_inspect_scene` v3, `roman_inspect_scene` v5 and `inspector_microsat` v3 under `/data/shared/assets/digital_twin/`.

## 2. Photograph, Model And Reconstruction

We fitted a camera and the clean-room lighting to NASA's photograph of Webb emerging from Chamber A, then rendered the delivered NASA model and our reconstruction from that camera. The fit uses the photograph's EXIF lens, the gold mirror's silhouette and the secondary mirror as a keypoint; the reconstruction is shown in the photographed configuration (optical telescope and instrument module, no sunshield or bus).

![Photograph, original NASA model and our reconstruction from the fitted camera](assets/triptych_jwst_chamber_a.png){width=100%}

- **Fit:** EXIF gives a Hasselblad X1D with the HCD 24 mm lens; the resample sweep selects a factor of 0.83, at which the projected mirror silhouette reaches IoU 0.8844 with the secondary mirror keypoint inside 0.02 px. Source: `triptychs/jwst_chamber_a_2017/camera_fit.json` in the brief seal.
- **Render gate:** the path-traced reconstruction's semantic mirror outline overlaps the photograph's at IoU 0.8837 against the 0.80 floor, and its mirror luminance is within 2.98 % of the photograph's after one lighting round. Source: `jwst_chamber_a_2017_triptych.sidecar.json`.
- **Coverage:** a 2021 photograph of the deployed mirror wings fits only to IoU 0.7115, under the floor, because struts and the box occlude the outline (D-apmc5-789); every Roman photograph from 2024 to launch shows the observatory stowed, while our Roman v5 is the deployed configuration, so Roman carries no photo row (D-apmc5-770).

## 3. Exploded Views And How The Twins Were Built

Each twin is rebuilt from the NASA source geometry into a contract hierarchy with semantic classes, safety zones and measured materials, then released only when its acceptance report is green. The exploded views spread that hierarchy in contract order, the optics outward and the sunshield, bus and arrays downward, as a session layer that leaves the scene untouched.

::: {.pairs}
![JWST v3 exploded](assets/explode_jwst.png){height=2in} ![Roman v5 exploded](assets/explode_roman.png){height=2in}
:::

*JWST v3 (left) and Roman v5 (right) exploded in contract order, path traced at 4K.*

- **JWST v3:** acceptance green on 9 of 9 dimensions, 17 semantic classes, five safety zones; the exploded layer places 120 frames with zero overlaps and a tightest clearance of 1.072 m between sunshield layers 1 and 2.
- **Roman v5:** acceptance green on 9 of 9 dimensions, 15 semantic classes, five safety zones; zero overlaps and a tightest clearance of 0.704 m between the solar array sunshield and the high gain antenna.
- **Sources:** each version's `acceptance_report.json` and `semantic_labels_v1.json` under `/data/shared/assets/digital_twin/`; the placement checks in the brief seal's `logs/explode_full.log` and `logs/explode_roman.log`.

![JWST versions v1.1, v2 and v3 from one camera in the look-dev clean room](assets/version_strip_jwst.png){width=100%}

## 4. Inspector V3 And The Inspector's View

VERITAS H v3 adds a telephoto pair, an LWIR pair, four strobe heads and a thermal zoom to the v2 vehicle. The damage-detection study flew both vehicles to the same poses around every mapped damage site of the flagship scene and scored the healthy and damaged renders with the fault pack's own rules.

::: {.pairs}
![VERITAS H v2 and v3](assets/vehicle_sheet.png){height=2.15in} ![Inspector telephoto stills](assets/stills_grid.png){height=2.15in}
:::

*Left: VERITAS H v2 and v3 from one camera, the v3 additions numbered. Right: telephoto stills at tracked areas, path traced at 4K from the mounted camera pose.*

- **Damage detection:** 738 frames path traced at 128 samples per pixel, 364 of 364 healthy and damaged pairs scored, no negative control visible across 56 control pairs, and every pose clear of the 19.183 m keep-out shell (closest 20.145 m). Source: `docs/notebooks/damage_detection_v2_full_d2ca5d/damage_detection_v2.ipynb`, criteria DD-01 to DD-11.
- **Thermal zoom:** the 72.8 mm thermal lens resolves 3.6 mm per pixel at 22 m against 18.6 mm for the wide LWIR lens, and confirms damage the wide lens cannot (figure below, same proof set).

- **Inspector's view:** each still is path traced at 3840 px from the PortTelephoto pose of the least-error steady interval flown in sunlight, at 33.7 to 43.1 m; areas inspected only under the v3 strobes appear in the live footage instead, and one Roman interval that saw an unlit face is recorded as a failed capture (D-apmc5-790). Source: `stills/selection.json`, `stills/failures.json`.

::: {.pairs}
![Thermal windows](assets/thermal_windows.png){height=2.2in} ![Inspector versions](assets/version_strip_inspector.png){height=2.2in}
:::

*Left: the wide thermal lens against the thermal zoom at 22 m around four perforation sites. Right: inspector_microsat v2 and v3 from one camera in the look-dev clean room.*

## 5. Omniverse At Work

Each component below is named because a run measured it on this workstation.

- **OpenUSD:** both twins are layered OpenUSD stages released only with green acceptance (9 of 9 dimensions each); the exploded views are session layers over the published stages, 120 frames each with zero overlaps.
- **RTX path tracing:** the frame-locked orbits render 360 frames per target at 3840 by 2160 and 64 samples per pixel, both targets in one 2,403 s job (`logs/orbit.log`, `orbits/*/*_orbit.sidecar.json`); the damage study path traced 738 frames at 128 samples per pixel.
- **RTX Real-Time:** the live session renders the Director viewport in RTX Real-Time 2.0 (the renderer menu in the sealed tour window captures) at 9.33 frames per second median and 165.8 ms 95th-percentile frame time across the tour (`figures/performance.sidecar.json`).
- **Replicator:** the Sensor Wall reads four RGB render products through Replicator annotators in 10.37 ms median per frame and draws three LWIR views in 3.65 ms.
- **Warp:** the damage study's line-of-sight check ray-casts 38 inspector poses against the flagship JWST mesh in 0.4 s on the granted card (proof notebook, section 3).
- **Isaac Sim and Kit:** the observatory is a Kit application in the pinned Isaac Sim 6.1.0 container whose Director exposes 232 controls once the session is prepared (`activity.jsonl`, 09:18:25 UTC); the Director proof drives 15 workflows through their own buttons.
- **Slurm:** every render and the live session ran in Slurm grants on the workstation card with ECC read at start and end; no uncorrected memory error rose in any of them.

::: {.pairs}
![Director window](assets/director_wall.png){height=2.05in} ![Live session performance](assets/performance.png){height=2.05in}
:::

*Left: the Director during the release tour, viewport with paths and safety zones beside the docked Sensor Wall and live readouts. Right: frame rate, Sensor Wall stages and card load across the tour.*

## 6. Results, Progress And Next Steps

![Boresight error of the tracked area across the release session, JWST above and Roman below](assets/tracking_error.png){height=2.5in}

- **Done:** the Digital Twin package now delivers the JWST and Roman scenes with semantic labels and safety zones, the inspector v3 vehicle, and an observatory that flies, tracks and senses the inspection live under Slurm, every release verified by its own notebook and sealed with its evidence.
- **Measured gap to close:** the live session holds a 9.33 frames per second median because the main thread, not the card, sets the pace; the next performance step moves the encounter physics and Sensor Wall readback off that thread rather than lowering any fidelity.
- **Toward learned inspection:** the tracked survey shown here is the scripted policy; Group 3 trains behavior cloning and Isaac Lab PPO policies against the same scenes, and the benchmark scores them in rasterized and path-traced rendering to measure the R2P gap with identical seeds.
- **Roman benchmark:** Roman v5 is published, its fault registry v4 is merged (PR 271), and it flies the same encounter, so the benchmark carries a second, differently shaped target.
- **Next release:** v7 publishes without new survey sweeps (D-apmc5-771); a sweep under the tracking law, with its own sizing preflight, is queued as v7_r1.
