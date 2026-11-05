# G1-27 Notice: The Fast Lane Does Not Rasterize, And What The R2P Study Uses Instead

Our Group 1 notice to all three groups on the render lanes of the R2P study (task cards G1-27 and G1-18, open item OI-04). The full measurements, assumptions and path forward are in `docs/findings/rasterized_lane_finding.md`, section 11 of which is the proposal this notice summarises.

## Contents

- [1. Recipients](#1-recipients)
- [2. What We Established](#2-what-we-established)
- [3. What Changes For Each Group](#3-what-changes-for-each-group)
- [4. What We Publish And When](#4-what-we-publish-and-when)
- [5. Decisions Requested](#5-decisions-requested)
- [6. Evidence](#6-evidence)

## 1. Recipients

- **Group 2, Benchmark:** Yi-wei Liu (G2-24 paired perception), Chi Chun Siu (G1-27 fixtures recipient and reviewer), Crystal Huang (delivery owner).
- **Group 3, Autonomous Inspection:** Justin Wei (G3-08 and G3-09 paired harness, G1-27 reviewer), David W. Trott (DP-4 and DP-5), Haibin Zhang (G3-08 reviewer).
- **Group 1, Digital Twin:** Swapnil Daingade (OI-16, scene v2), Seema Kavatkar (G1-28 evidence index), Sarthak Baral (request 97, superseded).

## 2. What We Established

- **No RTX mode on Isaac Sim 6.1.0 rasterizes primary visibility.** RTX Real-Time 2.0, Real-Time Legacy, the path tracer and Minimal all resolve what the camera sees by ray generation, in every configuration we could hold (26 of 26), read from their GPU work under controls.
- **Two lanes outside Kit's RTX renderer do rasterize:** nvdiffrast and Hydra Storm. nvdiffrast passes the 0.5 px geometry bar, casts shadows and renders a view in 12.4 ms; Storm casts no shadows on this build.
- **RTX frames are linear in radiance at π times the exposure formula,** and only the path tracer, nvdiffrast, Storm and Minimal pass the geometry bar; Real-Time 2.0 and Legacy miss it by about 0.9 px.

## 3. What Changes For Each Group

- **Everyone:** the R2P study becomes a three-arm renderer ladder. The rasterized arm is nvdiffrast, the real-time arm is RTX Real-Time 2.0, the reference is the RTX path tracer, and the path tracer on the preview materials is the control that separates the material model from the renderer. "Rasterized" names the nvdiffrast arm only; Real-Time 2.0 against the path tracer is a fast-to-reference comparison.
- **Group 2:** name renderer arms by lane id and backend from `config/lanes/raster_lanes_v1.yaml`, read each lane's frames in the encoding its fixture certificate names, and report the perception gap per arm (G2-24). Replicator production data stays on RTX.
- **Group 3:** the real-time and reference arms can run in the paired harness now; the rasterized arm is published at `/data/shared/assets/digital_twin/rasterized_arm/versions/v1` (`interface/raster_arm_v1/README.md` is its contract) and joins as a PyTorch module called from the step loop. Record the renderer backend and the frames since the last camera cut with every observation, because the real-time arm's edges change as it settles (G3-08, G3-09).
- **Group 1:** the fixture and trade-off numbers were measured on JWST v1.1 and are re-run on JWST v2 and Roman v3. This corrects our earlier Roman v2: Roman v3 replaced v2 as the current Roman release on September 29, so the Roman certificate and trade-off are measured on v3.

## 4. What We Publish And When

- **October 2:** the projection and depth fixtures with each lane's certificate, re-run on JWST v2 and Roman v3 (`docs/handoffs/lane_fixtures_v1.md`). Both certificates are done: on JWST v2 (job 8366) and Roman v3 (job 8457) the path tracer, Minimal, Storm and nvdiffrast pass, Real-Time 2.0 and Legacy are unmeasurable on repeat floors above the bar, and Legacy with DLAA passes on Roman v3 only (sections 4 and 5 of the handoff).
- **Published September 29, ahead of October 16:** the trade-off on JWST v2 and Roman v3 as pilot evidence (`docs/findings/rasterized_lane_finding.md` section 9.1), and the rasterized arm as the versioned deliverable `digital_twin/rasterized_arm` v1 (`/data/shared/assets/digital_twin/rasterized_arm/versions/v1`): the nvdiffrast capture program, its pinned environment and builder, the lane catalogue, the contract and both scenes' certificates. Run from the published copy in an environment built by its own builder, the program reproduced every certified fixture buffer bit for bit (job 8524).
- **October 23 and November 6:** the production settings candidate and the frozen settings manifest of G1-27.

## 5. Decisions Requested

- **DP-4, by October 23 (Justin Wei, David W. Trott):** which renderer arms are primary cells; we recommend the rasterized arm against the reference as the primary R2P cell, the real-time arm as the fast-to-reference cell and the preview path tracer as a control.
- **OI-04 and DP-5, by November 30 (Crystal Huang, David W. Trott):** accept or amend the three-arm ladder and its names in every claim.

## 6. Evidence

- **Finding:** `docs/findings/rasterized_lane_finding.md`.
- **Proof sets:** `docs/notebooks/raster_verdict_v1_full_5db077`, `docs/notebooks/lane_fixtures_v1_full_d0d898`, `docs/notebooks/raster_tradeoff_v1_full_03e48c`, on JWST v2 `docs/notebooks/lane_fixtures_v1_full_e42b5e`, `docs/notebooks/raster_tradeoff_v1_full_6fff88` and `docs/notebooks/lane_explainer_v1_full_228b5a`, and on Roman v3 `docs/notebooks/lane_fixtures_v1_full_f986d5`.
- **Explainer:** `docs/guides/render_lanes_explained.md`, each lane's visibility work shown in its own buffers, traces and fixture edges, with a seven-lane film.
- **Request:** GitTemu request 105, which supersedes request 97.
