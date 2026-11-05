# Roman Commissioning Model Protocol V1

NASA's commissioning page hosts a newer Roman model than the 2015 outreach model every earlier Roman version was rebuilt from. This protocol turns that model into a frozen, layered OpenUSD reference scene without editing its geometry, holds it to the verified 2026 mission state, and shows it beside every earlier Roman version from identical cameras.

## Contents

- [1. Question](#1-question)
- [2. Sources](#2-sources)
- [3. Conditions](#3-conditions)
- [4. Metrics](#4-metrics)
- [5. Acceptance](#5-acceptance)
- [6. Evidence](#6-evidence)

## 1. Question

Does the NASA commissioning model, converted faithfully to OpenUSD at one measured uniform scale, match the published Roman dimensions, deployment states and final-configuration appearance, and how does it differ from Roman v0.1 to v3?

## 2. Sources

- **Geometry:** `RST_Model_V004.glb` from the NASA commissioning page, installed under `/data/shared/raw/roman_geometry/` with its digest.
- **Technical metadata:** the NASA Roman technical-information repository at the commit the fetch resolved, under `/data/shared/raw/roman_technical_information/`.
- **Mission state:** `config/targets/roman/mission_state_2026.yaml`, every value cited, every quote checked against the page snapshot installed with the sources.
- **Trajectory:** JPL Horizons target -211 from its coverage start, with the object record naming the trajectory solution and the last tracking date.
- **Final configuration:** NASA SVS 14971, the 2026 360-degree spin, ProRes 4444 with alpha.

## 3. Conditions

- **Conversion:** `omni.kit.asset_converter` in the pinned Isaac Sim container, converter output kept byte for byte; one thin layer applies a uniform scale, a rotation snapped to a signed axis permutation when the measured axes allow it, and centring on the target bounds.
- **Scale:** each reference the target configuration marks implies a metres-per-unit; the adopted scale follows the declared rule (`ROMAN_SCALE_RULE`) and every reference's residual is reported at the adopted scale and at the mirror anchor.
- **Attitude:** no attitude telemetry is public, so the flight-state layer carries the nominal attitude the repository's roll tables imply: Sun in the body X-Z plane at a declared pitch inside the measured field-of-regard band, boresight leaning toward a declared reference direction.
- **Renders:** RTX path tracing through the release capture program; stills through shared whole-target cameras in the look-dev clean room at the sealed look-dev exposure; orbit loops at evenly spaced azimuths with exposure held for every frame.
- **Silhouette match:** SVS alpha frames at evenly spaced spin positions; per-frame camera fitted on the GPU by a coarse angle search with distance and offset from silhouette moments, then Nelder-Mead on intersection over union.

## 4. Metrics

- **Scale:** implied metres-per-unit per reference, adopted scale, residual fractions.
- **Attributes:** measured mirror and antenna diameters, panel grid and per-panel extents, cell islands, deployment indicators.
- **Materials:** every glTF factor and texture slot against the converted shader inputs.
- **Silhouette:** intersection over union per sampled SVS frame.
- **Renders:** per-view capture reports and sidecars, loop frame digests, encoded stream checks.

## 5. Acceptance

- **Conversion complete:** mesh and face counts equal the glTF inventory; every material and texture reaches the converted stage or is listed as dropped.
- **Scale honest:** at least the configured share of fit references within tolerance at the adopted scale; every reference outside tolerance becomes a discrepancy card.
- **Layers compose:** the package root opens with no unresolved layer or asset and names no private path.
- **Mission state cited:** every attribute row has a source whose quote is found in the installed snapshot.
- **Renders complete:** every version renders every comparison view; every loop frame exists and the encoded stream holds the requested frame count.
- **Refusal:** a source whose digest differs from the raw manifest, or an exposure source that is not a measured capture report, stops the run.

## 6. Evidence

The package, renders, loops and reports are written to the allocated attempt root and sealed under `records/runs/scene_reconstruction/`; the publications cite the sealed record.
