# Flight Epoch Replay Protocol V1

We replay the real Horizons trajectories of both observatories into epoch-correct flight stages: the sun oriented and scaled from the ephemeris, the star dome held inertially fixed, a constrained science attitude on the spacecraft state, angularly exact Earth and Moon proxies, and rendered evidence that light arrives from the authored direction.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

A flight stage authored from the merged ephemeris parquet reproduces the source states with zero row loss, orients the sun, stars, attitude, and body proxies consistently with those states within documented tolerances at every sampled epoch, composes exactly one active sun and one active physics scene, and renders with the lit side facing the authored sun direction.

## 2. Conditions

- **Inputs:** the raw JWST Horizons vector CSVs under the shared raw tree, recorded by path, size, and sha256; Roman and Moon vectors fetched from the Horizons API into the attempt raw cache with a manifest carrying URL, retrieved-at, and sha256; the published JWST v1.1 and Roman v0.1 scene packages as geometry sources.
- **Frames:** Horizons vectors are sun-centered or earth-centered J2000 ecliptic states in AU and AU per day with TDB timestamps; the flight stage's local axes stay parallel to that ecliptic frame and the star dome carries the equatorial-to-ecliptic obliquity rotation.
- **Seed:** the project seed drives every sampled-epoch selection; sample counts and strides are knobs.
- **Network:** the Horizons fetch is connectivity-gated; an unreachable service blocks the Roman and Moon products with the measured error rather than substituting invented states.

## 3. Metrics

- **Row identity:** source CSV row count equals parquet row count per center, and both time grids agree exactly.
- **Sun-vector agreement:** the parquet-derived sun direction at sampled epochs agrees per axis with an independent recomputation from the raw CSV rows within the tolerance knob.
- **Attitude round trip:** the boresight recomputed from the authored state quaternion agrees with the requested target direction within the tolerance knob, and the solar elongation at every replay sample stays inside the mission window knobs.
- **Composition:** the composed flight stage carries exactly one active distant light, one active dome light, and one active physics scene, with the geometry package's own environment and physics scene deactivated under the asset prim.
- **Star dome inertia:** the dome orientation carries the documented obliquity tilt, maps the north celestial pole to its ecliptic direction within tolerance, and holds no time samples.
- **Trajectory scale:** the measured rotating-frame distances from the instantaneous L2 marker and the vertical amplitude stay inside the documented mission ranges widened by the tolerance knob.
- **Shading:** the sunward render's mean scene-referred luminance over spacecraft pixels exceeds the anti-sun render's by at least the ratio knob, under one fixed exposure contract, and every frame accumulates the sample count its knob requests, as the renderer reads it back.

## 4. Acceptance

- Every metric lands inside its tolerance, or the criterion reports blocked with the measured deficit. A miss is a finding, not a threshold change. Render criteria report blocked when no device budget is granted.

## 5. Evidence

- Terminal attempts are sealed under `records/runs/lighting_epochs/<attempt_id>/`; findings cite that path. The flight stages, sidecars, parquet, manifests, and renders publish into the run and attempt interface trees.
