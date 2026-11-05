# Frame Reference V1 Protocol

Task card G1-22 (time, coordinate-frame and astrodynamics reference validation), study `lighting_epochs`, experiment `frame_reference_v1`. The bundle it produces is handed to Haibin Zhang for G3-05 and to Chi Chun Siu for G2-03 (handoff H-02).

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Method](#3-method)
- [4. Acceptance](#4-acceptance)
- [5. Outputs](#5-outputs)
- [6. Limits](#6-limits)

## 1. Question

Do a rendered telescope, a measured sensor ray and a propagated inspector describe the same physical event? We answer it for the software interface: one frame graph with stated conventions, transform functions that round-trip within the plan section 3.2 bars, epoch fixtures that agree with an independent ephemeris query, and a numerical error budget that separates software consistency from knowledge of the real spacecraft.

## 2. Inputs

- **Flight stages:** `/data/shared/assets/digital_twin/flight_stages/versions/v5` (JWST states in its parquet; Roman and Moon tables named by its manifest and held in the sealed record of attempt `4e2b79`).
- **Mission frames:** `data/calibration/mission_frames_{jwst,roman}.json` from `mission_frames_v1` on JWST v2 and Roman v3 (attempt `d29b33`).
- **Inspector frames:** the published inspector's `frame_graph.json` (`inspector_microsat/versions/v2`).
- **Independent queries:** JPL Horizons vectors from the geocentre, and MAST CAOM records of JWST science observations, each retrieved in the run with URL, time, bytes and sha256.

## 3. Method

- **Frame graph:** every frame names its parent, origin, axes, transform kind and source. Quaternions are scalar-first unit quaternions of active rotations; `R_XY` maps frame Y components into frame X; metres and TDB.
- **Transform cases:** at least 100 generated cases, every axis at the sign and edge angles, seeded random rotations and their negations, each run quaternion to matrix and back, matrix against sandwich product, and offset round trips about a local origin and about the heliocentric origin.
- **Rotating frame:** every JWST row round-trips through the rotating Sun-Earth frame about the small-mass L2 point.
- **Epoch fixtures:** per craft the first, middle and last knot and held-out whole-minute epochs between knots; at each, the spacecraft and the Sun are queried from the geocentre and their difference is compared with the interpolated heliocentric state. Each epoch is marked reconstructed or predicted as of its table's retrieval, since a table's later rows were predictions that today's solution may have revised.
- **Roman early arc:** the whole Roman arc is fetched on a halving ladder from the stage's 6 h step; each rung's interpolant is scored at the next rung's mid-grid samples, before and after the epoch `flight_physics_validation` starts scoring.
- **Constructed attitude:** real JWST science pointings on seeded days of operations are scored against the constructed elongation window and against the constructed boresight.
- **Render precision:** encounter-scale offsets are stored in float32 as absolute heliocentric coordinates and as local offsets, against float64 truth.

## 4. Acceptance

- **FR-01:** at least 100 cases; local position round trip at most 1 um; rotation round trip at most 1e-6 rad.
- **FR-02:** paths through the heliocentric origin at most `ROUND_TRIP_ULP_FACTOR` units in the last place of its magnitude, and rotating axes orthonormal.
- **FR-03:** each calibrated asset frame proper, reproduced by its quaternion, boresight row as recorded.
- **FR-04:** Sun direction within 0.01 deg of the independent query at three knots including the endpoints and at the held-out epochs of each craft.
- **FR-05:** each interpolant refuses epochs before and after its coverage.
- **FR-06:** clear of the impulsive events no step bridges (mids still above the tolerance on the finest rung pair, widened by that pair's step and listed with the error each rung makes there), a ladder step holds the 100 m replay tolerance over the Roman arc before the split epoch.
- **FR-07:** at least `MAST_MIN_RECORDS` real JWST pointings, all inside the constructed elongation window.
- **FR-08:** float32 local offsets inside the depth bar's 1 mm floor.

## 5. Outputs

`interface/frame_graph.json`, `transform_cases.csv`, `epoch_fixtures.csv`, `roman_arc_ladder.csv`, `jwst_real_pointing.csv`, `error_budget.csv`, the raw Horizons manifest, `reports/acceptance.json`, the figures with sidecars, and the executed proof set.

## 6. Limits

The constructed attitude is an engineering assumption of the frozen mission contract; MAST records target coordinates and exposure times but no roll, so roll is not scored. The micrometre bar is a statement about the double-precision interface about a local origin; an absolute heliocentric coordinate cannot carry it. Group 3 owns the active solver and its mission-horizon error budget (G3-05); this bundle supplies the reference it is compared against.
