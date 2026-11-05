# Flight Physics Validation Protocol V1

We validate, independently of the authoring code, that the published flight stages carry real astrodynamics: the Horizons tracks obey Newtonian gravity with the sunshield's radiation pressure as the residual, they agree with a re-query from a different centre, the L2 and transfer geometry match the missions' documented scales, the constructed attitude keeps the shield toward the Sun and the boresight inside its elongation window, both observatories share one time grid, and the composed stage on a live seat renders the same state the provider computes.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

The second finite difference of the sun-relative Horizons positions equals the point-mass gravity of the Sun, Earth, Moon, and planets to within the radiation-pressure order, with the remaining residual pointing away from the Sun; the trajectory, attitude, and dual-craft geometry derived from the same tables stay inside their documented mission scales; and the stage composed from them reads back on a live seat within the tolerance knobs.

## 2. Conditions

- **Inputs:** the published flight-stage asset (parquet, sidecars, manifest) recorded by path and sha256; the raw Roman and Moon vector CSVs the manifest names, verified against their recorded hashes; planet vectors and re-query vectors fetched from the Horizons API into the attempt raw cache with a manifest; the promoted mission-frame calibrations.
- **Frames:** sun-centred J2000 ecliptic states in metres on the 6-hour TDB grid; the rotating Sun-Earth frame and the instantaneous L2 marker follow the flight-state service's definitions; body axes come from the calibrated alignment.
- **Seed:** the project seed selects every sampled epoch; counts and tolerances are knobs.
- **Network and seat:** Horizons fetches are connectivity-gated and report blocked with the transport error; the live readback needs the seat lease and reports blocked with the broker's own message otherwise.

## 3. Metrics

- **Gravity residual:** median ratio of the finite-difference-minus-model residual to the modelled acceleration on quiet epochs; median angle between the quiet residual and the anti-sun direction; ratio of the quiet residual to the cannonball estimate; epochs above the maneuver threshold listed with their dates.
- **Re-query agreement:** position and velocity differences between the parquet and a barycentre re-query differenced against the Sun at seeded epochs.
- **Interpolant error:** Hermite position at mid-grid epochs against Horizons at those epochs.
- **Mission scale:** JWST Earth distance inside its band; rotating-frame vertical loop period from zero crossings inside its band; fraction of Roman transfer steps with growing Earth distance.
- **Attitude:** elongation inside each mission window at every sample; sunward-axis sun angle under its ceiling; Earth and Moon on the sunward hemisphere; the calibration's shading verdict.
- **Dual geometry:** separation from sun-centred and earth-centred vectors agree on the shared grid; rows on the shared grid counted.
- **Live readback:** composed state orientation, sun orientation, and sun angular diameter at three time codes against the provider; state translation at the floating origin; exactly one active zero-gravity physics scene registered with the simulation manager.
- **Telemetry identity:** selected telemetry columns against an independent recomputation from raw rows.

## 4. Acceptance

- Every metric lands inside its tolerance, or the criterion reports blocked with the measured deficit. A miss is a finding, not a threshold change. A maneuver-like epoch is reported, never smoothed.

## 5. Evidence

- Terminal attempts are sealed under `records/runs/lighting_epochs/<attempt_id>/`; findings cite that path. Telemetry tables, residual tables, the dual-geometry table, planet and Moon states, the maneuver list, and the acceptance sheet publish into the run and attempt interface trees.
