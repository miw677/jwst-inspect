# Force Attitude Dynamics Protocol V1

We make the dynamics predictive rather than replayed: a heliocentric propagation against a held-out Horizons arc with and without radiation pressure, a faceted radiation-pressure force and torque on the labeled geometry, PhysX attitude gates with the calibrated inertia tensor, and a wheel-and-slew study that keeps the sun inside the pointing window.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

Sun, Earth, and Moon point-mass gravity with indirect terms propagates the published JWST state to kilometre-scale agreement over weeks, adding a fitted cannonball radiation pressure measurably shrinks the residual, the faceted pressure model on the labeled meshes produces an anti-sunward force at the documented order of magnitude, PhysX reproduces the analytic force and torque responses of the calibrated inertia, and a wheel array slews the observatory between attitudes without leaving the solar elongation window or violating momentum exchange.

## 2. Conditions

- **Inputs:** the published JWST Horizons tables and a geocentric Moon fetch with manifests; DE440 gravitational parameters as knobs; the mission-frame calibration's mass, centre of mass, and inertia; the published flight stage for the PhysX session.
- **Held-out arc:** the propagation consumes only the initial state, the perturber ephemerides, and constants; the spacecraft arc beyond the initial epoch serves as truth alone.
- **Radiation pressure:** the cannonball coefficient rides on knobs whose defaults cite the measured shield extent and calibrated mass; facet optical fractions are knobs documented as assumed pending measured momentum coefficients, and facet self-shadowing is recorded as unmodelled with the projected-area diagnostics beside the result.
- **Attitude:** the PhysX suite uses only interface calls proved in the pinned image, builds torque from equal-and-opposite force pairs, and enables gyroscopic forces; the wheel-and-slew integrator is the guide's coupled equations under RK4 with every gain and limit a knob.

## 3. Metrics

- **Propagation residual:** the maximum position error against the held-out arc for gravity alone, and again with radiation pressure, which must improve it.
- **Facet evidence:** force direction against the sun line, acceleration magnitude inside the documented order-of-magnitude band, torque about the calibrated centre of mass, and the projected-area diagnostics.
- **PhysX gates:** velocity change of a centred force, spin rate of a force couple, and torque-free momentum drift, each against its analytic value.
- **Step ladder:** the same three phases at each declared physics rate over the base session's simulated duration; the centred-force and force-couple errors at every rung against the G1-23 fixture bar, and their change across the ladder, which reports timestep convergence.
- **Slew gates:** wheel-bus momentum exchange, terminal pointing error and rate, and the solar elongation staying inside the science window along the whole slew.

## 4. Acceptance

- Every metric passes inside its knob tolerance or reports blocked with the measured deficit; the PhysX criteria block without a device budget.
- The step ladder passes when every rung's force and torque error is within the G1-23 bar and no rung's error differs from the finest rung's by more than the bar. A residual larger than budgeted is a finding about the force model, never a tolerance edit.

## 5. Evidence

- Terminal attempts seal under `records/runs/inspector_physics/<attempt_id>/`; trajectories, residual tables, facet diagnostics, the PhysX report, and slew traces ride in the run tree as parquet and JSON with figure sidecars.
