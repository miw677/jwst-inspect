# Dynamics Reference V1 Protocol

Task card G1-22 (time, coordinate-frame and astrodynamics reference validation), study `inspector_physics`, experiment `dynamics_reference_v1`. It delivers the card's October 2 joint fixture results for Haibin Zhang's G3-05 solver comparison and Chi Chun Siu's G2-03 sensor fixtures (handoff H-02), beside the September 25 frame bundle `frame_reference_v1`.

## Contents

- [1. Question](#1-question)
- [2. Inputs](#2-inputs)
- [3. Method](#3-method)
- [4. Acceptance](#4-acceptance)
- [5. Outputs](#5-outputs)
- [6. Limits](#6-limits)

## 1. Question

Does an independent double-precision reference of the inspector's motion about JWST and Roman, built from the published frames, targets and inspector, agree with itself, with other formulations of the same motion and with analytic limits over the whole declared episode horizon, and does its force model explain the targets' real trajectories? Where it does, its trajectories, fixtures and error budget are what a fast solver is scored against.

## 2. Inputs

- **Frame bundle:** `/data/shared/assets/digital_twin/frame_reference/versions/v1`, whose conventions this bundle keeps and whose Roman impulsive-event windows its epochs avoid.
- **Flight stages:** `/data/shared/assets/digital_twin/flight_stages/versions/v5` (the JWST grid) and the Roman table at `/data/shared/raw/roman_ephemeris/`.
- **Targets:** `data/calibration/mission_frames_{jwst,roman}.json` from `mission_frames_v1` on JWST scene v2 and Roman scene v3.
- **Inspector:** `/data/shared/assets/digital_twin/inspector_microsat/versions/v2`: mass, inertia, thrusters, exhaust speed, bounds and frame graph.
- **Mission contract:** `interface/v2/mission_contract_v1_1.yaml`, read by quantity id for ranges, speeds, horizons, steps, rates, torque, cadence and the inspector's radiation coefficient.
- **Time:** the NAIF leapseconds kernel `/data/shared/raw/naif_spice/naif0012.tls`.
- **Independent queries:** JPL Horizons sun-centred vectors of each target, the Earth, the Moon and seven planets on a 10 minute grid around each window epoch, retrieved in the run with URL, time, bytes and sha256.

## 3. Method

- **Windows:** three epochs per craft at the start, middle and end of its scored span, each one offset past a stage knot so the longest horizon stays in one stage interval; Roman windows keep their fetched span clear of the impulsive events.
- **Force model against real data:** at every interior knot the central difference of the target's tabulated velocity minus the modelled point-mass gravity is the acceleration the model does not carry; its quiet median is the target's non-gravitational acceleration.
- **Relative motion:** the inspector's centre of mass about the target's, differential point gravity of every body in the closed form `-mu (f(q) d + rho) / (|d|^3 (1 + f(q)))` with Battin's `f`, the inspector's cannonball radiation pressure minus the target's measured acceleration, and thrust held inertially with mass flow at the exhaust speed, integrated by DOP853 and split at every burn edge.
- **Fixtures:** the contract's clearances and an extra range at every contract speed and at rest with seeded directions in every window, an out-of-envelope range scored apart, and burns along each inspector body axis allocated as the largest pure force with no torque from the published thrusters: an impulse, an exact rocket-equation burn and one rounded to whole control periods.
- **Cross-checks:** a tolerance ladder; direct differencing in extended precision; the rotating Sun-Earth frame with its Coriolis, centrifugal and Euler terms; the target and inspector propagated separately about the Sun; an hourly ephemeris grid; fixed-step RK4 and semi-implicit Euler ladders run as one CUDA launch per rung with a NumPy twin measured against it.
- **Attitude:** the inspector's published inertia integrated torque-free against the Jacobi closed form, under constant principal torque, under an inertially fixed torque, and in pure spin.
- **Frames and time:** every state carried into the rotating, L2-centred, target body and asset frames with frame-rate terms and back; numerical derivatives of carried positions against carried velocities; one canonical test state per window; SOFA time scales against the leapseconds kernel.
- **Budget and controls:** every term's magnitude, and simplified models scored against the reference with the bundle's scorer at the contract horizons.

## 4. Acceptance

- **DR-01:** every case's reference agrees with its next tolerance rung over the longest horizon to the plan section 3.2 position bar.
- **DR-02:** extended-precision differencing, the rotating frame and the hourly grid agree with the reference to the position bar; the sun-centred pair to `PAIR_TOL_M`.
- **DR-03:** RK4 at the contract's integration step reproduces the reference to the position bar where forcing edges fall on steps; every rung of every scheme stays inside its first-order edge bound.
- **DR-04:** with forces off the propagator reproduces the straight line; a state at rest with no forces stays at rest.
- **DR-05:** every allocated burn has no torque and its speed change follows the rocket equation within the 1 percent fixture bar.
- **DR-06:** torque-free rates follow the closed form with energy and momentum conserved; constant torque, inertial torque and pure spin follow their closed forms.
- **DR-07:** every state round-trips through every frame to the position and velocity bars; carried velocities equal the derivative of carried positions.
- **DR-08:** SOFA and the kernel agree on leap seconds and the TT offset; the kernel's TDB formula agrees within the time a top-speed state takes to move the depth floor; window epochs round-trip through UTC.
- **DR-09:** in every window the modelled gravity explains the measured target acceleration to PV-01's fraction, and the remainder points away from the Sun inside PV-01's angle and band.
- **DR-10:** every case carries reference samples over the whole horizon, the scorer returns zero for the reference against itself, and every budget line is measured.

## 5. Outputs

`interface/reference_trajectories.parquet`, `window_states.parquet`, `fixture_cases.csv`, `target_non_gravitational.csv`, `ladder_errors.csv`, `burn_fixtures.csv`, `attitude_fixtures.csv`, `transform_round_trips.csv`, `canonical_test_state.json`, `time_scales.csv`, `force_inventory.csv`, `control_scores.csv`, `error_budget.csv`, `fixture_contract.json`, the raw Horizons manifest, `reports/acceptance.json`, the figures with sidecars, and the executed proof set.

## 6. Limits

The reference's agreement is software and model consistency plus the force model's fit to the targets' real tracks; it is not knowledge of the inspector's real optical properties, which no measurement exists for, nor of the targets' real attitude. The target's measured acceleration is the remainder of today's Horizons solution, which includes whatever that solution models beyond point-mass gravity. Group 3 owns the active solver and its mission-horizon verdict (G3-05); this bundle supplies the reference, the scorer and the measured size of each simplification.
