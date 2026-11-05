# Dynamics Reference V1

The G1-22 joint fixture results for David W. Trott and Haibin Zhang's G3-05 relative dynamics and Chi Chun Siu's G2-03 force and torque fixtures (handoff H-02, October 2 validation). It is an independent double-precision reference for the inspector's motion about JWST v2 and Roman v3 at real epochs: Horizons-driven differential gravity of the Sun, Earth, Moon and seven planets, the inspector's radiation pressure against the target's own measured non-gravitational acceleration, free drift and burns from the inspector's actual thrusters, attitude fixtures, frame and time conversions, a fixed-step convergence ladder, and the scorer Group 3's targets are stated in. It builds on `frame_reference/v1`'s conventions and replaces nothing in it. The run of record is attempt `dynamics_reference_v1__20261002T192153Z__apmc5__f2328d` (Slurm job 9452, batch partition, one slice), green on all ten criteria, sealed under `records/runs/inspector_physics/`, with its executed proof set at `docs/notebooks/dynamics_reference_v1_full_f2328d`.

## Contents

- [1. Conventions](#1-conventions)
- [2. Files](#2-files)
- [3. What The Run Establishes](#3-what-the-run-establishes)
- [4. Findings For Consumers](#4-findings-for-consumers)
- [5. Limits](#5-limits)
- [6. Reproduce](#6-reproduce)

## 1. Conventions

- **Frames and rotations:** those of `frame_reference/v1`: scalar-first `(w, x, y, z)` active unit quaternions, `R_XY` maps components in Y into X, the J2000 mean ecliptic Sun-centred frame in metres and TDB.
- **Relative state:** the inspector's centre of mass about the target's, in inertial axes unless a column names another frame, metres and metres per second, seconds from each window's epoch in TDB.
- **Other frames:** `rot` is the rotating Sun-Earth frame (radial Sun to Earth, along-track, orbit normal); `body` is the target body frame of the constructed attitude (`+Z` boresight, `+X` sunward transverse). Their velocities carry the frame-rate term.
- **Force model:** each body's point-mass gravity differenced in closed form, `-mu (f(q) d + rho) / (|d|^3 (1 + f(q)))`, so no difference of two heliocentric magnitudes is taken; the inspector as a cannonball with the published `inspector_microsat/v2` mass, area and the contract's reflectivity; the target's non-gravitational acceleration measured from its own Horizons track in each window; thrust held inertially with mass flow at the exhaust speed.
- **Scoring:** `dtlib.dynamicsreference.score`, the 95th percentile of per-case worst errors over a horizon against Group 3's 0.10 m and 0.001 m/s targets, with the percentile over samples, the maxima and every exceeded case beside it. Out-of-envelope cases are scored apart.

## 2. Files

- **`reference_trajectories.parquet`:** 474 cases, each sampled every 5 s over 3600 s (721 samples), in inertial, rotating and target-body axes, with the inspector's mass.
- **`fixture_cases.csv`:** every case's window, epoch, initial state, mass, radiation coefficient, target acceleration and burn: 360 free-drift cases (ranges 5, 25, 60, 100 and 1000 m at the contract speeds and at rest), 108 burns and 6 burn twins.
- **`window_states.parquet`:** the Sun-centred state of the target and of every gravitating body at every 10-minute knot of each 24 h window, the ephemeris the reference interpolates.
- **`fixture_contract.json`:** the conventions, frames, force model, scorer and the digest of every input, for an adapter to read rather than restate.
- **`target_non_gravitational.csv`:** the target's measured acceleration per window, with its anti-sun angle, fraction of gravity, knot-to-knot spread and ratio to the illustrative cannonball.
- **`burn_fixtures.csv` and `attitude_fixtures.csv`:** every burn against the rocket equation, and the torque-free, constant-torque, inertial-torque and pure-spin fixtures against their closed forms.
- **`ladder_errors.csv`:** RK4 and semi-implicit Euler at eight fixed steps from 60 s to 0.01 s, each case's error against the reference and its first-order edge bound.
- **`transform_round_trips.csv` and `canonical_test_state.json`:** every case's first and last state through every frame and back, and one test state per window written in every frame with the inspector's attitude and the port navigation camera's optical axis.
- **`time_scales.csv`:** UTC, TAI, TT and TDB at ten epochs by SOFA and by the NAIF leapseconds kernel.
- **`force_inventory.csv`, `control_scores.csv` and `error_budget.csv`:** every force term's size and the displacement it alone makes, ten simplified models scored at 900, 1800 and 3600 s, and the 27-line budget with each line's bound and cause.

## 3. What The Run Establishes

- **DR-01 reference convergence:** all 474 cases agree with the next tolerance rung within 7.07e-13 m over the whole 3600 s horizon.
- **DR-02 independent formulations:** extended-precision direct differencing agrees within 4.64e-13 m, the rotating frame with its frame terms within 3.93e-8 m and an hourly ephemeris grid within 5.08e-13 m; the target and inspector propagated separately about the Sun agree within 1.88e-4 m, the double-precision floor at the heliocentric distance.
- **DR-03 timestep convergence:** RK4 at the contract's 0.01 s step reproduces the reference within 5.01e-10 m wherever forcing edges fall on step boundaries; a burn edge inside a step costs up to 2.36e-2 m at 0.01 s, and all 7,008 rung errors stay inside their first-order edge bounds. The ladder ran as one fused CUDA launch per rung.
- **DR-04 analytic limits:** with every force off the reference follows the straight line within 4.55e-13 m, and a state at rest stays exactly at rest.
- **DR-05 burns:** all six body axes allocate a pure force from the actual thruster lever arms with a torque residual of at most 1.14e-17 N m, and all 108 burns follow the rocket equation within 1.33e-5 of their speed change.
- **DR-06 attitude:** torque-free rates follow the Jacobi closed form within 1.22e-15 rad/s on both branches, constant and inertial torques within 4.2e-8 rad and 3.5e-13 of the momentum.
- **DR-07 frames:** every state round-trips through the rotating, body and asset frames within 4.82e-13 m and 1.97e-12 m/s, and through the L2 frame within 1.56e-5 m against its double-precision bar of 2.44e-4 m; carried velocities equal the derivative of carried positions within 3.01e-12 m/s.
- **DR-08 time scales:** SOFA and the NAIF kernel agree on every leap-second count and the TT offset at ten epochs, and the kernel's TDB formula agrees within 2.66e-5 s.
- **DR-09 the force law meets the data:** in all six windows the point-mass model explains the target's tabulated motion to 3.62e-5 of gravity, and what is left points within 5.92 degrees of anti-sun at 0.65 to 0.95 of the illustrative cannonball, as radiation pressure does.
- **DR-10 completeness:** every case carries 721 samples, the scorer returns zero for the reference against itself, and every one of the 27 budget lines is measured.

## 4. Findings For Consumers

- **Differential radiation pressure is the force that moves the inspector.** At 25 m the inspector's radiation pressure minus the target's measured acceleration leaves 5.23e-8 m/s² about JWST and 1.32e-7 m/s² about Roman, which alone carry it 0.085 m and 0.214 m in 30 minutes. The largest gravity term, Earth's at 1000 m about Roman, would carry it 4.17e-3 m in 30 minutes if held. Omitting radiation pressure scores 0.214 m at 30 minutes against the 0.10 m target; omitting gravity scores 2.15e-4 m.
- **Take the target's acceleration from its trajectory, not a cannonball.** The illustrative cannonball for the target in place of its measured acceleration scores 0.118 m at 30 minutes and 0.472 m at an hour; the measured value is in `target_non_gravitational.csv` per window.
- **The inspector's reflectivity is an assumption that matters.** Coefficient 1 in place of 1.3 scores 0.060 m at 30 minutes and 0.242 m at an hour, so a solver that inherits a different coefficient carries that error.
- **Linearised gravity is safe inside the envelope.** It scores 2.97e-11 m at 30 minutes inside the envelope, and 2.08e-8 m over an hour at 1000 m.
- **A rotating frame needs all its frame terms.** Dropping the Coriolis, centrifugal and Euler terms scores 0.058 m at 30 minutes and 0.233 m at an hour, where 72 in-envelope cases exceed the target; a velocity carried without the frame-rate term is wrong by 2.53e-4 m/s.
- **Put thrust edges on step boundaries.** RK4 is exact to 5.01e-10 m when burn edges fall on steps, but an edge inside a step is first order: at the 0.2 s control period 24 burn cases exceed the target at 30 minutes (0.110 m), and at 0.01 s the worst misaligned edge costs 2.36e-2 m. A solver either aligns commands to its step or integrates the partial step.
- **Every simplified model meets the velocity target.** The worst, the straight line, scores 4.80e-4 m/s at an hour against 0.001 m/s.
- **TDB is not UTC plus the periodic term.** That reading, in the draft contract of request 145, drops the leap seconds and the TT offset and is 69.184 s wrong; take TDB from TT.

## 5. Limits

- **The target's acceleration varies inside a window.** The reference holds each window's median; its knot-to-knot 95th-percentile spread is 3.67e-8 to 7.17e-8 m/s² about JWST (attitude-dependent radiation pressure) and below 3.4e-10 m/s² about Roman, and JWST's widest spread held over an hour corresponds to 0.465 m in the error budget. A consumer modelling a specific hour of JWST should read its own window's spread.
- **Inspector parameters are scenario assumptions.** Mass, area, reflectivity, inertia, thrust and exhaust speed are the published `inspector_microsat/v2` values and the contract's ranges, not measured hardware.
- **Six windows.** Three epochs per craft across each target's scored span (JWST 2022-07-12, 2024-07-06, 2026-07-01; Roman 2026-09-05, 2026-09-18, 2026-09-30 TDB), each queried live from Horizons at 10-minute knots over 24 h.
- **The constructed attitude is geometry, not history,** as `frame_reference/v1` establishes.
- **This is the reference, not the solver's validation.** G3-05 compares its fast environment against these trajectories with this scorer and owns the mission-horizon error budget.
- **Device telemetry is card-wide.** The compute figure samples the shared card; the run's own process held 556 MiB (`measure_kernel.json` in the sealed record).

## 6. Reproduce

From a clean clone at the merge commit, on the batch partition with the measured plan the sealed record carries:

```bash
git-temu clone && cd jwst_inspect/digital_twin
ROOT=$(python tools/allocate_attempt.py --study inspector_physics --experiment dynamics_reference_v1 | tail -1)
cp /data/groups/digital_twin/records/runs/inspector_physics/dynamics_reference_v1__20261002T192153Z__apmc5__f2328d/attempt/gpu_plan.json "$ROOT/"
DT_ATTEMPT_ROOT="$ROOT" sbatch --comment="$(jwst-gpu-plan comment "$ROOT/gpu_plan.json")" sbatch/run_dynamics_reference.sbatch
```

The run re-queries Horizons for its windows; two runs on October 2 returned identical measurements on every criterion (jobs 9446 and 9452).
