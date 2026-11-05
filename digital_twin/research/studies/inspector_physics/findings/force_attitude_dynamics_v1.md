# Force And Attitude Dynamics Finding

G1-23 sets a component bar for the inspector's force and torque fixtures: the error in the nonzero velocity and angular-velocity change at most 1 percent of the analytic value, with timestep convergence reported. The first run of record met the bar at a single PhysX step and reported no convergence. Our team added a step ladder and ran the experiment again; this finding records what both sealed runs establish. Every number is read from the record named beside it.

## Contents

- [1. Answer](#1-answer)
- [2. What Was Run](#2-what-was-run)
- [3. Acceptance](#3-acceptance)
- [4. The Step Ladder](#4-the-step-ladder)
- [5. What The Bars Do Not Establish](#5-what-the-bars-do-not-establish)
- [6. Status](#6-status)
- [7. Evidence](#7-evidence)

## 1. Answer

- **PhysX meets the G1-23 bar at every step tested, and the result does not depend on the step.** Over a 10 s simulated session at 60, 120, 240 and 480 Hz, the centred-force velocity-change error is at most 1.49e-05 and the force-couple angular-acceleration error at most 3.34e-03, against the 0.01 bar; neither error changes across the ladder by more than 6.93e-04 (criterion FD-07, `reports/step_ladder.csv`).
- **The torque residual is the analytic model's, not the integrator's.** The angular-acceleration error falls only from 3.34e-03 at 60 Hz to 2.64e-03 at 480 Hz, an eighth of the step for a fifth of the error, so most of it is the gyroscopic coupling of a body whose principal axes are not the torque axis, which the closed-form expectation `torque_z / I_zz` leaves out.
- **Finer steps degrade torque-free momentum conservation.** Free-spin momentum drift grows with the step count from 5.92e-05 at 60 Hz to 1.79e-03 at 480 Hz, which exceeds the session's own 1e-03 tolerance at 480 Hz; a consumer gains nothing in force accuracy by stepping PhysX finer than 60 Hz and loses momentum conservation.
- **The rest of the experiment reproduces the first run of record.** The heliocentric propagation, the radiation-pressure checks, the slew and the elongation window return the same values as job 4825 (section 3).

## 2. What Was Run

- **Protocol:** `research/studies/inspector_physics/protocols/force_attitude_dynamics_v1.md`, with the step-ladder metric and acceptance added; experiment record `research/studies/inspector_physics/experiments/force_attitude_dynamics_v1.yaml`; knobs `config/experiments/force_attitude_dynamics_v1.yaml`; notebook `notebooks/experiments/inspector_physics/force_attitude_dynamics_v1.py`; container program `src/programs/attitude_suite.py`, which now declares a physics rate on the session's physics scene (`--scene-steps-per-second`).
- **Run of record:** attempt `force_attitude_dynamics_v1__20261009T000034Z__apmc5__b617c6`, run `20261009T000042Z_force_attitude_dynamics_v1_full`, Slurm job 12526 on the admin card with 6 slices under its measured plan, commit eb198cd1, clean; the executed notebook's own run `20261009T000245Z_force_attitude_dynamics_v1_full` returns the same acceptance and ladder values to every digit; proof set `docs/notebooks/force_attitude_dynamics_v1_full_b617c6`.
- **First run of record:** attempt `force_attitude_dynamics_v1__20260913T014202Z__apmc5__41ed19`, run `20260913T050926Z_force_attitude_dynamics_v1_full`, Slurm job 4825, commit 638db1ea; proof set `docs/notebooks/force_attitude_dynamics_v1_full_41ed19`.
- **Scene and inputs:** the epoch flight stage with sha256 `2ef55dd1`, now read through its pinned path `flight_stages/versions/v1`, and the JWST v1.1 meshes for the faceted radiation pressure through `jwst_inspect_scene/versions/v1_1`, the same bytes the first run read through retired aliases; the mission-frame calibration at the run's commit.
- **Ladder:** the base session at the scene's authored 60 Hz, then three concurrent sessions declaring 120, 240 and 480 Hz, each holding the base session's 10 s simulated duration.

## 3. Acceptance

The run of record passes 7 of 7 criteria (`reports/acceptance.json`):

- **FD-01 propagation:** gravity-only residual 1,261.9 km against the 2,000 km budget over 30 days, the same as job 4825.
- **FD-02 radiation pressure:** the residual falls to 268.7 km, an improvement of 993.2 km.
- **FD-03 faceted pressure:** 1.560e-07 m/s2, anti-sun cosine 0.999.
- **FD-04 PhysX fixtures at 60 Hz:** every gate holds; velocity-change error 6.70e-06, angular-acceleration error 3.34e-03 (`physx/attitude_report.json`).
- **FD-05 slew:** settles at step 6,700 with pointing error 0.0000 deg and momentum drift 2.59e-15.
- **FD-06 elongation:** 89.97 deg throughout, inside the 85 to 135 deg window.
- **FD-07 step ladder:** worst velocity-change error 1.488e-05, worst angular-acceleration error 3.336e-03, largest change across the ladder 6.930e-04, bar 0.01.

## 4. The Step Ladder

- **60 Hz, 600 steps:** velocity 6.70e-06, angular acceleration 3.34e-03, momentum drift 5.92e-05.
- **120 Hz, 1,200 steps:** velocity 9.17e-06, angular acceleration 3.26e-03, momentum drift 9.16e-05.
- **240 Hz, 2,400 steps:** velocity 1.49e-05, angular acceleration 3.04e-03, momentum drift 5.47e-04.
- **480 Hz, 4,800 steps:** velocity 5.97e-06, angular acceleration 2.64e-03, momentum drift 1.79e-03, which fails the session's 1e-03 momentum tolerance.
- **Reading:** the velocity error sits at single-precision roundoff with no step trend; the angular-acceleration error carries a step-independent model residual; the momentum drift accumulates per step.

## 5. What The Bars Do Not Establish

- **FD-01's budget is coarse.** A 2,000 km budget over 30 days tests that point-mass gravity with indirect terms tracks the published arc to kilometre scale; it is not a mission-horizon dynamics reference. The inspector's relative motion over an episode is G1-22's `dynamics_reference_v1`, converged within 7.07e-13 m over 3600 s.
- **Radiation-pressure coefficients are assumed.** The cannonball coefficient and facet optical fractions are knobs documented as assumptions; FD-03 tests direction and order of magnitude.
- **The slew controller is a study controller.** FD-05 and FD-06 test exact momentum exchange and window compliance, not a flight attitude law.

## 6. Status

- **Plan label:** accepted against new bar for the G1-23 constant-force and constant-torque component fixtures, with timestep convergence reported; G3-05 owns the stricter mission-horizon budget.
- **Consumer guidance:** step PhysX at the scene's 60 Hz for force and torque fidelity; do not step finer to buy accuracy, because momentum conservation degrades with step count.

## 7. Evidence

- **Run of record:** `records/runs/inspector_physics/force_attitude_dynamics_v1__20261009T000034Z__apmc5__b617c6`; `attempt/outputs/runs/20261009T000042Z_force_attitude_dynamics_v1_full/reports/acceptance.json`, `step_ladder.csv`, `physx/attitude_report.json` and `physx/ladder_<rate>hz/attitude_report.json`, figure `figures/step_ladder.png` with its sidecar.
- **First run of record:** `records/runs/inspector_physics/force_attitude_dynamics_v1__20260913T014202Z__apmc5__41ed19`, manifest sha256 `042f5207`.
- **Proof sets:** `docs/notebooks/force_attitude_dynamics_v1_full_b617c6` and `docs/notebooks/force_attitude_dynamics_v1_full_41ed19` (manifest sha256 `25844564`).
- **Sizing:** plan `force_attitude_dynamics_v1` on 6 admin slices, from test run `force_attitude_dynamics_v1__20261008T235019Z__apmc5__06a1be` (job 12516): one session peaked at 4,622 MiB, three at 8,316 MiB, device utilization 0.4 percent mean.
