# Deployment Mechanisms Finding

Inspector and telescope disturbances that move the observing geometry must conserve what physics says they conserve. This finding records what the sealed run establishes for three disturbance sources: a hinged panel deploying on a free base, reaction-wheel imbalance, and micrometeoroid impulses. Every number is read from the record named beside it.

## Contents

- [1. Answer](#1-answer)
- [2. What Was Run](#2-what-was-run)
- [3. Acceptance](#3-acceptance)
- [4. What The Bars Test](#4-what-the-bars-test)
- [5. Status](#5-status)
- [6. Evidence](#6-evidence)

## 1. Answer

- **A hinged deployment on a free base conserves angular momentum in PhysX.** Over 480 steps the worst total-momentum drift is 1.10e-04 N m s on a 20.9 N m s scale, a fraction of 5.24e-06 against the 0.05 budget, and the base counter-rotates (-0.0553 rad/s) against the panel (0.1192 rad/s) (DM-01, `physx/deployment_report.json`).
- **Wheel imbalance forces at the spin frequency with rate-squared amplitude:** worst tone error 0.234 Hz against 0.5 Hz, fitted exponent 2.0000 against 2 plus or minus 0.05 (DM-02).
- **Micrometeoroid impulses arrive at their Poisson expectation** (825 events against 800, inside the 5 sigma budget) and accumulate exactly through the inertia (DM-03).

## 2. What Was Run

- **Protocol:** `research/studies/inspector_physics/protocols/deployment_mechanisms_v1.md`; experiment record `research/studies/inspector_physics/experiments/deployment_mechanisms_v1.yaml`; knobs `config/experiments/deployment_mechanisms_v1.yaml`; notebook `notebooks/experiments/inspector_physics/deployment_mechanisms_v1.py`; container program `src/programs/deployment_suite.py`.
- **Run of record:** attempt `deployment_mechanisms_v1__20260913T014202Z__apmc5__e08afa`, run `20260913T051410Z_deployment_mechanisms_v1_full`, Slurm job 4826, commit 638db1ea, clean; proof set `docs/notebooks/deployment_mechanisms_v1_full_e08afa`.
- **Scene:** the epoch flight stage with sha256 `2ef55dd1`, published as `flight_stages` version v1, at the scene's 60 steps per second.

## 3. Acceptance

4 of 4 criteria pass (`reports/acceptance.json`):

- **DM-01 deployment:** drift fraction 5.24e-06 against 0.05; counter-rotation present.
- **DM-02 wheel imbalance:** worst tone error 0.234 Hz, exponent 2.0000.
- **DM-03 micrometeoroids:** 825 events against an expectation of 800; impulse sum exact.
- **DM-04 identity:** the articulation session reports MEASURED with its stage identity recorded.

## 4. What The Bars Test

- **The PhysX criterion is DM-01 only.** DM-02 and DM-03 are host-side disturbance generators checked against their own closed forms; they establish that the generators are correct, not that a flight wheel or the L2 micrometeoroid environment has these parameters, which are knobs.
- **Readback warm-up is excluded.** The first two readback steps after attach carry a 5.37 N m s skew (`readback_warmup_steps`, `warmup_readback_skew_nms`); the drift is scored after them, so a consumer reading momentum in the first two steps of a session reads the skew, not physics.
- **One step size.** The deployment runs at 60 Hz only; step dependence of PhysX force and torque fixtures is measured in `force_attitude_dynamics_v1`.

## 5. Status

- **Plan label:** accepted against new bar as a G1-08 component fixture for momentum-conserving articulation and disturbance generation; flight-specific wheel and micrometoroid parameters stay engineering assumptions.
- **Retired path:** the run read the stage through the `flight_stages_v1` alias, now retired; the same bytes are `flight_stages/versions/v1`.

## 6. Evidence

- **Sealed record:** `records/runs/inspector_physics/deployment_mechanisms_v1__20260913T014202Z__apmc5__e08afa`, manifest sha256 `0b3f6acf`; values in `attempt/outputs/runs/20260913T051410Z_deployment_mechanisms_v1_full/reports/acceptance.json` and `physx/deployment_report.json`.
- **Proof set:** `docs/notebooks/deployment_mechanisms_v1_full_e08afa`, manifest sha256 `e78b37f0`.
