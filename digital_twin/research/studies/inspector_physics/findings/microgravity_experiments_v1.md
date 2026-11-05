# Microgravity Experiments Finding

The flight stages declare a zero-gravity local frame, and every inspector fixture downstream assumes PhysX honours it. This finding records what the sealed run establishes about that convention: a free body holds its state, a floating-origin rebase adds no impulse, and a constant residual force reproduces its closed form. Every number is read from the record named beside it.

## Contents

- [1. Answer](#1-answer)
- [2. What Was Run](#2-what-was-run)
- [3. Acceptance](#3-acceptance)
- [4. What The Bars Test](#4-what-the-bars-test)
- [5. Status](#5-status)
- [6. Evidence](#6-evidence)

## 1. Answer

- **The local free-fall convention holds in PhysX.** A force-free probe holds its velocity to 7.45e-10 m/s against a 1e-06 m/s tolerance over 600 steps (MG-01), a 25 m detach-translate-reattach rebase changes its velocity by exactly zero (MG-02), and a constant 0.6 N residual force reproduces force over mass to 8.94e-07 relative error against 1e-03 (MG-03).
- **Position checks are bounded by single-precision storage, not by the integrator.** PhysX stores positions in float32, so at a 60 m spawn distance the straight-line and parabola errors of 1.04e-03 m are judged against a budget of 2.30e-03 m that is almost entirely the float32 spacing times the step count.

## 2. What Was Run

- **Protocol:** `research/studies/inspector_physics/protocols/microgravity_experiments_v1.md`; experiment record `research/studies/inspector_physics/experiments/microgravity_experiments_v1.yaml`; knobs `config/experiments/microgravity_experiments_v1.yaml`; notebook `notebooks/experiments/inspector_physics/microgravity_experiments_v1.py`; container program `src/programs/microgravity_suite.py`.
- **Run of record:** attempt `microgravity_experiments_v1__20260913T014202Z__apmc5__72e94e`, run `20260913T050625Z_microgravity_experiments_v1_full`, Slurm job 4824, commit 638db1ea, clean; proof set `docs/notebooks/microgravity_experiments_v1_full_72e94e`.
- **Scene:** the epoch flight stage with sha256 `2ef55dd1`, published as `flight_stages` version v1; its physics scene declares zero gravity with the free-fall rationale that solar gravity near L2 is shared by every co-moving body.
- **Probe:** a 12 kg, 0.25 m sphere spawned 60 m from the spacecraft, outside every collider, at the scene's 60 steps per second.

## 3. Acceptance

4 of 4 criteria pass (`reports/acceptance.json`):

- **MG-01 free hold:** velocity hold error 7.45e-10 m/s; line error 1.04e-03 m against a budget of 2.30e-03 m.
- **MG-02 rebase:** velocity change 0.00e+00 m/s across the teleport; post-rebase line error 3.46e-04 m against 7.73e-04 m.
- **MG-03 residual force:** acceleration error 8.94e-07 against 1e-03; parabola error 1.04e-03 m against 2.30e-03 m.
- **MG-04 identity:** the suite reports MEASURED with its session stage and scene digest recorded.

## 4. What The Bars Test

- **Software consistency, not mission physics.** The criteria show that the PhysX scene integrates a free body and a constant force as the closed forms predict; they do not test relative orbital dynamics, which the G1-22 dynamics reference covers.
- **The absolute line floor is not binding.** `MG_LINE_TOL_M` of 1e-05 m is added to the measured float32 spacing at the phase's coordinate magnitude times its step count (`physx/microgravity_report.json`, `quantization_budget_m`); a consumer that needs sub-millimetre positions at tens of metres must carry positions about a local origin, as the G1-22 frame reference states.
- **One step size.** The run steps at the scene's 60 Hz only; the force fixture's step dependence is measured in `force_attitude_dynamics_v1`.

## 5. Status

- **Plan label:** accepted against new bar as a G1-08 and G1-22 component fixture for the zero-gravity convention; the mission-horizon dynamics bar is G1-22's `dynamics_reference_v1`.
- **Retired path:** the run read the stage through the `flight_stages_v1` alias, now retired; the same bytes are `flight_stages/versions/v1`.

## 6. Evidence

- **Sealed record:** `records/runs/inspector_physics/microgravity_experiments_v1__20260913T014202Z__apmc5__72e94e`, manifest sha256 `ea0b4d5c`; acceptance and gate values in `attempt/outputs/runs/20260913T050625Z_microgravity_experiments_v1_full/reports/acceptance.json` and `physx/microgravity_report.json`.
- **Proof set:** `docs/notebooks/microgravity_experiments_v1_full_72e94e`, manifest sha256 `79a01d80`.
