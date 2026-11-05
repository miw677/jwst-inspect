# H-02 Notice: Dynamics Reference v1

Our Group 1 notice for handoff H-02 (mission frames and physics parameters, task card G1-22, October 2 validation). The independent relative-dynamics reference and its fixtures are ready for G3-05 and G2-03. This notice says what they hold, what a consumer must do with them, and what they do not claim.

## Contents

- [1. Recipients](#1-recipients)
- [2. What Is Delivered](#2-what-is-delivered)
- [3. What A Consumer Must Do](#3-what-a-consumer-must-do)
- [4. What It Does Not Claim](#4-what-it-does-not-claim)
- [5. Evidence](#5-evidence)

## 1. Recipients

- **Group 3, Autonomous Inspection:** Haibin Zhang, whose G3-05 fast environment is scored against these trajectories, and David W. Trott, its reviewer.
- **Group 2, Benchmark:** Chi Chun Siu, for the G2-03 force and torque fixtures.
- **Publication completes the handoff:** the bundle is requested as `dynamics_reference/v1` once the request that carries it merges, so its reproduction record names a commit on `main`; a recipient who finds a problem reports it, and we answer with a new version.

## 2. What Is Delivered

- **Run of record:** attempt `dynamics_reference_v1__20261002T192153Z__apmc5__f2328d` (job 9452), 10 of 10 criteria, sealed read-only.
- **Reference trajectories:** 474 cases about JWST v2 and Roman v3 at six real epochs, each sampled every 5 s over 3600 s in inertial, rotating and target-body axes: free drift at 5, 25, 60, 100 and 1000 m at the contract speeds, and 108 burns from the inspector's actual thrusters.
- **Fixtures and their checks:** burns against the rocket equation, torque-free and torqued attitude against closed forms, every frame round trip, one canonical test state per window in every frame, and SOFA against the NAIF kernel at ten epochs.
- **The scorer and the budget:** `dtlib.dynamicsreference.score` in Group 3's own terms, ten simplified models scored at 15, 30 and 60 minutes, and a 27-line error budget with each line's bound and cause.
- **Guide:** `docs/handoffs/dynamics_reference_v1/README.md`, the conventions, every file and how to reproduce the run.

## 3. What A Consumer Must Do

- **Model differential radiation pressure with the target's measured acceleration.** It moves the inspector 0.085 m about JWST and 0.214 m about Roman in 30 minutes; omitting it scores 0.214 m against the 0.10 m target, and a cannonball for the target in place of its measured value scores 0.118 m. Differential gravity is small at encounter range (omitting it scores 2.15e-4 m) and linearising it costs 2.97e-11 m.
- **Keep every frame term.** A rotating frame without its Coriolis, centrifugal and Euler terms scores 0.058 m at 30 minutes and 0.233 m at an hour; a velocity carried without the frame-rate term is wrong by 2.53e-4 m/s.
- **Align thrust edges to the step.** RK4 at 0.01 s matches the reference to 5.01e-10 m when burn edges fall on steps; at the 0.2 s control period an edge inside a step puts 24 burn cases over the target at 30 minutes.
- **Take TDB from TT.** TDB read as UTC plus the periodic term is 69.184 s wrong.

## 4. What It Does Not Claim

- **The inspector's mass, area, reflectivity, inertia and thrust are scenario assumptions** from `inspector_microsat/v2`; reflectivity 1 instead of 1.3 alone scores 0.060 m at 30 minutes.
- **The target's acceleration is a per-window median.** About JWST its knot-to-knot spread reaches 7.17e-8 m/s², which held over an hour is 0.465 m.
- **These are reference fixtures, not the solver's validation;** G3-05 owns the mission-horizon budget.

## 5. Evidence

- **Sealed record:** `/data/groups/digital_twin/records/runs/inspector_physics/dynamics_reference_v1__20261002T192153Z__apmc5__f2328d/`.
- **Proof set:** `docs/notebooks/dynamics_reference_v1_full_f2328d/`.
- **Protocol:** `research/studies/inspector_physics/protocols/dynamics_reference_v1.md`.
- **Decisions:** D-apmc5-294 (this bundle supersedes request 145's draft), D-apmc5-295 (differential radiation pressure against the measured target acceleration).
