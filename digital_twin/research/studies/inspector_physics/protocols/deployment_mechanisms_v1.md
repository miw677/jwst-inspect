# Deployment Mechanisms Protocol V1

We test articulated mechanics on a free base and the disturbance environment around them: a velocity-driven hinge must exchange momentum with its floating base rather than create it, wheel imbalance must force at the spin frequency with rate-squared amplitude, and micrometeoroid impulses must accumulate as a seeded Poisson rate random walk.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

PhysX deploys a hinged panel on a free-floating base with the base counter-rotating and total angular momentum bounded by the constraint-solver budget, while the host-side disturbance generators reproduce the analytic signatures their parameters imply: a spin-frequency tone scaling as rate squared, and Poisson arrivals whose attitude response steps at events and accumulates.

## 2. Conditions

- **Inputs:** the published flight stage for the PhysX session; base and panel masses, hinge drive, and every tolerance are knobs; the micrometeoroid rate and mass are illustrative knobs labeled as such, not a flux claim.
- **One session:** the articulation runs through the joint and drive schemas of the standard physics model with gyroscopic-clean bodies and zero damping; momentum is computed about the pair's combined centre of mass from the read-back states and authored box inertias.
- **Budget:** the momentum gate is measured against the panel's own momentum scale, because an iterative constraint solver holds a joint by force, not by conservation law.

## 3. Metrics

- **Articulation:** worst total-momentum drift as a fraction of the panel momentum scale, the base counter-rotation sign, and the panel actually moving.
- **Imbalance:** the forcing tone frequency against the commanded spin rate and the log-log amplitude exponent against two.
- **Impulses:** the seeded event count against its Poisson expectation and the rate history stepping exactly at arrivals.

## 4. Acceptance

- Every metric passes or reports blocked with the measured deficit; the PhysX criterion blocks without a device budget. This experiment is a stretch deliverable and its knobs stay study-scale, never flight-hardware claims.

## 5. Evidence

- Terminal attempts seal under `records/runs/inspector_physics/<attempt_id>/`; the session stage, deployment trace, spectra, and event tables ride in the run tree with figure sidecars.
