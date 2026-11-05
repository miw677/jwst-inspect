# Microgravity Experiments Protocol V1

We prove the local free-fall convention with PhysX gates on the flight stage: a force-free body holds its velocity and line, a floating-origin rebase moves coordinates without an impulse, and a constant residual force reproduces its analytic acceleration.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Hypothesis

In the zero-gravity flight scene, PhysX integrates a free dynamic body without drift, survives a detach-translate-reattach rebase without a velocity change, and matches the symplectic-Euler closed form of a constant applied force within the declared tolerances.

## 2. Conditions

- **Inputs:** the published flight-stage asset whose physics scene declares zero gravity with its free-fall rationale; the probe body spawns far outside every collider.
- **One session:** all three phases run inside one Kit session through the interface calls the physx_episode program proved in the pinned image; positions read back through the PhysX transformation query and velocities through the USD attribute PhysX writes.
- **Knobs:** step count, step size, probe mass, initial velocity, rebase offset, force, and every tolerance are environment knobs with documented defaults.

## 3. Metrics

- **Hold:** maximum velocity deviation and straight-line position error over the force-free phase.
- **Rebase:** velocity difference across the teleport and the straight-line error of the continued track.
- **Residual:** relative error of the measured acceleration against force over mass, and the position error against the symplectic-Euler closed form.

## 4. Acceptance

- Every gate inside its tolerance, or blocked with the measured deficit when no device budget is granted. A miss is a finding about the solver configuration, never a tolerance edit.

## 5. Evidence

- Terminal attempts seal under `records/runs/inspector_physics/<attempt_id>/`; the session stage, per-phase traces, and the gate report ride in the run tree with the executed notebook.
