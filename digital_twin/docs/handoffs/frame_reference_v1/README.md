# Frame Reference V1

The G1-22 time, frame and astrodynamics reference bundle, for Haibin Zhang's G3-05 solver comparison and Chi Chun Siu's G2-03 sensor fixtures (handoff H-02). It states one frame graph with its conventions, checks the transform functions on generated cases, checks epoch fixtures against an independent Horizons query, scores Roman's arc before the stage interpolant's first scored epoch, tests the constructed attitude against real JWST pointing, and carries the numerical error budget. The run of record is attempt `frame_reference_v1__20260930T152847Z__apmc5__efca6d` (Slurm job 8720, CPU partition), green on all eight criteria, sealed under `records/runs/lighting_epochs/`, with its executed proof set at `docs/notebooks/frame_reference_v1_full_efca6d`.

## Contents

- [1. Conventions](#1-conventions)
- [2. Files](#2-files)
- [3. What The Run Establishes](#3-what-the-run-establishes)
- [4. Findings For Consumers](#4-findings-for-consumers)
- [5. Limits](#5-limits)
- [6. Reproduce](#6-reproduce)

## 1. Conventions

- **Quaternions:** scalar-first `(w, x, y, z)` unit quaternions of active rotations; `q` and `-q` are one rotation.
- **Rotation matrices:** `R_XY` maps components in frame Y into frame X, so `v_X = R_XY v_Y`.
- **Inertial frame:** J2000 mean ecliptic and equinox, sun-centred, metres and TDB, as the Horizons tables with `VEC_CORR NONE`.
- **Target frames:** each target's body frame has `+Z` along the boresight and `+X` sunward transverse; its asset frame maps into it by the calibrated `R_BA` of `mission_frames_v1` on JWST v2 and Roman v3.
- **Inspector frames:** the published inspector's own frame graph, hung under whichever target body the encounter flies.
- **Positions:** the transform functions carry offsets about a local origin (the target's centre of mass); absolute heliocentric coordinates are used only for origins (section 4).

## 2. Files

- **`frame_graph.json`:** every frame with its parent, origin, axes, transform kind and source, and the conventions above.
- **`transform_cases.csv`:** 120 generated cases (the 36 axis and edge-angle cases, seeded random rotations and their negations) with every round-trip residual.
- **`epoch_fixtures.csv`:** per craft the first, middle and last knot and 20 held-out whole-minute epochs, each with the interpolated and the independently queried heliocentric position, the Sun-direction difference, whether the epoch was reconstructed or predicted when its table was retrieved, and whether it falls in a Roman event window.
- **`roman_arc_ladder.csv` and `roman_impulsive_events.csv`:** the Roman arc on a 360, 180, 90 and 45 minute ladder, each rung scored at the next rung's mid-grid samples, and the impulsive events no step bridges.
- **`jwst_real_pointing.csv`:** 542 real JWST science pointings from MAST on 24 seeded days of operations, each with its solar elongation and its angle from the constructed boresight.
- **`error_budget.csv`:** every budget line with its measurement, bound and kind.
- **`manifest.csv`:** every Horizons table the run fetched, with URL, retrieval time, bytes and sha256; the tables themselves are in the bundle's `raw/` folder.

## 3. What The Run Establishes

- **FR-01 transform functions:** 120 cases; the offset round trip about a local origin reaches 1.49e-12 m against the 1 um bar, and the quaternion round trip 2.98e-8 rad against 1e-6 rad.
- **FR-02 heliocentric paths:** the same offset carried through the absolute heliocentric origin reaches 1.52e-5 m, half a unit in the last place of a double at the Sun-JWST distance (3.05e-5 m); every JWST row round-trips through the rotating Sun-Earth L2 frame within 4.78e-7 m with orthonormal axes.
- **FR-03 asset frames:** both calibrated `R_BA` are proper rotations reproduced by their quaternions to 2.2e-16.
- **FR-04 epoch fixtures:** the interpolated Sun direction agrees with the independent geocentre query to at most 2.16e-4 deg at 46 epochs, against the 0.01 deg bar.
- **FR-05 span:** both interpolants refuse epochs before and after their coverage.
- **FR-06 Roman early arc:** clear of the impulsive events, a 90 minute grid holds the 100 m replay tolerance before 2026-09-05 (63.0 m); the 6 h stage grid does not (369.7 m), and neither does 3 h (147.7 m).
- **FR-07 real pointing:** all 542 real pointings lie inside the constructed 85 to 135 deg elongation window (86.9 to 134.1 deg observed).
- **FR-08 render precision:** float32 offsets from a local origin stay within 5.98e-6 m of truth, inside the 1 mm depth floor.

## 4. Findings For Consumers

- **Carry positions about a local origin.** A double cannot hold a micrometre at 1.5e11 m (FR-02), and a float32 renderer given absolute heliocentric coordinates misplaces encounter-scale offsets by 138.6 m, the whole offset, against 5.98e-6 m for local offsets.
- **Roman's Horizons solution carries six impulsive events.** Their windows are 2026-08-31 03:45 to 06:45, 2026-08-31 14:15 to 17:15, 2026-09-04 17:15 to 20:15, 2026-09-08 11:15 to 14:15, 2026-09-14 11:15 to 14:15 and 2026-09-21 11:15 to 14:15 TDB. Inside them the interpolant's error does not shrink as the step halves (8,196 m at 3 h and 8,158 m at 90 minutes on 2026-09-04, peak 14,406 m on 2026-08-31), so a solver or a replay must break its interpolant at them rather than refine the grid. The 2026-09-08 window is the maneuver `flight_physics_validation` already excludes.
- **Replaying Roman before 2026-09-05 at the replay tolerance needs a flight-stage revision.** It takes a 90 minute grid broken at the events; `flight_stages/v5` uses 6 h. That revision belongs to G1-10S's stable package, and `flight_physics_validation` keeps scoring Roman from 2026-09-05 until it lands.
- **JWST's stage table is a July prediction after 2026-07-03.** At epochs reconstructed when it was retrieved it agrees with today's solution within 37.0 m; at later epochs it differs by up to 607 km (2026-11-09), while the Sun direction still meets its bar. A consumer who needs JWST's current late-2026 position re-queries rather than reading the stage.
- **The constructed attitude is geometry, not history.** It holds the boresight at the ecliptic pole with the sunshield sunward and respects the real field of regard, but it sits a median 74.2 deg from where JWST actually pointed (1.7 to 175.2 deg), so no claim about a specific real observation rests on it.

## 5. Limits

- **Roll:** MAST records target coordinates and exposure start, not roll, so the constructed roll is not scored.
- **Time scales:** MAST exposure starts are MJD in UTC and the stage runs in TDB; the 69 s difference moves the Sun direction far below every figure above.
- **Scope:** the checks are software consistency and ephemeris reproduction; the solver's mission-horizon error budget is Group 3's (G3-05). The flight-physics gravity, re-query and interpolant checks of `flight_physics_validation` are repointed to `flight_stages/v5` in the same request.

## 6. Reproduce

From a clean clone at the merge commit, on the CPU partition:

```bash
git-temu clone && cd jwst_inspect/digital_twin
ROOT=$(python tools/allocate_attempt.py --study lighting_epochs --experiment frame_reference_v1 | tail -1)
DT_ATTEMPT_ROOT="$ROOT" sbatch sbatch/run_frame_reference.sbatch
```

The run re-queries Horizons and MAST, so an epoch predicted today may later be reconstructed and move the prediction-drift line; every other line reproduces within its bound.
