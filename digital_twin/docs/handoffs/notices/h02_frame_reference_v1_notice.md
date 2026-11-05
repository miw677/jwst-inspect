# H-02 Notice: Frame Reference v1 Is Published

Our Group 1 notice for handoff H-02 (mission frames and physics parameters, task cards G1-22 and G1-10S). The time, coordinate-frame and astrodynamics reference bundle is published as `frame_reference/v1`. This notice says what it holds, what a consumer must do with it, and what it does not claim.

## Contents

- [1. Recipients](#1-recipients)
- [2. What Is Published](#2-what-is-published)
- [3. What A Consumer Must Do](#3-what-a-consumer-must-do)
- [4. What It Does Not Claim](#4-what-it-does-not-claim)
- [5. Evidence](#5-evidence)

## 1. Recipients

- **Group 3, Autonomous Inspection:** Haibin Zhang, whose solver validates against our frame and epoch fixtures.
- **Group 2, Benchmark:** Chi Chun Siu, for the epoch-environment fixtures.
- **Publication completes the handoff** (D-apmc5-133); a recipient who finds a problem reports it, and we answer with a new version.

## 2. What Is Published

- **Location:** `/data/shared/assets/digital_twin/frame_reference/versions/v1/`, 202 files, with `REPRODUCE.json` naming merge commit `b05eb1b8` and the sealed run of record `frame_reference_v1__20260930T152847Z__apmc5__efca6d` (job 8720, 8 of 8 criteria).
- **Interface files (`interface/`):** the frame graph, 120 transform cases with their round-trip residuals, 46 epoch fixtures, the error budget, the Roman halving ladder, the six Roman impulsive events with their windows, and the MAST pointing check.
- **Horizons responses (`horizons/`):** every table the run fetched, with its query, retrieval time and sha256 in the enclosed manifest.
- **Guide:** `README.md`, the conventions (scalar-first active quaternions; `R_XY` maps Y components into X; the J2000 ecliptic Sun-centred frame in metres and TDB) and how to reproduce the run.

## 3. What A Consumer Must Do

- **Carry positions about a local origin.** About a local origin the position round trip holds 1.49e-12 m; through the absolute heliocentric origin it reaches 1.52e-5 m, the double-precision floor at the Sun-JWST distance, and a single-precision renderer loses the whole 138.6 m offset while keeping local offsets to 5.98e-6 m.
- **Break a Roman interpolant at the six impulsive events.** No interpolation step bridges them. Clear of them, the 6 h stage grid reaches 369.7 m before 2026-09-05 against the 100 m replay tolerance, and a 90 minute grid holds it; the flight-stage revision on that grid comes with the G1-10S stable package (D-apmc5-242). Until then, score Roman from 2026-09-05.
- **Treat JWST's predicted epochs as predictions.** After its table's July retrieval they drift up to 607 km from today's solution; its reconstructed epochs agree within 37 m.

## 4. What It Does Not Claim

- **Constructed attitude is geometry, not recorded pointing.** All 542 real JWST science pointings from MAST lie inside the constructed elongation window, a median 74.2 degrees from the constructed boresight; MAST records no roll.
- **The frame bars test software consistency,** not knowledge of the actual spacecraft pose.

## 5. Evidence

- **Sealed record:** `/data/groups/digital_twin/records/runs/lighting_epochs/frame_reference_v1__20260930T152847Z__apmc5__efca6d/`.
- **Proof set:** `docs/notebooks/frame_reference_v1_full_efca6d/`.
- **Decisions:** D-apmc5-242 (Roman events and the grid revision), D-apmc5-243 (local origin), D-apmc5-244 (JWST prediction drift).
