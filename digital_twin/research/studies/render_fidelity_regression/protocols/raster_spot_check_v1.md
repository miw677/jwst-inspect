# Raster Spot Check Protocol V1

The rasterized arm v2 renders shaped point lights from an RTX calibration and tessellates implicit surfaces, so that inspector v3's strobed spot heads, the v2 floods and the v3 payload's cylinders and cubes reach the arm's frames. This protocol fixes the test that the arm then lights the shadowed side of the targets as the path tracer does, on the views where inspector v3's case was decided.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

On the shadow-proof views, where the Sun leaves the surface dark and the inspector's own light makes the image, the arm lit by the published RTX spot calibration delivers the path tracer's spot-lit footprint and brightness, so a frame's lit fraction and the median ratio of the arm's lit-pixel luma to the path tracer's are near one; and the arm's distance from the path tracer on those surfaces is smaller against a reference whose detail normal maps are decoded as authored than against the published reference, which decodes them as sRGB.

## 2. Conditions

- **Views from the sealed shadow proof.** Every launch of `shadow_proof_v1` supplies its candidate stage, its views with their poses, cameras, exposures and variant selections, and its path-traced frames: conditions A, B and F on the v2 navigation camera, Z and C on the v3 telephoto, and the sunlit references. The D bracket repeats C at other exposures and is left out.
- **Published inspector.** Sealing writes a private scratch folder as the token `${DT_PRIVATE_SCRATCH}`, so the sealed v3 candidates reference the pre-release inspector build by a path no renderer resolves and compose the v2 inspector beneath it instead. Every lane renders a wrapper whose inspector reference list keeps each reference that resolves, in its composed order, and replaces the unresolved one with the published inspector v3; the plan refuses a stage whose composition reports any error, or a view whose variant selection the stage does not offer. The sealed frames, rendered from the pre-release build, stay a reference; the re-rendered frames over the published inspector are the primary one.
- **The arm.** The capture program at the request's commit, in the environment the published lock pins, renders each view from a wrapper that applies the view's selections and the preview material variant, at the sealed frame size, with `DT_NVDR_SPOT_CALIBRATION` naming inspector v3's `calibration/rtx_spot_calibration_v3.json`.
- **Path-tracer references.** The telephoto views are rendered again through the same capture program with the shadow proof's own knobs, once as published and once with every untagged MDL detail normal-map input tagged `raw`; the sealed frames are the third reference.
- **Inspector materials.** The published inspector carries MDL surfaces only, so the arm renders its parts as recorded clay; the comparison scores the target's pixels, excluding every pixel whose class carries the `inspector` token, and reports how many it excluded.
- **Display.** Both lanes are read as the fixture certificate reads them: a path-traced frame is its HdrColor, which the capture writes after the camera's exposure, and an arm frame is its radiance times the physical-camera gain at the view's own RTX exposure times the certificate's reference gain ratio for the target, each quantised to eight bits. The stored rgb is not compared, because the capture program's rgb encoding changed between the sealed run and the re-render; the report records which encoding each stored rgb matches.

## 3. Metrics

- **Distance:** the mean absolute difference in eight-bit levels over the target pixels the path tracer labels (neither background, unlabelled nor inspector), per view and reference.
- **Lit fraction:** the share of target pixels at or above `RSC_LIT_LEVEL` in the arm and in the reference.
- **Lit-pixel ratio:** the median of the arm's luma over the reference's on the pixels lit in both.
- **Reference spread:** the same distances between the re-rendered and sealed path-traced frames, which bound what part of the arm's distance the path tracer's own run-to-run and colour-space differences explain.

## 4. Acceptance

- Every planned view renders in every lane, and the arm reports one calibrated spot per visible spot head under C and one per flood under B and F.
- The as-published re-render agrees with the sealed frame within the repeat floor of the reference lane.
- The report names the commit, the program sha256, the calibration path and sha256, the sealed record and the scheduler job.

The lit-pixel ratio and the lit fraction are measured, not gated: the finding states them with the conditions under which they hold.

## 5. Evidence

- `outputs/plan.json`, `outputs/rtx/launches.json`, `outputs/raster/launches.json` and `outputs/reports/` under the attempt, sealed under `records/runs/render_fidelity_regression/<attempt_id>/`.

## 6. Revisions

- **v1, 2026-10-25:** first version, for the rasterized arm v2 with inspector v3 (D-apmc5-691).
