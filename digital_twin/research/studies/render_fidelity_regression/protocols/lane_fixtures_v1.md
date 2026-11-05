# Lane Fixtures Protocol V1

G1-27 asks that every render lane see the same geometry through the same published sensor contract before any appearance difference between lanes is attributed to rendering. This protocol fixes the fixtures that decide it: a target grid over the whole field of view at every published range, lit by the release's own sun, measured in every lane of the rasterization study, with the tolerance the plan proposes and the measurement's own repeat floor reported beside it.

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Revisions](#6-revisions)

## 1. Hypothesis

Every lane projects a point through the published pinhole intrinsics to within the plan's 0.5 px over the full field of view, and returns the ray distance to within the larger of 1 mm and 0.1 percent of range (plan section 3.2, sensor geometry). A lane whose primary visibility is rasterized meets the same bars as one whose G-buffer is ray generated, and any difference between lanes in edge placement is a property of how each lane reconstructs an edge, which the fixtures measure rather than absorb.

## 2. Conditions

- **Derived, not chosen.** Intrinsics from the published inspector camera block (checked against every published intrinsic and against the footprint table's instantaneous field of view), ranges from `interface/v2/pixel_footprint_v1.csv`, the light from the release's own distant light, and target and backdrop albedos solved from the published exposure under the exposure-gain model so each sits at a declared linear output level. The levels are linear because RTX writes its frame linear in radiance under the Linear tonemap operator, and they sit low enough that a lane several times brighter than the model stays below its eight-bit ceiling.
- **Target grid over the field of view.** Nine square targets per range, at the centre, the four edge midpoints and the four corners of a declared fraction of the frame, each of a declared pixel side, on a backdrop a declared backset behind, all in a plane normal to the optical axis. The nine targets carry nine different sub-pixel phases on each axis, spread evenly over the pixel and paired differently on the two axes, so a lane that samples pixel centres is measured across the pixel instead of at the one offset a regular grid would give every target.
- **Nothing shadows the fixtures.** The cameras look along the sun's own direction from a plane sunward of the observatory, so every target faces the sun and the observatory is behind the fixtures relative to the light. Because the sun lies along the optical axis while the camera's rays diverge, a target's own shadow on its backdrop would border its inner edges in a band about (u - cx) times backset over range pixels wide. The targets therefore carry RTX's `primvars:doNotCastShadows`, which nvdiffrast also honours, the backset is kept small so any band a lane still casts is at most two pixels at the nearest range, and every edge is normalised against the backdrop on its own side with the spread of the four sides reported, so a band that survives is measured rather than absorbed.
- **Pure Lambert surfaces.** UsdPreviewSurface in the specular workflow with a black specular colour, so a lane that evaluates a specular lobe differently cannot move the target's level.
- **Lanes from the catalogue.** The reference path tracer, RTX Real-Time 2.0, RTX Real-Time Legacy with its reconstruction as held and with every switch the verdict experiment found declared, RTX Minimal where it renders, Hydra Storm and nvdiffrast, at the published sensor resolution. Temporal lanes are captured both straight after the pose and after a declared number of settle frames.
- **Repeats.** Every lane renders its views twice in separate launches, so the edge and depth floors are measured on the lane itself.

## 3. Metrics

- **Edge error:** per target, the measured sub-pixel position of the left, right, top and bottom edges against the pinhole projection of the target's corners; the worst edge, the span error and the centre error per axis. The position is the covered fraction integrated across a window holding the whole transition, from a profile averaged along the middle half of the target's side and normalised between the mean target level and the mean backdrop level on that side; the means, not medians, are what the integrated coverage is consistent with, and averaging along the edge takes a lane's per-pixel noise out of the profile without moving a straight edge. That estimator is exact for an area-sampled edge and unbiased under any symmetric blur, so reconstruction and anti-aliasing do not move it; an interpolated fifty-percent crossing is biased by up to a twelfth of a pixel on a box-filtered edge and is not used. A point-sampled edge reads as its pixel boundary, which is the aliasing the bar is meant to expose.
- **Depth error:** the distance buffer at the target centre pixel against the ray distance to the target plane, and at a backdrop pixel against the ray distance to the backdrop plane.
- **Frame encoding:** every RTX view measured twice, reading the frame as linear and with the sRGB transfer inverted. The level test decides: only the right reading puts the target-to-backdrop level ratio at the known albedo ratio. The width test corroborates where it can tell the readings apart, which is when their width biases differ by more than the lane's own launch-to-launch edge floor; a lane whose informative width test contradicts its level test is ambiguous. Each lane is measured in the reading its encoding names.
- **Radiometry:** the target's linear level against the Lambert prediction under the published exposure, which tests the exposure-gain model; the reference lane's ratio is the gain `raster_tradeoff_v1` displays the raster lanes with.
- **Repeat floor:** per lane, the largest difference in any edge and in any distance between the two launches.
- **Lane agreement:** per target, the edge and distance differences between each lane and the reference.

## 4. Acceptance

- Every published range has its target grid measured in every lane, both launches, with every buffer retained.
- A lane passes when every edge is within 0.5 px and every distance within the larger of 1 mm and 0.1 percent of range, and its repeat floor is below both bars; a lane whose floor reaches a bar, whose targets reach its eight-bit ceiling, or whose encoding is ambiguous is reported as unmeasurable rather than passing.
- The reference lane's frames read as linear, or the stage stops, because every edge and level it measures depends on that reading.
- A target that disagrees with its own closed-form expectation in every lane indicts the fixture, not the lanes, and the run is not a certificate.
- The certificate names each lane's verdict separately; a failing lane is reported as failing and is never removed from the table.

## 5. Evidence

- Sealed under `records/runs/render_fidelity_regression/<attempt_id>/`: the fixture layer and stage, the views, every lane's capture reports and buffers, the per-target table, the lane agreement table, the radiometry table and the figures with their sidecars.
- The executed proof set under `docs/notebooks/lane_fixtures_v1_full_<attempt>`.

## 6. Revisions

- **v1, 2026-09-28:** first version, replacing the on-axis single-bar fixture of request 97 with the full-field target grid plan section 3.2 asks for.
- **v1, 2026-09-28, before any run of record:** the test run (job 8250), re-measured both ways in job 8254 (`work/encoding_check.json` of attempt `lane_fixtures_v1__20260928T221402Z__apmc5__dd2468`), showed RTX's HdrColor linear in radiance, not sRGB-encoded: read as linear the path tracer's worst edge error has median 0.027 px, and with the sRGB transfer inverted 0.295 px, with each target 0.50 px too narrow, and its target-to-backdrop ratio equals the albedo ratio. The display levels (target 0.8, backdrop 0.25) then put the targets past the eight-bit ceiling in RTX's linear frame. The albedos are now solved for linear levels, every RTX view is read both ways with the encoding decided from its own targets, and the targets carry sub-pixel phases because every target of the regular grid sat at the same phase, which left nvdiffrast's point-sampled edges at one offset.
- **v1, 2026-09-28, after the first full run and before any record is cited:** the full run (job 8263, attempt `lane_fixtures_v1__20260928T231437Z__apmc5__59e6ed`) showed two defects of the method, which an edge profile and a preview on its stored captures (jobs 8284 and 8286, `work/estimator_preview.csv` of that attempt) confirmed. The estimator normalised a single-row profile between median levels; RTX Real-Time Legacy without reconstruction writes two-valued noise (target pixels at 0.788 or 0.394, backdrop at 0.074 or 0.037), under which the median sits at the upper value and the window loses about two pixels of coverage per edge, so that lane read 3.85 px narrow. Profiles are now averaged along the edge and normalised between means, which leaves the lane 0.01 px narrow and the path tracer's worst edge 0.018 px. The encoding rule let the width test decide alone; for Minimal's hard edges the two readings give identical widths, and for Legacy with DLAA they differ by 0.05 px against a 0.11 px repeat floor, while the level test separates the readings by a factor of about seven in every lane. The level test now decides and the width test corroborates where it can. A new attempt re-renders every lane under this revision.
- **v1, 2026-09-28, release JWST v2:** the release the fixture layer composes over moves to JWST v2 (`/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda`), the current version, for the October 2 re-run; the method, bars and lanes are unchanged, and the v1.1 run of record (job 8287, attempt `lane_fixtures_v1__20260928T235858Z__apmc5__d0d898`) stays the record for v1.1.
- **v1, 2026-09-29, Roman v3:** the stage also runs over Roman v3 (`/data/shared/assets/digital_twin/roman_inspect_scene/versions/v3/roman_inspect_scene_v3.usda`, the current Roman version) through `DT_FIXTURE_RELEASE_STAGE`, and every run adds `storm_preview_normals` and `nvdiffrast_preview_normals`, so the certificate names the lane ids the rasterized arm is published under beside the drop lanes; the method and bars are unchanged, and the JWST v2 run of record (job 8366) stays the record for JWST v2.
