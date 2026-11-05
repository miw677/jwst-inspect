# Anomaly Scene Composer Protocol V2

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Handoff](#6-handoff)

## 1. Hypothesis

The V1 composer, with each damage class shaded by a layered MDL material whose angle-dependent reflectance is the Fresnel solution of its measured n,k (D-apmc5-347), renders anomaly scenes whose observability can be stated per capture and per inspector channel (D-apmc5-346): the RTX path-traced render, the inspector camera model at the sheet exposure and at the exposure-change confounder's stops, and the range channel. Every truth record carries the pinned stage's sunshield extent deviation (D-apmc5-348) and an LWIR input hook (D-apmc5-349).

## 2. Conditions

- **Inherited:** scene pin, physics input, layer classes, geometry, cameras and execution follow `anomaly_scene_composer_v1.md`.
- **Materials:** each non-intact class is a `df::measured_curve_factor` over a GGX lobe at the class roughness. The curve is the unpolarised reflectance of the class's measured n,k, solved over incidence angle by the characteristic Fresnel recursion, integrated against D65 and the CIE 1931 observer to linear RGB. The delaminated film keeps the scene's SiO2 overcoat over gold, so its curve is the two-interface solution; the overcoat thickness carries its configuration basis. A material layer defines the materials inside the damage subtree and rebinds each class's faces.
- **Fresnel proof:** smooth twins of the class materials and a unit-curve mirror are rendered as flat tiles under a uniform dome from normal to grazing incidence with the scene's Kit contract, sample count and exposure; the rendered reflectance is the tile's HdrColor over the mirror's at the tile centre's projection.
- **Lighting:** the family capture preset and every lighting confounder the registry records are rendered in one launch per state, switching the lighting variant per view.
- **Camera model:** linear HdrColor frames pass through the sheet's noise model after the renderer's denoiser; display full scale maps to the saturation capacity. Each frame draws its own seed from the project seed, the anomaly id and the capture identity. The exposure-change confounder is applied inside the camera model at `DT_SCENES_EXPOSURE_STOPS`.
- **Range channel:** the boresight return along the camera's optical axis, with the sheet's error and its dropout on the mirror classes the target names as glare numerator classes.
- **Rim ripple:** the displacement map is rebuilt at several map cells from the same dumps; the residual's dominant wavelength is fitted against a cell-proportional model and a fixed-in-metres model, and folded on the shell phase of the graded target. The initial surface is folded the same way as the lattice-only control.

## 3. Metrics

- **Closed forms:** the oblique solver's residuals against the normal-incidence film formula, s equal to p at normal incidence, the bare Fresnel formula, a zero-thickness film and unit grazing reflectance.
- **Fresnel residual:** rendered minus analytic reflectance per channel at each tile's exact incidence angle, and rendered minus the interpolated MDL curve.
- **Observability:** per capture, footprint (coating loss and relief) and channel, the measured status and the contrast-based observable flag; range change against its standard error.
- **Ripple:** dominant wavelength per map cell, fit misfits, shell-phase amplitude and coherence in the rim window, and the rendered diagnostic view's residual wavelength.
- **Sunshield:** the pinned stage's largest principal-axis membrane extent against the published length.

## 4. Acceptance

- V1 acceptance holds, with the material layer included in the isolation checks.
- The worst Fresnel residual is at or below `DT_FRESNEL_TOLERANCE`; a larger residual is reported as a failed proof, not tuned.
- Every truth record validates and carries the D-apmc5-346 to D-apmc5-349 fields.

## 5. Evidence

- Terminal attempts seal under `records/runs/semantics_zones_anomalies/<attempt_id>/`; test-mode attempts are structural evidence for CP4 and CP5b review and are not published.

## 6. Handoff

- `digital_twin/jwst_anomaly_scenes` is requested only after the owner approves CP4 and CP5b.
