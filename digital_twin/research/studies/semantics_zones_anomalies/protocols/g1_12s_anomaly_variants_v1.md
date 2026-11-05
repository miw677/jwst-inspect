# G1-12S Anomaly Variants Protocol V1

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Handoff](#6-handoff)
- [7. Review Measurements](#7-review-measurements)

## 1. Hypothesis

Three isolated visual-damage selections can be composed over the current JWST scene, switched on one USD variant set, and captured with the existing semantic and instance annotation suite without changing the published target labels.

## 2. Conditions

- **Inputs:** the current pinned JWST scene release, the clone-bound G1-24 fault registry, severity bands, pixel-footprint table, semantic taxonomy, and the approved commissioning report.
- **C3 event:** use only the reported segment, event window, and wavefront-error values as sourced facts. Do not infer crater diameter, impact position, or exterior-camera detectability from the report.
- **Synthetic geometry:** record every crater proxy dimension, tear dimension, and flap displacement as a design assumption. Keep the G1-24 severity selection and observability categories in the truth record.
- **Execution:** author source in the percent-format notebook script, build the notebook, and execute under the project-approved Slurm GPU allocation. Do not write outputs beneath the published group tree or asset release.

## 3. Metrics

- **Composition:** the USD root layer resolves the pinned target and exposes healthy plus one selection for each supported visual family.
- **Labels:** every pre-existing semantic class is unchanged in every selection; synthetic damage geometry carries the taxonomy class and its separate anomaly-family metadata.
- **Truth:** records use `fault_truth_v1`, bind the registry and target hashes, identify the truth-only access field, and report face or geometry masks plus resolution bands.
- **Capture:** paired healthy and damaged views use matching camera, lighting, exposure, resolution, and samples per pixel; the existing capture report and view sidecars carry RGB, depth, normals, semantic masks, instance masks, and label maps.
- **Detection:** below-resolution and occluded states are not represented as observable image positives. A visible label needs damage-mask pixels whose healthy-to-damaged change exceeds the upper quantile of change on the same prim in a surround band, at a fraction well above the chance rate.

## 4. Acceptance

- Each family can be selected on `/World` through `G1_12S_Anomaly` and the healthy selection restores the undamaged source.
- Original semantic labels and the source acceptance report are retained and hashed.
- The MLI record identifies removed face indices and the corresponding `thermal_blanket` Group 2 mask class.
- C3 truth distinguishes the commissioning event from the synthetic crater, states that the report does not establish a crater size or exterior-camera visibility, records the exposed-substrate material derivation, and places the target segment at C3 in the cited flight layout.
- The sunshield record identifies the affected membrane prim and synthetic tear geometry assumptions.
- Each paired capture has nonempty outputs, complete sidecars, semantic and instance masks, and an acceptance report.
- The handoff JSON names the Group 2 recipients, per-family mask mapping, truth records, capture report, and truth-only restriction.

## 5. Evidence

- **Source:** `/data/shared/raw/inspector_refs/jwst_commissioning_performance_2207.05632.pdf` and its digest in the generated truth record.
- **Attempt:** allocate with `tools/allocate_attempt.py`; keep generated USD, JSON, render buffers, sidecars, report, and handoff beneath the attempt's `outputs/` directory.
- **Proof:** retain the executed notebook, rendered buffers and their sidecars, the capture report, the truth index, and the Group 2 handoff together in the attempt record.

## 6. Handoff

Send `outputs/group2_handoff.json` and its referenced variant stage and capture artifacts to Yaimara Gonzalez Pineiro and Arturo Gamboa through the project coordination channel. Record feedback as G1-24 issues; do not treat the handoff as a sign-off or publish artifacts by writing into `/data/groups/digital_twin/`.

## 7. Review Measurements

Measure each pair from its actual capture intrinsics and buffers. Keep physical damage separate from the observable image label; retain reference and distant controls. Report per-family damage pixels, the matched RGB difference, and the surround-contrast result that decides the label. Do not infer detectability from the inspector footprint table for a different camera. Derive the C3 flight position from the JDox V-frame definition and flight layout figure, and state the model-handedness assumption it rests on.

Draw the C3 and tear sites from faces the published close-up preset sees in frame, unoccluded, and lit. Re-shade the C3 bowl as exposed beryllium, because the registry parameter is the diameter of the damaged coating region and the segments are gold-coated beryllium.

Use the published warm-side lighting preset for both MLI states and verify its per-view readback. Select lit, depth-visible seed faces and evaluate the removed triangles against rendered depth, including self-occlusion by the same blanket mesh. Keep optics-side and distant controls at unchanged render fidelity.
