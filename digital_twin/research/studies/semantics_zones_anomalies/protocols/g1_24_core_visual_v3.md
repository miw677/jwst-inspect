# G1-24 Core Visual Pack V3 Protocol

## Contents

- [1. Question](#1-question)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)

## 1. Question

Which cells of the three visual families of fault registry v3 can the sealed physics fill on the JWST anomaly scenes v3 release, and for each filled cell, what do the inspector's matched captures show at its close-up and survey clearances, below resolution and behind other geometry?

## 2. Conditions

- **Release and registry:** `jwst_anomaly_scenes` v3 by its version path; `config/targets/jwst/fault_registry_v3.yaml`; the published `fault_pack` v3 family table for each family's status; the scene and inspector pins of `config/targets/jwst/anomaly_scenes.yaml`.
- **Cells:** a crater sits at its physics case's impact energy, read from its own sealed run, against the registry's band intervals; a perforation carries the band the release drew it in; a tear is the recorded or the arrested state. A band no physics fills is a named gap: craters ship at the C3 energy only (D-apmc5-488), and the tear energy map shows every impact band leaves a hole and no tear.
- **Variants:** one per cell, the drawn single-scene variant with the lowest global anomaly id; for a perforation band, the draw at `DT_CORE_PERFORATION_DRAW_RANK` by hole size at the site with the lowest id.
- **Matched purposes:** the release scene's own close-up (minimum clearance) and survey cameras; a below-resolution camera on the close-up line where the variant spans `DT_CORE_BELOW_RESOLUTION_PX`, never nearer than the close-up; an occlusion camera, the nearest found by casting rays from the site against the scene with the variant's own hosts removed, stepped out to keep the minimum clearance from every surface sample, and confirmed by segment tests from the camera to the site and to a ring around it in the surface plane at the location tolerance plus `DT_CORE_OCCLUSION_MARGIN_PX`, so the blocker hides every pixel the location test reads.
- **Renders:** each release stage once per state with the family preset's published Kit contract, exposure and sample count, calibrated on the view the preset probed; healthy and damaged from the same cameras.
- **Images and measures:** the inspector camera model at the sheet exposure, one seeded draw per state, variant and purpose; location and detection by `src/dtlib/defect_confirm.py`, the rule confirmed in `defect_confirmation_v1`.

## 3. Metrics

- **Per capture:** range, footprint in pixels, location, change over noise, detection, whether other geometry crosses the camera-to-site segment, and the label: occluded, visible (resolved and detected), detected but unresolved, below resolution, or unresolved.
- **Per variant:** the purposes it was captured in, the close-up's location and label, and the purposes that detect it.
- **Per family:** filled cells and named gaps.

## 4. Acceptance

- **Purposes:** every variant has close-up, reference, occlusion control and below-resolution control, healthy and damaged.
- **Location:** every close-up confirms the location.
- **Controls:** every below-resolution control is in frame below the resolvable pixel count; every occlusion control is crossed by other geometry and shows none of the variant at its centre and no detection; the close-up, survey and below-resolution segments are clear.
- **Labels:** an unresolved footprint is never an observable positive (D-apmc5-346); a detection is reported whether or not it is resolved.
- **Memory:** no uncorrected error or pending remap rises during the run.

## 5. Evidence

- **Tables:** `outputs/tables/{captures,visibility_acceptance,occlusion_plans,gpu_cost,camera_model_draws}.csv`.
- **Records:** `outputs/truth/<variant>/fault_truth.json`, `outputs/group2_handoff.json`, `outputs/visibility_acceptance.json`, `outputs/run_metadata.json`, `outputs/run_summary.json`.
- **Renders:** `outputs/renders/` with every launch's report and log, and the camera-model images under `outputs/renders/sensor/`.
- **Figures:** `outputs/figures/{view_geometry,capture_sheet,detection_by_range,compute_usage}.png` with sidecars.
