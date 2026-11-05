# Anomaly Scene Composer Protocol V1

## Contents

- [1. Hypothesis](#1-hypothesis)
- [2. Conditions](#2-conditions)
- [3. Metrics](#3-metrics)
- [4. Acceptance](#4-acceptance)
- [5. Evidence](#5-evidence)
- [6. Handoff](#6-handoff)

## 1. Hypothesis

One target-agnostic composer turns a validated physics damage field into an isolated, true-scale damage layer over a pinned published scene, and its matched RTX path-traced captures measure whether that damage is observable at the inspector's ranges. Swapping the target is configuration only, and a family with no host or no physics on a target produces an explicit not-applicable record.

## 2. Conditions

- **Scene pin:** the target configuration names the scene by deliverable and version; the composer reads `versions/<version>/` and records its `manifest_sha256`, never `current/`. A pin that is no longer current is reported, not refused, because DP-FP-1 may re-point it.
- **Physics input:** a damage field is rebuilt from the run's first and last dumps with the run's own surface-map functions, and its depth, level diameter, rim height and rim diameter must match the run's metrics table. In test mode the input is the approved CP1b run, labelled CP1b test content: the C3-energy crater is the rendered case and the 25 nm test-condition crater exercises the writer at micrometre scale.
- **Layer classes:** each map cell is intact coating, delaminated coating, exposed substrate, spall or impactor residue. A coated run classifies by the particle that forms each cell's surface and its displacement against the film thickness. A bare-substrate run classifies by excavation: the coating is gone only where the surface dropped below its original level by more than the flight film thickness. Spall marks exposed substrate whose surface particle reached the run's tension cutoff; fracture opening and resolidification are not modelled.
- **Geometry:** a seeded host patch, grown until it holds the physics disc, is replaced by a polar micro-mesh whose rings sample the map at its own cell spacing; the outer ring follows the host patch boundary, heights fall linearly to zero across the strip outside the map, and points are float32 relative to a double-precision site translate.
- **Materials:** intact cells keep the host's own measured material. Every other class binds a material derived from its measured n and k table by CIE integration, the rule the scene's measured materials use; a class without a measured table is refused unless the record declares it unsourced.
- **Cameras and lighting:** presets sit on the line from the site toward the family's published reference camera, at the inspector ranges the footprint table cites, with the published inspector intrinsics and resolution. A geometry diagnostic view, beyond the capture camera's near plane, spans the damage over a configured pixel count and is never an inspector range. Lighting presets are the pinned scene's variants with their confounder roles from the registry.
- **Execution:** one Slurm job on the team card runs the percent-format notebook built with `jwst-nb`; Kit captures run as steps of that allocation, one launch for the healthy root and one for the damaged root, with the same views, exposure, resolution and sample count.

## 3. Metrics

- **Reproduction:** difference of the rebuilt crater metrics from the run table in map cells, and whether each reproduces exactly.
- **Isolation:** every opinion of a damage layer lies under its subtree except empty ancestor overs and the host's `holeIndices`; across the composed healthy and damaged roots, every prim, attribute value and relationship outside the subtree is unchanged except those declared hole faces, and every semantic label is unchanged.
- **Observability:** per view, damage pixels, contrast pixels above the same-prim surround quantile, projected footprint against the resolvable pixel count, and the status (visible, unresolved, occluded, below resolution or out of frame), measured by `programs/anomaly_visibility.measure_pair`.
- **Cost:** per-view render time, peak device memory from the capture reports, and the device probe sampled during the damaged capture.

## 4. Acceptance

- The rebuilt damage field matches the run table within `DT_DAMAGE_REPRO_CELLS` map cells for depth, level diameter, rim height and rim diameter; any metric that is not an exact reproduction is reported.
- The isolation checks pass for every layer.
- Every truth record validates against `config/common/anomaly_scene_truth_v1.schema.json` and sits only under `simulator_truth.damage_labels`.
- Every capture pair matches camera, lighting, exposure, resolution and samples per pixel, and its observability status comes from the measurement; a below-resolution result is reported as a result.
- The swap target produces host resolution and not-applicable records from configuration alone.
- The scene folder names no private path.

## 5. Evidence

- Terminal attempts seal under `records/runs/semantics_zones_anomalies/<attempt_id>/`; the executed notebook, HTML and PDF form the proof set. Test-mode attempts are structural evidence for CP4 and CP5b review and are not published.

## 6. Handoff

- `digital_twin/jwst_anomaly_scenes` v1 is requested only after the owner approves CP5b; the scene folder this experiment writes is the candidate content, with its README, manifest and `REPRODUCE.json`.
