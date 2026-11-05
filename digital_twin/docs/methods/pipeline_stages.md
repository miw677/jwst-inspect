# Pipeline Stages

How the weeks 1 to 6 method lives on as a study-owned, target-agnostic stage chain. The frozen originals stay under `archive/m2_weeks_01_06/`; this document maps the method to its current home.

## Contents

- [1. The Chain](#1-the-chain)
- [2. Identity](#2-identity)
- [3. Configuration Layers](#3-configuration-layers)
- [4. Stage Map](#4-stage-map)
- [5. Historical Mapping](#5-historical-mapping)

## 1. The Chain

One target build executes the ordered stages declared in `config/common/pipeline_stages.yaml` inside one allocated attempt root, one run per stage, stopping on the first stage that is not green. `sbatch/run_pipeline.sbatch` is the submit path; `notebooks/syntheses/m3/pipeline_end_to_end.py` scores the finished chain and writes the target_build_v1 verdict.

## 2. Identity

A run directory is `<UTC stamp>_<experiment_id>_<mode>`; the experiment id is the stage id, and the historical `week_NN` ids remain parseable so the M2 record and its replay stay readable. A stage resolves its upstream artifacts with `run.Run.latest(RUNS_ROOT, "<upstream experiment>", "<relative path>", require_green=True)`, never through a shared mutable path.

## 3. Configuration Layers

Every stage resolves its registry from three layers, later overriding earlier: `config/common/pipeline.yaml` (target-agnostic knobs), `config/targets/<target>/target.yaml` (everything that names the telescope, plus paths to its component spec, taxonomy, reference dimensions, mass budget, validator allowlist, lighting presets, and release provenance), and `config/experiments/<experiment_id>.yaml` (stage knobs). Every knob stays `DT_<NAME>` overridable, and relative path values resolve against the package root so the configuration travels with a checkout.

## 4. Stage Map

- **calibrated_environment_v1** (lighting_epochs): ephemeris sun vector, star-map dome plus measured-illuminance sun, Lambertian calibration gate, lighting preset variants.
- **geometry_rebuild_v1** (scene_reconstruction): corpus audit, raw import and alignment, canonical camera rig, mirror segment extraction, component subtree assembly, LOD candidates, Warp geometry metrics, scale and frames.
- **measured_materials_v1** (materials_radiometry): measured-data audit, native-resolution texture conversion with the byte-identity drill, a textured material library read through cited source-shader defaults with height maps converted to tangent-space normals, and, under appearance spec schema 2, measured n and k families bound by semantic class plus source shading group with physically declared detail maps.
- **labels_and_zones_v1** (semantics_zones_anomalies): taxonomy validation, semantics and zone layers, contract and validator gates, full composition, label coverage on renderer masks.
- **physics_overlay_v1** (inspector_physics): per-class colliders with cited masses, collider fidelity, PhysX episode with an injected abort.
- **validation_renders_v1** (render_fidelity_regression): throughput baseline, noise floor and LOD sweep with the working-LOD decision, the path-traced validation set, preset renders with the sidecar-only reproduction check, the rebuild filmstrip.
- **release_gate_v1** (reuse_reproduction): release candidate with topology repair and the appearance fixes overlay, contract verification, packaging with provenance manifest, the eight-dimension gate plus appearance integrity where the target enables it, staging for the shared-asset custody with the reproduction record and a clean custody scan, downstream consumability, glare consistency, assembly animation.
- **appearance_audit_v1** (materials_radiometry), beside the chain: per-prim appearance inventory of a composed release against its target's appearance specification, with every finding attributed to render pixels; the release gate's appearance integrity dimension applies the same checks.

## 5. Historical Mapping

The registry (`research/registry.yaml`) maps weeks 1 to 6 to their studies as navigation; the frozen week notebooks and configs are pinned by `research/freeze_m2.csv` and never edited. Content carried forward (floor policy, target configuration) was copied byte-identical or decomposed knob-by-knob from the frozen files, recorded in the decision log.
