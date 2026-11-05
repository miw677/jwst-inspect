# VERITAS H Surface Detail

We improve the supplied microsatellite's surface definition and small exterior hardware for the observatory demonstration and a reusable Group 3 asset. The attached front and rear images guide appearance; they do not establish measured dimensions, optical scattering, hidden construction or flight-qualified hardware.

## Contents

- [Scope & Milestones](#scope--milestones)
- [Asset Contract](#asset-contract)
- [Build & Evidence](#build--evidence)
- [Group 3 Reuse](#group-3-reuse)
- [Review & Publication](#review--publication)

## Scope & Milestones

This work serves **G1-08 Inspector Microsat v2**, with **G1-05** material definition, **G1-14** validation renders, **G1-23** sensor and actuator specification, and **G1-29** reproducible handoff. The [published alignment](/data/shared/docs/project_alignment.md) and [active Group 1 plan](../../../plans/active/group1_digital_twin_project_plan.md#g1-08-inspector-microsat-v2-baseline) place the joint inspector/specification freeze on September 25 and the validated asset handoff on October 2. Group 3 consumes that handoff through G3-04/G3-05; full scene integration remains G1-09.

Appearance improvements do not close the complete inspector milestone. Its physical specification, analytic force/torque fixtures, sensor calibration, field-of-view and plume exclusions, and downstream acceptance remain separately evidenced. The existing [engineering reference](veritas_asset.md) retains the model's assumptions and limitations.

## Asset Contract

The additive [visual asset proposal](../../../interface/v2/veritas_visual_asset_v1.json) preserves the `observatory-veritas-adapter-v1` manifest consumed by `compose_veritas`. The manifest supplies the stage, vehicle root, engineering record and texture inventory; consumers resolve these fields instead of guessing filenames. Appearance metadata supplements the existing adapter fields.

- **Frames:** Preserve metres, Z up, optical front +Y, right +X and the supplied model origin. Preserve the `referenceH` pose and original articulation pivots. In other positive-unit Z-up stages, the existing adapter owns the unit conversion.
- **Geometry:** Preserve original mesh points, topology, placement and pivots. Added small visual hardware must remain within the source vehicle bounds. Geometric containment does not establish camera visibility, swept clearance or plume safety.
- **Engineering:** Preserve the original engineering record and its identity. Added appearance geometry does not become a new mass, inertia, actuator, sensor or collision model. The existing engineering envelope remains an explicit approximation.
- **Materials:** Record texture and material inputs, conversion choices, colour-space interpretation and roughness/reflectance assumptions. Image-derived material tuning is provisional appearance modelling, not measured spectral reflectance or bidirectional scattering.
- **Ownership:** Composition adds no competing rigid-body or dynamics owner. Group 3 retains controller and runtime physics ownership through the declared project interfaces. Optical housings do not become validated measurement models merely because they render.
- **Provenance:** Retain the source archive and its hash, engineering specification identity, reference-image provenance, effective appearance configuration, builder/source identity, generated texture hashes and validation receipts. Preserve unresolved source-image licensing qualifications.

## Build & Evidence

Develop and run from a personal checkout after `jwst-agent-context --require-mutable`. Allocate a unique private attempt and a fresh output directory. The maintained builder accepts explicit inputs:

```bash
python tools/observatory/build_veritas_appearance.py \
  --source-usdz "$VERITAS_SOURCE_USDZ" \
  --specification "$VERITAS_ENGINEERING_SPECIFICATION" \
  --output "$VERITAS_OUTPUT" \
  --appearance-config "$VERITAS_APPEARANCE_CONFIG" \
  --hardware-config "$VERITAS_HARDWARE_CONFIG"
```

The variables name reviewed files and an unused directory inside the allocated attempt. The maintained configurations are `config/observatory/veritas_appearance.json` and `config/observatory/veritas_hardware_detail.json`. Numeric and boolean appearance settings use the documented `OBS_VERITAS_APPEARANCE_<JSON_PATH>` environment overrides; hardware settings use `OBS_VERITAS_DETAIL_<KEY>`. Effective settings and dependency versions enter the immutable asset identity. A changed input requires a new candidate path. For this implementation, the evidence attempt is `/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt`. Its existence or a successful build does not establish native acceptance. Read the candidate manifest and its linked evidence to determine which checks actually ran and their outcomes.

Required validation covers source-mesh and pivot preservation, unchanged engineering identity, added-detail containment, local dependency resolution after relocation, declared material bindings, texture integrity and absence of a competing physics owner. Native inspection must exercise the intended Isaac Sim/Omniverse renderer with the same candidate manifest and retain actual rendered images and sidecars. Compare the source and improved vehicle at matched camera, illumination, exposure, resolution and renderer settings; inspect front, rear, oblique and close surface views. Material response must be checked under changed light direction as well as a presentation view.

The render sidecars bind source/candidate hashes, camera and lighting, effective renderer settings, application/container identity, scheduler job and validation result. A configured material, CPU composition pass or source image is not proof of native reflection or visual improvement. Retain failed checks and describe unresolved warnings. The standalone validation notebook and its executed notebook/HTML/PDF proof set remain required to close G1-08; do not infer that proof from a build log.

## Group 3 Reuse

H-01 carries the relocatable visual asset and its scene contract; H-02 carries the unchanged, qualified frame/mass/actuator specification; H-03 carries the separately declared sensor and observable-field contract. Publish producer revision, manifest digests, configuration, limitations, acceptance evidence and a minimal consumer command together. Record the Group 3 version consumed and its accepted or rejected integration result.

Use the published manifest through `observatory.veritas_asset.compose_veritas(stage, parent_path, adapter_manifest)` in the consumer's own checkout and scheduled application. The function returns the composed parent prim. Preserve one owner for pose and physical state. Continue to separate sensor observations from exact state, depth and other truth labels.

The observatory demo also selects a verified adapter manifest. Its maintained preparation entry point accepts the appearance configuration explicitly:

```bash
PYTHONPATH=src python -m observatory.data prepare veritas_adapter \
  --attempt "$DT_ATTEMPT_ROOT" \
  --appearance-config config/observatory/veritas_appearance.json \
  --hardware-config config/observatory/veritas_hardware_detail.json
```

That command creates a new immutable adapter and updates only the private attempt's `outputs/assets/veritas/current.json` selection. The builder's paired `--demo-manifest` and `--demo-output` arguments can also compose the asset into a verified inspector-free observatory stage. They preserve the base world's stage scale and validate mounted cameras and asset geometry; they refuse an existing inspector whose state ownership would require a separate migration. Update its selection through the maintained composition path and retain new native evidence; copying an improved stage beside an existing attempt does not replace that attempt's selected asset. Validate the mounted cameras and the selected inspector's scene integrity after integration. The [observatory guide](../../guides/solar_system_observatory.md) describes the complete package's private-attempt hydration workflow; standalone asset acceptance and complete mission-demo acceptance are separate results.

## Review & Publication

Source changes enter a personal topic branch and a draft GitTemu request against canonical `main`. Include the study, experiment, attempt, evidence paths and closed indexed agent-log receipt. The reviewed source publisher materializes the accepted revision at `/data/groups/digital_twin`; never copy source changes into that published tree. Run publication preflight before the authorized approval/merge/publication sequence and resolve its findings.

Stage the immutable asset under private scratch. Once its required evidence is ready, request publication with the reviewed versioned name:

```bash
jwst-asset-publish request \
  --group digital_twin \
  --source "$VERITAS_OUTPUT" \
  --name "$VERITAS_ASSET_NAME" \
  --note "G1-08 visual asset with G1-05/G1-14 evidence and H-01/H-02/H-03 qualifications"
```

The request proposes `/data/shared/assets/digital_twin/<reviewed-name>/`; administrator approval is a separate publication action. A candidate or pending request is not a shared release. Preserve the published custody record and manifest, then add the actual versioned path to the consumer instructions. `/data/shared` and `/data/groups/digital_twin` are publication locations; personal clones and private attempts are the development and execution locations.
