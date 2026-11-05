# G2-19 Anomaly Specification

## Contents

- [Status & Ownership](#status--ownership)
- [Published Inputs](#published-inputs)
- [Owner Proposal & Producer Evidence](#owner-proposal--producer-evidence)
- [Ontology & Severity](#ontology--severity)
- [Cause & Symptom Labels](#cause--symptom-labels)
- [Pilot Protocol](#pilot-protocol)
- [Visibility & Masks](#visibility--masks)
- [C3 Limitations](#c3-limitations)
- [Local Commands](#local-commands)
- [Acceptance & Handoff](#acceptance--handoff)

## Status & Ownership

We implement the first software/specification version of [G2-19](http://jwst-ws:3970/gittemu/task/G2-19), using the published Group 1 handoff. Yaimara Gonzalez Pineiro owns the diagnosis taxonomy, Chi Chun Siu reviews it, and Chenchen Shen is the Group 1 counterpart. This implementation prepares scientific review while retaining pending task acceptance. The branch extends the G2-16/G2-18 work from PR #85, incorporates current canonical source, and remains WIP for software/interface review.

The version contains a pinned source inventory, reproducible ontology export, severity ladder, ideal geometric visibility table, complete visual-class control matrix, strict cause/symptom label schema, observation-only selector, matched-pair validator and rejecting tests. It retains every declared visual class, including unsupported variants, rather than reducing coverage to the implemented injector.

The full task is incomplete. A labelled rendered pilot, actual contrast/occlusion measurements, validated damage masks, independent positive realizations and measured detectability remain outstanding. All exports retain `task_complete=false`. Contract-test records are authored software cases, not rendered data. No detection-model accuracy or physical camera capability is inferred from them.

## Published Inputs

[Source lock](../config/g2_19_sources.json) pins the publication and each consumed file by absolute published path and SHA-256. The program reads the published sources in place and verifies every pin before deriving output. Published paths are absolute; the owner draft path resolves from the Benchmark package so the clone remains portable. The lock consumes the latest published September handoff and its revised label/zone contract. Updating a source requires a reviewed lock change, not silent acceptance of newer bytes.

- **Owner draft:** [Yaimara’s taxonomy](../interface/damage_taxonomy_v1.yaml) is retained from her GitTemu branch with only trailing whitespace normalized. Repository, commit, upstream SHA-256 and local SHA-256 are recorded in the source lock. Its empty definitions are populated in the derived export, preserving her ownership, interface mapping, observability states and empty pilot evidence. A populated replacement draft is rejected until its definitions are explicitly reconciled.
- **Taxonomy:** the Group 1 fault registry supplies mechanism, affected component/channel, source qualification, no-fault state, severity definitions, control conditions, confounders, truth privileges and implementation status.
- **Component mapping:** semantic classes are checked against the published JWST label registry. The label/zone contract is retained as the component and frame reference.
- **Geometry:** the pixel-footprint and tessellation survey tables support planning. Neither table measures rendered contrast or empirical detection probability.
- **Injection:** the published MLI-missing injector is source material available for integration. Sunshield-tear and C3 variants remain specified without representable bands in the locked registry. Later canonical Group 1 source and the retained pilot demonstrate moderate variants; this does not silently update the historical contract. Temporal families are command specifications whose application belongs to Group 3.
- **Sensor contract:** Group 1's sensor specification pins a particular G2-16 measurement-register hash. The audit compares it with our current file and reports `requires_group1_realignment` on mismatch. It never rewrites Group 1's frozen specification or treats the mismatch as acceptance.

The source lock's component files are available independently of Group 1's pending source PRs. The upstream injector refers to package-relative `interface/v2` inputs, whereas the publication snapshot uses `interface_v2`; its modules are reference copies. Integrate a pinned copy into our personal clone with an explicit input mapping before running it. Do not execute from the published directory or silently rewrite its source registry paths.

The historical contract sources now use immutable `versions/` paths with unchanged hashes. Their older semantic source remains tied to the frozen label contract for historical planning and compatibility checks. New generation must adopt the current scene and a compatible semantic/label contract together; the diagnostic review of the later scene is not that adoption.

## Owner Proposal & Producer Evidence

We retain the exact [owner reconciliation proposal](../interface/g2_19_owner_reconciliation_draft.yaml) from Yaimara's [PR #142](http://jwst-ws:3970/jwst-inspect/jwst_inspect/pulls/142) separately from the original owner input. The [producer review configuration](../config/g2_19_pilot_review.json) binds the inspected owner commit, retained record, scene identity and metadata hashes. Core definitions, contrast-rule adoption, sampling budgets and unknown-class policy remain proposals. The exporter does not replace the original owner draft or change the receiver schema.

[pilot_review.py](../src/anomaly/pilot_review.py) reads the real retained handoff, family truth and paired sidecars. It verifies the seal/manifest identity, selected metadata and the exact RGB and diagnostic-mask bytes against the retained manifest. It cross-checks family, producer registry and base-scene identities, variant selection and paired capture settings. Hashing files does not decode buffers, validate lesion support or recompute contrast. The manifest audit covers selected inputs only.

The exporter retains `producer_pilot_review.json` with raw producer assessments, selected artifact references, producer status counts and distinct truth-record counts by family. Multiple views of the same truth record do not establish independent realizations. Every review sample has a null receiver label and remains excluded from receiver scoring pending acceptance. The generated manifest binds this diagnostic receipt alongside the historical planning tables.

The receiver's `pilot_status=not_generated` explicitly refers to the accepted receiver pilot. A separate producer status reports the retained evidence review, so it does not imply that Group 1 has produced no pilot. The frozen receiver registry, producer truth fingerprint and inspected canonical registry fingerprint remain separate. Later moderate evidence does not confer all-band support or repair the sensor-register mismatch.

Preserve producer `unresolved` status outside receiver scoring. Do not convert it to unknown class, healthy, below-resolution or an accepted positive. The current receiver enum has no unresolved state; extending it requires an agreed contract. The receiver's existing unknown enum is a structural convention for unregistered classes, not a scientifically frozen unknown-class policy.

## Ontology & Severity

`damage_taxonomy_v1.json` fills the owner draft with every visual family, its published semantic class identifier and Group 2 mask family, severity definitions in metres, physical rationale, representability, controls and confounders. The original draft stays unchanged. The export carries a source-lock-derived `taxonomy_version` for the G2-16 prediction field and maps the owner’s `observable` state to the label validator’s `visible` state. Temporal families stay separate from visual anomalies. The exporter verifies truth routing, prediction field existence and label-contract semantic-source identity before producing output. Original owner open items remain recorded separately from the reconciliation status.

`ontology.py` copies the source definitions into the derived ontology rather than embedding class names or numerical severity lists in code. `severity_ladder.csv` enumerates every visual family and band with the source parameter, component, half-open physical bounds, implementation status and representability. Temporal families remain in the ontology for coordination but are not silently treated as camera-visible damage.

`visibility_envelope.csv` divides physical band endpoints by the delivered pixel footprint at each published range. These are ideal frontal, unoccluded, blur-free pixel spans. `source_resolvable_m` remains the source's planning criterion; it is not a measured minimum detectable defect. Record measured projected extent and contrast separately for each real frame before labelling visibility.

`scenario_matrix.csv` includes positive candidates, intact controls, damaged-occluded cases, damaged-below-resolution cases and each declared healthy confounder for every visual band. Unsupported rows remain marked as awaiting a variant. The `required` flag applies to this planning matrix; `requirement_scope` explicitly distinguishes it from a frozen pilot budget or a task-card acceptance condition. Every planned row remains present. Realization counts, camera angles, exposure strata and repeat budgets must be declared and sourced in the pilot configuration before generation. Independent positives, healthy confounders and measured minimum detectability remain mandatory; exhaustive severity/view/sensor coverage is an extension unless needed to support a declared claim.

## Cause & Symptom Labels

The [label schema](../interface/g2_19_label_v1.schema.json) separates identity, provenance, RGB observations and labels. The cause namespace records the hidden fault family, physical size, achieved severity and truth artifact. The symptom namespace records healthy, visible, occluded, below-resolution, unknown or unsupported status, with a reason and supporting assessment reference.

- **Healthy:** use the source registry's no-fault identity, null severity/size and no damage mask. Healthy glare, shadows and exposure confounders keep healthy truth even if a model produces a false alert.
- **Visible:** a supported damaged class requires a mask reference and a visibility-assessment reference. Their hashes establish retained identity, not correctness of their pixel contents.
- **Unobservable:** damaged-but-occluded and below-resolution cases retain positive hidden cause, carry assessment evidence and are excluded from observable-positive masks. They must never be relabelled as healthy negatives or scored as ordinary visible-damage misses.
- **Unknown:** the current structural validator requires unknown symptom and null severity/size for an unregistered class. Scientific class membership and scoring remain pending owner definition; unresolved visibility is retained separately in the diagnostic review. Unsupported known variants remain explicitly unsupported.
- **Provenance:** defect geometry is a synthetic proxy, even if the class is motivated by a reported physical event. Keep original scene identity separate from the damaged override's truth artifact.
- **Privileges:** `observation_only` returns only RGB artifact routing. File paths and hashes are for the loader, not model tensor features. Ground-truth family, seed, severity, event identity and mask never enter the observation selector. Runtime enforcement by the actual decoding/inference path remains unverified; the selector alone does not establish downstream leakage prevention.

Matched-pair validation requires exactly one intact control per capture pair and renderer, identical base scene and camera calibration, and a shared hashed capture configuration. Use a distinct capture pair for each view or lighting condition. That configuration must bind camera pose, exposure, illumination, simulation time and randomization identity; our hash comparison cannot establish that the renderer actually obeyed it. Episode, realization, pair and RGB-hash identities may not cross splits. Final-set permissions, full family lineage and near-duplicate auditing remain G2-17 responsibilities.

## Pilot Protocol

1. Freeze the source lock, taxonomy assumptions, split registry, independent-realization budget, severity sampling rule, camera/view/range grid, exposure and healthy confounders. Resolve the G2-16 hash mismatch with Group 1 through a versioned alignment change.
2. Integrate the delivered MLI injector in the personal clone and verify its actual help, environment and relative-input mapping. Preserve the published base scene, author damage as an isolated override and retain its truth record. A hole removes surface area; it is not automatically a damage-mask label in the damaged semantic image.
3. Measure the generation and validation path in a scheduled allocation using the GPU sizing procedure before selecting workers, render batches or a long run. Reuse the scene and renderer state where correct; each worker owns disjoint global realization/capture identities. Record matched accepted-output throughput and output hashes.
4. Render healthy and damaged counterparts under identical capture conditions, retaining full configured resolution, required buffers, metadata, scene and calibration hashes. A failed severity realization remains a recorded failure; never silently enlarge the defect or replace the class.
5. Generate the lesion-support mask from the original affected faces projected into the healthy geometry, and validate it against depth/occlusion and the damaged counterpart. Keep lesion support distinct from a generic image-difference mask, which can include shadows and global illumination effects.
6. Measure pixel extent, visible fraction, contrast, blur/exposure status and mask alignment across the declared view/range grid. Freeze empirical visibility rules using calibration evidence before assigning scored visible-positive labels. Preserve unresolved visibility outside receiver scoring until its contract is agreed; do not reinterpret it as an unknown damage class.
7. Validate paired labels and all referenced bytes, audit leakage across every partition, and retain matched negative cases. Keep sunshield/C3 coverage pending until their representable variants and masks have passed the same checks.
8. Execute the full end-to-end notebook under Slurm, retain its outputs and exports with manifests, and hand Yaimara/Chenchen the class-coverage and failure report before claiming accepted G2-19 pilot delivery to Chloe/Gwen.

## Visibility & Masks

A visibility assessment must identify its source RGB, healthy counterpart, lesion-support mask, depth/occlusion evidence, calibration, renderer and metric implementation by hash. Record per-frame projected size, visible fraction, local contrast, exposure/clipping and mask-alignment results. Store measurements as CSV or parquet with a manifest, and identify the empirical threshold calibration artifact and validity envelope separately.

The label validator checks schema, identity, severity, support status and evidence references. Its CLI verifies referenced file existence, size and hashes. It does not decode images, certify mask alignment, or recompute the assessment's measurements. A valid label JSON with a hashed assessment is still not scientific acceptance. Those device-based measurements belong to the real pilot and must be independently checked before release.

## C3 Limitations

The published registry explicitly separates the reported C3 event from any proposed visible crater representation. No source in this handoff establishes a real crater diameter, exterior-camera detectability, subsurface integrity or optical wavefront degradation from an image. The historical locked registry supplies no representable C3 severity bands; later moderate producer evidence requires explicit source/support reconciliation before receiver validation can accept it.

The later retained producer pilot authors a synthetic crater bowl with exposed beryllium and a scene-derived C3 placement. Its moderate visibility assessments are diagnostic evidence recorded by the producer. They establish neither a generic impact class nor fidelity to the real flight damage. Preserve the material, geometry and placement assumptions in Yaimara's limitations note when adapting the evidence.

Any future C3-labelled geometry is a synthetic observable scenario with its own assumptions and source revision. A visually attractive scar cannot establish fidelity to the actual event. Below-resolution or occluded geometry remains unobservable; lack of a visible cue does not prove the absence of physical damage. Radiation-counter changes are not automatic impact labels, and decoupled controls remain required before causal claims.

## Local Commands

Author and test in `~/jwst_inspect`; `/data/groups/benchmark` is the published workstream. Shared assets are read-only inputs, never an execution directory. The source audit reads only YAML/JSON and small CSV metadata and performs hashes/scalar planning arithmetic; it opens no image buffers, mesh arrays or tensors and needs no GPU job. No empirical sensor result is produced by this command.

Use the inspected Python environment and the pinned [requirements](../src/anomaly/requirements.txt). Set `G2_19_OUTPUT` to a new directory inside a permitted private attempt root before running the audit. Existing output directories are refused, preserving previous snapshots.

```bash
cd ~/jwst_inspect
/data/shared/env/miniforge3/envs/jwst-dt/bin/python -B benchmark/src/anomaly/ontology.py --out "${G2_19_OUTPUT:?Set a new private attempt directory}"
/data/shared/env/miniforge3/envs/jwst-dt/bin/python -B -m unittest discover -s benchmark/tests -p test_g2_19_anomaly.py -v
/data/shared/env/miniforge3/envs/jwst-dt/bin/python -B benchmark/src/anomaly/labels.py --help
```

The label CLI takes a JSON array of real label records, `--input-root` for their retained references and optional `--sources` for an explicitly reviewed source lock. It rejects missing references rather than synthesizing pilot examples. Run image decoding, geometry, mask checks and renders only under the scheduler, following `/data/shared/docs/student_README.md` section 6.1 and a measured GPU sizing record. An allocated IDE uses `jwst-ws-code`.

## Acceptance & Handoff

The local source-audit and contract-test receipt is `/data/scratch/csiu/g2_19_first_version/source_audit_voc3x_ui/verification.json`. Its `derived/` directory contains the ontology, severity ladder, geometric visibility envelope, complete scenario matrix, coverage summary and artifact manifest; `source_manifest.csv` pins the tested implementation. This evidence is metadata/software validation only.

- [x] **Specification:** source-pinned ontology, severity/control planning tables, strict label contract and observation-only selector implemented locally.
- [x] **Source qualification:** taxonomy status, unsupported variants, sensor-register alignment and C3 limitations remain explicit.
- [ ] **Definitions & Alignment:** freeze scientifically justified core definitions, severity/sample budgets, unknown-class policy and compatible source contracts. Publication with the complete required evidence establishes handoff completion; receiving-group human sign-off is not an added condition.
- [ ] **Pilot:** independent positive realizations, healthy confounders and matched negative controls generated and retained for every core class.
- [ ] **Visibility:** actual projected pixels, contrast and minimum detectability measured across the frozen range/view conditions.
- [ ] **Masks:** lesion support, occlusion, calibration and render correspondence independently validated.
- [ ] **Evidence:** executed full-mode notebook, exports, scheduler accounting, manifests and recipient compatibility evidence retained.

The first software/specification version is suitable for local review. Full G2-19 acceptance remains open and is not implied by successful source auditing or contract tests.

The producer-run consumer compatibility test, receiving-interface test and recorded recipient smoke test remain distinct technical integration evidence. The metadata review performs none of them. It completes neither the taxonomy/authoring-request handoff to Chenchen nor the accepted-pilot handoff to Chloe/Gwen.
