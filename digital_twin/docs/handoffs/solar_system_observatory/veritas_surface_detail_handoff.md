# VERITAS H Unfinished Work Handoff

- **Status:** Stopped incomplete. The requested reference-quality spacecraft and its shared/demo integration were not delivered.
- **Scope:** Record what the agent changed, what evidence exists, what failed, and what remains. This documentation follow-up does not resume rendering or implementation.
- **Source:** `~/jwst_inspect_veritas_materials/digital_twin`, branch `apmc5/veritas-surface-detail`, based on commit `72b8920e9064c4a016fcc30a818a78d6c4133502`. The appearance changes remain uncommitted.
- **Attempt:** `/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt`.
- **Evidence:** [Verified handoff snapshot](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/handoff/handoff_evidence.json), [source inventory and hashes](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/handoff/source_inventory.csv), and [closed original work log](/data/groups/digital_twin/agent_logs/2026-09-21T131327-0700__apmc5__codex__veritas-surface-detail-upgrade.md).

## Contents

- [Requested Result](#requested-result)
- [Actual Result](#actual-result)
- [Asset Changes](#asset-changes)
- [Files Created Or Modified](#files-created-or-modified)
- [Retained Artifacts](#retained-artifacts)
- [Checks And Their Limits](#checks-and-their-limits)
- [Rendering Failures](#rendering-failures)
- [Agent Failures](#agent-failures)
- [Remaining Work](#remaining-work)
- [Continuation Boundaries](#continuation-boundaries)

## Requested Result

The request was to substantially improve the supplied VERITAS H microsatellite against the attached front and rear reference images, especially its geometry detail, texture, material definition and response to light. The completed asset was to reach the visual standard of the project's JWST and Roman scenes, work in the Omniverse/Isaac Sim observatory demo, and be documented and shared with Group 3 through `/data/shared/assets` and the Digital Twin project.

The relevant project work is **G1-08 Inspector Microsat v2**, supported by **G1-05** materials, **G1-14** validation renders, **G1-23** sensor/actuator specification, and **G1-29** handoff/reproduction. The [alignment's G1-08 card](/data/shared/docs/project_alignment.md:1064) sets a September 25 specification freeze and October 2 validated asset handoff for G3-04/G3-05. Appearance work alone does not satisfy its physical, sensor, force/torque and standalone notebook acceptance requirements. The [G1-14 card](/data/shared/docs/project_alignment.md:1130) requires a declared multi-view render set with valid buffers, sidecars and configuration evidence.

The supplied archives and reference images were preserved in the attempt's [input manifest](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/inputs/supplied/manifest.csv). Neither supplied project plan was edited.

## Actual Result

We have a private candidate containing new surface maps, native material networks and additional exterior fittings. CPU checks support preservation of the original geometry and engineering record, material/dependency integrity and composition into other stage scales. That is the extent of the established asset result.

The requested visual result was not achieved or accepted. No matched before/after comparison demonstrates a dramatic improvement, and no comparison with the JWST or Roman assets establishes comparable visual quality. The only visible native color image retained is a single realtime diagnostic. It still shows much simpler panel construction and exterior detail than the supplied reference images. Its lighting and framing do not match the references, so it cannot establish material equivalence either.

No appearance changes were committed or pushed. No draft pull request or asset publication request was opened. Nothing from this task was published to `/data/shared/assets` or materialized into `/data/groups/digital_twin`. The live observatory demo was not switched to this candidate. A private demo composition exists, with its inspector hidden until an encounter initializes it; this is not a completed running demo integration.

There is no successfully executed validation notebook, HTML export or PDF proof set. There is no completed standalone release package. A Group 3 acceptance receipt is not required: publication completes the handoff (D-apmc5-133).

## Asset Changes

The main record is the [candidate manifest](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/assets/veritas_surface_detail/candidate_02/manifest.json), with its detailed [appearance record](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/assets/veritas_surface_detail/candidate_02/appearance.json). The following describes authored changes, not visually accepted quality.

- **Surface maps:** Created deterministic base-color, roughness, metalness and tangent-space normal maps for the declared material profiles. Profiles cover painted panels, brushed metals, dark coatings, foil, solar cells and contacts, radiators, optical surfaces and cable insulation. The manifest records 17 profiles and 68 new texture maps, alongside retained original maps.
- **Native materials:** Added `OmniPBR_ClearCoat` MDL networks and corresponding `UsdPreviewSurface` networks. Declared color spaces and normal-map decoding separately. The native MDL module is supplied by the Isaac/Omniverse runtime; it is not a missing local texture file.
- **Exterior hardware:** Added procedurally placed panel fasteners and latches, nozzle rim detail, and a chamfered main optical shroud. The recorded additions are 504 fasteners, 24 latches, 24 nozzle lips and one shroud. These are visual design assumptions derived from the supplied exterior, not measured hardware specifications.
- **Preservation:** Kept original mesh points, topology, UVs, transforms, articulation pivots, body frame and engineering record unchanged. The candidate records preservation of 1,228 original prims. Added fittings remain within the original overall body envelope.
- **Optical limits:** The shroud check preserves the original circular opening and the declared parallel forward auxiliary corridors. It does not certify the complete off-axis field of view, stray-light response, plume clearance, thermal behavior or revised physical mass.
- **Optical material limitation:** Lens and lidar surfaces are opaque reflective appearance surrogates. They do not model measured transmission, spectral filtering or thin-film interference.
- **Composition:** Retained the existing adapter schema and composition entry point. Added an explicit appearance-selection option to the private demo asset preparation command and a builder option for composing an inspector-free base observatory scene.

The additive approach deliberately retained the original major geometry. That choice preserved compatibility but left the original simplified proportions, panel construction and component shapes largely intact. It must not be mistaken for a full reference-faithful rebuild.

## Files Created Or Modified

All paths in this section belong to the private package checkout. The [source inventory](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/handoff/source_inventory.csv) records their hashes at handoff.

- **Appearance implementation:** [veritas_appearance.py](../../../src/observatory/veritas_appearance.py) and [veritas_appearance.json](../../../config/observatory/veritas_appearance.json), new material and texture generation with recorded effective settings.
- **Hardware implementation:** [veritas_hardware_detail.py](../../../src/observatory/veritas_hardware_detail.py) and [veritas_hardware_detail.json](../../../config/observatory/veritas_hardware_detail.json), new bounded exterior detail and shroud construction.
- **Candidate builder:** [veritas_visual_asset.py](../../../src/observatory/veritas_visual_asset.py), new preservation checks, immutable input identity, dependency verification and private demo composition.
- **Build command:** [build_veritas_appearance.py](../../../tools/observatory/build_veritas_appearance.py), new command-line entry point for the appearance candidate and optional demo successor.
- **Demo selection:** [prepare_veritas_adapter.py](../../../src/observatory/cli/data/prepare_veritas_adapter.py), modified to accept explicit appearance/hardware configurations and include them in cache selection.
- **Native capture:** [render_veritas_appearance.py](../../../tools/observatory/render_veritas_appearance.py), new Isaac capture harness. This remains diagnostic source; its path-traced output is not validated.
- **Render review:** [review_veritas_appearance.py](../../../tools/observatory/review_veritas_appearance.py), new scheduler/log/telemetry review helper. No final accepted render review was produced.
- **GPU submission:** [run_veritas_appearance.sbatch](../../../sbatch/run_veritas_appearance.sbatch), new Slurm/container entry point used for the recorded rendering attempts.
- **Notebook source:** [veritas_surface_detail_v1.py](../../../notebooks/experiments/reuse_reproduction/veritas_surface_detail_v1.py), new validation notebook source. It was built but not executed successfully and has the interface mismatches listed below.
- **Notebook execution/export:** [run_veritas_surface_validation.sbatch](../../../sbatch/run_veritas_surface_validation.sbatch), newly prepared CPU batch path with separate execution and canonical export actions. It was not submitted.
- **Asset tests:** [test_veritas_appearance.py](../../../tests/observatory/test_veritas_appearance.py), new checks using the real candidate for source preservation, byte integrity, bounded additions, local texture resolution, physical-owner exclusion and relocated composition.
- **CLI inventory:** [test_observatory_cli.py](../../../tests/test_observatory_cli.py), modified to include the new command entry points.
- **Experiment definition:** [veritas_surface_detail_v1.yaml](../../../research/studies/reuse_reproduction/experiments/veritas_surface_detail_v1.yaml), new research registration. Its status still says `planned`; its generic output paths do not identify the actual `candidate_02` artifact. Use this handoff and candidate manifest for the stopped state.
- **Method documentation:** [veritas_surface_detail.md](../../methods/observatory/veritas_surface_detail.md), new scope, build, reuse and publication guidance. It describes required gates, not completed acceptance.
- **Interface proposal:** [veritas_visual_asset_v1.json](../../../interface/v2/veritas_visual_asset_v1.json), new proposed consumer boundary and evidence requirements. It is not an accepted Group 3 interface release.
- **Project navigation:** [README.md](../../../README.md), modified to link the appearance documentation.
- **Decisions:** [study_decisions.md](study_decisions.md), appended the separate appearance-candidate and validation-before-publication decisions.
- **This document:** Records the stopped state and corrects the incomplete final rendering account from the prior response.

## Retained Artifacts

- **Original supplied inputs:** [Input manifest and retained files](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/inputs/supplied/manifest.csv). This retains both archives and both reference images independently of temporary clipboard paths.
- **Unchanged baseline adapter:** [Baseline manifest](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/assets/veritas_baseline/manifest.json).
- **Latest enhanced asset:** [Candidate stage](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/assets/veritas_surface_detail/candidate_02/veritas_h.usdc) and [manifest](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/assets/veritas_surface_detail/candidate_02/manifest.json). Its folder contains the original archive, engineering/specification files, retained source stage, configuration copies and textures. The native acceptance field remains pending.
- **Private demo successor:** [Scene manifest](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/demo/candidate_02/scene_manifest.json). It references an existing private observatory base stage, retains its kilometre stage units and adds this inspector. It is not a standalone relocatable release of the complete observatory.
- **Shroud component evidence:** [Geometric validation](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/optical_shroud_check/validation.json).
- **Unexecuted notebook:** [Built notebook](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/validation/notebook_build/veritas_surface_detail_v1.ipynb). Its code cells have no execution counts or outputs.
- **Latest visible diagnostic:** [Realtime image](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/appearance/enhanced_rt_diagnostic/FrontHero.png), [sidecar](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/appearance/enhanced_rt_diagnostic/FrontHero.sidecar.json), [configuration](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/appearance/enhanced_rt_diagnostic/configuration.json), and [result](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/appearance/enhanced_rt_diagnostic/result.json).
- **Failed diagnostics:** [Appearance evidence directory](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/appearance) and [attempt logs](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/logs). Failed outputs remain retained.

## Checks And Their Limits

- **Candidate structural tests passed:** [appearance_tests_03.log](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/logs/appearance_tests_03.log) records the six real-candidate tests. They validate source preservation, retained files, added triangle validity and bounds, material/texture resolution, absence of a competing physical owner, and relocated composition with mounted camera authoring. They do not establish attractive or reference-matching renders.
- **Existing adapter tests passed:** [source_adapter_tests.log](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/logs/source_adapter_tests.log) records 19 passing tests. These exercise the existing adapter, normals, units, engineering calculations and force/torque relationships. They are not a new end-to-end dynamics certification of the appearance candidate.
- **CLI verification has incomplete retained evidence:** [cli_tests.log](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/logs/cli_tests.log) contains the initial missing-entry failure for `review_veritas_appearance.py`. The entry list was corrected and a later interactive rerun displayed passing CLI progress with asset tests skipped when no candidate environment variable was provided. That successful rerun was not saved as a separate proof log. The initial failure file must not be cited as a passing result.
- **Demo composition passed only on the CPU:** The private scene manifest records successful geometry integrity after composing the candidate and authoring its cameras. Native rendering, actual encounter initialization and the running demo's selected asset were not validated.
- **Notebook structure is not execution evidence:** The generated notebook is unexecuted. In addition, its current comparison code still expects `focal_length_mm` and `aperture_mm`, while the renderer now writes `focal_length_usd` and `aperture_usd`. Its matching-key list also omits the newly recorded settling, warm-up, diagnostic-light and orbit settings. These changes were interrupted before synchronization.
- **Native path tracing did not pass:** All retained `PathTracing` captures that reached image extraction failed their color-buffer check. Populated depth and instance buffers establish visible geometry, not a valid color render.

## Rendering Failures

The [scheduler snapshot](/data/groups/digital_twin/records/runs/reuse_reproduction/veritas_surface_detail_v1__20260921T201421Z__apmc5__14e97f/attempt/outputs/handoff/render_accounting.txt) and per-job logs record these attempts. Their configuration and failure JSON files remain in the corresponding appearance output directories.

- **Jobs 6159 and 6160:** Submission-path/preflight failures before useful rendering. The device-selection handling and required sizing-record parameter were corrected during the task.
- **Job 6161:** USD overlay construction failed because the destination `/World` parent did not exist when copying the studio rig. The harness was changed to create the parent.
- **Job 6166, `original_probe_r4`:** Original asset reached native capture but returned an all-zero color buffer. Cold renderer startup occurred in this run.
- **Job 6167, `original_probe_r5`:** Added settling and exact face-varying normal representation; the original asset still returned all-zero color.
- **Job 6168, `original_probe_r6`:** Used native LDR color extraction and retained HDR, depth and instance arrays. Color remained zero while geometry buffers contained the vehicle.
- **Job 6169, `original_probe_r7`:** Added a diagnostic distant light and independent viewport capture. The viewport showed a black vehicle silhouette over the grid; the color capture still failed.
- **Job 6170, `enhanced_probe_r1`:** Tested the enhanced MDL candidate, reset rendering settings after stage-open and retained renderer diagnostics. Color still failed.
- **Job 6171, `enhanced_probe_r2`:** Captured the viewport before creating Replicator products to check whether annotation setup caused the failure. Color still failed; reported color rendering was enabled.
- **Job 6172, `enhanced_probe_r3`:** Applied zero path-tracing radiance bias, based on an earlier observatory setting. Color still failed. This hypothesis did not solve the problem.
- **Job 6173, `enhanced_rt_diagnostic`:** Switched the same candidate to `RealTimePathTracing` with an explicitly diagnostic distant light. This produced the retained visible front image. It was a single diagnostic view, not the required matched path-traced comparison or final material validation.

The last diagnostic's nonzero image was missed in the previous final response. This documentation pass discovered and inspected the retained result. The correction is that realtime color rendering produced an image, while the required path-traced validation remained unresolved. No new rendering was launched to obtain this correction. Its recorded sampling setting is not proof of an interactive path-traced sample count in realtime mode.

Several runs with a `failure.json` nevertheless appear as `COMPLETED` with a zero scheduler exit code. The application or shutdown path therefore did not reliably propagate the failed validation to Slurm. The exact suppression mechanism was not established. A scheduler success alone must not be treated as a passed image check; the launch path needs an explicit required-result/failure check.

The root cause of the path-traced all-zero buffer remains unknown. Render progression, the per-launch sample limit and renderer-mode startup were discussed as possible next diagnostic targets but were not proved to be causes. The material roughness clamp was also identified as a possible visual-quality concern, not a demonstrated explanation of black images. None of these hypotheses should be reported as a fix.

## Agent Failures

The agent did not deliver the requested visible, reference-quality asset or the requested published integrations. It spent the session building infrastructure and repeating rendering diagnostics without first establishing a reliable color-rendering path and completing a useful reference comparison.

The geometry work was mostly additive. It did not reconstruct the richer panel shapes, seams, component housings, cable routing and manufacturing detail visible in the supplied references. The resulting realtime diagnostic cannot justify the earlier language of a substantially improved final asset.

The agent also left verification gaps: notebook and renderer field names disagree, successful CLI rerun evidence was not retained, failed capture checks could end with scheduler success, and the last realtime image was missed in the stop summary. This document makes those gaps explicit rather than presenting the structural tests as task completion.

Method documentation, an interface proposal and an operational log existed, but they did not provide the complete, candid handoff requested here. The published source, shared assets, active demo and Group 3 handoff all remained unfinished.

## Remaining Work

- [ ] **R-01: Establish reliable native rendering.** Reproduce the retained path-traced failure using the existing candidate and recorded settings. Compare it with the already retained realtime image. Record a demonstrated cause and correction before repeating a full render campaign.
- [ ] **R-02: Repair failure reporting.** Make the batch path reject missing required results, explicit failure records, invalid buffers and unsuccessful application exits. Prove that a failed validation produces a failed scheduler outcome.
- [ ] **R-03: Reassess visual construction against the references.** Review the current visible diagnostic beside the supplied front and rear images. Rework major shapes and detailed components where the additive approach is insufficient. Validate the body panels, brushed finishes, seams, inset fittings, fasteners, cable routing, optical housing, radiators and solar-cell appearance at useful close views. Preserve or deliberately revise the engineering contract with explicit evidence if geometry changes require it.
- [ ] **R-04: Produce matched native visual evidence.** Freeze the capture source and settings for both baseline and candidate; render the required front, rear, oblique, close and orbit views. Retain valid raw/output buffers and sidecars. Complete the planned changed-light test; it was not implemented as an accepted final comparison. Compare against the actual JWST/Roman detail standard before claiming parity.
- [ ] **R-05: Synchronize and execute the notebook.** Repair the documented metadata-key mismatch and compare all effective rig/render controls. Rebuild from the Python source, execute the full notebook inside the scheduled CPU validation path, retain all outputs, and generate HTML/PDF through the canonical project exporter. Inspect the exports and record their hashes.
- [ ] **R-06: Complete demo integration.** Select the reviewed asset through the maintained adapter path, initialize the inspector under the existing encounter owner, validate mounted cameras and physical state, and capture it in the actual observatory context. A hidden inspector in a private composed layer does not close this step.
- [ ] **R-07: Complete the Group 3 package.** Assemble a versioned relocatable asset with relative dependencies, engineering/frame and sensor contracts, provenance, limitations, accepted images and validation receipts. Run the documented consumer load ourselves from a non-owner account against the package and publish its result with it; Group 3 runs it whenever it chooses, and its result is never a completion condition.
- [ ] **R-08: Complete source review and publication.** Update the source docs and experiment record to the actual outcome; review the diff against the active observatory work, commit and push the personal topic branch, and open the GitTemu request with a closed log receipt. Publication preflight and authorized review/merge must precede materialization at the group root.
- [ ] **R-09: Complete shared-asset publication.** Submit the accepted private release through `jwst-asset-publish request`, retain the authorized publication receipt and update consumer instructions to the actual immutable `/data/shared/assets/digital_twin/` path. No such request or shared path exists for this candidate yet.
- [ ] **R-10: Close the milestone only on its own evidence.** Keep G1-08/G1-23 physical, camera, force/torque and exclusion fixtures separate from appearance acceptance. The prior adapter unit tests do not replace the complete milestone proof.

## Continuation

The remaining work R-01 to R-10 was taken up on 2026-09-21 as experiment `inspector_microsat_v2` (attempt `inspector_microsat_v2__20260921T212136Z__apmc5__fb2b17`), which rebuilt the exterior on the preserved skeleton and rendered through the project capture contract; see `docs/methods/observatory/inspector_microsat_v2.md` and `interface/v2/inspector_microsat_v2.json`. The additive candidate recorded here is retired.

## Continuation Boundaries

This is a record of unfinished work, not authorization to restart it. No GPU jobs or implementation changes were started during this documentation follow-up.

The private checkout and attempt are the recoverable working state. Do not edit the original source archives, overwrite either retained candidate or change the published group trees in place. The separate observatory session belongs to concurrent work and was left running untouched. Future work must coordinate with that source/runtime state before attempting any live asset replacement.

The next substantive result should be a demonstrably valid native render and a candid reference comparison. Source inventory, material counts, CPU tests, a queued job or a publication plan cannot substitute for that result.
