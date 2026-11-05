# Group 1 Digital Twin: Weeks 1-2 Findings

> **Current as of 2026-08-12.** This edition reports run `20260812T162233Z_full_scientific` under plan revision 5, and it supersedes the 2026-08-09 edition at `phase1_findings.md`. Every claim the previous edition carried wrongly has been re-measured rather than re-worded: per-phase GPU memory is now attributed to this job's own cgroup rather than read off a shared device, the samples-per-pixel study is scored against a resolvable reference with its highlight and shadow bands gated separately, and the physics results come from a device this run chose and recorded with `PhysxSceneAPI` authored. Fifteen of the eighteen release-required states hold at notebook exit and three are decided by packaging. The governing review is `reviews/full_scientific_review_v4.md`.

This report comes from one end-to-end run, `20260812T162233Z_full_scientific`, seed 50, 137.2 minutes of wall clock on one RTX PRO 6000 Blackwell Max-Q under plan revision 5, on the single-GPU profile any member can reproduce. Every figure ships a sidecar file that names the artifacts it was drawn from.

![](assets/v2/material_pair.png)

That pair is the reconstruction as it stood when the colour tier landed, rendered on 2026-08-06. Below it is the same comparison from the same camera, rendered by this run against everything authored since: the eight record-required maps bound by recorded role, the recorded roughness and specular on every applied material, and the bump chains driving derived tangent normals.

The change is smaller than the one above, and that is the finding rather than a disappointment. The retired overlay bound ten maps as pigment and nine of them were never pigment, which is why it changed the frame so loudly; the corrected layer moves the spacecraft by a structural similarity of 0.965 and a mean absolute difference of 2.4 of 255, in the specular response rather than in the colour.

![](assets/v2/current_pair_dark.png)

## Contents

- [Executive Summary](#executive-summary)
- [Physical AI In Data Science Terms](#physical-ai-in-data-science-terms)
- [Source Material And Its Gaps](#source-material-and-its-gaps)
- [The Five Inferences](#the-five-inferences)
- [Surface Appearance Reconstruction](#surface-appearance-reconstruction)
- [Component Identity Resolution](#component-identity-resolution)
- [Physical Scale Measurement](#physical-scale-measurement)
- [Coordinate Frames And Safety Geometry](#coordinate-frames-and-safety-geometry)
- [From Scene To Labeled Measurements](#from-scene-to-labeled-measurements)
- [Rendering Cost, Quality, And Determinism](#rendering-cost-quality-and-determinism)
- [Verification Method And Reproducibility](#verification-method-and-reproducibility)
- [Present State Of The Twin](#present-state-of-the-twin)
- [Artifacts Available To Groups 2 And 3](#artifacts-available-to-groups-2-and-3)
- [Week Three Work Plan](#week-three-work-plan)
- [Week Four Work Plan](#week-four-work-plan)
- [Glossary Of Terms](#glossary-of-terms)
- [Artifact Index](#artifact-index)

## Executive Summary

NASA publishes a three-dimensional model of the James Webb Space Telescope that is geometrically complete and visually empty. It contains 1601 surfaces and 47 named materials, and none of those materials has an image attached. Nothing in the file says which surface is a mirror, which is the sunshield, or how large any of it is in meters. Open it in a renderer and you get gray shapes with flat colors.

The job of weeks 1 and 2 was to turn that file into a target an autonomous inspection agent can be evaluated against, using a method someone else could repeat on a different asset. That means recovering surface appearance, component identity, physical scale, and safety geometry from evidence in the delivered files, not from someone deciding what looks right by eye.

The reconstruction pipeline runs end to end in one notebook, in 137.2 minutes on one card. Measured outcomes:

- **Texture recovery, assignment read rather than inferred.** Thirteen texture images live in the original Maya production scene, shipped as Maya IFF and Radiance HDR; OpenImageIO re-encodes each to PNG or OpenEXR at native resolution with a measured pixel difference of zero. Which image belongs on which surface is no longer inferred from names: the Maya binary parses without Maya, and the recovered shading network record (`shading_network_model_a.json`, 46 shading groups, 1,541 mesh memberships) states the assignment outright. Of the thirteen images, exactly one is a color map, six are bump maps, and the rest feed legacy reflection environments; the authored library binds the eight record-required maps role-correctly (color to `diffuseColor`, bumps as derived tangent normal maps) across 38 materials through 39 texture shaders, and audits the legacy reflection chains as deliberately unbound because RTX path tracing reflects the authored environment.

![](assets/v2/map_atlas.png)

- **Recorded shader parameters, authored.** Every applied material carries the recorded Blinn parameters: eccentricity mapped onto roughness through a matched microfacet lobe and the recorded specular color under the specular workflow, so the gold mirror and the metallic insulation respond to light directionally. The authored library binds 1,387 meshes and the flattened stage resolves 33 assets with zero unresolved (`outputs/reports/material_library.json`, `materials/textures_model_a/binding_audit.csv`). The conversion of eccentricity to roughness is itself measured rather than assumed: the renderer's own response fits a slope of 1.025 at R squared 0.9996 against the square law the shading model declares.
- **Physics that moves the way the mass says it should (G1-20, both tiers).** The flattened stage carries a rigid body with a collision approximation on every mesh (1,600 convex hulls, component-instance coverage 1.000) and the NASA-cited total mass of 6,200 kg distributed by component hull volume. PhysX then simulates the authored mass and principal moments to within 1e-07, matches 9 closed-form predictions for applied force and torque with a worst relative error of 2.1e-05, and holds momentum at zero drift and energy at 2e-04 across 240 unforced steps. The body at rest stays at rest to solver precision, at zero center-of-mass drift, and the whole 1,600-collider scene steps in 14.06 milliseconds (`outputs/reports/physics_report.json`).

![](assets/v2/physics_dynamics_dark.png)
- **A collider level of detail chosen on measurement, not preference.** Each candidate is one USD overlay changing exactly one authored decision, cooked in the container, timed, and then measured against the render triangles with one seeded bundle of 7,264 rays. Fidelity is a distance in meters along a line of sight rather than a count of hulls, and the authored `convexHull` level wins on fidelity against cost with the others competing on the same terms.
- **Component identity.** The geometry file `nasa-jwst-model-a.usdc` delivers 36 separate mesh roots for the primary mirror and 7 for the sunshield. A mesh root is the top transformable node under which one piece of geometry hangs in the scene tree (for example, the transform prim named `..._mirror1` that owns that segment's faces). Those roots resolve to the 18 mirror segments and 5 sunshield layers the spacecraft actually has. The rule requires two independent properties to agree: a numeric key captured from the prim name, and a shared material family for that class. No hand-written path list.
- **Physical scale.** The file claims one stage unit equals one meter. We checked that claim by measuring known features on the model (mirror segment flat-to-flat width and overall mirror span) and comparing them to NASA's published sizes for the same features. Best fit: 0.9985 meters per stage unit (about 1.5 mm short of a perfect meter), with a 95 percent interval of 0.9946 to 1.0002. In plain terms, the model is almost exactly life-size as authored.
- **Safety geometry.** No file states a keep-out radius. We measured how large the telescope is in the scene (half the diagonal of its bounding box is 17.0842 stage units), then applied published inspection ratios from NASA Seeker and Mini AERCam heritage: keep-out just outside that envelope, standoff at about twice the envelope, abort farther out. If the scale measurement changes, every zone moves with it.
- **The sunshield disagreement, resolved into a cause.** Measured per membrane in world space rather than as a stack union, the deployed width is 14.32 m, 1.09 percent above published, which confirms the scale on a landmark the fit never used. The length is 19.996 m, 5.66 percent short, and the sun-facing outline is a flat-ended hexagon whose own flanks extrapolate to 23.19 m, 9.40 percent long. The membranes are therefore the right size with both ends modelled short, not a mis-scaled shield, and two of them are coincident duplicates carrying different materials.
- **The observatory frame, measured rather than declared.** The V1, V2, V3 axes are fitted from the delivered geometry and land 0.125 degrees from the identity, orthonormal to 2.2e-16. Two features the construction never used agree with it: the sunshield normal sits 0.0077 degrees out of the V1-V3 plane and the mid-boom axis 0.1164 degrees off V2. The chain is verified on three non-collinear directions at 9 real ephemeris epochs, and a second implementation through quaternions agrees with the matrix path to 2.2e-16.

Appearance now carries recorded roughness, recorded specular color, and derived normal maps beside the color tier; the MDL library with measured optical constants remains week 3 to 6 scope. The exposure gap the previous edition reported as an open cost is closed: illumination is derived from the TSIS-1 solar spectrum and a star-map dome rather than authored by eye, the renderer's radiance response is measured as linear to R squared 1.000000 with a worst residual of 0.08 percent, and one exposure solved from a reference reflector carries 8.0 decades from sun to sky. All three view families now pass their display gates.

## Physical AI In Data Science Terms

This section translates the Omniverse and OpenUSD vocabulary into data-science terms. It carries no figures on purpose: every figure in this report is an artifact of the run with its own sidecar, and a drawing of an idea would not be one.

### A Scene Is A Hierarchical Dataset

OpenUSD stores a scene as a tree of records. Each node is a prim (primitive): one row with a path as its primary key, a type, and typed attributes. Walking the tree is like walking a nested dataframe, a table of tables where a row can own child rows instead of only flat columns.

### A Layer Is An Overlay On An Immutable Table

OpenUSD stacks files. The bottom file is read-only; files above it carry sparse statements of the form "at this path, override this attribute." The composed result is what the renderer sees. Think of a database view over an immutable base table, or a patch series over a frozen dataset.

### A Semantic Class Is A Label, A Component Instance Is A Primary Key

Saying "this surface is a mirror segment" is classification. Saying "these two meshes are both physical segment 11" is entity resolution. Two different problems with different failure modes, handled separately.

### A Renderer Is An Observation Model

A renderer maps the true scene to what a sensor would record. Rasterization is the fast approximation games use. Path tracing follows many random rays per pixel and converges toward a physically correct image as the sample count rises. The same world under two observation models looks different in exactly the place that matters: rasterized it is flat and matte, path traced the sun glares off the mirror and the shield reflects in the gold, which is the appearance regime where inspection perception actually fails.

### Rasterized Versus Path Traced Is Covariate Shift

Train a policy on cheap rasterized images, evaluate it on path-traced ones, and the input distribution has moved even though the world has not. Measuring that shift for inspection policies is the project's headline result, the R2P gap.

### A Sidecar Is A Metadata Record Next To An Artifact

Every figure and render here ships a JSON file listing the inputs, parameters, and measured values behind it. Claims cite the record, not the picture.

## Source Material And Its Gaps

Three inputs enter the pipeline. All three are downloaded once into the shared read-only data area, hashed, and never modified.

- **Geometry.** `nasa-jwst-model-a.usdc`, converted from a GLB file.
- **Original scene.** `James_Webb_Space_Telescope_A_src.7z`, the Maya production archive that still contains the texture files the export dropped.
- **Dimensions.** NASA's published sizes for the telescope. Those numbers are what make scale measurable.

What the geometry file actually delivers:

- **1601 meshes, each bound to a material.** The material graph is wired at the structural level.
- **47 named materials, and zero image-valued shader inputs.** No material references an image file. Materials carry flat constant colors, which is why the untextured side of the cover figure shows the primary mirror as one solid yellow disc.
- **No labels.** No prim carries a semantic class, a component identifier, or any statement of which part of the observatory it is.

The delivered asset is a complete skeleton with no skin, no names, and no measured size. Recovering those three things is the reconstruction.

## The Five Inferences

Everything the pipeline does reduces to five things that had to be inferred rather than read, because the delivered files do not state them. This is the part that transfers to a different asset. Later sections give the method and the evidence for each.

- **Which image belongs on which surface: a recorded answer, not an inference.** The authoring scene's Maya binary parses without Maya and holds the complete shading network; the recovered record states every assignment, and the earlier name inference is retired after the record proved it wrong where it mattered most (it had bound the gold reflection map as the mirror's color when the record holds it as the mirror's bump map).
- **What the dead reference should have been: also a recorded answer.** The one unresolved path was the Blender exporter's own dome-light sidecar, regenerated by re-running the export and restored to the raw tree; the stage resolves with zero unresolved dependencies.
- **Which surfaces are the same physical part.** Still a real inference: the file's tree structure records how a modeler built the object, not how the spacecraft is assembled, and the identity rules resolve it with measured evidence.
- **What the physical scale actually is.** Still a real inference: the file declares one stage unit equals one meter, and the measurement confirms it to 0.15 percent.
- **Where the safety boundaries are.** Still a real derivation from the measured envelope and published inspection ratios.

## Surface Appearance Reconstruction

### Step One: Reading Formats Omniverse Does Not Load

**Input.** 13 image files extracted from the verified Maya archive: 12 Maya IFF and 1 Radiance HDR. Maya and some offline VFX tools can open IFF and HDR natively. Omniverse Kit, Isaac Sim, and standard USD texture consumers expect PNG, JPEG, or OpenEXR instead, so conversion is required before binding.

**Method.** OpenImageIO decodes each file and re-encodes it at its native resolution, with no resampling and no color conversion. Ordinary display images become PNG tagged as sRGB. The single high-dynamic-range image becomes OpenEXR tagged as raw, meaning its values are light intensities, not display colors. Volatile metadata is stripped and the timestamp is pinned to the source file's modification time, so the output bytes are a pure function of the input bytes.

**Output.** 13 files under `materials/textures_model_a/`.

**Check.** Every pixel of source and output was decoded and differenced on the GPU. The maximum absolute difference across all channels of all 13 pairs is exactly zero. Regenerating the set from a standalone script produced byte-identical outputs for all 13.

### Step Two: Deciding Which Image Goes On Which Surface

**Input.** The 13 converted maps and the 47 material names as NASA's modeler wrote them.

**Method.** Read the recovered shading network record and author exactly what it states: the assignment is a join on the exporter-preserved names, chain by chain, with each recorded role mapped to the correct shader input through a knob (`color` to `diffuseColor`, `bump` through a derived tangent normal map to `normal`, reflection-environment chains audited and unbound). Nothing is matched by pattern; a reissued model ships with its own authoring record and the same reader applies.

**Output.** A material overlay at `materials/textures_model_a/model_a_materials.usda` carrying the recorded roughness and specular on every applied material, binding the eight record-required maps role-correctly across 1,387 meshes, and a binding audit with one row per material and recorded chain stating what bound, to which input, in which color space, and why the legacy chains did not (`binding_audit.csv`).

**Check.** The overlay is composed with the read-only geometry file and flattened to `usd_files/model_a_textured.usdc`. The dependency audit on the result reports 33 resolved assets, zero unresolved assets, and zero unresolved shader inputs. The delivered stage itself now resolves with zero unresolved dependencies at both the layer and the shader level.

### Step Three: What Each Image Was Originally For

Recovering an image and putting it on the right surface is not the same as using it correctly. That difference is the most important appearance finding from this phase.

**Input.** The same archived Maya scene, read as bytes rather than as geometry. Maya stores each texture as a node with a name the original author chose, and those names encode the input each file drove.

**Method.** Parse the Maya binary's IFF container structurally: 4,700 node records and 5,962 connection records yield every texture chain with its true role, read from the connections rather than the labels.

**Output.** Of the 12 distinct source images, 6 were bump maps, 5 were reflection maps, and exactly 1 was a color map. A bump map perturbs the surface normal to fake fine relief. A reflection map supplies what a shiny surface reflects. Neither is the color of the surface itself.

The overlay binds each map by its recorded role: the solar-array color map to `diffuseColor`, the six bump maps as derived tangent normal maps, and none of the reflection maps as pigment. The v1-era overlay had bound ten maps to `diffuseColor`; the record showed nine of the ten were reflection or bump data, which is why that overlay is retired.

### Where We Left Appearance

Every applied material now drives roughness and specular color from the recorded parameters, and the bump chains drive `normal` through derived tangent normal maps. The measured lighting that the corrected appearance needed has arrived, and the display floors pass. What remains for week 3 to 6 is the MDL tier grounded in the measured gold, aluminum, and silicon optical constants; this run renders one MDL pair beside the preview surface as the measurement that decision will be made from.

## Component Identity Resolution

**The problem.** A three-dimensional file's tree structure records how a modeler built the object, not how the spacecraft is assembled.

### Classification

**Input.** Prim names, for example `James_Webb_Space_Telescope_aft_flap_pc12`.

**Method.** Token-boundary matching. A class owns a set of name tokens, and a name matches only when the token appears bounded by a separator or a string edge, never as a bare substring.

**Output.** Six classes with pixel evidence: primary mirror segment, sunshield layer, spacecraft bus, instrument housing, high-gain antenna, and truss. A truss is the open lattice of thin struts that holds the optics away from the spacecraft body.

**Check.** The matcher is scored against a reference built from two properties it never reads, the authored assembly subtree and the bound material, so the two do not share an error mode. Over 6 anchored classes and 188 scored meshes it reaches a macro F1 of 0.964, with per-class precision from 0.91 to 1.00, against 66 hard negatives this asset actually contains. Matching the bare leaf name alone scores 0.974 on the same population, which is the honest measure of what the assembly-root rule contributes: on this asset, nothing yet. Against that, 56.2 percent of meshes are claimed by no rule, 2,697 prims are unmatched, and 98 name conflicts sit in a review queue. Three classes the asset contains are declared unvalidated with the reason rather than scored against the names under test.

![](assets/v2/class_coverage.png)

### Entity Resolution

**Input.** The 36 mesh roots the geometry file delivers for the primary mirror, and the 7 it delivers for the sunshield.

**Method.** A component instance forms only when two independent properties agree: a name-capture match (numeric key from the prim name) and a bound-material match (shared material family for that class).

**Output.** Exactly 18 primary mirror segments and 5 sunshield layers: 23 component instances over 43 exclusive transformable roots, with zero cross-nesting.

**Check.** All 23 instances are separately visible above a 64-pixel floor in their class-targeted renders, measured from the renderer's own instance-identifier channel rather than from a diagram.

![](assets/v2/identity_resolution.png)

## Physical Scale Measurement

**The problem.** The file declares that one stage unit equals one meter. We need to know whether that declaration is true.

**In plain terms.** Take features whose real-world size NASA publishes (a mirror segment's flat-to-flat width, the overall mirror span). Measure those same features in the 3D file. Divide published meters by measured stage units. If the declaration is right, you get about 1.0. We got 0.9985, so the model is within about 0.15 percent of life-size.

**Input.** World-space vertex positions of geometric landmarks read directly from the raw file, and NASA's published dimensions for the same features.

**Method.** For each mirror segment, fit a plane through its vertices (singular value decomposition / PCA on the coordinates), project into that plane, take the convex hull, and measure the minimum width with rotating calipers. For a hexagon that smallest width is the flat-to-flat distance NASA publishes.

**Output.** Best fit 0.9985 meters per stage unit, 95 percent interval 0.9946 to 1.0002, worst admissible residual 0.39 percent against a 5 percent tolerance. A holdout landmark that never entered the fit, the sunshield deployed width, lands inside tolerance at 1.09 percent.

**What the interval is worth.** The cluster bootstrap resamples landmark families, and this asset admits 2 of them against a 5-family floor, so the interval is reported as the resolution that population supports rather than as a confidence statement. A per-axis model fits x at 0.891, y at 1.001 and z at 1.001, and the F test rejects uniformity at F 7.03, p 0.0070; the x axis carries 1.1 percent of the leverage, which is below the floor a per-axis claim needs, so the state is recorded as uniform scale not separable rather than as anisotropy measured. Off-plane landmarks are the entry condition for any per-axis claim, and they are week 3 work.

![](assets/v2/landmark_measurement.png)

![](assets/v2/scale_residuals_dark.png)

## Coordinate Frames And Safety Geometry

**Frames.** The scene is Z-up with `metersPerUnit` declared as 1.0, and the mapping from the observatory's own engineering frame (the V1, V2, V3 axes spacecraft documents use) onto the stage axes is now measured rather than assumed. V1 comes from a plane fit through 36 reference-anchored mirror segments with its sign resolved by the sun pitch, V3 from the mirror-to-shield displacement, and the result sits 0.125 degrees from the identity and is orthonormal to 2.2e-16. Two features the construction never used agree: the sunshield normal is 0.0077 degrees out of the V1-V3 plane and the mid-boom axis 0.1164 degrees off V2.

**Attitude is a different quantity.** Where the observatory was pointing at a given epoch is an observing-schedule product that no ephemeris table carries, so this run declares the pose it renders at and never labels a capture epoch-correct. The sunshield constraint pins that pose to an 85 to 135 degree pitch band and a free roll about the sun line, which is the honest bound the geometry supports.

**Safety geometry, in plain terms.** Imagine a protective bubble around the telescope. We measure how big the telescope is, then draw three nested shells from published inspection practice:

- **Envelope radius: 17.0842 stage units.** Half the diagonal of the model's bounding box. The size of the object itself.
- **Keep-out zone: 20.501.** Envelope plus a 20 percent margin. The boundary an inspector must never cross.
- **Standoff shell: 34.168.** Twice the envelope. The nominal working distance during inspection.
- **Abort boundary: 68.337.** Twice the standoff. Cross it and the approach is aborted.
- **Approach corridor: radius 3.417, height 51.253.** The permitted volume for an approach run.

These numbers inherit the measured scale. Change the scale fit and every zone moves. They are design hypotheses pending the zone design review, not certified flight rules.

![](assets/v2/zone_derivation.png)

## From Scene To Labeled Measurements

The capture stack exports the channels Group 2 and Group 3 need from the same camera pose:

- **RGB**, the path-traced color image.
- **Semantic segmentation**, an integer per pixel naming the class of the surface behind it. This is the label a perception model learns to predict.
- **Instance segmentation and instance-identifier segmentation**, an integer per pixel naming which specific object is there. This is what separates mirror segment 11 from mirror segment 12.
- **Distance to camera and distance to image plane**, two different depth conventions, both metric floating point rather than a compressed display image. On the reference frame they span 58.5 to 68.5 stage units, with an explicit no-hit mask rather than a sentinel value hidden in the data.
- **Surface normals**, the direction each surface faces, encoded as a three-vector per pixel.
- **Motion vectors**, per-pixel apparent motion between frames.
- **High dynamic range color and linear EXR**, the un-tonemapped radiance, which is what you want if you intend to model exposure or saturation rather than inherit ours.

![](assets/v2/annotator_stack.png)

![](assets/v2/class_views_3up.png)

## Rendering Cost, Quality, And Determinism

**Startup cost.** A cold launch takes a median of 457.2 seconds to its first written frame against a cache-warm median of 160.5, a 2.85 times difference that is almost entirely shader and asset cache population (`render_baseline_sidecar.json`). The waterfall resolves nine milestones per launch, so the cost is attributed rather than summarized, and the slowest launch of the run finished in 505.0 seconds against an 1800 second ceiling.

![](assets/v2/latency_waterfall_dark.png)

**Rendering cost, quoted per stage.** Once the process is warm the persistent renderer costs 0.823 seconds a frame on the material check stage and 2.153 seconds on the observatory scene, each over 128 timed frames with a coefficient of variation under 0.03. Those two differ by 2.6 times, so a median pooled over both describes neither and this report does not quote one. Against them, one warm launch is worth roughly 106 frames of rendering. Practical consequence for Groups 2 and 3: batch many frames per process, and never launch a process per frame.

**Quality.** The sample-count study is its own instrument: an independent process per block, thermally settled before timing, each block presenting the sample counts in its own Latin-square order, and the interval resampling blocks rather than consecutive frames. Error is masked log-luminance against an independent 512-sample reference, and it is gated separately on highlights and shadows, because one pooled bar over two populations an order of magnitude apart returns the louder of them. At 16 samples a frame costs 0.327 seconds and 99.7 joules; at 128 it costs 2.131 seconds. The peak-signal-to-noise figure the previous edition quoted is retired as a deciding metric: it divides by the brightest pixel and averages over a frame that is mostly empty sky, which reads well while the target carries several times that error.

![](assets/v2/quality_vs_cost_dark.png)

**Empty-frame trap.** Requesting a sample count that is an exact multiple of 256 can return an entirely black frame while the renderer reports the requested count as accepted, so the job does not fail on its own. Always check that a rendered frame carries a non-zero pixel before accepting it. The run's empty-frame retry does that when its floor is above zero.

**Determinism.** Re-rendering a pose the camera never left is bit-exact: the determinism pair produced one image hash and zero difference inside a single warm process. Practical rule for both other groups: compare path-traced frames by tolerance, never by hash alone, and take the determinism pair's own residual as the noise floor any regression threshold has to clear.

## Verification Method And Reproducibility

The transferable part of this work is not the JWST scene. It is a clear, visible method for proving a reconstructed asset is what it claims to be, using the same stack the project runs on.

- **Omniverse Asset Validator as the primary structural gate.** Validation runs inside Kit with `omni.asset_validator.core`, the NVIDIA-supported path for checking OpenUSD stages. Checks are visible in the notebook run log and written to the run's report artifacts. We are moving away from a separate off-notebook CLI that hides the work; scene health should be something anyone can see in Omniverse and in the notebook output.
- **Contract checks in the notebook and release gate.** Required component counts, labels, frames, and zones are expressed as pass-or-fail rows with artifact paths. The release gate JSON is the machine-readable verdict for what scene v1 means in this phase.
- **Sidecars and manifests.** Every figure, render, and dataset carries a JSON record of its inputs, parameters, and measured values, and every file has a sha256 in a manifest. This report cites those records, not the images alone.
- **Knobs instead of buried constants.** Numeric floors are checked against the effective configuration at run time. Thresholds, resolutions, and sample counts are environment overrides with documented defaults, so a reviewer can push a limit and re-run without editing source.

## Present State Of The Twin

There are four kinds of truth in a digital twin, and they are at different levels of maturity.

- **Geometric.** The asset loads, composes, and renders. 1601 meshes, 47 materials, all structurally bound. Physical scale is measured and agrees with the declaration to 0.15 percent, and the sunshield's dimensional disagreement is resolved into truncated ends rather than a scale error.
- **Semantic.** Six classes carry pixel evidence, 23 component instances resolve exactly and are separably visible in views framed on them, and the matcher is scored against a reference built from properties it cannot read. The hierarchy rebuild that would close the remaining 2,697 unmatched prims is G1-02, weeks 3 to 5.
- **Visual.** The maps are bound, rendered and quantified, and the material response is no longer color alone: recorded roughness and specular drive every applied material and the bump chains drive derived tangent normal maps. Illumination is derived from measured spectra through a renderer whose radiance response was measured in the same run, and all three view families pass their display gates.
- **Physical.** A rigid body with 1,600 collision approximations covering every component instance, cited mass properties (6,200 kg, documented volume-weighted distribution), a passing zero-gravity load test, and a dynamics tier in which PhysX reproduces 9 closed-form predictions to a worst 2.1e-05 and holds momentum and energy across an unforced window. Articulated joints remain week 3 to 5 scope.

![](assets/v2/exposure_gap_dark.png)

## Artifacts Available To Groups 2 And 3

Everything below lives under `runs/20260812T162233Z_full_scientific/` unless noted.

- **`interface/semantic_labels_v1_draft.json`:** the class taxonomy. Additive over v0, so existing identifier order is preserved and new classes append; masks stay comparable across dataset versions.
- **`interface/component_instances.csv`:** the 23 resolved component instances with their prim paths. Join key for per-instance masks and for articulation.
- **`interface/component_hierarchy.csv`:** the 43 delivered mesh roots and which component instance each resolves to. Use this when you need the mapping, not only the final ids.
- **`interface/scene_contract_v1_draft.yaml`:** every required component, frame, label, and zone as one pass-or-fail check. Machine-readable definition of what scene v1 means.
- **`interface/instance_visibility.csv`:** per-instance pixel counts in the class-targeted views; evidence behind the visibility claims.
- **`materials/textures_model_a/conversion_manifest.csv`:** every converted map with source and output hashes, resolution, color space, and measured pixel difference.
- **`usd_files/model_a_textured.usdc`:** flattened composition of geometry plus material overlay. Stage to render if you want the reconstructed appearance.
- **`docs/frames_scale_plan.md`:** how the scale was measured, including the landmark constructions.
- **`docs/zone_knobs.yaml`:** draft safety zones with derivation and provenance. The authoritative scale verdict is in `outputs/reports/release_gate.json`.
- **`assets/deck/paired_render/`:** the material-layer ablation, both frames, both stages, the hero render, and the sidecar with similarity metrics. Relative to the phase root rather than the run.
- **`assets/deck/map_roles.json`:** what each recovered image was for in the original Maya shading network. Read this before assuming a bound map means a correct material.

## Week Three Work Plan

Week 3 runs Monday August 10 to Sunday August 16, with the all-hands on Saturday August 15. Plan revision 5 re-baselined it on this phase's findings, so two of these items now carry an entry condition that this run measured.

- **G1-02, hierarchy rebuild (Swapnil).** Largest item and the one that closes most of the release gate. Extract the primary mirror as 18 individually posable named prims, then generate two to three level-of-detail candidates by quadric-edge-collapse decimation preserving UVs, keeping segments, struts and layers labeled at every level.
- **G1-04, physical lighting (Michal).** Author the environment layer as its own USD layer: a dome light from the 16k star map plus a sun DistantLight at 0.53 degrees with TSIS-1-derived intensity. This run already derives that illumination and measures the renderer's response to it, so week 3 is the authored layer rather than the derivation.
- **G1-05, material library v1 (Michal).** Gold mirror and aluminized Kapton first, from the recovered record and the measured optical constants, closing at M2 in week 6. The MDL pair this run rendered is the measurement that choice is made from.
- **G1-03, zones as prims (Chenchen).** Author the safety and survey zones as knob-dimensioned prims with provenance, replacing the guide-purpose shells this run derives from the measured envelope.
- **G1-20, physics overlay (Michal with Swapnil).** Author the UsdPhysics overlay with knob-selected approximations per component class and the cited mass distribution, validated by the Usd:Physics rules. The collider level of detail this run selected is the starting point.
- **G1-17 and G1-06, the level-of-detail sweep (Sarthak and Seema).** Build the render harness at 1024 by 1024 and 64 samples, and run the noise-floor pilot on it before the sweep: the sweep may not start until the pilot publishes the instrument's own resolution. The metrics pipeline's peak-memory column is gated on per-child attribution, for the reason section 11 gives.
- **Contract v1 freeze** in `interface/scene_contract_v1.yaml` after this review round closes.

## Week Four Work Plan

Week 4 runs Monday August 17 to Sunday August 23. G1-03 is due Friday August 21 and the cross-group label review is at the all-hands on Saturday August 22.

- **Labels v1 land (Chenchen).** Finalize the class list and the zone set, update `coordinate_frames.md` with Michal, and present at the all-hands with the Group 2 and Group 3 reviewers, recording both sign-offs. The label freeze clock starts September 4.
- **Sunshield separation and the missing subtrees (Swapnil).** Separate the five sunshield layers into independent labeled meshes, which is also the repair for the two coincident duplicate membranes this run found, and assemble the bus, ISIM, antenna and star tracker subtrees under taxonomy names.
- **Materials iterate (Michal).** MLI foil and truss composite, binding tests on the extracted meshes, and lighting iterated against the exposure histograms rather than by eye.
- **Render validation online (Sarthak).** Land render-validate as a headless preset set under Slurm with complete sidecars, wired to the report stage. From then on it is the release instrument for every publish.
- **Label coverage in the validator (Seema).** Add the check that every prim carries exactly one class, and assemble the fidelity-versus-compute curve from the week 3 sweep.
- **Zero-gravity smoke on the authored overlay (Michal).** Run it against the week 3 physics layer and archive `physics_report.json`, which this run's tier 1 and tier 2 results are the baseline for.

## Glossary Of Terms

Terms are grouped by where they appear rather than alphabetically, so a reader can find them from context.

**Scene structure.**

- **OpenUSD:** the scene file format and composition engine used throughout. Think of it as a schema plus a merge engine for hierarchical data.
- **Prim:** one node in a scene. A record with a path, a type, and typed attributes.
- **Mesh root:** the top transformable prim that owns a piece of geometry in the delivered tree. Example: `.../James_Webb_Space_Telescope_mirror1` for one mirror segment's meshes.
- **Layer and overlay:** a file of sparse statements applied on top of another file. The base stays unmodified; the composed result is what tools see.
- **Sublayer:** the mechanism that stacks one layer over another.
- **Attribute and primvar:** a typed value on a prim. A primvar is an attribute that varies across a surface, for example one value per vertex.
- **Texture coordinates, also called UVs or the st primvar:** two numbers per vertex saying which part of an image lands on that point of the surface.
- **metersPerUnit and up axis:** scene metadata stating the physical size of one coordinate unit and which axis points up. This scene is Z-up with one unit declared as one meter.
- **purpose = guide:** an attribute marking a prim as existing for tooling and validation only, never drawn in a render.
- **Maya:** Autodesk's 3D authoring application. The JWST archive is a Maya binary (`.mb`) production scene; it is where the original texture files and shading-network roles still live.

**Appearance.**

- **Material:** the recipe that turns a surface plus its images into the color a camera records.
- **Texture map:** an image consumed by a material. A map is not a picture of the object; it is a lookup table indexed by texture coordinates.
- **Albedo, also called diffuse color:** the base color of a surface independent of lighting. It is one of three appearance properties this scene now drives, beside roughness and specular.
- **Roughness and metallic:** the two properties that control how a surface reflects light directionally. Roughness is now driven on every applied material, converted from the recorded Maya eccentricity through a matched microfacet lobe and the renderer's own measured response.
- **Normal map:** an image encoding fine surface orientation, used to make a flat surface appear textured without adding geometry.
- **Bump map:** an older form of the same idea, a grayscale image read as height so the renderer perturbs the surface normal from its gradient. Six of the twelve recovered source images were bump maps.
- **Reflection map:** an image supplying what a shiny surface reflects, standing in for actually tracing rays into the surroundings. Five of the twelve recovered images were reflection maps, and binding one to color paints the reflected scene onto the surface as if it were pigment.
- **MDL, Material Definition Language:** the physically based material system that replaces the current color-only setup in weeks 3 to 6.
- **Kapton:** a polyimide film, gold or amber in appearance, used as spacecraft thermal insulation. On JWST it is the sunshield membrane material, and its highly specular, wrinkled surface is a principal source of the glare the benchmark studies.
- **MLI, multi-layer insulation:** the stacked reflective blanketing wrapped around spacecraft structures. Several of the recovered maps cover MLI surfaces.
- **Maya IFF / Radiance HDR:** source image containers from the Maya archive. Readable by Maya and by OpenImageIO; not usable directly as Omniverse material textures until converted to PNG or OpenEXR.

**Geometry and structure.**

- **Mesh:** a surface made of triangles or quadrilaterals.
- **Truss:** an open lattice of thin struts. On JWST it holds the optics away from the spacecraft body, and thin high-contrast structure is a known failure case for inspection perception.
- **Convex hull:** the smallest convex outline containing a set of points.
- **Bounding envelope:** half the diagonal of the axis-aligned box enclosing the target. Measured here as 17.0842 stage units.
- **Handedness:** whether a transform preserves or mirrors orientation. A left-handed transform flips the object and inverts surface normals, which corrupts lighting.

**Cameras and rendering.**

- **Azimuth and elevation:** the compass bearing and height angle from which a camera views the target. Together with distance they fully specify a viewpoint on an orbit.
- **Rasterization:** the fast approximate rendering used in games and in most simulator training loops.
- **Path tracing:** physically based rendering that follows many random light paths per pixel and converges to the correct image.
- **Samples per pixel:** the number of light paths traced per pixel. A Monte Carlo sample size, with the usual square-root error behavior.
- **Isaac Sim and Kit:** the simulator and the application framework it is built on. Both run headless under the job scheduler here.
- **Omniverse Asset Validator:** NVIDIA's Kit extension (`omni.asset_validator.core`) for checking OpenUSD stages. Primary structural validation path for this project.
- **Replicator:** the framework component that drives synchronized multi-channel capture and randomization.

**Measurement and labels.**

- **Annotator:** one output channel of a render, for example depth or semantic segmentation.
- **Semantic segmentation:** an integer per pixel naming the class of what is visible.
- **Instance segmentation:** an integer per pixel naming which specific object is visible.
- **Depth and normals:** per-pixel distance to the surface, and per-pixel surface orientation. Both are metric floating point here, not display images.
- **Subject occupancy:** the fraction of frame pixels belonging to the framed class. Used here as a reproducible camera-placement criterion and as a directly readable class prior.
- **SSIM, structural similarity:** an image comparison score, 1.0 for identical images, falling toward 0 as structure diverges.
- **Masked log-luminance error:** the image comparison this study decides on. It scores only the pixels inside the target mask, in the logarithm of luminance, so a frame that is mostly empty sky cannot flatter the result the way a peak-normalized score in decibels does.
- **Sidecar:** a small JSON file shipped beside an artifact recording the inputs, parameters, and measured values behind it. Every number in this report traces to one.

**Safety geometry.**

- **Keep-out zone:** the boundary an inspecting spacecraft must never cross.
- **Standoff:** the nominal working distance held during an inspection.
- **Abort boundary:** the distance at which an approach is abandoned.
- **Approach corridor:** the permitted volume for an approach run.

## Artifact Index

Every claim in this report resolves to a file. Paths are relative to `runs/20260812T162233Z_full_scientific/` unless noted.

- **Run summary, states, and all top-level counts:** `outputs/reports/results.json`.
- **Release gate and the authoritative state verdicts:** `outputs/reports/release_gate.json`.
- **Texture conversion, per-map hashes and pixel differences:** `materials/textures_model_a/conversion_manifest.csv`.
- **Material binding, rules and per-material outcome:** `outputs/reports/material_library.json`.
- **Material layer as authored:** `materials/textures_model_a/model_a_materials.usda`.
- **Component identity and the instance rules:** `outputs/reports/component_instances.json` and `interface/component_hierarchy.csv`.
- **Label matcher scoring and the review queue:** `outputs/reports/label_audit_metrics.csv` and `interface/taxonomy_review_queue.csv`.
- **Scale measurement, every landmark and the bootstrap:** `outputs/reports/scale_analysis.json`.
- **Safety zone derivation:** `docs/zone_knobs.yaml`, with the authored prims in `usd_files/semantics_model_a.usda`.
- **Render latency and the sample-count sweep:** `outputs/reports/render_baseline_sidecar.json` and `outputs/reports/persistent_render_sweep.json`.
- **Class visibility and camera placement:** `outputs/reports/class_visibility.json`.
- **Reproduction and interruption drills:** `outputs/reports/resume_drill.json`.
- **Acceptance criteria with per-row evidence:** `outputs/reports/acceptance_week1_2.csv`.
- **Material-layer ablation and the hero render, all frames and the metrics:** `assets/deck/paired_render/paired_render.sidecar.json`, relative to the phase root rather than the run.
- **Original role of each recovered image, read from the Maya scene:** `assets/deck/map_roles.json`, produced by `assets/deck/map_roles.py`, both relative to the phase root.
- **Every figure in this report:** each `docs/assets/v2/*.png` has a `.sidecar.json` beside it listing its sources and the numbers it displays.
- **Physics dynamics, every closed-form comparison and the collider ray bundle:** `outputs/reports/physics_dynamics.json`.
- **The document lint over this run's own reports:** `outputs/reports/document_lint.json`.
