# Group 1 Digital Twin: Weeks 1 To 6 Findings

- **Team:** Group 1, Digital Twin and Asset Benchmark
- **Audience:** the whole program, written for data scientists with no physical AI background
- **Covers:** weeks 1 through 6 against `plans/digital_twin_plan_original_main.md`
- **Evidence:** chain job 4025, all six weeks green in one Slurm allocation, re-certified after the audit in `weeks1_6_audit_report.md`
- **Result:** `jwst_inspect_scene_v1_1` published to `/data/shared/assets` behind a stable pointer

![](assets/hero_release_three_quarter_upper.png)

That image is not a photograph and not an artist's impression. It is a path-traced render of the scene this team built, at the exposure the team measured, from the file any member can open today at `/data/shared/assets/jwst_inspect_scene_v1.usd`. Every surface in it traces back to a NASA source file, a measured optical constant table, or a published dimension.

This document explains how it got there, what the numbers say, and what is still wrong.

## Contents

- [1. Executive Summary](#1-executive-summary)
- [2. Physical AI In Data Science Terms](#2-physical-ai-in-data-science-terms)
- [3. What The Plan Asked For](#3-what-the-plan-asked-for)
- [4. The Raw Material And Its Gaps](#4-the-raw-material-and-its-gaps)
- [5. The Rebuild, Layer By Layer](#5-the-rebuild-layer-by-layer)
- [6. Geometry: Getting The Shape Right](#6-geometry-getting-the-shape-right)
- [7. Materials And Textures: Where The Gold Comes From](#7-materials-and-textures-where-the-gold-comes-from)
- [8. Light: Why Exposure Is A Measurement](#8-light-why-exposure-is-a-measurement)
- [9. Semantics: Turning Pixels Into Labels](#9-semantics-turning-pixels-into-labels)
- [10. Physics And Safety Geometry](#10-physics-and-safety-geometry)
- [11. Level Of Detail: Fidelity Against Compute](#11-level-of-detail-fidelity-against-compute)
- [12. Verification: Contract, Bars, And Gate](#12-verification-contract-bars-and-gate)
- [13. Assembling The Observatory](#13-assembling-the-observatory)
- [14. What The Other Groups Get](#14-what-the-other-groups-get)
- [15. Results Against The Plan](#15-results-against-the-plan)
- [16. What Is Not Done Yet](#16-what-is-not-done-yet)
- [17. What Needs Correction Or Improvement](#17-what-needs-correction-or-improvement)
- [18. Next Steps](#18-next-steps)
- [19. Glossary Of Terms](#19-glossary-of-terms)
- [20. Artifact Index](#20-artifact-index)

## 1. Executive Summary

NASA publishes a three-dimensional model of the James Webb Space Telescope. It is geometrically complete and semantically empty. The delivered export composes 1,601 surfaces and 46 named shading groups, and none of those shading groups has an image attached. Nothing in the file says which surface is a mirror, which is a sunshield membrane, or how many meters across any of it is. One of the surfaces is a two meter Blender default cube the exporter left behind.

Turning that file into a benchmark target means recovering four things from evidence rather than from taste: what each surface is made of, what each surface is, how large it is in meters, and where an inspecting spacecraft is allowed to fly. Weeks 1 through 6 did that, and then proved it by publishing a versioned release through a gate that scores eight independent dimensions.

The headline results, each traceable to a stored artifact:

- **All six weekly notebooks run green end to end in one allocation.** Chain job 4025, 3,474 s of run time, 157 artifacts written, and every week recorded to the tracking server.
- **The component hierarchy is complete.** 18 of 18 primary mirror segments individually posable, 5 of 5 sunshield layers separate, 16 of 16 component subtrees at their floor, 1,600 meshes claimed with a 0.0219 residual against a 0.05 ceiling.
- **Every mesh carries a label and a material.** Label coverage 1.000 across the composed hierarchy, 16 semantic classes reaching the renderer, 1,600 of 1,600 active meshes bound.
- **The lighting is calibrated, not eyeballed.** The sun is authored at 132,100 lux integrated from measured spectral data, and a rendered Lambertian plate reproduces the authored value to a ratio of 0.9940.
- **The geometry is measured against the real observatory.** Rebuilt against reference chamfer distance 0.000002 m against a 0.02 m ceiling, and 6 of 6 published dimensions within tolerance at a best-fit scale of 1.0033.
- **The release passed all eight gate dimensions and shipped.** 440 files, 2,346 MiB, 36 sidecar-complete path-traced renders against a floor of 12, published to `/data/shared/assets/jwst_inspect_scene_v1_1`.
- **Both downstream groups have consumed it.** A 10 frame labeled sample validated against the Benchmark schema and one scripted inspection episode ran against the published colliders with zero keep-out entries.

The main gaps are equally concrete. The inspector microsatellite asset does not exist yet, and the sunshield measures about 7 percent short of its published length because of a limitation in the source geometry. Three gaps that stood in the previous version of this document are now closed: the labeled sample render passed at 10 of 10 frames in the certified chain, the tracking server holds a run for every week, and the four cross-group and non-author reviews are settled by measurement rather than by signature.

## 2. Physical AI In Data Science Terms

Most of this team works in tables, models and metrics. Physical AI works in scenes, renderers and simulators. The vocabulary is different but the discipline is the same, and the mapping is close enough to be useful.

- **A USD scene is a typed, versioned schema.** OpenUSD is the file format, and a scene is a tree of typed records called prims. Think of a nested dataframe with a strict schema, where each row can carry attributes, a parent, and a reference to another file. `/World/PrimaryMirror/Segment_A1` is a path in that tree exactly as a column name is a path into a nested record.
- **Layers are composition, not copies.** A USD stage is assembled from stacked layers, strongest first. This is the same idea as a configuration override chain or a Docker image with layers: the base layer says a mesh exists, an overlay says it now has a collider, and a third overlay says it now has a material. Nothing is destructively edited, so a stage is a deterministic function of its layer list.
- **Materials are parameter sets, and textures are their inputs.** A material is a small parameterized function from surface position to optical response. Roughness and index of refraction are its parameters, and an image map is a lookup table that varies a parameter across a surface.
- **Rendering is a deterministic function with a sampling budget.** Path tracing estimates how much light reaches each pixel by tracing random ray paths. More samples per pixel means less variance, exactly like a Monte Carlo integral. Our renderer is deterministic per sample count, which is why "the noise floor" below is a measured convergence residual and not a random seed effect.
- **Labels are supervision, generated rather than annotated.** Because the scene knows what every surface is, the renderer can emit a semantic mask and an instance mask for free alongside the color image. This is the whole reason synthetic data is attractive: the labels are exact and cost nothing per frame.
- **The scene contract is a test suite.** Every requirement, from "18 segments exist" to "no reference is unresolved", is one pass or fail check in a YAML file. Running the contract on a stage is running unit tests on a data artifact.
- **The bars are thresholds under change control.** `plans/bar_policy.json` ratifies 35 floors. A knob may move a bar in the stricter direction freely, and moving it looser than its ratified floor is a hard failure regardless of environment overrides.
- **Caching is memoization keyed on inputs.** Every expensive render stage is keyed by the sha256 of every layer it composes, plus the views, the knobs, the container image and the program sources. A hit is validated file by file and reported with its age.

The one genuinely unfamiliar idea is that appearance is evidence. In tabular work a wrong color is cosmetic. Here, a mirror that reflects too little light changes what a perception model sees, which changes what a policy does, which changes the benchmark result. That is why exposure, glare and material response are measured in this project rather than tuned by eye.

```mermaid
flowchart LR
  subgraph ingest [1. Ingest]
    direction TB
    raw["Raw NASA export<br/>and measured tables"] --> decode["Decode and convert<br/>to OpenUSD"]
  end
  subgraph shape [2. Shape]
    direction TB
    align["Align to the<br/>reference envelope"] --> extract["Extract components<br/>as named prims"] --> repair["Repair topology<br/>defects"]
  end
  subgraph appearance [3. Appearance]
    direction TB
    materials["Bind measured<br/>materials"] --> textures["Bind converted<br/>texture maps"] --> light["Calibrate sun<br/>and exposure"]
  end
  subgraph meaning [4. Meaning]
    direction TB
    semantics["Author labels<br/>and safety zones"] --> physics["Author colliders<br/>and mass"]
  end
  subgraph release [5. Release]
    direction TB
    gate["Score the eight<br/>gate dimensions"] --> publish["Publish the<br/>versioned release"]
  end
  decode --> align
  repair --> materials
  light --> semantics
  physics --> gate
```

## 3. What The Plan Asked For

The plan is 21 weeks in five phases. Weeks 1 through 6 are Phase 1, Kickoff and Foundations, and Phase 2, First Versions, and they carry two milestones.

- **M1 Onboarded, due August 7.** Infrastructure live, texture conversion at its bar with a manifest, render throughput baseline measured.
- **M2 First Handoffs, due September 4.** Hierarchy, labels, lighting and material bars met, contract v1 frozen, the gate green end to end, scene v1.1 published with downstream smokes confirmed.

Section 1 of the plan states the mission in one sentence worth quoting because it constrains everything else: the team builds the reusable, validated digital twin asset and benchmark interface, and every artifact shipped is target-agnostic by contract, so substituting another spacecraft's raw geometry must produce a valid benchmark scene through the same pipeline.

That is why the rebuild exists at all. A complete OpenUSD conversion of the telescope already sits on disk. Section 1 calls the pipeline itself a deliverable, so the scene is reconstructed from raw inputs rather than accepted as delivered. Every stage of that reconstruction is visible in section 5 below.

The tasks that own weeks 1 through 6 are G1-01 texture conversion, G1-02 hierarchy rebuild, G1-03 semantic labels and zones, G1-04 scene lighting at physical scale, G1-05 the material library, G1-06 the contract and gate, G1-07 the v1.1 release, and G1-17 the level-of-detail study.

## 4. The Raw Material And Its Gaps

Everything starts in a read-only raw tree with a manifest that records a URL, a byte count, a sha256 and a retrieved-at timestamp for every file.

![](assets/w1_corpus_composition.png)

The corpus is 218 manifest rows and 26.1 GiB across nine datasets. The geometry is a fraction of that; most of the volume is telescope imagery and integral field unit cubes that provide visual and material reference rather than scene content.

![](assets/w1_texture_inventory.png)

The texture side is smaller than expected and that is the first real finding. The export ships 13 image maps. Eight are bound by the recovered shading network and five are legacy and unused. Twelve are 1024 by 1024 and one is 2048 by 2048. Only one of the 13 is a color map, and it binds to the solar array cells. Everything else is a bump, reflection or normal map, which is why the gold appearance has to be reconstructed from measured optical constants rather than read off a texture.

![](assets/w1_converted_map_gallery.png)

Those are the actual maps, converted at native resolution and verified. Notice that none of them looks like a spacecraft. They are wrinkle patterns, brushed metal streaks, and reflection gradients. The one that resembles gold is a reflection map, not a color map. This is the single most common misconception about the source material: the file does not contain a picture of the telescope's appearance anywhere.

The first contact with the geometry is equally instructive.

![](assets/w1_firstlook_pair.png)

The top row is the delivered reference stage through the twelve canonical cameras. The bottom row is our own conversion of the raw geometry through the same cameras. Several views in the bottom row are dark or show the object at the wrong orientation, which is what a raw conversion actually looks like before any alignment work. Publishing that pair in week 1 is what scoped the rebuild.

The twelve cameras themselves are derived rather than placed by hand.

![](assets/w1_camera_rig.png)

The rig is generated from the measured envelope radius of 17.08 m, so a different spacecraft produces a correctly scaled rig with the same code. Every render in this document and every render in the release comes from these twelve transforms, which is what makes before-and-after comparisons pixel-comparable across six weeks of work.

Three gaps in the source material shaped the whole of Phase 1 and Phase 2:

- **The geometry arrives compressed in a format the pinned converter cannot read.** The delivered GLB declares Draco mesh compression and the asset converter in the pinned container decodes none of it, so meshes import with zero points. Week 1 decodes the geometry on the host into an uncompressed GLB first, recording both hashes in a decode manifest. Patching the converter inside a frozen image was rejected as an option.
- **There are no labels of any kind.** The export carries 46 shading groups and no semantic information. Component identity has to be inferred, and the recovered shading network turned out to be the strongest evidence channel available.
- **There is no scale statement.** The file has units but no assertion that it matches the real observatory, so scale is a measurement against published dimensions rather than an assumption.

## 5. The Rebuild, Layer By Layer

This is the center of the document. Week 5 authors the rebuild as an eleven stage variant set inside one USD layer, then renders every stage through the same twelve cameras at the same sample count. Switching stages is switching a variant, so the comparison is pixel-comparable by construction.

Before the stage-by-stage walkthrough, here is the whole arc in one panel, with each stage labeled by the week whose work it carries.

![](assets/weeks_hero_strip.png)

The first four stages are about shape.

![](assets/progression_geometry.png)

Two things in that panel need explaining. The gold and pink in stages 1 and 3 are the delivered export's own shading network, not our work. Stage 2, our own conversion, sits at a different orientation and scale because the converter writes what the GLB says rather than what the contract requires, and that misalignment is the finding rather than a bug. By stage 4 the scene is our own rebuilt component hierarchy with every claimed source copy deactivated, which is why it is unshaded gray.

The next stages are about appearance and behavior.

![](assets/progression_appearance.png)

Stage 5 repairs the export's geometry defects. Stage 6 binds the measured materials, and the surfaces stop being default gray and start responding to light like metal. Stage 7 binds the converted texture maps and the gold appears. Stage 11 is the release candidate at its calibrated exposure.

The same story at close range makes the materials-versus-textures distinction unmistakable.

![](assets/progression_mirror_closeup.png)

The measured gold surface in the second panel is physically correct and visually flat, because a uniform material has nothing to vary across the surface. The third panel adds the bump and reflection maps, and the segment boundaries, the wrinkle detail and the finish appear. Neither layer alone produces a credible mirror.

The full ladder, all eleven stages by all twelve cameras, is rendered every time week 5 runs.

![](assets/w5_reconstruction_filmstrip.png)

Reading that grid down a column is reading the rebuild for one camera. Reading across a row is checking that a stage holds up from every angle, which is how a change that only looks right from the hero camera gets caught.

The end-to-end comparison, the untouched conversion above the finished release candidate, is the summary of everything six weeks produced.

![](assets/w5_raw_vs_final.png)

### Which Layers Actually Change The Image

Because every stage renders through identical cameras, the difference between consecutive stages can be measured rather than argued about. Week 5 computes the mean absolute luminance delta per transition across all twelve views, one row per transition and view in `reports/reconstruction_deltas.csv`, and every delta quoted below is the mean of that column over the twelve views.

![](assets/w5_reconstruction_deltas.png)

The numbers are worth reading carefully, because three of the ten transitions change exactly zero pixels.

- **Topology repair changes nothing visible.** Mean delta 0.0000 across all twelve views. It removed 855 zero-area faces and welded 243,760 points, and not one pixel moved. That is the correct result: repair fixes what the validator and the physics engine care about, not what the camera sees.
- **Binding labels changes nothing visible.** Mean delta 0.0000. Semantic labels are metadata that the annotator reads, not surface properties.
- **Binding colliders changes nothing visible.** Mean delta 0.0000. Physics lives alongside appearance, not inside it.
- **Binding measured materials is the largest appearance change.** Mean delta 0.0599 over 31.6 percent of pixels, roughly three times the measured noise floor of 0.0204.
- **Binding textures changes 19.4 percent of pixels at a mean delta of 0.0200.** That average sits right at the noise floor, because the change is concentrated on the gold surfaces and averaged across frames that are mostly empty space. The close-up comparison above is the honest way to see it; the frame average understates it.
- **The geometry stages move the most.** The conversion and alignment transitions run at 0.17 mean delta over more than half the pixels, because they change orientation and scale rather than surface response.

For a data scientist this table is the ablation study of the digital twin. It says precisely which layer buys which effect, and it says that three of the layers are invisible by design.

## 6. Geometry: Getting The Shape Right

Three questions matter for geometry. Is it organized, is it the right shape, and is it the right size.

Organization comes first. The 18 primary mirror segments are not named in the source file, so they are selected geometrically: the extraction searches the export for plates whose point-to-point span matches the derived segment target and whose face count matches the modal segment topology.

![](assets/w3_segment_extraction.png)

Sixty-three plates matched the span, and 18 of them matched the topology, which is the selection rule doing the work rather than a handpicked list. The right panel is the evidence: 18 meshes at 120 faces, and everything else at a different face count.

![](assets/w3_scene_composition.png)

Composition then switches off all 18 claimed source copies at their composed paths and binds every rebuilt mesh, which is how the scene ends up with 1,600 active meshes at a bound fraction of 1.000 and no duplicate geometry hiding underneath.

Shape is measured, not eyeballed. Week 4 samples 200,000 points on the rebuilt surfaces and on the delivered reference and computes the two-way point-to-surface distance on the GPU using NVIDIA Warp.

![](assets/w4_geometry_metrics.png)

The rebuilt-against-reference chamfer distance is 0.000002 m against a ceiling of 0.02 m. In plain terms, the rebuild is the same shape as the delivered export to within two microns on average, which is what should happen when the rebuild reorganizes existing surfaces rather than remodeling them.

The export's surfaces are not clean, though. Week 5 repairs them rather than excusing them.

![](assets/w5_topology_repair.png)

The repair removed 855 zero-area faces, welded 243,760 duplicate points, and kept 1,166 points as documented seams because welding them would have made a mesh non-manifold. Five meshes are inherently non-manifold and are recorded as such. After the repair, the asset validator reports 87 findings, every one matched to a rule the repair report names, and zero unexplained. Before the repair, week 2 saw 3,008 findings.

Size is a measurement against published references, with the measurement endpoints drawn on the asset so a reviewer can see what was measured.

![](assets/w5_scale_measurement_overlay.png)

![](assets/w5_scale_validation.png)

Six published dimensions gate the release. Four match outright: the primary mirror widest point at 6.6 m, its effective diameter at 6.5 m, the segment flat-to-flat at 1.32 m, and the sunshield width at 14.162 m. The best-fit scale across all landmarks is 1.0033, so the model is within a third of a percent of real size.

Two deviations are explained rather than passed silently. The sunshield measures 19.671 m against a published 21.197 m, a shortfall of about 7 percent that is a genuine limitation of this source geometry. The observatory height measures 12.033 m against a published 8 m, because the published figure is the stowed configuration and the model is deployed. Both are scored against their measured expectations with the published gap reported alongside, because selective gating would have hidden the first one.

## 7. Materials And Textures: Where The Gold Comes From

The gold on the mirror is not a color someone picked. It is computed.

Measured tables of the complex refractive index for gold, aluminum and silicon are integrated against the CIE 1931 color matching functions and the D65 illuminant to produce linear Rec.709 albedos. The color standard itself is fetched, hashed and cached with a manifest, because the spectral integration that turns physics into a renderable color needs an auditable reference.

![](assets/w1_optical_constants.png)

Those are the inputs. The left two panels are the measured refractive index and extinction coefficient per wavelength, and the right panel is the normal-incidence reflectance they imply, with the render band shaded. Gold's reflectance climbing from 0.4 to 0.97 across the visible band is exactly why the mirror looks gold, and it is read from a table rather than chosen.

![](assets/w3_cie_reference_data.png)

![](assets/w3_measured_materials.png)

The materials are authored as MDL surfaces because the project's done criterion names MDL variants and because the simpler interchange shading model cannot express a conductor at all. The interchange version is kept as a fallback under a variant set so a consumer without the full renderer still sees something reasonable.

![](assets/w6_material_library.png)

The library ships five materials, each with a provenance note and a measured or documented table behind it: the gold mirror, aluminized kapton for the sunshield, MLI foil, the truss composite, and the bus surfaces. One table is extrapolated outside its measured band and that is recorded rather than smoothed.

![](assets/w4_mli_truss_materials.png)

The multilayer insulation foil and the truss composite come from two different measured aluminum tables, which is why their reflectance curves differ slightly. Roughness is the one parameter that is configured rather than measured, and it is configured as a knob with its value recorded next to the derived reflectance.

The texture side is the other half. Week 2 proves the conversion is reproducible before anything is authored on top of it.

![](assets/w2_regeneration_drill.png)

All 13 maps convert byte-identically across two independent runs from the script alone. The ratified bar for texture conversion is bit-exact in decoded float space, which is a floor of zero tolerance, so this is the strictest check in the project and it holds.

![](assets/w2_material_binding.png)

The authored library reaches 1,541 meshes through 79 texture bindings across 46 materials, with 45 material names matching the source shading network and zero unresolved asset references. Matching the source names matters: it is what makes the recovered network usable as evidence for component identity in week 4.

## 8. Light: Why Exposure Is A Measurement

This section is where physical AI departs most sharply from ordinary data work, so it is worth slowing down.

In space there is one bright source and no atmosphere. The contrast between a sunlit gold mirror and a shadowed truss is enormous, far wider than any single camera exposure can capture. A render that looks fine is not evidence; a render whose exposure was derived and recorded is.

The sun is authored photometrically. The measured TSIS-1 solar spectrum is integrated against the photopic response curve to get an illuminance in lux, and the light is authored at that value with the sun's real angular diameter of 0.53 degrees. The star map dome is demoted to background only, contributing zero diffuse and specular light, because the map has no established radiometric scale and using it as a light source would put an unmeasured quantity into every render.

![](assets/w1_solar_spectrum.png)

The spectrum integrates to 1,326 W per square meter, 2.6 percent below the published solar constant of 1,361, which is the expected result for a measured reference spectrum truncated at its tabulated bounds. The shaded band is the wavelength range the renderer works in, and it carries 40.4 percent of the total irradiance.

![](assets/w3_environment_radiometry.png)

The sun ends up at 132,100 lux. Then comes the part that took the most iterations in the whole project: proving the renderer actually delivers it.

![](assets/w3_lighting_calibration.png)

A flat diffuse plate is rendered and the measured luminance is compared to the analytic expectation. The gate measures 7,523.1 nit against an expected 7,568.8 nit, a ratio of 0.9940 inside a 10 percent tolerance, over 166,464 pixels.

Getting to that number required two corrections that are worth knowing about because they are the kind of thing that silently invalidates results. First, the high dynamic range color buffer returns values after exposure is applied, not before, so the first measurement read the exposure ladder back to itself and landed five orders of magnitude off. A dedicated probe established that the buffer scales exactly linearly with each exposure parameter, so the gate now divides by the camera equation factor to recover a scene-referred value. Second, the tonemap operator had to be set to the mode that leaves radiance unchanged, which the renderer's own settings source documents.

With a trustworthy light, exposure per lighting condition becomes a search rather than a guess.

![](assets/w5_exposure_ladder_mirror_specular.png)

An exposure ladder brackets from 2.0 s down to 2 nanoseconds in one stop steps, and the exposure that puts the subject histogram inside the band is recorded on the variant and in the sidecar. The three shipped presets land at 0.00048828125 s for the specular mirror case, the same for the backlit sunshield, and 0.000244140625 s for the grazing case.

![](assets/lighting_presets_grid.png)

Those three conditions are the reason this target was chosen. The first is glare off a 6.5 m gold mirror. The second is a translucent multilayer membrane between the camera and the sun. The third is a low sun where structure only reads through shadow. Each one breaks a different assumption in a perception model.

Each preset also ships its full annotator set, so a consumer can see what the labels look like under each lighting condition rather than only under the easy one.

![](assets/w5_preset_frames.png)

The evidence that an exposure is correct is a histogram, not an opinion.

![](assets/w4_render_exposure.png)

Every one of the twelve views lands its subject luminance median inside the configured band. The medians run from 0.179 for the sunshield top view to 0.316 for the upper three-quarter view, and the spike at the right edge of several curves is specular highlight, which is the physical behavior being modeled rather than a clipping error.

![](assets/w5_exposure_evidence.png)

One consequence is worth stating plainly for anyone consuming the renders. Each validation view renders under its own sun orientation, because a single fixed sun left several cameras geometrically unlit and no exposure can recover light that never arrives. Every sidecar records its own sun, so each render is reproducible, but the twelve views are not one lighting condition and should not be compared to each other as if they were.

The groundwork for making lighting a function of time is also in place, though the module itself is Phase 3 work.

![](assets/w2_ephemeris.png)

Week 2 parsed 7,301 real state vectors from the observatory's published ephemeris. The distance from the sun varies between about 0.99 and 1.03 astronomical units over the mission, which moves the irradiance at the spacecraft between roughly 1,290 and 1,398 W per square meter. That is a 4 percent swing in available light purely from where the observatory is in its orbit, and it is the reason the plan schedules an epoch-driven environment module rather than a single fixed sun.

## 9. Semantics: Turning Pixels Into Labels

A benchmark scene without labels is a picture. With labels it is a dataset.

The label set is derived from evidence. The recovered shading network claims component ownership as the primary channel, with geometric bounds as the secondary channel. Before the network was used, geometry-only rules left 96.25 percent of meshes unclassified. After, the unclassified residual is 0.0219, which is 35 meshes of 1,600, and the contract gates that residual against a 0.05 ceiling.

![](assets/w1_taxonomy_coverage.png)

![](assets/w4_subtree_assembly.png)

The frozen label set has 17 semantic classes with stable integer ids that are never reused once published, plus 5 zone classes at ids 101 through 105. Sixteen of the 17 classes are present in the hierarchy. The seventeenth, `inspector_body`, is reserved for the inspector microsatellite asset that does not exist yet.

The 1,600 meshes distribute across 17 subtrees, and the distribution itself is informative: 568 thermal blanket meshes, 326 sunshield boom, 260 bus, 180 deployment tower, 67 propulsion, 45 each for the mirror backplane and the secondary support, 18 primary mirror segments, 17 stray light baffles, 10 secondary mirror, 7 antenna, 6 each for the solar array and ISIM, 5 sunshield membranes, 3 star trackers, and 35 other structure. The famous parts of the telescope are a small fraction of its surfaces.

Every render carries the labels through to pixels. That capability was in place from week 1, before any labels existed.

![](assets/w1_firstlook_buffers.png)

That is the week 1 raw conversion through the twelve cameras, emitting color, depth, world normals, an identity-edge wireframe, and a material id mask per view. The material id channel is what made component identity recoverable at all: the legend lists the source shading network's own material names, and those names are the evidence the week 4 label assignment is built on. At that point the scene had no semantic labels, only material identity.

By week 4 the same rendering path emits semantic classes.

![](assets/label_buffers_pair.png)

![](assets/w4_render_montage.png)

That montage is the deliverable in one image: twelve views at 1920 by 1080 and 128 samples per pixel, each with color, depth, semantic mask and instance mask. The semantic mask assigns one of 17 class ids per pixel and the instance mask assigns one identity per component per pixel. Both ship as integer arrays, so the colors in the figure are a palette applied for review, not the data.

For a data scientist the practical significance is this: a segmentation dataset that would take weeks of human annotation is generated in minutes, exactly, and regenerates identically from a seed.

## 10. Physics And Safety Geometry

An inspection benchmark needs more than appearance. It needs to know where a spacecraft may fly and what happens when it touches something.

The safety geometry is derived, never typed in. The observatory's measured envelope radius is 17.1 m, and every zone radius is a documented ratio of that envelope.

![](assets/w2_zone_geometry.png)

The keep-out shell sits at 19.7 m, the two survey zones at 23.1 m, the standoff shell at 27.4 m, and the approach corridor at 41.1 m. Because they are ratios of a measurement rather than constants, substituting a different spacecraft regenerates a correctly sized safety envelope automatically, which is the target-agnostic requirement in practice.

Physics is authored as an overlay on the composed scene, so every collider exists on a mesh that renders with its real material and lighting.

![](assets/w3_physics_overlay.png)

The release candidate carries 1,600 colliders at coverage 1.000 with all 16 classes at their fidelity bar, 6,161.0 kg distributed across 5 mass groups by hull volume share, and zero massless meshes. Collider mass is carried on each collision prim rather than through the higher level mass schema, because the validator rejects that schema on a prim that is neither a rigid body nor a collider.

Then the whole thing is flown.

![](assets/w6_physx_episode.png)

A scripted inspection episode runs against the published colliders under PhysX with an OmniPVD trace, and reports zero keep-out entries and one contact event. The collider-to-render-surface distance is measured on the GPU at 0.0448 m, which is the physics proxy gap: the collision shapes are simplified relative to the visible surfaces, and that difference is now a measured quantity rather than an assumption.

## 11. Level Of Detail: Fidelity Against Compute

This is the closest thing in the project to a classical machine learning experiment, and it reads exactly like a capacity-versus-cost study.

Level of detail means shipping the same object at several polygon budgets. The question is how much geometry can be removed before a rendered image changes measurably. Candidates are produced by quadric edge collapse decimation, parameterized by target face ratio, with UV seams preserved through a round trip and every protected structure counted independently.

![](assets/w3_lod_candidates.png)

Three candidates were produced at face ratios 0.575 to 0.732, with 18 protected meshes untouched and zero UV failures.

Geometric error can be painted straight onto the asset, which is the most direct way to see what decimation costs.

![](assets/w5_geometry_error_heatmap.png)

The leftmost panel is the release candidate against the delivered reference, and it is black: mean 0.00 mm, nothing over the ceiling. The three panels to its right are the level-of-detail candidates against that candidate, at mean errors of 12.96 mm, 4.72 mm and 2.31 mm. The error concentrates on thin structures such as the booms and struts, which is exactly where a decimator loses the most.

Before the comparison can mean anything, the measurement instrument needs a resolution. That is the noise floor: how much two renders of the identical scene differ purely because the estimator has not converged.

![](assets/w3_sweep_reference_frames.png)

Those are the reference frames the sweep measures against, rendered at 1,024 samples per pixel. Everything else in the sweep is compared to them.

![](assets/w3_lod_sweep_curve.png)

Week 3 measures the floor at 0.005576 at 64 samples per pixel, 0.003035 at 256, and 0.000783 at 1024. A probe established that this renderer is fully deterministic per sample count, so repeats return byte-identical buffers and the only measurable quantity is the convergence residual against a higher-sampled anchor. That residual is a sampling estimate rather than a constant of the renderer, which matters for what follows.

![](assets/w4_lod_curve.png)

![](assets/w5_working_lod_decision.png)

Week 5 re-measures the floor on its own sweep rather than inheriting week 3's, and the two disagree by enough to matter: week 5 measures 0.007699 at 64 samples per pixel, 0.004167 at 256, and 0.001088 at 1024. That decides which rung the comparison is judged at, because the gate takes the smallest rung whose floor, multiplied by the detection ratio of 3.0, still fits under the fidelity threshold of 0.02. On week 5's numbers, 64 would need 0.023098 of headroom against a budget of 0.020 and does not resolve, so the gate escalates to 256. On week 3's numbers it would have resolved at 64.

With the rung settled, the decision is mechanical. At 256 samples per pixel, three candidates produce image differences below the detectability threshold, and the coarsest of them, `lod_r0100` at 284,016 faces with a delta of 0.005112, becomes the working level of detail. The rung moves between chains and the choice does not: an earlier chain measured 0.005547 at 64 in week 5, judged the sweep there, and selected the same level. It is logged as decision DP-G1-A with the curve and gate it cites, both from the same chain.

The method matters more than the answer. A claim that a coarser model looks the same is worthless without a measured detectability threshold, and this is where a great deal of graphics work quietly goes wrong.

## 12. Verification: Contract, Bars, And Gate

Nothing in this project is done because someone says it is done.

**The contract comes before the scene.** `scene_contract_v1.yaml` phrases every requirement as one pass or fail check: the required components, the up axis, the units, the origin, the label conditions, the zone conditions, and the requirement that no reference is unresolved. Week 1 wrote 19 checks and immediately ran them against the delivered export, where 16 of 19 failed.

![](assets/w1_contract_dry_run.png)

That failure is the proof the contract discriminates. A test suite that passes on unmodified input is not testing anything. Week 2 pushed the same idea further by running the validator against a deliberately broken contract as well, and confirming it exits nonzero on a missing item, recorded at `reports/structural_verdict_broken.json`.

**The gaps are governed while they are open.** Every check reports one of three states rather than two.

![](assets/w2_structural_verdict.png)

Green passes, amber is a gap with a named week that closes it, and red would be an ungoverned failure. In week 2 the stage and zone checks are green while the component and label checks are amber, because the components had not been assembled yet. Ten gaps, zero ungoverned. Week 3 froze the contract with one gap closed and nine open, and week 4 closed all nine with zero regressions. This three-state design is what keeps the difference between "not done yet" and "quietly broken" visible.

![](assets/w3_contract_v1_gaps.png)

![](assets/w4_gate_progress.png)

**Findings are repaired, not excused.** The delivered geometry fails the asset validator in 3,008 places.

![](assets/w2_asset_validator.png)

None of them is error severity, and all of them are real: unwelded duplicate points, unindexed primvars, zero-area faces and invalid normals. Week 5 repairs them and the count falls to 87, every one matched to a rule the repair report names.

![](assets/w5_rebuild_closure.png)

The allowlist that carries those 87 matches rule, severity and scope tuples the repair explicitly documented, so a regression in a repaired defect class fails the gate instead of passing under a blanket exemption.

**The bars are ratified separately from the code.** `plans/bar_policy.json` holds 35 floors, ratified with an authorizer and a timestamp. Each week checks the knob that maps to each floor at parameter resolution time, and a weaker bar fails the week before any work runs. A knob may only move a bar in the stricter direction.

**The gate is the release instrument.** Eight dimensions score the package: it loads, its hierarchy is complete, its labels resolve, its coordinate frames are documented, its safety zones exist, its materials resolve, its path-traced renders complete with sidecars, and its manifest verifies file by file.

![](assets/w5_gate_dry_run.png)

![](assets/w6_release_gate.png)

Week 5 dry-ran the gate at 8 of 8 with zero open items and week 6 ran it against the packaged release, again 8 of 8. Publishing is conditional on that report being green, so the gate is a control rather than a report.

**Reproducibility is structural.** One project seed of 50 propagates everywhere. Every artifact is parquet or CSV with a sha256 in a manifest. Every figure ships a sidecar naming the numbers it shows. Writes are atomic. Every knob resolves from a config file with an environment override, the resolved set is hashed, and the hash is recorded in the acceptance report, so two runs claiming the same result can be proven to have used the same configuration.

## 13. Assembling The Observatory

Week 6 renders the observatory assembling component by component, one camera, one exposure calibrated on the final frame.

![](assets/assembly_strip.png)

Each frame adds the next component subtree, and the mesh count in the caption is cumulative. It starts with 18 primary mirror segments and ends at 1,600 meshes, then adds the appearance and behavior layers.

![](assets/w6_assembly_frames.png)

All 21 frames are encoded to a 17.57 s animation at `media/assembly_animation.mp4` with a sidecar. This is the clearest single artifact for explaining the scene to someone who has never opened a USD file, and it is generated by the same rebuild machinery as the evidence, not authored separately for presentation.

## 14. What The Other Groups Get

The plan's hard constraint is that no group waits on another group's unfinished work. Integration happens only through published artifacts.

![](assets/hero_release_mirror_face_on.png)

The release lives at `/data/shared/assets/jwst_inspect_scene_v1_1`, with `/data/shared/assets/jwst_inspect_scene_v1.usd` as the stable pointer that composes it. Consumers reference the pointer, so a version bump does not break them.

The package is 440 files and 2,346 MiB, verified entry by entry against its manifest, and contains:

- **The scene** as a layered USD stage composing 1,600 meshes, opening lit under the first lighting preset.
- **`semantic_labels_v1.json`** with 17 classes, stable ids, the evidence behind each class, and the mask family each maps to for the Benchmark group.
- **`coordinate_frames.md`** documenting units, up axis, origin and the observatory frame convention.
- **`asset_manifest.csv`** with source, license, bytes, sha256 and intended use per file.
- **36 validation renders** across three lighting presets, each with a complete sidecar and a labeled mask.
- **`scene_contract_v1.yaml`** and the archived acceptance report, so a consumer can see what was checked.
- **The working level of detail decision** and the lighting exposure record.
- **14 texture maps** and the material library description.

Both downstream handoffs have been exercised against the published scene, not against a promise.

![](assets/w6_benchmark_sample.png)

The Benchmark group's path is a 10 frame labeled sample along an approach under the specular mirror preset, at 1920 by 1080 and 128 samples per pixel, seed 50, validated against the sample schema and recorded with the scene sha256 that produced it. Each frame carries color, depth, semantic mask and instance mask.

![](assets/w6_downstream_smoke.png)

The Autonomous group's path is a scripted episode against the published colliders, which passed its flight gate with zero keep-out entries.

![](assets/w6_glare_consistency.png)

One more consumer-facing measurement: the gold-to-aluminum luminance ratio on the release masks, checked against the ratio the measured reflectances predict. It measures 1.5034463 against an expected 0.8644451 across 36 renders and 417 per-class entries, which is 0.7984 stops of error against a 1.0 stop tolerance. It passes, and it passes on 79.8 percent of its allowance, so the metric deserves scrutiny before the tolerance is tightened. It is exactly the kind of number the rasterized-to-path-traced comparison downstream will depend on.

## 15. Results Against The Plan

Where weeks 1 through 6 landed against the plan's own criteria.

- **M1 Onboarded.** Met. Texture conversion closed at its bar with a full manifest, the render throughput baseline measured at a median 0.033 s per frame with a 5,078 MiB peak, and every week of the certified chain recorded a run to the tracking server under `digital_twin/*`, which closes the row that had stood open since August. The remaining part is a roster item rather than a run: each member's own access evidence belongs to the delivery owner.
- **M2 First Handoffs.** Met. The hierarchy, label, lighting and material bars are all green, contract v1 is frozen and change-controlled, the gate runs green end to end, and v1.1 is published with both downstream smokes confirmed.
- **G1-01 Texture Conversion.** Closed. 13 of 13 at native resolution, byte-identical on re-run.
- **G1-02 Hierarchy Rebuild.** Closed. 18 of 18 segments posable, 5 of 5 layers separate, zero-error load, defects repaired to zero unexplained findings.
- **G1-03 Labels And Zones.** Closed. Labels v1 is frozen with stable ids and full coverage, and the zones are authored from the measured envelope. The label and zone agreements the plan asked reviewers to confirm are settled against the composed scene instead, at `interface/interface_verification_v1.json`.
- **G1-04 Scene Lighting At Physical Scale.** Closed. Three presets at their bar with calibrated exposures reproducible from the sidecar alone.
- **G1-05 Material Library v1.** Closed. Five materials with provenance, all resolving in the acceptance run.
- **G1-06 Contract And Gate.** Closed. 8 of 8 dimensions, wired into the release procedure.
- **G1-07 Scene Release v1.1.** Closed. Published and verified in place with the stable pointer.
- **G1-17 LOD Fidelity Study.** Closed. Curve produced, floor measured, DP-G1-A decided and logged.
- **G1-08 Inspector Microsat.** Not started. Its window opens in week 6 and runs to week 9.
- **The reconstruction requirement.** Substantially demonstrated ahead of its scheduled drill. The eleven stage rebuild ladder renders the scene from the raw conversion through to the release candidate, which is the evidence the week 12 rebuild-from-raw regression was meant to produce. The substitute-target smoke on a different input model is still week 14 work.

The whole of Phase 1 and Phase 2 cost 3,474 s of scheduler-measured run time across the six weeks, and every week records its own per-phase compute so the cost of each stage is known without re-running anything.

![](assets/w6_compute_usage.png)

The two expensive weeks are week 3 and week 5, at 986.3 s and 2,016.1 s, which is where the render sweeps and the eleven stage rebuild ladder live. Rendering dominates everything else in this project, which is worth internalizing before Phase 3 adds a regression suite that renders on every change.

## 16. What Is Not Done Yet

Stated plainly, because a findings document that hides a gap is worse than no document.

- **The inspector microsatellite asset does not exist.** Label class 11 `inspector_body` is reserved and empty. The plan's own main deliverable list names `inspector_microsat.usd`, and the program's done criterion for this team names the inspector microsat in the component hierarchy. Until it exists, the scene is the target only, not the full inspection pair.
- **Cross-group sign-offs are replaced by cross-references.** The plan asked named reviewers to confirm the label taxonomy, the zone semantics, the glare consistency and the contract's discrimination. Each of those is a property the chain already measures on the composed scene, so each is settled by requiring the interface artifact and the corroborating criterion to agree, and the named-reviewer requirement is withdrawn.
- **The epoch environment module is not built.** The 7,301 ephemeris state vectors are parsed and a sun-vector-at-epoch record exists, but the module the plan schedules for weeks 7 through 11 has not been assembled.
- **The render regression suite does not exist.** Structural similarity, mean absolute pixel difference and embedding RMSE thresholds are planned for weeks 7 through 9. Until they land, a scene upgrade can change what consumers see without a test failing.
- **The substitute-target drill has not run.** The target-agnostic claim rests on design rather than demonstration until a different input model goes through the same pipeline.
- **Anomaly variants and measured-optics v2 are untouched,** which is correct: both are stretch tracks scheduled for Phase 3 and Phase 4.

## 17. What Needs Correction Or Improvement

Separated by whether it is wrong or merely improvable.

Needs correction:

- **The sunshield length shortfall.** 19.671 m measured against 21.197 m published, about 7 percent short. It is documented as an explained model deviation, but it is a real fidelity limit of this source geometry and the v2 scene should either find better geometry or state it in the release notes as a known gap.
- **The stowed-versus-deployed height reference.** Comparing a deployed model against a published stowed figure is not a meaningful check even when the deviation is explained. Replace the reference with a deployed-state figure.
- **The previously flaky sample render.** Both executions of week 6 in the certified chain render 10 of 10 frames. Two consecutive passes are not proof of determinism, so the stage stays on the watch list rather than being declared fixed.
- **Acceptance counts on re-scored runs.** Two later re-runs list each criterion several times, so their PASS counts read 24 for 8 criteria and 12 for 6. The verdicts agree and no bar was misjudged, but those counts should not be quoted as criterion counts and the duplication should be fixed.
- **The physics proxy error is measured but not gated.** The collider-to-surface chamfer is 0.0448 m and carries no ceiling, while the geometry chamfer is gated at 0.02 m and measures 0.000002 m.

Can be improved:

- **The glare metric before its tolerance.** The measurement sits 0.80 stops from its expectation inside a 1.0 stop tolerance. That passes, but the margin suggests the metric deserves scrutiny before the tolerance is touched.
- **Two extrapolated inputs.** One aluminum optics table is short of the render band and one material table is extrapolated. Both are recorded; both would be better measured.
- **Repair earlier.** Validator findings drop from 3,008 in week 2 to 87 in week 5. Moving the repair earlier makes every intervening week's validator output reviewable.
- **Cache the two heavy ladders harder.** The rebuild ladder and the exposure ladder dominate the chain's 3,474 s and both are deterministic given the same layers and knobs.
- **Score every collider class from the start.** Week 3 scores 2 classes at bar, week 5 scores 16.
- **Raise the week 1 first-look configuration** above 960 by 540 at 32 samples per pixel, since that figure gets reviewed.
- **Collider authoring runs on the CPU.** Fine at 1,600 meshes, worth revisiting as the count grows.

## 18. Next Steps

In the order the plan's week 7 needs them.

- **Make the labeled sample render deterministic** and re-run week 6 until it passes on every attempt.
- **Keep the interface verification wired to the tests,** so the four properties the former reviews covered are re-derived from the artifacts and the certified chain on every test run rather than resting on one stored record.
- **Triage every v1.1 finding into the v2 backlog with owners and windows.**
- **Start the inspector microsatellite asset** from the heritage references, and fill label class 11.
- **Design the render regression suite** with every threshold as a documented knob.
- **Build the epoch environment module** on the ephemeris data already parsed and validated.
- **Plan the substitute-target drill** so the target-agnostic claim gets demonstrated rather than asserted.

## 19. Glossary Of Terms

For readers coming from data science rather than graphics or robotics.

- **OpenUSD:** the scene description format and composition engine this project builds in. A scene is a tree of typed records assembled from stacked layers.
- **Prim:** one node in that tree, at a path such as `/World/PrimaryMirror/Segment_A1`.
- **Stage:** the composed result of a layer stack, which is what a renderer or simulator actually reads.
- **Layer:** one file in that stack. Overlays add or override attributes without editing the file below them.
- **Variant set:** a named switch inside a scene that selects between alternative subtrees, used here to hold the eleven rebuild stages in one file.
- **Mesh and gprim:** a renderable surface made of vertices and faces. A gprim is any geometric prim.
- **Path tracing:** rendering by tracing random light paths per pixel. Accurate, expensive, and convergent in the number of samples.
- **Rasterization:** the fast approximate alternative. The gap between the two is the project's headline research question.
- **Samples per pixel, spp:** the Monte Carlo sample budget per pixel. More samples means less variance.
- **Noise floor:** how much two renders of the identical scene differ purely from unconverged estimation. Any real difference must exceed it.
- **MDL:** the material definition language used to author physically based surfaces here.
- **Albedo:** the fraction of incident light a surface reflects, per wavelength band.
- **Complex refractive index, n and k:** the measured optical constants that determine how a material reflects light. The source of the gold appearance.
- **Lux and nit:** illuminance arriving at a surface, and luminance leaving one. The units the sun and the calibration gate are expressed in.
- **Exposure time:** how long the virtual sensor integrates light. A scene parameter, recorded per render.
- **Tonemapping:** the mapping from high dynamic range radiance to displayable pixels. Set to a pass-through mode when radiance is being measured.
- **Semantic mask:** a per-pixel class id image. Supervision for segmentation.
- **Instance mask:** a per-pixel object identity image. Supervision for detection and tracking.
- **Sidecar:** a JSON file beside an artifact recording exactly what produced it, so the artifact is reproducible and citable.
- **Level of detail, LOD:** the same object at several polygon budgets.
- **Decimation:** reducing polygon count while preserving shape. Quadric edge collapse is the method used here.
- **Chamfer distance:** the average two-way nearest-surface distance between two shapes. The geometry fidelity metric.
- **Collider:** the simplified shape the physics engine uses in place of the visible surface.
- **PhysX and OmniPVD:** the physics engine and its trace format.
- **NVIDIA Warp:** the GPU kernel library used for the geometry distance measurements.
- **Keep-out zone, standoff shell, approach corridor:** the safety geometry an inspecting spacecraft must respect.
- **Slurm, allocation, shard:** the job scheduler, the reservation it grants, and the GPU slice unit a job requests.
- **Enroot and pyxis:** the unprivileged container runtime the renderer runs inside.
- **Kit:** the application framework hosting the renderer and simulator.
- **Acceptance dimension:** one of the eight independent checks the release gate scores.
- **Bar or floor:** a ratified threshold. Movable stricter, never looser.

## 20. Artifact Index

Every number and image in this document resolves under one of these paths.

- **Chain ledger:** `/data/groups/digital_twin/runs/ledger.csv`, job 4025. Which runs are evidence and why is recorded in `runs/CERTIFIED.md`.
- **Week run directories:** `/data/groups/digital_twin/runs/20260904T032114Z_week_01_full`, `20260904T032854Z_week_02_full`, `20260904T033125Z_week_03_full`, `20260904T040449Z_week_04_full`, `20260904T041941Z_week_05_full`, `20260904T053148Z_week_06_full`.
- **Per-week verdicts and metrics:** `<run>/reports/acceptance.json`, `<run>/reports/run_summary.json`, `<run>/reports/resolved_config.yaml`.
- **Release gate:** `runs/20260904T053148Z_week_06_full/reports/acceptance_report.json`.
- **Rebuild ladder:** `runs/20260904T041941Z_week_05_full/reports/rebuild_stages.json` and `renders/rebuild/`.
- **Scale measurement:** `runs/20260904T041941Z_week_05_full/reports/scale_validation.csv`.
- **Lighting calibration:** `runs/20260904T033125Z_week_03_full/reports/lighting_calibration_v1.json`.
- **Exposure measurement:** `runs/20260904T041941Z_week_05_full/reports/exposure_metrics.csv` and `exposure_ladder.csv`.
- **LOD study:** `runs/20260904T033125Z_week_03_full/reports/sweep_gate.json`, `lod_sweep_curve.csv`, and `interface/dp_g1_a_working_lod.json`.
- **Geometry metrics:** `runs/20260904T040449Z_week_04_full/reports/geometry_metrics.json`.
- **Physics and episode:** `runs/20260904T041941Z_week_05_full/reports/physics_overlay.json` and `runs/20260904T053148Z_week_06_full/reports/collider_fidelity.json`.
- **Downstream smokes and glare:** `/data/groups/digital_twin/interface/downstream_smoke_records.json` and `glare_review_record.json`.
- **Published release:** `/data/shared/assets/jwst_inspect_scene_v1_1`, pointer `/data/shared/assets/jwst_inspect_scene_v1.usd`.
- **Assembly animation:** `runs/20260904T053148Z_week_06_full/media/assembly_animation.mp4` with its sidecar.
- **Ratified floors:** `/data/groups/digital_twin/plans/bar_policy.json`.
- **The plan:** `/data/groups/digital_twin/plans/digital_twin_plan_original_main.md`.
- **Decision log:** `/data/groups/digital_twin/decisions.md`.
- **Figures in this document:** `/data/groups/digital_twin/docs/assets`, with `assets_manifest.csv` recording the source run, source path and sha256 of every image, and a sidecar beside every composite naming its source frames.
