# Inspector Microsat v2

The G1-08 inspector asset: the supplied VERITAS H reconstruction rebuilt procedurally on a preserved engineering skeleton, rendered and judged through the project capture contract, packaged for Group 3 and composed into the observatory demo. This page is the method; the numbers live in the retained attempt and the published package.

## Contents

- [Why A Rebuild](#why-a-rebuild)
- [Skeleton Contract](#skeleton-contract)
- [Design Specification](#design-specification)
- [Geometry](#geometry)
- [Materials](#materials)
- [Build](#build)
- [Renders And Judgement](#renders-and-judgement)
- [Engineering And Fixtures](#engineering-and-fixtures)
- [Notebook Proof](#notebook-proof)
- [Demo Integration](#demo-integration)
- [Package And Publication](#package-and-publication)
- [Publication History](#publication-history)
- [Knobs](#knobs)
- [Limitations](#limitations)

## Why A Rebuild

The additive candidate that kept every original mesh and layered fasteners on top could not reach the detail of the supplied references, and its bespoke render harness returned black path-traced buffers because it launched at 256 samples per iteration, the eight-bit wrap `src/programs/kit_app.py` documents. We rebuilt the exterior instead and rendered through `programs.capture_suite`, the contract that produced the published JWST validation set. The stopped work is recorded in `docs/handoffs/solar_system_observatory/veritas_surface_detail_handoff.md`.

## Skeleton Contract

The engineering derivation in `observatory.veritas_asset.engineering` reads world bounds of named prims: the three `Structure` envelopes for the shell mass model, every `Bell` and its sibling `DarkThroat` for thruster position and axis, and the `Lens` and `BlackBaffle` of each camera mount; the source `AxialPort` bounds are read too, but the rebuild relocates those thrusters (see Embedded Axial Thrusters And Plume Clearance). `inspector_geometry.record_skeleton` reads those bounds from the unchanged source adapter and every rebuilt prim fills its box exactly; the pivot and group transforms and the root bounds are preserved as well. `tests/observatory/test_inspector_geometry.py` asserts all of it on a built candidate, and the builder refuses a candidate whose engineering v3 differs numerically from v2.

## Design Specification

`config/observatory/inspector_design_v2.json` carries every exterior dimension with a basis: `source_envelope` (read from the retained geometry), `reference_ratio` (a pixel ratio from `tools/observatory/measure_reference.py`, which thresholds the supplied renders by colour and texture and writes `reference_measurements.csv` beside its hashes), or `design_assumption`. The notebook tallies the three so a reader sees how much of the exterior rests on measurement.

## Geometry

`observatory.inspector_mesh` builds bevelled boxes, revolved profiles, tubes along polylines, discs, hex heads and perforation lattices with face-varying normals and metre-scaled UVs. `observatory.inspector_geometry` assembles the vehicle in the body frame: panelled arm faces with seam grooves, crimson stripes and fastener rows, edge rails and gold brackets, perforated radiator plates, dark equipment bays with latches on the inboard and outboard faces, celled solar wings with busbars, hinges and cross rails, flanged articulation rings with bolt circles, drum ribs, harness loops and conduits, thruster clusters with revolved bells, feed lines, valve blocks and embedded axial thrusters behind side tailpipes and louvred grilles, the bus with panelled faces, rear plates, hatch, access boxes, camera housings, the optical hood with internal baffle rings, the dish and mast, top posts, the bottom interface and MLI patches. Component groups carry semantic labels through `programs.semantics.author_labels`.

### Rear Arrays And Wing Drives

The owner's two reference photographs (back and front) add three component groups that the first rebuild lacked: the rear arrays and the wing drives here, and the floodlights below. `build_rear_arrays` stands two trapezoid cell arrays off the vehicle's rear envelope plane above and below the axle (`rear_arrays` in the design: standoff, panel, frame, inner and outer half widths, cell grid clipped to the trapezoid, four standoff posts); they power the vehicle when the Sun is behind it and shade the rear camera and payload. Each solar wing hangs on a knuckle hinge whose pin stands off the arm's outboard face by the equipment reach, the hinge clearance and the leaf half thickness (`inspector_geometry.wing_hinge_line`), with fixed `SolarWingMount` brackets in the gaps between the outboard bays, so a wing folds aft flat over the outboard face (`solar_wing.stow_angle_rad`) clear of the latches and thruster bells; the v4 wings sat on typeless prims that compose no transform and never moved, and the v4 left lamps shone toward the body because their tilt was authored in the half-turned left arm frame. `author_articulations` types every drive (two wing drives, four lamp pans and tilts) with a pivot, rotate, inverse-pivot op stack whose axis and sign are read in the prim's parent frame and attributes `inspector:articulation`, `driveOp`, `driveSign`, `driveAxisBody`, `pivotBodyM`, `driveLimitsRad` and `restRad`, and `articulation_clearance` sweeps each drive over its whole travel (`OBS_INSPECTOR_ARTICULATION_STEP_DEG`) with oriented-box separating-axis tests against the fixed vehicle, refusing the build below `OBS_INSPECTOR_ARTICULATION_MARGIN_M`. The source envelope grows only by the rear arrays and the lamp keep volumes; `inspector_geometry.envelope_growth` derives the growth from the design, the engineering body bounds are that declared envelope (the rest pose fills its X and Y faces, the swept lamp heads stay inside its arm-end faces), and `veritas_asset.geometry_integrity` accepts a driven op anywhere inside its declared limits while every static op must still match. The v6 package changes the lamp masses, the battery and the four axial thrusters and keeps the declared transfer propellant and tank; the recorded mission plays its solved masses against the current engineering, and its legs are not re-solved for v6 because transfer propulsion lies outside this package's scope.

### Floodlights

`build_floodlights` stands one pan and tilt spotlight on each arm-end cover plate after the owner's spotlight reference (`floodlights`): a base plate bolted inside the cover plate and between its corner fasteners, a bearing drum, a turntable carrying a U fork with bolted trunnion hubs (the pan gimbal), and a head (the tilt gimbal) with a rear cap, finned housing, chamfered bezel, refracting cover glass (`FloodGlass`), a faceted polished reflector (`FloodReflector`) and a ring of datasheet LED emitters on a board (`FloodEmitter`). The lamp is sized from the inspection camera rather than drawn: `inspector_geometry.floodlight_requirement` takes the illuminance that lets the navigation camera expose a shadowed surface at the survey standoff at its widest aperture within a half-pixel blur at the survey rate (the `requirement` block), and `floodlight_photometry` derives the beam from the declared emitter part (`led`: datasheet flux, forward voltage and current), the cover glass's Fresnel loss and the declared reflector and driver efficiencies, which also give the lamp's electrical input. `floodlight_thermal` refuses a head whose finned housing cannot radiate its dissipation at the housing temperature limit, and `floodlight_mass` sums the head, fork and base shells from the geometry, so the mass lump, the power model and the heat check follow the same parts. `inspector_asset.author_floodlight_sources` puts one point `UsdLux.SphereLight` (treat as point, photometric power, shaping cone) in front of each cover glass on the tilting head; `tools/observatory/probe_lamp_authoring.py` found that only this authoring keeps the inverse square law on both the metre stage and the 1000 m per unit world, so `veritas_asset.correct_photometric_power` leaves point lights as authored (`config/observatory/photometric_units.json`, `point_lights`, with the ladder and design probe receipts) and keeps the measured power scale of D-356 only for a disk light. The lamp load enters the encounter power model: lamps start off, the operator's lamp commands reach the solver, and each lit lamp draws its electrical input from the battery in the reference loop, the kernel and the energy validation (`actuators.lamp_load_w` per step).

### Embedded Axial Thrusters And Plume Clearance

The source vehicle's four axial cold-gas thrusters exhausted straight out of the arm-end caps the lamps stand on. By the owner's decision each axial thruster is embedded inside its arm end and exhausts like a car: `build_axial_exhaust` runs a tailpipe from inside the manifold out through the outboard face behind a louvred grille and turns it into a nozzle canted off the arm axis by the plume half-angle (`thruster_cluster.axial_exhaust`), so the exclusion cone's inner edge runs parallel to the arm axis and the exit's inboard rim stands a declared clearance outboard of the lamp's design swept radius (`inspector_geometry.axial_exhaust_layout`, `floodlight_pan_radius`). The rebuilt nozzle records its exit and exhaust axis as `inspector:exitPositionBodyM` and `inspector:exhaustDirectionBody`, which `veritas_asset.engineering` reads for those thrusters, so thrust along the arm is the cosine of the cant and the outboard components of a left and right pair cancel; the source port bounds leave the skeleton contract (`skeleton.relocated_source_prims`) and the builder lets the engineering comparison differ only in those four thrusters' position and axes. `inspector_geometry.plume_clearance` tests every thruster's exclusion cone (apex at its exit, the engineering plume half-angle) against every rest-pose vertex, each wing over its whole drive and each lamp's panning cylinder: a cone reaching a lamp, or any reach of an embedded axial exhaust, refuses the build, and the source bells' reaches are recorded as findings in `geometry_provenance.plume_clearance` beside the lamps' angular margins. `articulation_clearance` measures each lamp's panning cylinder against every other polygon, the wing sweeps and the other lamps, and refuses a base outside its cover plate or a lamp wider than the design radius the exhausts were placed by.

## Materials

`observatory.inspector_materials` authors one Material per family through `dtlib.materials.author_material`: the `mdl` variant is `OmniPBR`, `OmniPBR_ClearCoat` or `OmniSurface` (anisotropic brushed metal) with textured inputs and declared colour spaces; the `preview` variant is a textured `UsdPreviewSurface`. Texture sets (base colour, roughness, metallic, normal, ambient occlusion) are generated deterministically from the project seed on the array module the allocation grants: CuPy on the device, numpy otherwise, selected by `INSPECTOR_TEXTURE_DEVICE`. The two blanket families take their linear colour from the published measured layer and record the table and layer hash on the prim; every other family records `appearance_assumption`. Device output matches host output within one eight-bit level; the benchmark that measured it is retained beside the candidate.

## Build

```
python -m observatory.inspector_asset --source-usdz <VERITAS_H_Full_Scene.usdz> --output <fresh candidate dir>
```

Run inside a shard allocation so texture synthesis takes the device. The builder writes the baseline adapter, records the skeleton, strips the source geometry and materials, generates the exterior, authors materials and labels, flattens with relative texture paths, checks the skeleton contract, recomputes engineering v3 and compares it to v2, and writes `manifest.json` in the `observatory-veritas-adapter-v1` shape the demo composes, plus `geometry.json`, `materials_summary.json` and `engineering_v3_comparison.json`.

## Renders And Judgement

`tools/observatory/capture_inspector.py prepare` composes the asset under the published photometric sun (read from the JWST lighting preset layer) for a mission set and a changed-light set, derives the declared views from the vehicle bounds (whole views, component close-ups, an orbit), and picks the sun-facing whole view for the exposure ladder. `sbatch/run_inspector_capture.sbatch` renders through `dtlib.renderstage` at the G1-14 floor and fails the job on any failed verdict. `capture_inspector.py verify` judges colour on sun-facing depth-foreground pixels using the normals buffer, so a shadowed face is physics and an unrendered buffer is a failure. `tools/observatory/judge_inspector_appearance.py` runs on the device and compares candidate against baseline: geometric relief from the depth buffer, array and perforation periodicity, brushed-metal highlights, changed-light shading, semantic class coverage and the capture verdicts, with contact sheets beside the supplied references.

## Engineering And Fixtures

Engineering v4 adds the rear arrays (trapezoid area at the declared areal density) and the four floodlights (mass summed from their parts) as lumps to the v3 shells and lumps; `engineering_v4_comparison.json` lists every difference from the v2 record and the builder refuses any outside the mass fields (`body_bounds_m`, `dry`, `initial_wet`, `resolved_mass_parameters`, the thruster wrench arms about the moved centre of mass, the mass-dependent `transfer_propulsion` figures, and the four embedded axial thrusters' exit and axes). `geometry_provenance` carries the added lumps, the hinge records, the light paths and the power geometry the encounter reads.

`observatory.inspector_fixtures` runs the G1-08 and G1-23 component fixtures on the engineering record: zero input, constant force and constant torque about each principal axis against closed forms at two timesteps, inertia admissibility, thruster sign checks and six-axis nonnegative wrench authority, and exports the frame graph.

## Notebook Proof

`notebooks/experiments/reuse_reproduction/inspector_microsat_v2.py` is the run of record. `sbatch/run_inspector_validation.sbatch` executes it inside a shard allocation, where it asserts the granted device, re-hashes every artifact, recomputes the appearance metrics on the device and cross-checks the judgement receipt, and exports the executed notebook, HTML and PDF through the canonical converter.

## Demo Integration

```
python -m observatory.data prepare veritas_adapter --attempt <observatory attempt> --design config/observatory/inspector_design_v2.json
```

selects the rebuilt asset in the observatory attempt; the encounter runtime composes it at `/World/Inspector` through `compose_veritas` and remains the single physical owner.

Attitude and arrays follow `observatory.array_drive`, shared by the solver and the renderer. The boresight roll follows the configured `attitude_up_reference` (`ecliptic_north` in both encounter configs, so the H reads upright in every north-up view; `target_ring` is the legacy roll about the tilted survey ring). Each frame the runtime turns both wings about their hinges by `wing_drive_angle`, the rotation that puts the wing normal on the Sun's projection in the body XY plane within the drive limit, and the solver's power model uses the same angle: two wings with cells on both faces (`solar_panel_count`), the drive limit, and the fixed rear arrays (`solar_rear_array_area_each_m2`, `solar_rear_array_count`), reported per step in `actuators.solar_arrays`. Changing the roll reference changes every recorded encounter, so the surveys recorded under the ring roll are re-recorded under the north roll.

## Package And Publication

`tools/observatory/publish_inspector.py` assembles the relocatable package (stage, textures, engineering, spec, frames, labels, fixtures, renders, judgement, design, provenance, README, manifest) under private scratch and proves it opens from a relocated copy; `jwst-asset-publish request` then the administrator's approval place it at `/data/shared/assets/digital_twin/inspector_microsat_v2/`. The contract is `interface/v2/inspector_microsat_v2.json`.

## Publication History

The published name has carried three packages, each replacing the one before in place, so a consumer identifies what it received by the publication record, never by the path. `PUBLICATION.json` in the published root and the `publication` block of the contract name all three.

- **Current:** candidate_09 (v6), request `20260924T214203Z-digital_twin-inspector_microsat_v2-0367f447`, published September 24 (D-apmc5-037): four full-size pan-tilt floodlights, axial thrusters embedded in the arm ends with side exhausts, engineering v6, 660 files under manifest `4270bfefce1cfe8e`. Its executed notebook (job 6867) ships inside the package under `notebook/`, and the proof set is `docs/notebooks/inspector_microsat_v2_full_fb2b17_v6`.
- **Superseded, v4:** candidate_05, request `20260922T054230Z-digital_twin-inspector_microsat_v2-f4cd4e79`: rear trapezoid arrays, four photometric floodlights and hinged Sun-tracking wings with engineering v4, 609 files under manifest `c9d8c945b3082e92`, proof set `docs/notebooks/inspector_microsat_v2_full_fb2b17_v4` (job 6322). Consumers can read it at `/data/shared/assets/digital_twin/.inspector_microsat_v2.retired_20260924T215627Z/`.
- **Superseded, first publication:** candidate_04, request `20260921T231253Z-digital_twin-inspector_microsat_v2-1cb13848` (D-327), with engineering v3, 602 files under manifest `a8f70d9c8e6b78a0`. Its proof set is `docs/notebooks/inspector_microsat_v2_full_fb2b17_r4` (job 6820), run with candidate_04's judgement and fixture receipt pinned; it supersedes the job 6210 set `docs/notebooks/inspector_microsat_v2_full_fb2b17`, which the retired package ships byte-identical under `notebook/`. Consumers can read it at `/data/shared/assets/digital_twin/.inspector_microsat_v2.retired_20260922T054256Z/`; the retained copy the contract also records sits in private scratch.
- **Source:** since request 61 merged, the `inspector_microsat_v2` notebook on canonical main validates candidate_09.
- **Scope ruling:** propellant and fuel work is out of scope (D-360, D-apmc5-029); each published record keeps the stores it was published with.
- **Consumer pin:** the benchmark group's `inspector_sensor_reference_v1.json` pins the candidate_04 inspector sheet. Every field it copies (schema, qualification, frame, camera, observable and truth-only fields) is unchanged in the v6 sheet, so only its pinned digest is stale; the pin itself needs refreshing by that group.

## Knobs

`config/experiments/inspector_microsat_v2.yaml` documents every capture, sun, view, verdict, texture and budget knob; `INSPECTOR_TEXTURE_DEVICE`, `INSPECTOR_JUDGE_*` and `INSPECTOR_FIXTURE_*` are read at their call sites with documented defaults; `OBS_INSPECTOR_MATERIAL_<FAMILY>_<KEY>` overrides numeric material fields and enters the build identity.

## Limitations

Image-derived design, assumed mass distribution, opaque optical surrogates, appearance-assumption materials outside the two measured blankets, and no flight, thermal or plume qualification; the source bells' plume findings (their cones reach the arm-end navigation cameras and, at some drive angles, the wing top edges) are recorded, not resolved. The package README repeats these beside the load recipe.
