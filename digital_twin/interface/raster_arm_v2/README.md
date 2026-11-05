# Rasterized Arm Interface v2

The rasterized arm of the JWST-Inspect renderer ladder, published by our team (Digital Twin, task card G1-27) so Groups 2 and 3 can render it from a versioned copy instead of from our source tree. The arm is nvdiffrast's CUDA rasterizer shading the release's UsdPreviewSurface variant with a classic raster model; the rasterized-to-path-traced (R2P) gap is this arm against the RTX path tracer on the release materials. The finding that selected it is `docs/findings/rasterized_lane_finding.md`. Version 2 supersedes version 1: the arm now reads every DistantLight input the way the path tracer does.

## Contents

- [1. What Is Published](#1-what-is-published)
- [2. What Changed From V1](#2-what-changed-from-v1)
- [3. Lane Identities](#3-lane-identities)
- [4. Environment](#4-environment)
- [5. Preparing A Stage](#5-preparing-a-stage)
- [6. Running The Capture Program](#6-running-the-capture-program)
- [7. Lights](#7-lights)
- [8. Outputs](#8-outputs)
- [9. Encoding And Display Gain](#9-encoding-and-display-gain)
- [10. Certificates](#10-certificates)
- [11. What The Arm Does Not Model](#11-what-the-arm-does-not-model)
- [12. Reproducing And Checking A Copy](#12-reproducing-and-checking-a-copy)

## 1. What Is Published

The shared asset `digital_twin/rasterized_arm` holds, verbatim from one commit on canonical `main`:

- **`programs/nvdiffrast_capture.py`:** the capture program, standard library, numpy, torch, triton, nvdiffrast, `pxr` and Pillow only, so it runs as a script without our package.
- **`environment/raster-nvdiffrast.requirements.lock`, `tools/build_raster_env.sh` and `tools/raster_env_freeze.py`:** the pinned environment, the script that builds it, nvdiffrast verified by its source sha256 before it compiles, and the freeze step that writes the lock's form. The triton the soft-shadow kernel uses is the one the PyTorch build already pins.
- **`config/raster_lanes_v1.yaml`:** the lane catalogue, the one place every lane's backend, material model, normal-input handling and role is declared.
- **`certificates/<scene>/`:** per scene version, the geometry and encoding certificate, the display gain table and the normal-input equality table, copied from sealed run records with a `MANIFEST.csv` naming each source.
- **`REPRODUCE.json`:** the commit, the entry point that regenerates this bundle, and the scene releases the certificates were measured on.

## 2. What Changed From V1

- **Light inputs:** version 1 lit with each DistantLight's intensity, exposure and colour alone. Version 2 also applies colour temperature, the per-light `diffuse` and `specular` multipliers, `angle`, `normalize` and `shadow:enable`. A scene whose fill lights carry a small `specular` multiplier no longer shows full-strength mirror highlights from them, and a light with an angle casts soft shadows and broadened highlights instead of point-light ones.
- **Normalize as the path tracer reads it:** on the pinned Isaac Sim build a DistantLight without `omni:rtx:usdluxVersion` is lit by its intensity as irradiance whatever `normalize` says, so the arm does the same by default; section 7 gives the rule.
- **Reported omissions:** light types the arm does not render and authored inputs it does not model are listed per stage and per light in the report, and `DT_NVDR_UNMODELLED_LIGHTS=refuse` makes them fatal.
- **Authored normals:** version 1 carried authored normals to world space by the inverse of each prim's linear transform instead of its inverse transpose, so every rotated prim shaded with normals turned the wrong way; version 2 uses the inverse transpose, and the `normals` buffer changes with it.
- **GeomSubset materials:** version 1 shaded every face with its prim's material. Version 2 shades each face with the material bound to its `materialBind` GeomSubset, and the report lists each prim's subset bindings.
- **Normal maps:** version 1 perturbed normals in a cotangent frame from screen-space derivatives, which changes from triangle to triangle, and read normal textures bilinearly at full resolution. Version 2 builds per-vertex tangent frames from `st`, split at UV seams and mirrored charts, and reads normal textures trilinearly over a mip chain.
- **Texture colour space:** a `sourceColorSpace` of `auto` follows the UsdPreviewSurface rule: the file's own colour metadata, and without any, sRGB for an eight-bit image with three or four channels. Version 1 decoded only colour and emissive textures as sRGB under `auto`.
- **Shadow-map edge:** a shadow tap that falls off a light's map occludes nothing instead of reading the map's edge texel.
- **Spot lights:** a SphereLight or DiskLight with ShapingAPI, as inspector v3 flies its strobed spot heads and v2 its floods, renders as a point source at the on-axis intensity and angular profile the RTX lamp photometry measured for its cone, softness and colour authoring; version 1 dropped every light other than a DistantLight. Section 7 gives the calibration it reads.
- **Implicit surfaces:** Cube, Sphere, Cylinder, Cone, Capsule and Plane prims are tessellated and rendered; version 1 drew meshes only, so inspector v3's camera barrels, cover glasses and star-tracker bodies were missing from its frames and its shadows.
- **Materials without a preview surface:** a bound material with no UsdPreviewSurface, which is what a stage flattened under the MDL selection leaves, stops the program by default instead of rendering grey clay; section 5 says how to prepare such a stage.
- **Display encoding:** version 1 described the comparable display frame as linear because every RTX rgb frame it was measured against was written linear; RTX rgb now carries the declared sRGB transfer, so section 9 gives the frame for each encoding the capture records.
- **Scenes:** the certificates cover the JWST release v2 and the Roman release v4, both measured on this program.

Group 3 (Haibin Zhang) found the authored-normal, GeomSubset, normal-map and shadow-edge defects in their copy of version 1 and fixed them there, and reported the flattened-stage and untagged normal-map cases; version 2 carries those fixes so every group renders the same arm. A stage whose prims carry no rotation, no GeomSubset binding and no normal map, lit by an intensity-lit DistantLight with no angle, renders as it did under version 1.

## 3. Lane Identities

- **`nvdiffrast_preview_normals`:** the rasterized arm. nvdiffrast on the preview variant with the normal inputs the bound preview materials connect kept, applied through per-vertex tangent frames.
- **`nvdiffrast_preview`:** the same renderer with those normal inputs dropped. Where no bound preview material connects a normal input the two lanes are bit-identical, and each scene's `normal_inputs_equality.csv` records that check.
- **`storm_preview_normals` and `storm_preview`:** Hydra Storm on the same materials, a raster control that is not published as a program here; it renders inside the pinned Isaac Sim container.
- **`nvdiffrast_preview_detail`:** a diagnostic, not an arm. It wires each material's declared `material:detailNormalMap` into the preview normal input, which the published materials do not do; open item OI-16 decides whether they should.

Record the lane id, the asset version path and its `manifest_sha256` with every frame rendered from this arm.

## 4. Environment

Build the environment once on the `cpu` partition, where it is pure compilation, submitting from the bundle root so the builder finds `tools/raster_env_freeze.py`:

```
sbatch -p cpu --cpus-per-task=16 --mem=32G --time=01:00:00 tools/build_raster_env.sh
```

The script refuses an existing target, writes `freeze.txt` beside the environment in the same form as the lock (local build references pinned by version, nvdiffrast by its source URL and sha256), and prints the torch, CUDA, USD and nvdiffrast versions it imported. `DT_RASTER_ENV` sets the target path, `DT_RASTER_ENV_BASE` the interpreter whose PyTorch build the venv reuses, and `DT_RASTER_TORCH_CUDA_ARCH_LIST` the compute capability compiled for. Rendering needs a Slurm GPU grant; a login session sees no device. Size the grant from the `peak_allocated_mib` the certified capture reports in its sealed record, read against `jwst-gpu-budget`.

## 5. Preparing A Stage

The program renders the stage it is given as it composes, so the caller selects the materials and the lighting:

- **Materials:** a wrapper layer that sublayers the release, declares the release's `metersPerUnit` and `upAxis`, and sets the `materialModel` variant to `preview` on every prim that carries the set. A wrapper without units is read in centimetres.
- **Flattened stages:** flattening keeps only the selected variant of each material, so a stage flattened under the release's default `mdl` selection carries no UsdPreviewSurface and the program refuses it. Select `preview` before flattening, or compose the wrapper instead of flattening; `DT_NVDR_FALLBACK_MATERIALS=record` renders such materials as their prims' displayColor and lists them in the report. The published inspector, version 3, current since October 26, references the vehicle layer of version 2 unchanged, and that layer was flattened under the MDL selection: a stage that composes either version is refused until the stage records the vehicle's parts as clay, which changes only the inspector's own pixels and none of the target's.
- **Normal maps:** a UsdUVTexture on a preview `normal` input should carry `sourceColorSpace` `raw`; an untagged eight-bit normal map is decoded as sRGB under the UsdPreviewSurface rule, which tilts a flat normal.
- **Lighting:** the preset selected in the `lighting` variant set on `/World/Environment`, on the same wrapper or a second one over it; the program lights with the stage's visible distant lights and shaped point lights and refuses a stage that has neither.
- **Normal inputs:** for `nvdiffrast_preview`, an explicit empty connection list on each bound preview shader's `inputs:normal`; for the arm lane, nothing.

Our own wrapper author is `materialvariant.author_wrapper` in the source tree at the published commit; the wrapper records it wrote are kept in the sealed runs the certificates cite.

## 6. Running The Capture Program

```
<env>/bin/python programs/nvdiffrast_capture.py --stage <wrapper.usda> --views <views.json> --out-dir <dir> --report <dir>/nvdiffrast_capture.json --width <px> --height <px> --clipping <near_m>,<far_m>
```

`views.json` is a list of views. Each carries `name`, `position` and `look_at` in stage units, optional `up`, and the pinhole camera as `focal_length_mm`, `horizontal_aperture_mm` and optional `vertical_aperture_mm`. Optional per view: `write` (the buffer names to keep), `compress` (write `.npz`), `buffers` (per-stage shading buffers), `window` and `build_up` (diagnostic crops and accumulation). Rendering knobs read from the environment: `DT_NVDR_SSAA`, `DT_NVDR_SHADOW_MAP_PX`, `DT_NVDR_SHADOW_BIAS_TEXELS`, `DT_NVDR_MIN_ROUGHNESS`, `DT_NVDR_CLIPPING`, `DT_NVDR_TIMED_RENDERS`, `DT_NVDR_TANGENT_FRAME` (`vertex`, or `screen` for the version 1 cotangent frame), `DT_NVDR_NORMAL_MAP_FILTER` (`linear-mipmap-linear`, or `linear` at full resolution) and `DT_NVDR_FALLBACK_MATERIALS` (`refuse` or `record`) and `DT_NVDR_IMPLICIT_SEGMENTS` (azimuth steps of a tessellated implicit surface); the light knobs are in section 7. The certified values are the defaults in the published program.

## 7. Lights

Every visible `UsdLux.DistantLight` lights the frame, its instance proxies included. Per light the program reads intensity, exposure, colour, `enableColorTemperature` with `colorTemperature`, `diffuse`, `specular`, `angle`, `normalize`, `inputs:shadow:enable` and `omni:rtx:usdluxVersion`, and prints one `[NVDR light]` line with the irradiance it lights with and every input it read.

- **Normalize:** with `DT_NVDR_DISTANT_NORMALIZE=rtx`, the default, a light without `omni:rtx:usdluxVersion` at or above `DT_NVDR_RTX_USDLUX_VERSION` is lit by intensity times two to the exposure as irradiance, as the path tracer does on the pinned build; a light with the version attribute reads `normalize` off as the disc's radiance, so its irradiance is that times pi times the squared sine of the half angle, and every versioned light is scaled by `DT_NVDR_RTX_USDLUX_IRRADIANCE_SCALE`. `usdlux` reads `normalize` as the UsdLux schema text does on every light, with no versioned scale, and `irradiance` ignores it.
- **Angle:** a light with an angle is a uniform disc. Its diffuse term is the sphere-cap irradiance through the horizon. Its specular term follows `DT_NVDR_DISC_SPECULAR`: under `rtx`, the default, an unversioned light uses a GGX lobe widened in quadrature by `DT_NVDR_DISC_LOBE_K` times the sine of the half angle and a versioned light uses the disc point nearest the mirror direction with the lobe widened additively and its energy conserved; `lobe` and `disc` force one model.
- **Shadows:** a rasterized orthographic shadow map per light, filtered as percentage-closer soft shadows whose blocker search keeps only texels inside the cone the disc subtends, with receiver-plane depth bias; a light with no angle, or a penumbra under one texel, gets hard filtering. `DT_NVDR_PCSS_BLOCKER_TAPS`, `DT_NVDR_PCSS_FILTER_TAPS`, `DT_NVDR_PCSS_MAX_SLOPE`, `DT_NVDR_PCSS_BACKEND` (`triton`, the fused kernel, or `torch`, the reference path) and `DT_NVDR_PCSS_BLOCK` tune it. `inputs:shadow:enable` false drops the light's map, and prims with `primvars:doNotCastShadows` are left out of every map.
- **Spot lights:** every visible SphereLight or DiskLight with ShapingAPI is a point source at its world position, aimed along its negative z axis. Its on-axis intensity is its `photometric:power` in lumens, times two to its exposure, times the candela per lumen RTX rendered for its cone angle, softness and colour authoring, and its fall-off off the axis is the angular profile measured with it; both come from the `rtx-spot-calibration-v1` record `DT_NVDR_SPOT_CALIBRATION` names, which for inspector v3 is `calibration/rtx_spot_calibration_v3.json` in its pinned version folder. A cone the record does not hold, or a light without photometric power, stops the program, since the arm does not guess an intensity. Irradiance falls with the inverse square of distance, the light's `diffuse` and `specular` multipliers apply, its colour is the luma-normalised colour RTX rendered, and a perspective shadow map over every angle the profile lights casts its shadows, sized by `DT_NVDR_SPOT_SHADOW_MAP_PX`, `DT_NVDR_SPOT_SHADOW_MARGIN_DEG` and `DT_NVDR_SPOT_SHADOW_BIAS_M`; `inputs:shadow:enable` false leaves it unshadowed. Its radius and normalize do not enter, as the calibration is per lumen of a point emitter.
- **What is not lit:** any other light type is listed under `scene.unmodelled_lights` and any authored input the program does not model under the light's `ignored_inputs`. `DT_NVDR_UNMODELLED_LIGHTS=record`, the default, renders and reports them; `refuse` stops before rendering.

## 8. Outputs

Per view, `HdrColor` (linear radiance, float32), `distance_to_camera` (metres along the ray), `normals`, `instance_id` and `semantic_id`, each as `<view>__<buffer>.npy`. The report, schema `nvdiffrast_capture_v1` with `model.revision` 2, records per buffer its shape, dtype and the sha256 of the array bytes, the intrinsics, the timing of every timed render, the scene's classes, instances and lights, the shading model, and the list of what is not modelled. Rendering is deterministic: the same stage, views, frame size and knobs give the same buffer digests on the same device class.

## 9. Encoding And Display Gain

The arm writes radiance, not a display frame. The gain for a lighting preset is the physical-camera gain `t * (ISO / 100) / N^2 * responsivity` at that preset's exposure, times the ratio the path-traced reference showed on the analytic fixtures at the same exposure; each scene's `display_gain.csv` lists both factors per preset, and `fixture_certificate.json` carries the reference ratio, read from the reference's HdrColor.

- **Against RTX HdrColor:** HdrColor is written after the camera's exposure, so the comparable arm frame is `radiance * gain`, or `clip(rint(radiance * gain * 255), 0, 255)` beside `clip(rint(HdrColor * 255), 0, 255)` in eight bits.
- **Against RTX rgb:** encode `clip(radiance * gain, 0, 1)` the way the RTX capture wrote its rgb before quantising. Every capture that renders HdrColor records that encoding as `rgb_encoding` in its report: `srgb` since HdrColor renders on its own render product (`src/programs/capture_suite.py`), and `linear` in captures that rendered HdrColor on the rgb product, as every RTX frame of rasterized arm v1 and of the sealed records before it did. `dtlib.lanemetrics.display_from_linear(radiance, gain, encoding)` writes either; `raster_tradeoff_v1` follows the encoding its RTX captures recorded and refuses captures that disagree.

## 10. Certificates

Each `certificates/<scene>/` folder names in `fixture_certificate.json` the release path and sha256 it was measured on, the sensor, the sun, the bars, and per lane the worst edge error in pixels, the depth error against its bar, the measured encoding and the verdict. `certificate.csv` is the per-target table behind it. The certificates are measured on JWST v3 and Roman v5, the scene versions current since their October 26 derived releases. Both measure `nvdiffrast_preview` and `nvdiffrast_preview_normals` directly against the path-traced reference, and each scene's `normal_inputs_equality.csv` shows the two lanes deliver bit-identical frames on every trade-off view. Their sensor is inspector v3's: `sensor_spec` names v3's `inspector_spec_v1_2.yaml` and, as `camera_source`, the camera block its `sensors.camera.geometry` adopts, checked against the sha256 its `extends` entry pins. A certificate applies only to the release sha256 it names; a new scene version is certified by a new `lane_fixtures_v1` run before its frames are compared.

## 11. What The Arm Does Not Model

Bounce light, reflections of the scene and of the dome, ambient or dome illumination, light types other than DistantLight and shaped point lights, area light shapes (a spot is a point source), the light inputs a light lists under `ignored_inputs`, opacity and translucency, and clearcoat. These omissions are the classic raster model the R2P comparison measures, not defects to correct in a consumer; the report names them per stage so a consumer can see which apply.

## 12. Reproducing And Checking A Copy

`REPRODUCE.json` gives the commit and the command that writes this bundle again from a clean clone. `tools/check_raster_arm_interface.py` in the source tree renders certified views with the published program and compares every buffer digest with the sealed capture; its report for this version sits in the evidence map of the G1-27 records.
