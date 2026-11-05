# Rasterized Arm Interface v1

The rasterized arm of the JWST-Inspect renderer ladder, published by our team (Digital Twin, task card G1-27) so Groups 2 and 3 can render it from a versioned copy instead of from our source tree. The arm is nvdiffrast's CUDA rasterizer shading the release's UsdPreviewSurface variant with a classic raster model; the rasterized-to-path-traced (R2P) gap is this arm against the RTX path tracer on the release materials. The finding that selected it is `docs/findings/rasterized_lane_finding.md`.

## Contents

- [1. What Is Published](#1-what-is-published)
- [2. Lane Identities](#2-lane-identities)
- [3. Environment](#3-environment)
- [4. Preparing A Stage](#4-preparing-a-stage)
- [5. Running The Capture Program](#5-running-the-capture-program)
- [6. Outputs](#6-outputs)
- [7. Encoding And Display Gain](#7-encoding-and-display-gain)
- [8. Certificates](#8-certificates)
- [9. What The Arm Does Not Model](#9-what-the-arm-does-not-model)
- [10. Reproducing And Checking A Copy](#10-reproducing-and-checking-a-copy)

## 1. What Is Published

The shared asset `digital_twin/rasterized_arm` holds, verbatim from one commit on canonical `main`:

- **`programs/nvdiffrast_capture.py`:** the capture program, standard library, numpy, torch, nvdiffrast, `pxr` and Pillow only, so it runs as a script without our package.
- **`environment/raster-nvdiffrast.requirements.lock`, `tools/build_raster_env.sh` and `tools/raster_env_freeze.py`:** the pinned environment, the script that builds it, nvdiffrast verified by its source sha256 before it compiles, and the freeze step that writes the lock's form.
- **`config/raster_lanes_v1.yaml`:** the lane catalogue, the one place every lane's backend, material model, normal-input handling and role is declared.
- **`certificates/<scene>/`:** per scene version, the geometry and encoding certificate, the display gain table and the normal-input equality table, copied from sealed run records with a `MANIFEST.csv` naming each source.
- **`REPRODUCE.json`:** the commit, the entry point that regenerates this bundle, and the scene releases the certificates were measured on.

## 2. Lane Identities

- **`nvdiffrast_preview_normals`:** the rasterized arm. nvdiffrast on the preview variant with the normal inputs the bound preview materials connect kept, applied through a cotangent frame built from screen-space derivatives.
- **`nvdiffrast_preview`:** the same renderer with those normal inputs dropped. Where no bound preview material connects a normal input the two lanes are bit-identical, and each scene's `normal_inputs_equality.csv` records that check.
- **`storm_preview_normals` and `storm_preview`:** Hydra Storm on the same materials, a raster control that is not published as a program here; it renders inside the pinned Isaac Sim container.
- **`nvdiffrast_preview_detail`:** a diagnostic, not an arm. It wires each material's declared `material:detailNormalMap` into the preview normal input, which the published materials do not do; open item OI-16 decides whether they should.

Record the lane id, the asset version path and its `manifest_sha256` with every frame rendered from this arm.

## 3. Environment

Build the environment once on the `cpu` partition, where it is pure compilation, submitting from the bundle root so the builder finds `tools/raster_env_freeze.py`:

```
sbatch -p cpu --cpus-per-task=16 --mem=32G --time=01:00:00 tools/build_raster_env.sh
```

The script refuses an existing target, writes `freeze.txt` beside the environment in the same form as the lock (local build references pinned by version, nvdiffrast by its source URL and sha256), and prints the torch, CUDA, USD and nvdiffrast versions it imported. `DT_RASTER_ENV` sets the target path, `DT_RASTER_ENV_BASE` the interpreter whose PyTorch build the venv reuses, and `DT_RASTER_TORCH_CUDA_ARCH_LIST` the compute capability compiled for. Rendering needs a Slurm GPU grant; a login session sees no device. Size the grant from the `peak_allocated_mib` the certified capture reports in its sealed record, read against `jwst-gpu-budget`: a full sensor frame at the certified supersampling does not fit two slices and fits four.

## 4. Preparing A Stage

The program renders the stage it is given as it composes, so the caller selects the materials and the lighting:

- **Materials:** a wrapper layer that sublayers the release, declares the release's `metersPerUnit` and `upAxis`, and sets the `materialModel` variant to `preview` on every prim that carries the set. A wrapper without units is read in centimetres.
- **Lighting:** the preset selected in the `lighting` variant set on `/World/Environment`, on the same wrapper or a second one over it; the program lights with the stage's visible distant lights alone and refuses a stage that has none.
- **Normal inputs:** for `nvdiffrast_preview`, an explicit empty connection list on each bound preview shader's `inputs:normal`; for the arm lane, nothing.

Our own wrapper author is `materialvariant.author_wrapper` in the source tree at the published commit; the wrapper records it wrote are kept in the sealed runs the certificates cite.

## 5. Running The Capture Program

```
<env>/bin/python programs/nvdiffrast_capture.py --stage <wrapper.usda> --views <views.json> --out-dir <dir> --report <dir>/nvdiffrast_capture.json --width <px> --height <px> --clipping <near_m>,<far_m>
```

`views.json` is a list of views. Each carries `name`, `position` and `look_at` in stage units, optional `up`, and the pinhole camera as `focal_length_mm`, `horizontal_aperture_mm` and optional `vertical_aperture_mm`. Optional per view: `write` (the buffer names to keep), `compress` (write `.npz`), `buffers` (per-stage shading buffers), `window` and `build_up` (diagnostic crops and accumulation). Knobs read from the environment: `DT_NVDR_SSAA`, `DT_NVDR_SHADOW_MAP_PX`, `DT_NVDR_SHADOW_BIAS_TEXELS`, `DT_NVDR_MIN_ROUGHNESS`, `DT_NVDR_CLIPPING` and `DT_NVDR_TIMED_RENDERS`; the certified values are the defaults in the published program.

## 6. Outputs

Per view, `HdrColor` (linear radiance, float32), `distance_to_camera` (metres along the ray), `normals`, `instance_id` and `semantic_id`, each as `<view>__<buffer>.npy`. The report, schema `nvdiffrast_capture_v1`, records per buffer its shape, dtype and the sha256 of the array bytes, the intrinsics, the timing of every timed render, the scene's classes and instances, the shading model, and the list of what is not modelled. Rendering is deterministic: the same stage, views, frame size and knobs give the same buffer digests on the same device class.

## 7. Encoding And Display Gain

The arm writes radiance, not a display frame. A frame comparable with the RTX lanes is `clip(rint(radiance * gain * 255), 0, 255)` in eight bits, with no sRGB transfer, because RTX writes its rgb frame linear in radiance on this build. The gain for a lighting preset is the physical-camera gain `t * (ISO / 100) / N^2 * responsivity` at that preset's exposure, times the ratio the path-traced reference showed on the analytic fixtures at the same exposure. Each scene's `display_gain.csv` lists both factors per preset, and `fixture_certificate.json` carries the reference ratio and every lane's measured encoding.

## 8. Certificates

Each `certificates/<scene>/` folder names in `fixture_certificate.json` the release path and sha256 it was measured on, the sensor, the sun, the bars, and per lane the worst edge error in pixels, the depth error against its bar, the measured encoding and the verdict. `certificate.csv` is the per-target table behind it. The Roman v3 certificate measures `nvdiffrast_preview_normals` directly; the JWST v2 certificate measures `nvdiffrast_preview`, and that scene's `normal_inputs_equality.csv` shows the two lanes deliver bit-identical frames on every trade-off view. A certificate applies only to the release sha256 it names; a new scene version is certified by a new `lane_fixtures_v1` run before its frames are compared.

## 9. What The Arm Does Not Model

Bounce light, reflections of the scene and of the dome, ambient or dome illumination, the sun disc's penumbra, opacity and translucency, and clearcoat. Shadows come from a rasterized orthographic shadow map with 2x2 percentage-closer filtering, and prims with `primvars:doNotCastShadows` are left out of it. These omissions are the classic raster model the R2P comparison measures, not defects to correct in a consumer.

## 10. Reproducing And Checking A Copy

`REPRODUCE.json` gives the commit and the command that writes this bundle again from a clean clone. `tools/check_raster_arm_interface.py` in the source tree renders certified views with the published program and compares every buffer digest with the sealed capture; its report for this version sits in the evidence map of the G1-27 records.
