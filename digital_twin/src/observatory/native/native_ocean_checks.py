"""Capture a source-backed ocean material matrix against a finite solar disk."""

import asyncio
import hashlib
import json
import time
import types
import uuid
from pathlib import Path

import carb
import numpy as np
import omni.kit.app
import rasterio
from omni.kit.viewport.utility import add_aov_to_viewport, capture_viewport_to_file
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

import observatory.calibration as calibration_module
from observatory.calibration import CalibrationGuard
from observatory.common import atomic_json, knob, sha256, utc
from observatory.frames import look_rotation
from observatory.ocean_material import uv_raster
from observatory.ocean_selection import calibration_service


def prepare_inputs(root, out, simulation_utc, selection):
    service, prepared, selected = calibration_service(root, simulation_utc, selection)
    try:
        source = Path(service.color_identity["path"])
        manifest = service.color
        available = [block for block in manifest["blocks"] if block["counts"]["source_valid"]]
        chosen = np.unique(np.linspace(0, len(available) - 1, knob("OBS_OCEAN_TEST_SPECTRA", 3)).astype(int))
        samples = []
        size = knob("OBS_OCEAN_TEST_TEXTURE_PIXELS", 16)
        with uv_raster(prepared["texture"]) as texture:
            field = texture.read()
        with rasterio.open(manifest["texture"]) as geographic:
            for number, index in enumerate(chosen):
                block = available[index]
                if sha256(block["path"]) != block["sha256"]:
                    raise ValueError("ocean source block changed")
                with np.load(block["path"]) as data:
                    valid = np.flatnonzero(((data["flags"] & 8) != 0) & np.all(data["reflectance"] > 0, axis=-1))
                    if not len(valid):
                        raise ValueError("selected source block has no positive passive RGB samples for relative radiometry")
                    pixel = int(valid[len(valid) // 2])
                    row, column = np.unravel_index(pixel, data["flags"].shape)
                    rgb = data["reflectance"][row, column].astype(float)
                longitude, latitude = geographic.xy(block["start"] + row, column)
                longitude_index = int(np.round((longitude - service.wind.longitude[0]) / prepared["coordinate_spacing_deg"][0])) % len(service.wind.longitude)
                latitude_index = int(
                    np.clip(np.round((latitude - service.wind.latitude[0]) / prepared["coordinate_spacing_deg"][1]), 0, len(service.wind.latitude) - 1)
                )
                alpha_upwind = float(field[0, -1 - latitude_index, longitude_index])
                supported = float(field[1, -1 - latitude_index, longitude_index])
                direction = float(field[2, -1 - latitude_index, longitude_index])
                alpha_crosswind = float(field[3, -1 - latitude_index, longitude_index])
                # the equivalence plates probe the isotropic point of the anisotropic surface: equal alphas at the combined slope, direction zero, skylight off through the material default
                alpha = float(np.hypot(alpha_upwind, alpha_crosswind))
                if supported != 1:
                    raise ValueError("selected source wind is unavailable")
                textures = {}
                for name, value in [
                    ("color", rgb),
                    ("mask", np.ones(3)),
                    ("wind", np.array([alpha, 1.0, 0.0, alpha])),
                    ("missing", np.array([alpha, 0.0, 0.0, alpha])),
                ]:
                    filename = out / f"sample_{number}_{name}.tif"
                    temporary = filename.with_suffix(".partial.tif")
                    with uv_raster(temporary, "w", driver="GTiff", width=size, height=size, count=len(value), dtype="float32") as texture:
                        texture.write(np.broadcast_to(value[:, None, None], (len(value), size, size)).astype(np.float32))
                    temporary.replace(filename)
                    textures[name] = {"path": str(filename), "sha256": sha256(filename)}
                samples.append(
                    {
                        "identifier": number,
                        "block": block,
                        "flat_index": pixel,
                        "reflectance": rgb.tolist(),
                        "color_longitude_deg": longitude,
                        "color_latitude_deg": latitude,
                        "wind_longitude_deg": float(service.wind.longitude[longitude_index]),
                        "wind_latitude_deg": float(service.wind.latitude[latitude_index]),
                        "wind_grid_index": [latitude_index, longitude_index],
                        "alpha": alpha,
                        "alpha_upwind": alpha_upwind,
                        "alpha_crosswind": alpha_crosswind,
                        "direction_rad": direction,
                        "wind_utc": prepared["wind_utc"],
                        "wind_uv": [(longitude_index + 0.5) / len(service.wind.longitude), (latitude_index + 0.5) / len(service.wind.latitude)],
                        "textures": textures,
                        "interpretation": "observed monthly color pixel paired with nearest native wind grid point; source locations retained independently",
                    }
                )
        return manifest, prepared, samples, {"path": str(source), "sha256": sha256(source)}, selected
    finally:
        service.close()


def author_diagnostic_plate(stage, path):
    plate = UsdGeom.Mesh.Define(stage, path)
    plate.CreatePointsAttr([(-1, 0, -1), (-1, 0, 1), (1, 0, 1), (1, 0, -1)])
    plate.CreateFaceVertexCountsAttr([4])
    plate.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    plate.CreateSubdivisionSchemeAttr("none")
    plate.SetNormalsInterpolation("vertex")
    plate.CreateNormalsAttr([Gf.Vec3f(0, 1, 0)] * 4)
    UsdGeom.PrimvarsAPI(plate).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set([(0, 0), (0, 1), (1, 1), (1, 0)])
    return plate


def author_lambert_control(stage, path, source):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath(str(source)), "mdl")
    shader.SetSourceAssetSubIdentifier("LambertReference", "mdl")
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return material, shader


def ocean_hidden_branches(stage, light):
    hidden = []
    light_path = light.GetPath()
    pending = list(stage.GetPrimAtPath("/World").GetChildren())
    while pending:
        prim = pending.pop()
        if prim.GetPath() == light_path:
            continue
        if light_path.HasPrefix(prim.GetPath()) or str(prim.GetPath()) == "/World/Inspector" or not UsdGeom.Imageable(prim):
            pending.extend(prim.GetChildren())
        else:
            hidden.append(str(prim.GetPath()))
    return sorted(hidden)


def ocean_illumination_contract(stage, light):
    surface = stage.GetPrimAtPath("/World/Bodies/Sun/Surface")
    materials = []
    if surface:
        bound, _ = UsdShade.MaterialBindingAPI(surface).ComputeBoundMaterial()
        if bound:
            for prim in Usd.PrimRange(bound.GetPrim()):
                materials.append(
                    {
                        "path": str(prim.GetPath()),
                        "attributes": {attr.GetName(): str(attr.Get()) for attr in prim.GetAttributes()},
                        "relationships": {rel.GetName(): list(map(str, rel.GetTargets())) for rel in prim.GetRelationships()},
                    }
                )
    return {
        "light_path": str(light.GetPath()),
        "light_attributes": {attr.GetName(): str(attr.Get()) for attr in light.GetAttributes()},
        "light_visibility": str(UsdGeom.Imageable(light).ComputeVisibility()),
        "surface_visibility": str(UsdGeom.Imageable(surface).ComputeVisibility()) if surface else None,
        "surface_materials": materials,
        "primary_visibility": light.GetAttribute("visibleInPrimaryRay").Get(),
    }


def ocean_sample_count():
    required = knob("OBS_OCEAN_TEST_RENDER_SAMPLES", 512)
    if not 0 < required <= np.iinfo(np.uint32).max:
        raise ValueError("ocean sample count must be a positive count representable by the installed UInt sample-cap schema")
    return required


def ocean_sampling_contract(runtime, settings, required):
    cap = settings.get("/rtx/pathtracing/totalSpp")
    product = runtime.stage.GetPrimAtPath(runtime.view.render_product_path).GetAttribute("omni:rtx:pt:samplesPerPixel").Get()
    if cap != required or product != required:
        raise RuntimeError(f"ocean accumulation cap did not take effect: requested={required} global={cap} product={product}")
    return {
        "required_samples": required,
        "accumulation_cap": cap,
        "product_cap": product,
        "samples_per_iteration": settings.get("/rtx/pathtracing/spp"),
        "iteration_clamp": settings.get("/rtx/pathtracing/clampSpp"),
    }


class OceanSampleProgress:
    def __init__(self, required, frame_info, stall, clock=None):
        if not np.isfinite(stall) or stall <= 0:
            raise ValueError("ocean accumulation stall window must be finite and positive")
        self.required = required
        self.stall = stall
        self.clock = clock or time.perf_counter
        self.started = self.clock()
        self.frame_progress = self.started
        self.sample_progress = self.started
        self.previous_frame = frame_info.get("frame_number")
        self.initial = self.count(frame_info)
        self.current = self.initial
        self.highwater = 0
        self.frames = 0
        self.initial_reset = False

    @staticmethod
    def count(frame_info):
        value = frame_info.get("progression")
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise RuntimeError(f"ocean renderer has no valid accumulation count: {value}")
        return int(value)

    def update(self, frame_info):
        now = self.clock()
        current = self.count(frame_info)
        frame = frame_info.get("frame_number")
        if frame != self.previous_frame:
            self.frames += 1
            self.previous_frame = frame
            self.frame_progress = now
        if current < self.initial and not self.initial_reset:
            self.highwater = 0
            self.initial_reset = True
            self.sample_progress = now
        if current <= self.required and current > self.highwater:
            self.highwater = current
            self.sample_progress = now
        self.current = current
        if now - self.frame_progress > self.stall:
            raise RuntimeError(f"ocean diagnostic renderer stopped producing frames: {self.status()}")
        if current != self.required and now - self.sample_progress > self.stall:
            raise RuntimeError(f"ocean diagnostic accumulation stopped advancing despite frame activity: {self.status()}")
        return self.frames >= self.required and current == self.required

    def status(self):
        return {
            "rendered_frames_observed": self.frames,
            "actual_accumulated_samples": self.current,
            "accumulation_high_water": self.highwater,
            "initial_accumulation": self.initial,
            "initial_reset_observed": self.initial_reset,
            "required_samples": self.required,
        }


async def checks(runtime=None):
    if runtime is None:
        from observatory.runtime import Runtime

        runtime = Runtime.active_instance
    r = runtime
    app = omni.kit.app.get_app()
    settings = carb.settings.get_settings()
    if (
        not r.first_frame
        or r.playing
        or r.transition
        or r.physics.future
        or r.flyover
        or r.tour
        or r.capture_hold
        or r.recording.active
        or getattr(getattr(r, "recorder", None), "busy", False)
    ):
        raise RuntimeError("ocean validation requires a settled paused session with no capture")
    if str(r.view.camera_path) != str(r.camera.GetPath()):
        raise RuntimeError("ocean validation requires the operator camera bound to the active viewport")
    phase = knob("OBS_OCEAN_TEST_PHASE", "full")
    if phase not in ("compile", "full"):
        raise ValueError("ocean test phase must be compile or full")
    required = ocean_sample_count()
    kind = "headless_ocean" if getattr(r, "execution_mode", None) == "headless calibration" else "native_ocean"
    out = r.root / "outputs/validation" / kind / r.session / uuid.uuid4().hex
    out.mkdir(parents=True)
    path = "/ObservatoryOceanDiagnostic"
    rows = []
    guard = CalibrationGuard(r)
    guard.camera_ready()
    if r.stage.GetPrimAtPath(path):
        raise RuntimeError("ocean diagnostic already exists")
    executed = globals().get("observatory_validation_source")
    if executed is None and kind == "headless_ocean":
        script = Path(r.spec["source_root"]) / "src/observatory/native/native_ocean_checks.py"
        payload = script.read_bytes()
        expected = r.spec["source_files"]["src/observatory/native/native_ocean_checks.py"]
        if hashlib.sha256(payload).hexdigest() != expected:
            raise RuntimeError("headless ocean source differs from the pinned specification")
        executed = {"path": str(script), "sha256": expected, "text": payload.decode("utf-8")}
    if executed is None or hashlib.sha256(executed["text"].encode("utf-8")).hexdigest() != executed["sha256"]:
        raise RuntimeError("ocean calibration requires exact execution-source provenance from the maintained runner")
    retained_script = out / "native_ocean_checks.py"
    retained_script.write_bytes(executed["text"].encode("utf-8"))
    helper = Path(executed["path"]).parents[3] / "src/observatory/calibration_state.py"
    helper_raw = helper.read_bytes()
    helper_copy = out / helper.name
    helper_copy.write_bytes(helper_raw)
    module = types.ModuleType("observatory.calibration_state")
    module.__package__ = "observatory"
    module.__file__ = str(helper_copy)
    exec(compile(helper_raw, str(helper_copy), "exec"), module.__dict__)
    guard_path = Path(calibration_module.__file__)
    guard_copy = out / guard_path.name
    guard_copy.write_bytes(guard_path.read_bytes())
    hdr_path = helper.with_name("hdr_capture.py")
    hdr_copy = out / hdr_path.name
    hdr_raw = hdr_path.read_bytes()
    hdr_copy.write_bytes(hdr_raw)
    hdr = types.ModuleType("observatory.hdr_capture")
    hdr.__package__ = "observatory"
    hdr.__file__ = str(hdr_copy)
    exec(compile(hdr_raw, str(hdr_copy), "exec"), hdr.__dict__)
    reader, reader_identity = hdr.openexr_reader()
    r.activity.emit("validation.ocean.started", path=str(out), phase=phase, renderer="PathTracing", simulation_utc=r.snapshot["clock"]["utc"])
    selection = getattr(r.terrain, "ocean_selection", None)
    if getattr(r, "execution_mode", None) != "headless calibration" and (
        selection is None or r.terrain.ocean_status != "applied" or r.terrain.ocean_request is not None
    ):
        raise RuntimeError("ocean calibration requires an applied, accepted observation selection with no pending change")
    selection = json.loads(json.dumps(selection)) if selection is not None else None
    manifest, prepared, samples, source, selection = await asyncio.wrap_future(
        r.terrain.pool.submit(prepare_inputs, r.root, out, r.snapshot["clock"]["utc"], selection)
    )
    guard.check()
    incidence = [float(value) for value in knob("OBS_OCEAN_TEST_INCIDENCE_DEG", "0,45,70").split(",")]
    offsets = [float(value) for value in knob("OBS_OCEAN_TEST_VIEW_OFFSETS_DEG", "-12,0,12").split(",")]
    if len(incidence) != len(samples) or any(abs(angle) >= 90 for angle in incidence) or 0.0 not in offsets:
        raise ValueError("provide one physical incidence per selected source sample and include the centered glint view")
    cases = []
    for sample, angle in zip(samples, incidence, strict=False):
        for mode, offset in [("constant", 0.0), ("mdl_missing", 0.0), ("mdl_uniform", 0.0), *[("mdl_global", offset) for offset in offsets]]:
            if abs(angle + offset) >= 90:
                raise ValueError("diagnostic outgoing direction is below the ocean plane")
            cases.append((sample, angle, mode, offset))
    if phase == "compile":
        cases = [next(case for case in cases if case[2] == "mdl_global" and case[3] == 0.0)]
    contract = {
        "relative_tolerance": knob("OBS_OCEAN_NATIVE_REL_TOL", 0.03),
        "pixel_rms_tolerance": knob("OBS_OCEAN_NATIVE_PIXEL_RMS_TOL", 0.1),
        "profile_relative_tolerance": knob("OBS_OCEAN_NATIVE_PROFILE_REL_TOL", 0.05),
        "confidence_sigmas": knob("OBS_OCEAN_NATIVE_CONFIDENCE_SIGMAS", 3.0),
        "center_fraction": knob("OBS_OCEAN_NATIVE_CENTER_FRACTION", 0.25),
        "block_grid": knob("OBS_OCEAN_NATIVE_BLOCK_GRID", 8),
        "profile_bins": knob("OBS_OCEAN_NATIVE_PROFILE_BINS", 16),
        "disk_radial": knob("OBS_OCEAN_NATIVE_DISK_RADIAL", 4),
        "disk_azimuth": knob("OBS_OCEAN_NATIVE_DISK_AZIMUTH", 16),
        "convergence_stride": knob("OBS_OCEAN_NATIVE_CONVERGENCE_STRIDE", 16),
        "quadrature_relative_tolerance": knob("OBS_OCEAN_NATIVE_QUADRATURE_REL_TOL", 1e-5),
    }
    study = Path(__import__("observatory.ocean_material", fromlist=[""]).__file__).resolve().parents[2]
    mdl = study / "assets/materials/observatory/OceanSurface.mdl"
    mdl_copy = out / mdl.name
    mdl_copy.write_bytes(mdl.read_bytes())
    lambert_copy = out / "LambertReference.mdl"
    lambert_copy.write_bytes((study / "assets/materials/observatory/LambertReference.mdl").read_bytes())
    light = r.stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")
    analysis_source = Path(executed["path"]).parents[1] / "cli/validate/analyze_ocean_material.py"
    retained_analysis = out / analysis_source.name
    retained_analysis.write_bytes(analysis_source.read_bytes())
    source_files = [
        source,
        {"path": str(mdl_copy), "sha256": sha256(mdl_copy)},
        {"path": str(lambert_copy), "sha256": sha256(lambert_copy)},
        {"path": prepared["manifest"], "sha256": prepared["manifest_sha256"]},
        {"path": str(retained_script), "sha256": executed["sha256"], "original_path": executed["path"]},
        {"path": str(retained_analysis), "sha256": sha256(retained_analysis), "original_path": str(analysis_source)},
    ]
    source_files.extend(
        [
            {"path": str(helper_copy), "sha256": sha256(helper_copy), "original_path": str(helper)},
            {"path": str(guard_copy), "sha256": sha256(guard_copy), "original_path": str(guard_path)},
        ]
    )
    run = {
        "schema": "observatory-native-ocean-v3",
        "status": "in progress",
        "phase": phase,
        "session": r.session,
        "started_at": utc(),
        "identity": r.identity(),
        "simulation_utc": r.snapshot["clock"]["utc"],
        "wind_reference_utc": prepared["wind_utc"],
        "reference_selection": "accepted observation selection; no latest-pointer or nearest-date substitution",
        "observation_selection": selection,
        "sources": source_files,
        "prepared": prepared,
        "acceptance": contract,
        "planned_cases": [f"{sample['identifier']}:{mode}:{angle:g}:{offset:g}" for sample, angle, mode, offset in cases],
        "captures": rows,
        "scope": "diagnostic flat ocean, source-linked constant color and native wind samples, finite uniform solar source; not a real wave field or atmosphere",
    }
    source_files.append({"path": str(hdr_copy), "sha256": sha256(hdr_copy), "original_path": str(hdr_path)})
    run["exr_reader"] = reader_identity
    run["writer_contract"] = "full EXR pixel decode with stable size and modification time; no nonempty-file completion assumption"
    run["control_material"] = {
        "path": str(lambert_copy),
        "sha256": sha256(lambert_copy),
        "sub_identifier": "LambertReference",
        "bsdf": "df::diffuse_reflection_bsdf, roughness=0; source-linked reflectance; no specular layer",
    }
    run["execution_mode"] = getattr(r, "execution_mode", "native viewport")
    run["native_viewport_acceptance"] = False
    atomic_json(out / "manifest.json", run)
    keys = [
        "/rtx/rendermode",
        "/rtx/pathtracing/radianceBias",
        "/rtx/pathtracing/optixDenoiser/enabled",
        "/rtx/pathtracing/fireflyFilter/enabled",
        "/rtx/pathtracing/cached/enabled",
        "/rtx/pathtracing/lightcache/cached/enabled",
    ]
    sample_keys = ["/rtx/pathtracing/totalSpp", "/rtx/pathtracing/spp", "/rtx/pathtracing/clampSpp"]
    exposure_keys = ["/rtx/post/tonemap/" + name for name in ("fNumber", "filmIso", "exposureTime", "responsivity")]
    background_keys = [
        "/rtx/background/source/" + name for name in ("type", "texture/path", "texture/colorSpace", "texture/textureMode", "texture/luminanceScale")
    ]
    camera = {name: getattr(r, name).copy() for name in ("eye", "target", "origin", "rotation")}
    owned = r.camera_owned
    focus = r.focus
    preset = r.preset
    hidden = ocean_hidden_branches(r.stage, light)
    state = module.CalibrationState(r, settings, [*keys, *sample_keys, *exposure_keys, *background_keys], visibility_roots=hidden)
    attrs = state.camera_attrs
    sample_cap = state.product.GetPrim().GetAttribute("omni:rtx:pt:samplesPerPixel")
    state.retain_property(sample_cap)
    camera_properties = [r.camera_op.GetAttr(), r.camera.GetClippingRangeAttr(), r.camera.GetFocusDistanceAttr()]
    coi = r.camera.GetPrim().GetAttribute("omni:kit:centerOfInterest")
    if coi:
        camera_properties.append(coi)
    for prop in camera_properties:
        state.retain_property(prop)
    native_log = r.root / "logs" / r.session / "isaac.log"
    log_offset = native_log.stat().st_size if native_log.exists() else None
    failure = None
    initial_illumination = ocean_illumination_contract(r.stage, light)
    run["initial_illumination"] = initial_illumination
    run["hidden_branches"] = hidden
    try:
        state.suspend()
        expected_settings = {keys[0]: "PathTracing", keys[1]: 0.0, **dict.fromkeys(keys[2:], False)}
        for key, value in expected_settings.items():
            settings.set(key, value)
        if any(settings.get(key) != value for key, value in expected_settings.items()):
            raise RuntimeError("ocean render settings did not take effect")
        settings.set(sample_keys[0], required)
        state.product.GetPrim().CreateAttribute(sample_cap.GetName(), Sdf.ValueTypeNames.UInt).Set(required)
        sampling = ocean_sampling_contract(r, settings, required)
        run["sampling_contract"] = sampling
        if initial_illumination["primary_visibility"] is not False or UsdGeom.Imageable(light).ComputeVisibility() == "invisible":
            raise RuntimeError("ocean diagnostic requires the visible calibrated solar source with primary-ray visibility disabled")
        center = r.snapshot["states"][r.ref.indices["Sun"], :3]
        distance = float(light.GetAttribute("photometric:illuminance:distance").Get())
        illuminance = float(light.GetAttribute("photometric:illuminance").Get())
        solar_color = np.asarray(light.GetAttribute("inputs:color").Get(), dtype=float)
        radius = float(light.GetAttribute("inputs:radius").Get()) * r.units
        if light.GetAttribute("inputs:treatAsPoint").Get() or not 0 < radius < distance:
            raise ValueError("ocean diagnostic requires the calibrated finite solar sphere")
        np.testing.assert_allclose(illuminance * solar_color, np.asarray(manifest["spectral"]["solar_rgb_lux"]), rtol=knob("OBS_OCEAN_SOLAR_RGB_REL_TOL", 1e-6))
        width = distance * knob("OBS_OCEAN_TEST_PLATE_FRACTION", 1e-4)
        plate = author_diagnostic_plate(r.stage, path + "/Plate")
        material = UsdShade.Material.Define(r.stage, path + "/Ocean")
        shader = UsdShade.Shader.Define(r.stage, path + "/Ocean/Surface")
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath(str(mdl_copy)), "mdl")
        shader.SetSourceAssetSubIdentifier("OceanSurface", "mdl")
        material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        control, plain = author_lambert_control(r.stage, path + "/Control", lambert_copy)
        add_aov_to_viewport(r.view, "HdrColor")
        for attr, value in zip(
            attrs, [knob("OBS_EXPOSURE_FNUMBER", 16.0), knob("OBS_EXPOSURE_ISO", 100.0), 1 / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0), 1.0], strict=False
        ):
            attr.Set(value)
            expected = float(np.float32(value)) if attr.GetTypeName() == Sdf.ValueTypeNames.Float else value
            if attr.Get() != expected:
                raise RuntimeError(f"ocean camera exposure did not take effect: {attr.GetName()}")
        for key, attr in zip(exposure_keys, attrs, strict=False):
            settings.set(key, attr.Get())
        if any(settings.get(key) != attr.Get() for key, attr in zip(exposure_keys, attrs, strict=False)):
            raise RuntimeError("ocean exposure settings did not take effect")
        for sample, incidence_degrees, mode, offset in cases:
            guard.check()
            angle = np.radians(incidence_degrees)
            view = np.radians(incidence_degrees + offset)
            plate_center = center - distance * np.array([np.sin(angle), np.cos(angle), 0.0])
            r.eye = plate_center + width * knob("OBS_OCEAN_TEST_CAMERA_FACTOR", 3.0) * np.array([-np.sin(view), np.cos(view), 0.0])
            r.target = plate_center
            r.rotation = look_rotation(r.eye, r.target, [0, 0, 1])
            r.origin = r.eye.copy()
            r.previous_guard_eye = r.eye.copy()
            r.camera_owned = True
            r.focus = "Sun"
            r.preset = "body"
            r._render()
            guard.camera_ready()
            state.suspend()
            local = np.array([[-width, 0, -width], [-width, 0, width], [width, 0, width], [width, 0, -width]])
            plate.CreatePointsAttr(((local + plate_center - r.origin) / r.units).astype(np.float32))
            textures = sample["textures"]
            wind = (
                {"path": prepared["texture"], "sha256": prepared["texture_sha256"]}
                if mode == "mdl_global"
                else textures["missing"]
                if mode == "mdl_missing"
                else textures["wind"]
            )
            for name, asset in [("water_leaving", textures["color"]), ("ocean_mask", textures["mask"]), ("wind_parameters", wind)]:
                attribute = shader.CreateInput(name, Sdf.ValueTypeNames.Asset)
                attribute.Set(Sdf.AssetPath(asset["path"]))
                attribute.GetAttr().SetColorSpace("raw")
            index = prepared["identity"]["parameters"]["ior"]
            shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(index)
            shader.CreateInput("mask_threshold", Sdf.ValueTypeNames.Float).Set(prepared["identity"]["parameters"]["mask_threshold"])
            shader.CreateInput("wind_uv_offset", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*(sample["wind_uv"] if mode == "mdl_global" else [0.5, 0.5])))
            shader.CreateInput("wind_uv_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0.0))
            plain.CreateInput("reflectance", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*sample["reflectance"]))
            UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(control if mode == "constant" else material)
            applied = state.observed()
            state.verify(applied)
            illumination = ocean_illumination_contract(r.stage, light)
            background = state.original_background
            observations = []
            if (
                illumination["light_attributes"] != initial_illumination["light_attributes"]
                or illumination["surface_materials"] != initial_illumination["surface_materials"]
                or illumination["primary_visibility"] is not False
                or illumination["light_visibility"] == "invisible"
                or illumination["surface_visibility"] not in (None, "invisible")
            ):
                raise RuntimeError("ocean diagnostic changed the calibrated illumination contract")

            def observe(phase):
                guard.check()
                state.verify(applied)
                state.verify_background(background)
                current = ocean_illumination_contract(r.stage, light)
                if current != illumination:
                    raise RuntimeError("ocean illumination changed during capture")
                actual_sampling = ocean_sampling_contract(r, settings, required)
                actual_samples = OceanSampleProgress.count(r.view.frame_info)
                if phase in ("before capture", "capture completed", "writer completed") and actual_samples != required:
                    raise RuntimeError(f"ocean capture accumulation differs: phase={phase} required={required} actual={actual_samples}")
                observations.append(
                    {
                        "phase": phase,
                        "frame_number": r.view.frame_info.get("frame_number"),
                        "hidden_visibility": state.observed()["hidden_visibility"],
                        "background": state.background(),
                        "illumination_verified": True,
                        "sampling_contract": actual_sampling,
                        "actual_accumulated_samples": actual_samples,
                    }
                )

            accumulation = OceanSampleProgress(required, r.view.frame_info, knob("OBS_OCEAN_TEST_RENDER_STALL_S", 30.0))
            reported = time.perf_counter()
            complete = False
            while not complete:
                await app.next_update_async()
                observe("settle")
                current = r.view.frame_info.get("frame_number")
                complete = accumulation.update(r.view.frame_info)
                if time.perf_counter() - reported >= knob("OBS_OCEAN_TEST_PROGRESS_S", 5.0):
                    reported = time.perf_counter()
                    r.activity.emit(
                        "validation.ocean.rendering",
                        mode=mode,
                        sample=sample["identifier"],
                        **sampling,
                        **{key: value for key, value in accumulation.status().items() if key not in sampling},
                    )
            observe("before capture")
            filename = out / f"{len(rows):03d}.exr"
            capture = await capture_viewport_to_file(r.view, str(filename), is_hdr=True, format_desc={"format": "exr", "compression": "zip"}).wait_for_result()
            observe("capture completed")
            if "HdrColor" not in capture:
                raise RuntimeError(f"missing HDR diagnostic capture: {capture}")
            pixels, writer_readback = await hdr.wait_exr(filename, reader, app, lambda phase, *args: observe(phase))
            if pixels.shape[:2] != (r.view.resolution[1], r.view.resolution[0]):
                raise RuntimeError("ocean EXR dimensions differ from the requested viewport")
            case = f"{sample['identifier']}:{mode}:{incidence_degrees:g}:{offset:g}"
            rows.append(
                {
                    "case": case,
                    "path": str(filename),
                    "sha256": sha256(filename),
                    "mode": mode,
                    "sample": sample,
                    "exposure_scale": float(r.camera.ComputeLinearExposureScale()),
                    "ior": index,
                    "textures": [textures["color"], textures["mask"], wind],
                    "incidence_degrees": incidence_degrees,
                    "view_offset_degrees": offset,
                    "plate": {"center_m": plate_center.tolist(), "normal": [0.0, 1.0, 0.0], "half_width_m": width},
                    "camera": {
                        "eye_m": r.eye.tolist(),
                        "rotation": r.rotation.tolist(),
                        "resolution": list(r.view.resolution),
                        "focal_length": float(r.camera.GetFocalLengthAttr().Get()),
                        "horizontal_aperture": float(r.camera.GetHorizontalApertureAttr().Get()),
                    },
                    "light": {
                        "center_m": center.tolist(),
                        "radius_m": radius,
                        "illuminance_lux": illuminance,
                        "reference_distance_m": distance,
                        "color": solar_color.tolist(),
                        "model": "uniform finite sphere calibrated by photometric illuminance at reference distance",
                    },
                    "settings": {key: settings.get(key) for key in keys},
                    "frame_info": {key: value for key, value in r.view.frame_info.items() if key != "metadata"},
                }
            )
            rows[-1].update(
                writer_readback=writer_readback,
                applied_controls=applied,
                illumination=illumination,
                background=background,
                isolation_observations=observations,
                sampling={**sampling, **accumulation.status(), "capture_samples": OceanSampleProgress.count(r.view.frame_info)},
            )
            atomic_json(out / "manifest.json", run)
            r.activity.emit("validation.ocean.progress", case=case, capture=str(filename), completed=len(rows), planned=len(cases))
        run["status"] = "captures ready; restoration pending"
    except BaseException as exc:
        failure = exc
        run["status"] = "cancelled" if isinstance(exc, asyncio.CancelledError) else "interrupted" if guard.interrupted else "failed"
        run["primary_error"] = f"{type(exc).__name__}: {exc}"
        atomic_json(out / "failure.json", {"error": run["primary_error"], "captures": rows})
        raise
    finally:
        cleanup_errors = []

        def cleanup(label, operation):
            try:
                return operation()
            except BaseException as exc:
                cleanup_errors.append(f"{label}: {type(exc).__name__}: {exc}")

        try:

            def remove_diagnostic():
                with Usd.EditContext(r.stage, state.edit_target):
                    r.stage.RemovePrim(path)
                if r.stage.GetPrimAtPath(path):
                    raise RuntimeError("ocean diagnostic geometry remains after cleanup")

            cleanup("diagnostic removal", remove_diagnostic)

            def restore_camera():
                if not guard.interrupted:
                    for key, value in camera.items():
                        setattr(r, key, value)
                    r.camera_owned = owned
                    r.focus = focus
                    r.preset = preset
                else:
                    for prop in camera_properties:
                        state.release_property(prop)
                r.previous_guard_eye = r.eye.copy()
                with Usd.EditContext(r.stage, state.edit_target):
                    r._render()

            cleanup("camera restoration", restore_camera)
            run["restoration"] = cleanup("owned state restoration", state.restore)
            if not cleanup_errors:
                if not guard.interrupted:
                    guard.camera_ready()
                restored = False
                last_error = None
                count = 0
                previous = r.view.frame_info.get("frame_number")
                progress = time.perf_counter()
                while count < knob("OBS_OCEAN_RESTORE_SETTLE_FRAMES", 24):
                    await app.next_update_async()
                    current = r.view.frame_info.get("frame_number")
                    try:
                        readback = state.verify_restored()
                        if ocean_illumination_contract(r.stage, light) != initial_illumination:
                            raise RuntimeError("original solar source or surface was not restored")
                        if r.stage.GetPrimAtPath(path):
                            raise RuntimeError("ocean diagnostic geometry reappeared")
                        run["restoration_readback"] = readback
                        restored = True
                        break
                    except RuntimeError as exc:
                        last_error = exc
                    if current != previous:
                        count += 1
                        previous = current
                        progress = time.perf_counter()
                    if time.perf_counter() - progress > knob("OBS_OCEAN_TEST_RENDER_STALL_S", 30.0):
                        raise RuntimeError("ocean renderer stopped producing frames during restoration")
                if not restored:
                    raise RuntimeError(f"ocean restoration did not settle: {last_error}")
                if failure is None:
                    guard.check()
                run["restored_at"] = utc()

            def retain_log():
                if log_offset is not None:
                    with native_log.open("rb") as stream:
                        stream.seek(log_offset)
                        (out / "isaac_excerpt.log").write_bytes(stream.read())
                    run["native_log_excerpt"] = {"path": str(out / "isaac_excerpt.log"), "sha256": sha256(out / "isaac_excerpt.log"), "start_byte": log_offset}

            cleanup("native log retention", retain_log)
            if cleanup_errors:
                raise RuntimeError(f"ocean restoration failed: {cleanup_errors}")
            if failure is None:
                run["status"] = "captures complete"
                run["completed_at"] = utc()
        except BaseException as exc:
            run["status"] = "restoration failed"
            run["restoration_error"] = f"{type(exc).__name__}: {exc}"
            if failure is None:
                raise
        finally:
            run["physical_snapshot_preserved"] = r.snapshot is guard.snapshot
            run["interrupted"] = guard.interrupted
            atomic_json(out / "manifest.json", run)
    r.activity.emit(
        "validation.ocean.captured",
        path=str(out / "manifest.json"),
        phase=phase,
        acceptance="awaiting independent analysis; compile phase cannot satisfy the full matrix",
    )
    return out / "manifest.json"


if not globals().get("OBS_CALIBRATION_LIBRARY", False):
    from observatory.runtime import Runtime

    validation_task = Runtime.active_instance.track_task(checks(), "native_ocean_validation")
