"""Capture complete catalog fields with guarded ownership and exact native HDR evidence."""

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
from omni.gpu_foundation_factory import TextureFormat
from omni.kit.viewport.utility import add_aov_to_viewport
from omni.kit.widget.viewport.capture import MultiAOVFileCapture
from pxr import Sdf, Usd

import observatory.calibration as calibration_module
from observatory.calibration import CalibrationGuard
from observatory.common import atomic_json, input_directory, knob, sha256, utc
from observatory.frames import look_rotation


def retain_sources(root):
    executed = globals().get("observatory_validation_source")
    if executed is None or hashlib.sha256(executed["text"].encode()).hexdigest() != executed["sha256"]:
        raise RuntimeError("sky fields require exact execution-source provenance from the maintained runner")
    study = Path(executed["path"]).parents[3]
    frozen = root / "source"
    sources = []
    modules = {}
    relatives = [
        "src/observatory/native/native_sky_fields.py",
        "src/observatory/cli/validate/analyze_sky_fields.py",
        "src/observatory/cli/validate/analyze_background_transfer.py",
        "src/observatory/cli/data/prepare_sky_motion.py",
        "src/observatory/cli/data/prepare_sky_radiometry.py",
        "src/observatory/calibration_state.py",
        "src/observatory/hdr_capture.py",
        "src/observatory/calibration.py",
        "src/observatory/common.py",
        "src/observatory/astrometry.py",
        "src/observatory/colorimetry.py",
        "src/observatory/frames.py",
        "src/observatory/sky.py",
        "src/observatory/sky_gpu.py",
        "config/observatory/radiometry.json",
    ]
    for relative in relatives:
        original = Path(calibration_module.__file__) if relative == "src/observatory/calibration.py" else study / relative
        raw = executed["text"].encode() if relative == "src/observatory/native/native_sky_fields.py" else original.read_bytes()
        target = frozen / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        sources.append({"path": str(target), "sha256": sha256(target), "original_path": str(original), "relative": relative})
        if target.stem in ("calibration_state", "hdr_capture"):
            module = types.ModuleType("observatory." + target.stem)
            module.__package__ = "observatory"
            module.__file__ = str(target)
            exec(compile(raw, str(target), "exec"), module.__dict__)
            modules[target.stem] = module
    return modules, sources


def field_plan():
    directions = [tuple(map(float, entry.split(":"))) for entry in knob("OBS_SKY_FIELD_DIRECTIONS_DEG", "0:0,180:0,0:90").split(",")]
    fields = list(map(float, knob("OBS_SKY_FIELD_FOV_DEG", "60,15").split(",")))
    if (
        not directions
        or any(len(row) != 2 or not np.isfinite(row).all() or not -90 <= row[1] <= 90 for row in directions)
        or not fields
        or any(not np.isfinite(fov) or not 0 < fov < 180 for fov in fields)
    ):
        raise ValueError("sky field directions or field of view are invalid")
    cases = [{"ra_deg": ra, "dec_deg": dec, "horizontal_fov_deg": fov} for ra, dec in directions for fov in fields]
    if len({tuple(row.values()) for row in cases}) != len(cases):
        raise ValueError("sky field matrix contains duplicate cases")
    return cases


def catalog_contract(root, manifest_path, loaded, parameters, flux):
    path = Path(manifest_path)
    manifest = json.loads(path.read_text())
    catalog_path = Path(root) / "outputs/sky/catalog/manifest.json"
    catalog = json.loads(catalog_path.read_text())
    pins = []
    rows = 0
    motion_hash = hashlib.sha256()
    flux_hash = hashlib.sha256()
    if manifest != loaded:
        raise ValueError("active sky manifest differs from retained source")
    if manifest["identity"]["catalog_sha256"] != sha256(catalog_path):
        raise ValueError("sky radiometry catalog identity changed")
    if not catalog["tiles"] or len(catalog["tiles"]) != len(manifest["tiles"]):
        raise ValueError("sky catalog and radiometry tile counts differ")

    def verify(path, digest):
        if sha256(path) != digest:
            raise ValueError(f"sky catalog source changed: {path}")
        pins.append({"path": str(path), "sha256": digest})

    for source, tile in zip(catalog["tiles"], manifest["tiles"], strict=False):
        motion = tile["motion"]
        for p, digest in [
            (source["path"], source["sha256"]),
            (tile["path"], tile["sha256"]),
            (motion["path"], motion["sha256"]),
            (motion["ids_path"], motion["ids_sha256"]),
        ]:
            verify(p, digest)
        if motion["source_path"] != source["path"] or motion["source_sha256"] != source["sha256"]:
            raise ValueError("sky motion catalog identity differs")
        records = np.load(source["path"], allow_pickle=False)
        photometry = np.load(tile["path"], allow_pickle=False)
        values = np.load(motion["path"], allow_pickle=False)
        ids = np.load(motion["ids_path"], allow_pickle=False)
        if len(records) != tile["rows"] or len(values) != len(records) or len(photometry) != len(records) or len(ids) != len(records):
            raise ValueError("sky source tile row counts differ")
        expected_ids = np.column_stack((records["catalog"].astype(np.int64), records["source_id"]))
        if ids.dtype != np.dtype("int64") or ids.shape != expected_ids.shape or not np.array_equal(ids, expected_ids):
            raise ValueError("sky motion IDs differ from the generator integer catalog/source-id matrix")
        for key in ("catalog", "source_id"):
            if not np.array_equal(records[key], photometry[key]):
                raise ValueError("sky catalog and photometry ordering differ")
        motion_hash.update(np.ascontiguousarray(values, dtype=np.float64).tobytes())
        flux_hash.update(np.ascontiguousarray(photometry["rgb_lux"], dtype=np.float32).tobytes())
        rows += len(records)
    motion_manifest = Path(manifest["tiles"][0]["motion"]["path"]).parent / "manifest.json"
    verify(motion_manifest, manifest["identity"]["motion_sha256"])
    for name in ("CIE_xyz_1931_2deg.csv", "CIE_xyz_1931_2deg.csv_metadata.json"):
        source = input_directory(root, "sky") / "colorimetry" / name
        verify(source, sha256(source))
    if np.shape(parameters) != (rows, values.shape[1]) or np.shape(flux) != (rows, 3):
        raise ValueError("active sky array shapes differ from verified source")
    expected = {"parameters": motion_hash.hexdigest(), "flux": flux_hash.hexdigest()}
    actual = {
        "parameters": hashlib.sha256(np.ascontiguousarray(parameters, dtype=np.float64).tobytes()).hexdigest(),
        "flux": hashlib.sha256(np.ascontiguousarray(flux, dtype=np.float32).tobytes()).hexdigest(),
    }
    if rows != manifest["rows"] or expected != actual:
        raise ValueError("active sky arrays differ from verified catalog inputs")
    return {
        "catalog": {"path": str(catalog_path), "sha256": sha256(catalog_path)},
        "radiometry": {"path": str(path), "sha256": sha256(path)},
        "tiles": pins,
        "rows": rows,
        "active_array_sha256": actual,
        "constants": manifest["constants"],
    }


def camera_contract(runtime):
    return {
        "path": str(runtime.view.camera_path),
        "resolution": list(runtime.view.resolution),
        "focal_length": runtime.camera.GetFocalLengthAttr().Get(),
        "horizontal_aperture": runtime.camera.GetHorizontalApertureAttr().Get(),
        "vertical_aperture": runtime.camera.GetVerticalApertureAttr().Get(),
    }


def verify_camera(runtime, guard, expected):
    if camera_contract(runtime) != expected:
        guard.interrupted = True
        runtime.activity.emit("validation.interrupted", reason="camera binding, resolution or optics changed during sky calibration")
        raise RuntimeError("camera binding, resolution or optics interrupted sky calibration")


def render_overrides(settings):
    renderer = knob("OBS_SKY_FIELD_RENDER_MODE", "current")
    precision = knob("OBS_SKY_FIELD_FP32", "current")
    denoiser = knob("OBS_SKY_FIELD_DENOISER", "current")
    values = {}
    if (
        renderer not in ("current", "PathTracing", "RealTimePathTracing")
        or precision not in ("current", "on", "off")
        or denoiser not in ("current", "on", "off")
    ):
        raise ValueError("unsupported sky diagnostic renderer, precision or denoiser override")
    if renderer != "current":
        values["/rtx/rendermode"] = renderer
    for option, keys in [(precision, ("/rtx/raytracing/fp32Target", "/rtx/rtpt/fp32Target")), (denoiser, ("/rtx/pathtracing/optixDenoiser/enabled",))]:
        if option != "current":
            for key in keys:
                if not isinstance(settings.get(key), bool):
                    raise RuntimeError(f"sky diagnostic boolean control unavailable: {key}")
                values[key] = option == "on"
    return values


class FieldReadiness:
    def __init__(self, frame_info, required_frames, required_samples, stall, clock=None):
        if required_frames <= 0 or not np.isfinite(stall) or stall <= 0:
            raise ValueError("sky field readiness controls are invalid")
        self.frames = 0
        self.previous = frame_info.get("frame_number")
        self.required_frames = required_frames
        self.required_samples = required_samples
        self.clock = clock or time.perf_counter
        self.frame_time = self.sample_time = self.clock()
        self.highwater = 0
        self.samples = None
        self.stall = stall
        self.initial = frame_info.get("progression")
        self.reset = False

    def update(self, frame_info):
        now = self.clock()
        frame = frame_info.get("frame_number")
        if frame != self.previous:
            self.frames += 1
            self.previous = frame
            self.frame_time = now
        if now - self.frame_time > self.stall:
            raise RuntimeError("sky renderer stopped producing frames")
        if self.required_samples is not None:
            value = frame_info.get("progression")
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise RuntimeError(f"sky renderer accumulation count is invalid: {value}")
            self.samples = int(value)
            if isinstance(self.initial, (int, np.integer)) and value < self.initial and not self.reset:
                self.reset = True
                self.highwater = 0
                self.sample_time = now
            if self.highwater < value <= self.required_samples:
                self.highwater = value
                self.sample_time = now
            if value != self.required_samples and now - self.sample_time > self.stall:
                raise RuntimeError("sky accumulation stalled despite frame activity")
        return self.frames >= self.required_frames and (self.required_samples is None or self.samples == self.required_samples)

    def state(self):
        return {
            "rendered_frames_observed": self.frames,
            "required_frames": self.required_frames,
            "required_samples": self.required_samples,
            "actual_accumulated_samples": self.samples,
            "initial_accumulation": self.initial,
            "initial_reset_observed": self.reset,
        }


async def check(runtime=None):
    if runtime is None:
        from observatory.runtime import Runtime

        runtime = Runtime.active_instance
    r = runtime
    settings = carb.settings.get_settings()
    app = omni.kit.app.get_app()
    if (
        not r.first_frame
        or r.playing
        or r.physics.future
        or r.transition
        or r.tour
        or r.flyover
        or r.sky.suspended
        or getattr(r, "capture_hold", None)
        or getattr(getattr(r, "recorder", None), "busy", False)
        or r.recording.active
    ):
        raise RuntimeError("sky fields require a ready settled paused session without recording")
    if str(r.view.camera_path) != str(r.camera.GetPath()):
        raise RuntimeError("sky fields require the active operator camera")
    root = r.root / "outputs/validation/sky_fields" / r.session / uuid.uuid4().hex
    root.mkdir(parents=True)
    modules, sources = retain_sources(root)
    capture = modules["hdr_capture"]
    reader, reader_identity = capture.openexr_reader()
    plan = field_plan()
    overrides = render_overrides(settings)
    background_keys = [
        "/rtx/background/source/" + name for name in ("type", "texture/path", "texture/colorSpace", "texture/textureMode", "texture/luminanceScale")
    ]
    exposure_keys = ["/rtx/post/tonemap/" + name for name in ("fNumber", "filmIso", "exposureTime", "responsivity")]
    keys = [
        "/rtx/rendermode",
        "/rtx/post/aa/op",
        "/rtx/pathtracing/optixDenoiser/enabled",
        "/rtx/pathtracing/radianceBias",
        "/rtx/pathtracing/totalSpp",
        "/rtx/pathtracing/spp",
        "/rtx/pathtracing/clampSpp",
        "/rtx/raytracing/fp32Target",
        "/rtx/rtpt/fp32Target",
        "/rtx/post/lensFlares/enabled",
        *background_keys,
        *exposure_keys,
    ]
    state = modules["calibration_state"].CalibrationState(r, settings, keys)
    guard = CalibrationGuard(r)
    guard.camera_ready()
    camera = {name: getattr(r, name).copy() for name in ("eye", "target", "rotation", "origin")}
    owned = r.camera_owned
    enhanced = r.sky_enhanced
    failure = None
    future = None
    expected_camera = camera_contract(r)
    camera_properties = [r.camera_op.GetAttr(), r.camera.GetFocalLengthAttr(), r.camera.GetClippingRangeAttr(), r.camera.GetFocusDistanceAttr()]
    coi = r.camera.GetPrim().GetAttribute("omni:kit:centerOfInterest")
    if coi:
        camera_properties.append(coi)
    for prop in camera_properties:
        state.retain_property(prop)
    cap = state.product.GetPrim().GetAttribute("omni:rtx:pt:samplesPerPixel")
    state.retain_property(cap)
    contract = {
        "roi_half_px": knob("OBS_SKY_FIELD_ROI_HALF_PX", 4),
        "flux_relative_tolerance": knob("OBS_SKY_FIELD_FLUX_RTOL", 0.03),
        "centroid_tolerance_px": knob("OBS_SKY_FIELD_CENTROID_TOL_PX", 0.25),
        "maximum_stars": knob("OBS_SKY_FIELD_MAX_VALIDATION_STARS", 128),
        "minimum_stars": knob("OBS_SKY_FIELD_MIN_VALIDATION_STARS", 8),
    }
    cases = []
    manifest = {
        "schema": "observatory-native-sky-fields-v2",
        "status": "in progress",
        "session": r.identity(),
        "sources": sources,
        "plan": plan,
        "cases": cases,
        "acceptance": contract,
        "resolution": list(r.view.resolution),
        "render_overrides": overrides,
        "exr_reader": reader_identity,
        "astrometry_parameters": {
            "OBS_SKY_PARALLAX_MIN_SNR": knob("OBS_SKY_PARALLAX_MIN_SNR", 5.0),
            "OBS_SKY_GAIA_MAX_RUWE": knob("OBS_SKY_GAIA_MAX_RUWE", 1.4),
        },
        "diagnostic": "World hidden solely to isolate complete catalog radiometry; no occultation, extended-sky or physical sensor acceptance",
        "native_viewport_acceptance": False,
    }
    atomic_json(root / "manifest.json", manifest)
    try:
        r.activity.emit("validation.sky_fields.sources.started", catalog=str(r.sky.manifest_path), rows=r.sky.manifest["rows"])
        parameters = r.sky.parameters.numpy()
        flux = r.sky.flux.numpy()
        future = asyncio.create_task(asyncio.to_thread(catalog_contract, r.root, r.sky.manifest_path, r.sky.manifest, parameters, flux))
        while not future.done():
            await app.next_update_async()
            guard.check()
            verify_camera(r, guard, expected_camera)
        manifest["catalog_contract"] = future.result()
        del parameters, flux
        r.activity.emit(
            "validation.sky_fields.sources.verified",
            rows=manifest["catalog_contract"]["rows"],
            catalog_sha256=manifest["catalog_contract"]["catalog"]["sha256"],
        )
        for key, value in overrides.items():
            settings.set(key, value)
        if any(settings.get(key) != value for key, value in overrides.items()):
            raise RuntimeError("sky renderer overrides did not take effect")
        required = None
        if settings.get("/rtx/rendermode") == "PathTracing":
            required = knob("OBS_SKY_FIELD_RENDER_SAMPLES", int(settings.get("/rtx/pathtracing/totalSpp")))
            if not 0 < required <= np.iinfo(np.uint32).max:
                raise ValueError("sky samples must fit the installed positive UInt accumulation cap")
            settings.set("/rtx/pathtracing/totalSpp", required)
            state.product.GetPrim().CreateAttribute(cap.GetName(), Sdf.ValueTypeNames.UInt).Set(required)
        state.suspend()
        add_aov_to_viewport(r.view, "HdrColor")
        r.sky_enhanced = False
        r.set_exposure("dark_sky")
        expected_exposure = [knob("OBS_DARK_SKY_FNUMBER", 2.8), knob("OBS_DARK_SKY_ISO", 1600.0), knob("OBS_DARK_SKY_EXPOSURE_S", 1.0)]
        for attr, value in zip(state.camera_attrs, expected_exposure, strict=False):
            expected = float(np.float32(value)) if attr.GetTypeName() == Sdf.ValueTypeNames.Float else value
            if attr.Get() != expected:
                raise RuntimeError("sky camera exposure did not take effect")
        for key, attr in zip(exposure_keys, state.camera_attrs, strict=False):
            settings.set(key, attr.Get())
        if any(settings.get(key) != attr.Get() for key, attr in zip(exposure_keys, state.camera_attrs, strict=False)):
            raise RuntimeError("sky renderer exposure did not take effect")
        matrix = np.asarray(r.ref.sky_rotation())
        manifest["icrs_to_scene"] = matrix.tolist()
        for planned in plan:
            guard.check()
            lon, lat = np.radians([planned["ra_deg"], planned["dec_deg"]])
            direction = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
            r.rotation = matrix @ look_rotation(np.zeros(3), direction, [0, 1, 0])
            r.target = r.eye + matrix @ direction * knob("OBS_SKY_LOOK_DISTANCE_M", 1e13)
            r.camera_owned = True
            focal = r.camera.GetHorizontalApertureAttr().Get() / (2 * np.tan(np.deg2rad(planned["horizontal_fov_deg"]) / 2))
            r.camera.GetFocalLengthAttr().Set(focal)
            r._render()
            guard.camera_ready()
            expected_camera = camera_contract(r)
            state.suspend()
            r.sky.suspended = False
            try:
                r.sky.update(force=True)
            finally:
                r.sky.suspended = True
            sky = r.sky.state()
            if (
                sky["exposure_gain"] != 1.0
                or sky["catalog_sha256"] != manifest["catalog_contract"]["radiometry"]["sha256"]
                or sky["rendered_et"] != r.snapshot["et"]
            ):
                raise RuntimeError("sky raster source, exposure or epoch differs")
            raster = r.sky.pixels.numpy()
            radiance_path = root / f"{len(cases):03d}_input.npz"
            temporary = radiance_path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, rgba=raster)
            temporary.replace(radiance_path)
            wanted = {
                "type": "backplate",
                "texture:path": settings.get("/rtx/background/source/texture/path"),
                "texture:colorSpace": "lin_rec709",
                "texture:textureMode": "clamp",
                "texture:luminanceScale": 1.0,
            }
            applied = state.observed()
            observations = []
            product_ready = False

            def observe(phase, require_product=False):
                nonlocal product_ready
                guard.check()
                verify_camera(r, guard, expected_camera)
                state.verify(applied)
                background = state.background()
                matched = background == wanted
                if require_product or product_ready:
                    state.verify_background(wanted)
                product_ready = product_ready or matched
                if required is not None and (settings.get("/rtx/pathtracing/totalSpp") != required or cap.Get() != required):
                    raise RuntimeError("sky accumulation cap changed")
                if (
                    required is not None
                    and phase in ("before capture", "capture completed", "writer completed")
                    and r.view.frame_info.get("progression") != required
                ):
                    raise RuntimeError("sky capture occurred before declared accumulation")
                observations.append(
                    {
                        "phase": phase,
                        "frame_number": r.view.frame_info.get("frame_number"),
                        "accumulated_samples": r.view.frame_info.get("progression"),
                        "world_visibility": str(state.world.ComputeVisibility()),
                        "render_product_path": str(state.product.GetPath()),
                        "background": background,
                        "product_matches": matched,
                    }
                )

            readiness = FieldReadiness(
                r.view.frame_info, max(knob("OBS_SKY_FIELD_SETTLE_FRAMES", 24), required or 0), required, knob("OBS_SKY_FIELD_RENDER_STALL_S", 30.0)
            )
            reported = time.perf_counter()
            complete = False
            while not complete:
                await app.next_update_async()
                observe("settle")
                complete = readiness.update(r.view.frame_info)
                if time.perf_counter() - reported >= knob("OBS_SKY_FIELD_PROGRESS_S", 5.0):
                    reported = time.perf_counter()
                    r.activity.emit("validation.sky_fields.rendering", case=planned, **readiness.state())
            observe("before capture", True)
            path = root / f"{len(cases):03d}.exr"
            native = await capture.capture_hdr(r.view, path, app, observe, reader, MultiAOVFileCapture, TextureFormat)
            width, height = map(int, r.view.resolution)
            cases.append(
                {
                    **planned,
                    "path": str(path),
                    "sha256": sha256(path),
                    "native_capture": native,
                    "input_radiance": str(radiance_path),
                    "input_sha256": sha256(radiance_path),
                    "width": width,
                    "height": height,
                    "camera_contract": expected_camera,
                    "actual_horizontal_fov_deg": float(
                        np.degrees(2 * np.arctan(r.camera.GetHorizontalApertureAttr().Get() / (2 * r.camera.GetFocalLengthAttr().Get())))
                    ),
                    "observer_icrs_m": (matrix.T @ r.eye).tolist(),
                    "icrs_to_camera": (r.rotation.T @ matrix).tolist(),
                    "jd_tdb": r.snapshot["clock"]["jd_tdb"],
                    "linear_exposure_scale": r.camera.ComputeLinearExposureScale(),
                    "sky": sky,
                    "applied_controls": applied,
                    "isolation": state.verify_background(wanted),
                    "isolation_observations": observations,
                    "readiness": readiness.state(),
                    "frame_info": {key: value for key, value in r.view.frame_info.items() if key != "metadata"},
                }
            )
            atomic_json(root / "manifest.json", manifest)
            r.activity.emit("validation.sky_fields.progress", completed=len(cases), planned=len(plan), path=str(path))
        manifest["status"] = "captures ready; restoration pending"
    except BaseException as exc:
        failure = exc
        manifest["status"] = "cancelled" if isinstance(exc, asyncio.CancelledError) else "interrupted" if guard.interrupted else "failed"
        manifest["primary_error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if future is not None:
            future.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
        errors = []

        def cleanup(label, operation):
            try:
                return operation()
            except BaseException as exc:
                errors.append(f"{label}: {type(exc).__name__}: {exc}")

        def restore_camera():
            r.sky_enhanced = enhanced
            if guard.interrupted:
                for prop in camera_properties:
                    state.release_property(prop)
            else:
                for key, value in camera.items():
                    setattr(r, key, value)
                r.camera_owned = True
                try:
                    with Usd.EditContext(r.stage, state.edit_target):
                        r._render()
                finally:
                    r.camera_owned = owned

        cleanup("camera restoration", restore_camera)
        manifest["restoration"] = cleanup("owned state restoration", state.restore)
        try:
            if errors:
                raise RuntimeError(str(errors))
            if not guard.interrupted:
                guard.camera_ready()
            readiness = FieldReadiness(r.view.frame_info, knob("OBS_SKY_FIELD_SETTLE_FRAMES", 24), None, knob("OBS_SKY_FIELD_RENDER_STALL_S", 30.0))
            restored = False
            last_error = None
            while not restored:
                await app.next_update_async()
                try:
                    manifest["restoration_readback"] = state.verify_restored()
                    restored = True
                except RuntimeError as exc:
                    last_error = exc
                if readiness.update(r.view.frame_info) and not restored:
                    raise RuntimeError(f"sky restoration did not settle: {last_error}")
            if failure is None:
                guard.check()
                manifest["status"] = "captures complete"
            manifest["restored_at"] = utc()
        except BaseException as exc:
            manifest["status"] = "restoration failed"
            manifest["restoration_error"] = f"{type(exc).__name__}: {exc}"
            if failure is None:
                raise
        finally:
            manifest["physical_snapshot_preserved"] = r.snapshot is guard.snapshot
            manifest["interrupted"] = guard.interrupted
            atomic_json(root / "manifest.json", manifest)
    print(f"Native sky field captures complete cases={len(cases)} path={root}/manifest.json", flush=True)
    return root / "manifest.json"


if not globals().get("OBS_CALIBRATION_LIBRARY", False):
    from observatory.runtime import Runtime

    validation_task = Runtime.active_instance.track_task(check(), "native_sky_field_validation")
