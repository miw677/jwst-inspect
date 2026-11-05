"""Compare an explicitly photometric material with an exposure-scaled native backplate."""

import hashlib
import time
import uuid
from pathlib import Path

import carb
import numpy as np
import omni.kit.app
import omni.ui as ui
import warp as wp
from omni.kit.viewport.utility import add_aov_to_viewport, capture_viewport_to_file
from pxr import Gf, Sdf, Usd, UsdGeom, UsdRender, UsdShade

from observatory.calibration import CalibrationGuard
from observatory.common import atomic_json, knob, sha256, utc


class RadiometryState:
    def __init__(self, runtime, settings):
        self.runtime = runtime
        self.settings = settings
        keys = [
            "/rtx/background/source/type",
            "/rtx/background/source/texture/path",
            "/rtx/background/source/texture/colorSpace",
            "/rtx/background/source/texture/textureMode",
            "/rtx/background/source/texture/luminanceScale",
            "/rtx/rendermode",
            "/rtx/post/tonemap/fNumber",
            "/rtx/post/tonemap/filmIso",
            "/rtx/post/tonemap/exposureTime",
            "/rtx/post/tonemap/responsivity",
        ]
        self.saved = {key: settings.get(key) for key in keys}
        self.attrs = [
            runtime.camera.GetExposureFStopAttr(),
            runtime.camera.GetExposureIsoAttr(),
            runtime.camera.GetExposureTimeAttr(),
            runtime.camera.GetExposureResponsivityAttr(),
        ]
        self.visibility = UsdGeom.Imageable(runtime.stage.GetPrimAtPath("/World")).GetVisibilityAttr()
        self.product = UsdRender.Product(runtime.stage.GetPrimAtPath(runtime.view.render_product_path))
        self.sky_suspended = runtime.sky.suspended
        self.edit_target = runtime.stage.GetEditTarget()
        self.layer = self.edit_target.GetLayer()
        self.backup = Sdf.Layer.CreateAnonymous()
        self.properties = {}
        for prop in [*self.attrs, self.visibility, self.product.GetOrderedVarsRel()]:
            path = self.edit_target.MapToSpecPath(prop.GetPath())
            present = bool(self.layer.GetPropertyAtPath(path))
            self.properties[str(prop.GetPath())] = (prop, path, present)
            if present:
                Sdf.CreatePrimInLayer(self.backup, path.GetPrimPath())
                if not Sdf.CopySpec(self.layer, path, self.backup, path):
                    raise RuntimeError(f"cannot retain radiometry property: {path}")

    def restore_property(self, prop):
        prop, path, present = self.properties[str(prop.GetPath())]
        if present:
            if not Sdf.CopySpec(self.backup, path, self.layer, path):
                raise RuntimeError(f"cannot restore radiometry property: {path}")
        else:
            with Usd.EditContext(self.runtime.stage, self.edit_target):
                prop.GetPrim().RemoveProperty(prop.GetName())

    def suspend(self):
        self.runtime.sky.suspended = True
        self.visibility.Set("invisible")
        if self.world_visibility() != "invisible":
            raise RuntimeError("radiometry world visibility isolation did not take effect")

    def world_visibility(self):
        return str(UsdGeom.Imageable(self.runtime.stage.GetPrimAtPath("/World")).ComputeVisibility())

    def product_background(self):
        prim = self.product.GetPrim()
        values = {}
        for name in ("type", "texture:path", "texture:colorSpace", "texture:textureMode", "texture:luminanceScale"):
            value = prim.GetAttribute("omni:rtx:background:source:" + name).Get()
            values[name] = value.path if isinstance(value, Sdf.AssetPath) else value
        return values

    def verify_product_background(self, expected):
        prefix = "/rtx/background/source/"
        wanted = {
            "type": "backplate",
            "texture:path": expected[prefix + "texture/path"],
            "texture:colorSpace": "lin_rec709",
            "texture:textureMode": "clamp",
            "texture:luminanceScale": expected[prefix + "texture/luminanceScale"],
        }
        observed = self.product_background()
        if observed != wanted:
            raise RuntimeError(f"radiometry render-product background differs: expected={wanted} actual={observed}")
        return {"world_visibility": self.world_visibility(), "render_product_path": str(self.product.GetPath()), "background": observed, "verified": True}

    def observed(self):
        return {
            "settings": {key: self.settings.get(key) for key in self.saved},
            "camera": {attr.GetName(): attr.Get() for attr in self.attrs},
            "sky_suspended": self.runtime.sky.suspended,
            "edit_layer": self.runtime.stage.GetEditTarget().GetLayer().identifier,
            "world_visibility": self.world_visibility(),
        }

    def verify(self, expected):
        actual = self.observed()
        if actual["world_visibility"] != "invisible":
            raise RuntimeError(f"radiometry world visibility isolation was lost: {actual['world_visibility']}")
        if actual != expected:
            raise RuntimeError(f"radiometry controls changed during capture: expected={expected} actual={actual}")
        return actual

    def restore(self, path):
        failures = []

        def restore_one(label, operation):
            try:
                operation()
            except BaseException as exc:
                failures.append(f"{label}: {type(exc).__name__}: {exc}")

        def remove_diagnostic():
            with Usd.EditContext(self.runtime.stage, self.edit_target):
                self.runtime.stage.RemovePrim(path)

        restore_one("diagnostic prim", remove_diagnostic)
        restore_one("render variables", lambda: self.restore_property(self.product.GetOrderedVarsRel()))
        for attr in self.attrs:
            restore_one(str(attr.GetName()), lambda attr=attr: self.restore_property(attr))
        for key, value in self.saved.items():
            restore_one(key, lambda key=key, value=value: self.settings.destroy_item(key) if value is None else self.settings.set(key, value))
        restore_one("world visibility", lambda: self.restore_property(self.visibility))
        self.runtime.sky.suspended = self.sky_suspended
        before_sky = {key: self.settings.get(key) for key in self.saved}
        if before_sky != self.saved:
            failures.append(f"settings restoration readback differs: expected={self.saved} actual={before_sky}")

        def property_text(layer, path):
            fragment = Sdf.Layer.CreateAnonymous()
            Sdf.CreatePrimInLayer(fragment, path.GetPrimPath())
            if not Sdf.CopySpec(layer, path, fragment, path):
                raise RuntimeError(f"cannot verify restored property: {path}")
            return fragment.ExportToString()

        def verify_properties():
            for prop, spec_path, present in self.properties.values():
                if bool(self.layer.GetPropertyAtPath(spec_path)) != present or (
                    present and property_text(self.layer, spec_path) != property_text(self.backup, spec_path)
                ):
                    raise RuntimeError(f"property restoration readback differs: {spec_path}")
            if self.layer.GetPrimAtPath(self.edit_target.MapToSpecPath(Sdf.Path(path))):
                raise RuntimeError(f"diagnostic prim remains after restoration: {path}")

        restore_one("property readback", verify_properties)
        restore_one("sky update", lambda: self.runtime.sky.update(force=True))
        after_sky = {key: self.settings.get(key) for key in self.saved}
        changed = {key: value for key, value in after_sky.items() if value != before_sky[key]}
        if any(not key.startswith("/rtx/background/") for key in changed):
            failures.append(f"sky restoration changed non-background controls: {changed}")
        if self.runtime.sky.suspended != self.sky_suspended:
            failures.append("sky suspension restoration readback differs")
        if failures:
            raise RuntimeError(f"radiometry restoration failed: {failures}")
        return {
            "settings_verified_before_sky": before_sky,
            "settings_after_sky": after_sky,
            "sky_republication_changes": changed,
            "property_specs_verified": True,
            "sky_suspended": self.runtime.sky.suspended,
        }


async def check(runtime=None):
    if runtime is None:
        from observatory.runtime import Runtime

        runtime = Runtime.active_instance
    r = runtime
    settings = carb.settings.get_settings()
    app = omni.kit.app.get_app()
    if not r.first_frame or r.playing or r.transition or r.physics.future or r.tour or r.flyover or r.capture_hold or r.recorder.busy or r.recording.active:
        raise RuntimeError("radiometry diagnostic requires a ready settled paused snapshot with no capture")
    capture_id = uuid.uuid4().hex
    directory = r.root / "outputs/validation/radiometry" / r.session / capture_id
    directory.mkdir(parents=True, exist_ok=True)
    path = "/ObservatoryRadiometryDiagnostic"
    if r.stage.GetPrimAtPath(path):
        raise RuntimeError("radiometry diagnostic already exists")
    executed = globals().get("observatory_validation_source")
    if executed is None or hashlib.sha256(executed["text"].encode("utf-8")).hexdigest() != executed["sha256"]:
        raise RuntimeError("radiometry diagnostic requires exact execution-source provenance from the maintained runner")
    retained = directory / "native_radiometry_checks.py"
    retained.write_bytes(executed["text"].encode("utf-8"))
    analysis = Path(executed["path"]).parents[1] / "cli/validate/analyze_radiometry.py"
    retained_analysis = directory / analysis.name
    retained_analysis.write_bytes(analysis.read_bytes())
    state = RadiometryState(r, settings)
    camera_attrs = state.attrs
    guard = CalibrationGuard(r)
    guard.camera_ready()
    provider = ui.DynamicTextureProvider("observatory_radiometry_" + capture_id)
    captures = []
    gpu = None
    failure = None
    cases = [
        (float(aperture), float(luminance), float(iso), float(exposure))
        for aperture, luminance, iso, exposure in [
            row.split(":")
            for row in knob("OBS_RADIOMETRY_CASES", "16:1000:100:0.005,8:1000:100:0.005,16:10000:100:0.005,16:1000:400:0.005,16:1000:100:0.02").split(",")
        ]
    ]
    if not cases or not np.isfinite(cases).all() or np.any(np.array(cases) <= 0):
        raise ValueError("radiometry cases require finite positive exposure and luminance")
    manifest = {
        "schema": "observatory-native-radiometry-v3",
        "session": r.session,
        "identity": r.identity(),
        "status": "in progress",
        "started_at": utc(),
        "planned_cases": [list(case) for case in cases],
        "captures": captures,
        "sources": [
            {"path": str(retained), "sha256": executed["sha256"], "original_path": executed["path"]},
            {"path": str(retained_analysis), "sha256": sha256(retained_analysis), "original_path": str(analysis)},
        ],
        "material": "OmniSurface emission_mode=1, nit (cd/m2), verified installed MDL source",
        "purpose": "diagnostic calibration patch; no astronomical image claim",
    }
    atomic_json(directory / "manifest.json", manifest)
    try:
        state.suspend()
        patch = UsdGeom.Mesh.Define(r.stage, path + "/Patch")
        distance = float(r.camera.GetClippingRangeAttr().Get()[0]) * knob("OBS_RADIOMETRY_PATCH_NEAR_FACTOR", 10.0)
        width = distance * knob("OBS_RADIOMETRY_PATCH_FRACTION", 0.15)
        patch.CreatePointsAttr(
            [Gf.Vec3f(-width, -width, -distance), Gf.Vec3f(width, -width, -distance), Gf.Vec3f(width, width, -distance), Gf.Vec3f(-width, width, -distance)]
        )
        patch.CreateFaceVertexCountsAttr([4])
        patch.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        patch.CreateSubdivisionSchemeAttr("none")
        patch.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(r.camera_op.Get())
        material = UsdShade.Material.Define(r.stage, path + "/Material")
        shader = UsdShade.Shader.Define(r.stage, path + "/Material/Shader")
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
        for name, value in [("diffuse_reflection_weight", 0.0), ("specular_reflection_weight", 0.0), ("coat_weight", 0.0), ("emission_weight", 1.0)]:
            shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)
        shader.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0))
        shader.CreateInput("emission_mode", Sdf.ValueTypeNames.Int).Set(1)
        intensity = shader.CreateInput("emission_intensity", Sdf.ValueTypeNames.Float)
        material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(patch.GetPrim()).Bind(material)
        add_aov_to_viewport(r.view, "HdrColor")
        background = {
            "/rtx/background/source/texture/colorSpace": 1,
            "/rtx/background/source/texture/textureMode": 2,
            "/rtx/background/source/texture/luminanceScale": 1.0,
            "/rtx/background/source/type": 1,
            "/rtx/background/source/texture/path": "dynamic://observatory_radiometry_" + capture_id,
        }
        for index, (aperture, luminance, iso, exposure_time) in enumerate(cases):
            guard.check()
            for attr, value in zip(camera_attrs, [aperture, iso, exposure_time, 1.0], strict=False):
                attr.Set(value)
                expected_value = float(np.float32(value)) if attr.GetTypeName() == Sdf.ValueTypeNames.Float else value
                if attr.Get() != expected_value:
                    raise RuntimeError(f"radiometry camera exposure did not take effect: {attr.GetName()} expected={expected_value} actual={attr.Get()}")
            expected = {
                **background,
                **{
                    "/rtx/post/tonemap/" + name: value
                    for name, value in [("fNumber", aperture), ("filmIso", iso), ("exposureTime", exposure_time), ("responsivity", 1.0)]
                },
            }
            intensity.Set(luminance)
            scale = r.camera.ComputeLinearExposureScale()
            pixels = np.ones((2, 2, 4), dtype=np.float32)
            pixels[:, :, :3] = luminance * scale
            gpu = wp.array(pixels, dtype=wp.float32, device="cuda:0")
            provider.set_bytes_data_from_gpu(gpu.ptr, [2, 2], format=ui.TextureFormat.RGBA32_SFLOAT, strict=True)
            for key, value in expected.items():
                settings.set(key, value)
            observed = {key: settings.get(key) for key in expected}
            if observed != expected:
                raise RuntimeError(f"radiometry settings did not take effect: expected={expected} actual={observed}")
            applied = state.observed()
            for frame in range(knob("OBS_RADIOMETRY_SETTLE_FRAMES", 24)):
                await app.next_update_async()
                guard.check()
                state.verify(applied)
            isolation = state.verify_product_background(expected)
            filename = directory / f"{index:03d}.exr"
            result = await capture_viewport_to_file(r.view, str(filename), is_hdr=True, format_desc={"format": "exr", "compression": "zip"}).wait_for_result()
            guard.check()
            state.verify(applied)
            if state.verify_product_background(expected) != isolation:
                raise RuntimeError("radiometry isolation changed during capture")
            if "HdrColor" not in result:
                raise RuntimeError(f"radiometry capture missing HdrColor: {result}")
            started = time.perf_counter()
            while not filename.is_file() or not filename.stat().st_size:
                if time.perf_counter() - started > knob("OBS_CAPTURE_WRITE_STALL_S", 30.0):
                    raise RuntimeError("radiometry capture writer stalled")
                await app.next_update_async()
                guard.check()
                state.verify(applied)
            if state.verify_product_background(expected) != isolation:
                raise RuntimeError("radiometry isolation changed while waiting for the writer")
            captures.append(
                {
                    "path": str(filename),
                    "sha256": sha256(filename),
                    "case": [aperture, luminance, iso, exposure_time],
                    "luminance_cd_m2": luminance,
                    "linear_exposure_scale": scale,
                    "background_linear_rgb": pixels[0, 0, :3].tolist(),
                    "applied_controls": applied,
                    "isolation": isolation,
                    "background_settings": settings.get("/rtx/background"),
                    "camera": {a.GetName(): a.Get() for a in camera_attrs},
                    "settings": settings.get("/rtx/post/tonemap"),
                    "renderer": settings.get("/rtx/rendermode"),
                    "compositor_settings": {
                        key: settings.get(key)
                        for key in (
                            "/rtx/post/backgroundZeroAlpha",
                            "/rtx/post/registeredCompositing",
                            "/rtx/post/aa/op",
                            "/rtx/rtpt/fp32Target",
                            "/rtx/raytracing/fp32Target",
                        )
                    },
                    "product_compositor": {
                        a.GetName(): str(a.Get())
                        for a in state.product.GetPrim().GetAttributes()
                        if a.GetName().startswith(("omni:rtx:post:compositing:", "omni:rtx:post:registeredCompositing:"))
                    },
                    "frame_info": {k: v for k, v in r.view.frame_info.items() if k != "metadata"},
                }
            )
            atomic_json(directory / "manifest.json", manifest)
        manifest["status"] = "captures complete"
        atomic_json(directory / "manifest.json", manifest)
        print(f"Radiometry diagnostic ready captures={len(captures)} path={directory}/manifest.json", flush=True)
    except BaseException as exc:
        failure = exc
        manifest["status"] = "cancelled" if type(exc).__name__ == "CancelledError" else "interrupted" if guard.interrupted else "failed"
        atomic_json(directory / "failure.json", {"error": f"{type(exc).__name__}: {exc}", "status": manifest["status"], "captures": captures})
        raise
    finally:
        try:
            manifest["restoration"] = state.restore(path)
            manifest["restored_at"] = utc()
        except BaseException as exc:
            manifest["status"] = "restoration failed"
            manifest["restoration_error"] = f"{type(exc).__name__}: {exc}"
            if failure is None:
                raise
            manifest["primary_error"] = f"{type(failure).__name__}: {failure}"
        finally:
            manifest["physical_snapshot_preserved"] = r.snapshot is guard.snapshot
            manifest["interrupted"] = guard.interrupted
            atomic_json(directory / "manifest.json", manifest)
    return directory / "manifest.json"


if not globals().get("OBS_CALIBRATION_LIBRARY", False):
    from observatory.runtime import Runtime

    validation_task = Runtime.active_instance.track_task(check(), "native_radiometry_validation")
