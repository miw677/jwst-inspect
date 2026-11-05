"""Own temporary calibration opinions without changing ancestor or operator state."""

import math
import struct
import time
from numbers import Integral

from pxr import Sdf, Usd, UsdGeom, UsdRender

from .common import knob


class CalibrationState:
    def __init__(self, runtime, settings, setting_keys, visibility_roots=None):
        self.runtime = runtime
        self.settings = settings
        self.saved = {key: settings.get(key) for key in setting_keys}
        self.camera_attrs = [
            runtime.camera.GetExposureFStopAttr(),
            runtime.camera.GetExposureIsoAttr(),
            runtime.camera.GetExposureTimeAttr(),
            runtime.camera.GetExposureResponsivityAttr(),
        ]
        self.world = UsdGeom.Imageable(runtime.stage.GetPrimAtPath("/World"))
        self.product = UsdRender.Product(runtime.stage.GetPrimAtPath(runtime.view.render_product_path))
        self.visibility = [UsdGeom.Imageable(runtime.stage.GetPrimAtPath(path)) for path in (["/World"] if visibility_roots is None else visibility_roots)]
        if any(not item for item in self.visibility):
            raise ValueError("calibration isolation paths must be Imageable prims")
        self.sky_suspended = runtime.sky.suspended
        self.edit_target = runtime.stage.GetEditTarget()
        self.layer = self.edit_target.GetLayer()
        self.backup = Sdf.Layer.CreateAnonymous()
        self.properties = {}
        for prop in [*self.camera_attrs, *[item.GetVisibilityAttr() for item in self.visibility], self.product.GetOrderedVarsRel()]:
            self.retain_property(prop)
        self.original_background = self.background()
        self.restored_settings = None

    def retain_property(self, prop):
        if str(prop.GetPath()) in self.properties:
            return
        path = self.edit_target.MapToSpecPath(prop.GetPath())
        present = bool(self.layer.GetPropertyAtPath(path))
        self.properties[str(prop.GetPath())] = (prop, path, present)
        if present:
            Sdf.CreatePrimInLayer(self.backup, path.GetPrimPath())
            if not Sdf.CopySpec(self.layer, path, self.backup, path):
                raise RuntimeError(f"cannot retain calibration property: {path}")

    def release_property(self, prop):
        self.properties.pop(str(prop.GetPath()), None)

    def restore_property(self, prop):
        prop, path, present = self.properties[str(prop.GetPath())]
        if present:
            if not Sdf.CopySpec(self.backup, path, self.layer, path):
                raise RuntimeError(f"cannot restore calibration property: {path}")
        else:
            with Usd.EditContext(self.runtime.stage, self.edit_target):
                prop.GetPrim().RemoveProperty(prop.GetName())

    def property_text(self, layer, path):
        fragment = Sdf.Layer.CreateAnonymous()
        Sdf.CreatePrimInLayer(fragment, path.GetPrimPath())
        if not Sdf.CopySpec(layer, path, fragment, path):
            raise RuntimeError(f"cannot verify calibration property: {path}")
        return fragment.ExportToString()

    def verify_properties(self):
        for prop, path, present in self.properties.values():
            if bool(self.layer.GetPropertyAtPath(path)) != present or (
                present and self.property_text(self.layer, path) != self.property_text(self.backup, path)
            ):
                raise RuntimeError(f"calibration property restoration differs: {path}")

    def suspend(self):
        self.runtime.sky.suspended = True
        for item in self.visibility:
            item.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        if any(item.ComputeVisibility() != UsdGeom.Tokens.invisible for item in self.visibility):
            raise RuntimeError("calibration World visibility isolation did not take effect")

    def observed(self):
        r = self.runtime
        return {
            "settings": {key: self.settings.get(key) for key in self.saved},
            "camera_exposure": {attr.GetName(): attr.Get() for attr in self.camera_attrs},
            "sky_suspended": r.sky.suspended,
            "world_visibility": str(self.world.ComputeVisibility()),
            "hidden_visibility": {str(item.GetPath()): str(item.ComputeVisibility()) for item in self.visibility},
            "edit_layer": r.stage.GetEditTarget().GetLayer().identifier,
            "render_product_path": str(r.view.render_product_path),
            "camera_path": str(r.view.camera_path),
            "resolution": list(r.view.resolution),
        }

    def verify(self, expected):
        observed = self.observed()
        if any(value != "invisible" for value in observed["hidden_visibility"].values()):
            raise RuntimeError("calibration World visibility isolation was lost")
        if observed != expected:
            raise RuntimeError(f"calibration controls changed: expected={expected} actual={observed}")
        return observed

    def background(self):
        values = {}
        for name in ("type", "texture:path", "texture:colorSpace", "texture:textureMode", "texture:luminanceScale"):
            value = self.product.GetPrim().GetAttribute("omni:rtx:background:source:" + name).Get()
            values[name] = value.path if isinstance(value, Sdf.AssetPath) else value
        return values

    def verify_background(self, expected):
        observed = self.background()
        if observed != expected:
            raise RuntimeError(f"calibration render-product background differs: expected={expected} actual={observed}")
        return {
            "verified": True,
            "world_visibility": str(self.world.ComputeVisibility()),
            "render_product_path": str(self.product.GetPath()),
            "background": observed,
        }

    def restore(self):
        failures = []

        def restore_one(label, operation):
            try:
                operation()
            except BaseException as exc:
                failures.append(f"{label}: {type(exc).__name__}: {exc}")

        for prop, path, present in self.properties.values():
            restore_one(str(prop.GetPath()), lambda prop=prop: self.restore_property(prop))
        for key, value in self.saved.items():
            restore_one(key, lambda key=key, value=value: self.settings.destroy_item(key) if value is None else self.settings.set(key, value))
        self.runtime.sky.suspended = self.sky_suspended
        before_sky = {key: self.settings.get(key) for key in self.saved}
        if before_sky != self.saved:
            failures.append(f"calibration settings restoration differs: expected={self.saved} actual={before_sky}")
        restore_one("property readback", self.verify_properties)
        restore_one("sky update", lambda: self.runtime.sky.update(force=True))
        after_sky = {key: self.settings.get(key) for key in self.saved}
        changed = {key: value for key, value in after_sky.items() if value != before_sky[key]}
        if any(not key.startswith("/rtx/background/") for key in changed):
            failures.append(f"calibration sky restoration changed unrelated controls: {changed}")
        if self.runtime.sky.suspended != self.sky_suspended:
            failures.append("calibration sky suspension was not restored")
        self.restored_settings = after_sky
        if failures:
            raise RuntimeError(f"calibration restoration failed: {failures}")
        return {
            "property_specs_verified": True,
            "settings_verified_before_sky": before_sky,
            "settings_after_sky": after_sky,
            "sky_republication_changes": changed,
            "sky_suspended": self.runtime.sky.suspended,
        }

    def verify_restored(self):
        self.verify_properties()
        actual = {key: self.settings.get(key) for key in self.saved}
        if actual != self.restored_settings or self.runtime.sky.suspended != self.sky_suspended:
            raise RuntimeError("calibration restored settings or sky ownership changed during cleanup")
        prefix = "/rtx/background/source/"
        wanted = dict(self.original_background)
        mapping = {"type": {1: "backplate"}, "texture:colorSpace": {1: "lin_rec709"}, "texture:textureMode": {2: "clamp"}}
        for name in ("type", "texture:path", "texture:colorSpace", "texture:textureMode", "texture:luminanceScale"):
            key = prefix + name.replace(":", "/")
            value = actual[key]
            if value == self.saved[key]:
                continue
            if name in mapping and value not in mapping[name]:
                raise RuntimeError(f"unsupported restored background token: {key}={value}")
            wanted[name] = mapping.get(name, {}).get(value, value)
        return {"property_specs_verified": True, "settings_verified": True, "product": self.verify_background(wanted)}


class ChapterAccumulation:
    def __init__(self, frame_info, samples, clock=None):
        self.samples = int(samples)
        self.clock = clock or time.perf_counter
        self.previous = frame_info.get("frame_number")
        self.started = self.clock()
        self.last_frame = self.last_progress = self.started
        self.frames = 0
        self.highwater = 0
        self.actual = None
        self.required_frames = knob("OBS_DARK_CHAPTER_SETTLE_FRAMES", 24)
        self.stall = knob("OBS_DARK_CHAPTER_STALL_S", 30.0)
        if self.samples <= 0 or self.required_frames <= 0 or not math.isfinite(self.stall) or self.stall <= 0:
            raise ValueError("dark chapter readiness controls must be positive")

    def update(self, frame_info):
        now = self.clock()
        frame = frame_info.get("frame_number")
        value = frame_info.get("progression")
        if frame is None:
            raise RuntimeError("dark chapter lacks a rendered frame counter")
        if frame != self.previous:
            self.previous = frame
            self.frames += 1
            self.last_frame = now
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise RuntimeError(f"dark chapter lacks a valid accumulated sample count: {value}")
        self.actual = value
        if self.highwater < value <= self.samples:
            self.highwater = value
            self.last_progress = now
        if now - self.last_frame > self.stall:
            raise RuntimeError("dark chapter renderer stopped producing frames")
        if value != self.samples and now - self.last_progress > self.stall:
            raise RuntimeError("dark chapter accumulation stalled; a moving scene may keep resetting samples; physical time was not changed")
        return self.frames >= self.required_frames and value == self.samples

    def state(self):
        return {"rendered_frames": self.frames, "required_frames": self.required_frames, "accumulated_samples": self.actual, "required_samples": self.samples}


class DarkSkyChapter:
    def __init__(self, runtime, settings):
        self.runtime = runtime
        self.settings = settings
        self.groups = []
        self.closed = False
        self.enhanced = runtime.sky_enhanced
        self.product_path = str(runtime.view.render_product_path)
        self.camera_path = str(runtime.view.camera_path)
        self.resolution = list(runtime.view.resolution)
        self.readiness = None
        if runtime.sky.suspended or self.camera_path != str(runtime.camera.GetPath()):
            raise RuntimeError("dark chapter requires the active operator camera and live catalog sky")
        self.backup = CalibrationState(runtime, settings, [], visibility_roots=[])
        self.backup.properties.clear()
        self.backup.edit_target = Usd.EditTarget(runtime.stage.GetSessionLayer())
        self.backup.layer = self.backup.edit_target.GetLayer()
        product = self.backup.product.GetPrim()
        self.samples = knob("OBS_DARK_CHAPTER_SAMPLES", 512)
        if not 0 < self.samples <= 2**32 - 1:
            raise ValueError("dark chapter sample cap must fit the registered positive UInt")
        self._group({"/rtx/rendermode": "PathTracing"}, [(product.GetAttribute("omni:rtx:rendermode"), Sdf.ValueTypeNames.Token, "PathTracing")])
        self._group(
            {"/rtx/raytracing/fp32Target": True, "/rtx/rtpt/fp32Target": True},
            [(product.GetAttribute("omni:rtx:rt:fp32Target"), Sdf.ValueTypeNames.Bool, True)],
        )
        self._group({"/rtx/pathtracing/totalSpp": self.samples}, [(product.GetAttribute("omni:rtx:pt:samplesPerPixel"), Sdf.ValueTypeNames.UInt, self.samples)])
        self._group({"/rtx/pathtracing/radianceBias": 0.0}, [])
        self._group(
            {"/rtx/pathtracing/optixDenoiser/enabled": False}, [(product.GetAttribute("omni:rtx:pt:denoising:enabled"), Sdf.ValueTypeNames.Bool, False)]
        )
        self._group({"/rtx/post/lensFlares/enabled": False}, [(product.GetAttribute("omni:rtx:post:bloom:enabled"), Sdf.ValueTypeNames.Bool, False)])
        values = [
            knob("OBS_DARK_SKY_FNUMBER", 2.8),
            knob("OBS_DARK_SKY_ISO", 1600.0),
            knob("OBS_DARK_SKY_EXPOSURE_S", 1.0),
            runtime.camera.GetExposureResponsivityAttr().Get(),
        ]
        if any(value is None or not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("dark chapter physical exposure controls must be finite and positive")
        for attr, name, value in zip(self.backup.camera_attrs, ("fNumber", "filmIso", "exposureTime", "responsivity"), values, strict=False):
            self._group({"/rtx/post/tonemap/" + name: value}, [(attr, attr.GetTypeName(), value)])
        self.before = {
            "settings": {key: value for group in self.groups for key, value in group["before"].items()},
            "camera_path": self.camera_path,
            "resolution": self.resolution,
            "enhanced": self.enhanced,
            "physical_et": runtime.snapshot["et"],
        }

    def _group(self, settings, properties):
        if any(self.settings.get(key) is None for key in settings):
            raise RuntimeError(f"dark chapter renderer controls are unavailable: {list(settings)}")
        for attr, dtype, value in properties:
            if not attr or attr.GetTypeName() != dtype:
                raise RuntimeError(f"dark chapter product or camera property is unavailable: {attr}")
            self.backup.retain_property(attr)
        self.groups.append(
            {
                "settings": settings,
                "properties": properties,
                "before": {key: self.settings.get(key) for key in settings},
                "property_before": [attr.Get() for attr, _, _ in properties],
                "written": None,
            }
        )

    def _property_state(self, attr):
        path = self.backup.edit_target.MapToSpecPath(attr.GetPath())
        present = bool(self.backup.layer.GetPropertyAtPath(path))
        return {"present": present, "text": self.backup.property_text(self.backup.layer, path) if present else None, "value": attr.Get()}

    def _observed(self, group):
        return {
            "settings": {key: self.settings.get(key) for key in group["settings"]},
            "properties": [self._property_state(attr) for attr, _, _ in group["properties"]],
        }

    def apply(self):
        for group in self.groups:
            try:
                with Usd.EditContext(self.runtime.stage, self.backup.edit_target):
                    for attr, dtype, value in group["properties"]:
                        if not attr.Set(value):
                            raise RuntimeError(f"dark chapter property write refused: {attr.GetPath()}")
                for key, value in group["settings"].items():
                    if group["properties"]:
                        value = group["properties"][0][0].Get()
                    self.settings.set(key, value)
            finally:
                group["written"] = self._observed(group)
            for attr, dtype, value in group["properties"]:
                expected = struct.unpack("f", struct.pack("f", value))[0] if dtype == Sdf.ValueTypeNames.Float else value
                if attr.Get() != expected:
                    raise RuntimeError(f"dark chapter property did not take effect: {attr.GetPath()}")
            if any(self.settings.get(key) != (group["properties"][0][0].Get() if group["properties"] else value) for key, value in group["settings"].items()):
                raise RuntimeError("dark chapter renderer setting did not take effect")
        self.runtime.sky_enhanced = False
        self.verify()
        return self.state()

    def verify(self):
        r = self.runtime
        if str(r.view.render_product_path) != self.product_path or str(r.view.camera_path) != self.camera_path or list(r.view.resolution) != self.resolution:
            raise RuntimeError("dark chapter camera, product or resolution changed")
        if r.sky.suspended or r.sky_enhanced:
            raise RuntimeError("dark chapter physical catalog sky was changed")
        for group in self.groups:
            if group["written"] is not None and self._observed(group) != group["written"]:
                raise RuntimeError("dark chapter render or exposure controls were changed externally")

    def arrived(self):
        self.verify()
        self.readiness = ChapterAccumulation(self.runtime.view.frame_info, self.samples)

    def update(self):
        self.verify()
        return self.readiness.update(self.runtime.view.frame_info)

    def state(self):
        return {
            "renderer": "PathTracing",
            "fp32_requested": True,
            "samples": self.samples,
            "settings": {key: self.settings.get(key) for group in self.groups for key in group["settings"]},
            "product": {
                attr.GetName(): attr.Get() for group in self.groups for attr, _, _ in group["properties"] if attr.GetPrim() == self.backup.product.GetPrim()
            },
            "physical_exposure": {attr.GetName(): attr.Get() for attr in self.backup.camera_attrs},
            "readiness": self.readiness.state() if self.readiness else None,
            "foreground": "live scene remains visible; no isolation or fill light",
            "physical_et": self.runtime.snapshot["et"],
            "scope": "render readiness only; callback precision, foreground occultation and radiometry require native evidence",
        }

    def restore(self):
        if self.closed:
            return self.restoration
        errors = []
        preserved = []
        restored = []
        for index, group in enumerate(self.groups):
            if group["written"] is None:
                continue
            try:
                external = False
                property_changed = False
                for number, (attr, _, _) in enumerate(group["properties"]):
                    observed = self._property_state(attr)
                    written = group["written"]["properties"][number]
                    if any(observed[key] != written[key] for key in ("present", "text")):
                        external = True
                        property_changed = True
                        continue
                    self.backup.restore_property(attr)
                    _, path, present = self.backup.properties[str(attr.GetPath())]
                    if bool(self.backup.layer.GetPropertyAtPath(path)) != present or (
                        present and self.backup.property_text(self.backup.layer, path) != self.backup.property_text(self.backup.backup, path)
                    ):
                        raise RuntimeError(f"dark chapter authored property restoration differs: {path}")
                    if attr.Get() != group["property_before"][number]:
                        external = True
                        property_changed = True
                for key, value in group["before"].items():
                    if self.settings.get(key) != group["written"]["settings"][key]:
                        external = True
                        continue
                    if property_changed:
                        value = group["properties"][0][0].Get()
                        if key == "/rtx/rendermode":
                            value = {"Real-Time Path-Tracing": "RealTimePathTracing"}.get(value, value)
                    self.settings.set(key, value)
                    if self.settings.get(key) != value:
                        raise RuntimeError("dark chapter setting restoration did not take effect")
                (preserved if external else restored).append(index)
            except BaseException as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        if self.runtime.sky_enhanced is False:
            self.runtime.sky_enhanced = self.enhanced
        self.restoration = {
            "restored_groups": restored,
            "preserved_external_groups": preserved,
            "errors": errors,
            "physical_et": self.runtime.snapshot["et"],
            "camera_pose_restored": False,
            "physical_state_modified": False,
        }
        self.closed = True
        if errors:
            raise RuntimeError(f"dark chapter restoration failed: {errors}")
        return self.restoration
