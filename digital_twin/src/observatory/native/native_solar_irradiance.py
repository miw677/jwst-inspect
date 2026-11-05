"""Measure irradiance from the finite emissive Sun on an independent Lambertian target."""

import asyncio
import hashlib
import json
import os
import time
import traceback
import types
import uuid
from pathlib import Path

import carb
import numpy as np
import omni.kit.app
from omni.kit.viewport.utility import add_aov_to_viewport
from omni.kit.widget.viewport.capture import MultiAOVFileCapture
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender, UsdShade

from observatory.calibration import CalibrationGuard
from observatory.colorimetry import Colorimetry
from observatory.common import atomic_json, knob, sha256, utc
from observatory.frames import look_rotation
from observatory.runtime import Runtime
from observatory.solar import author, author_appearance, load_appearance, reference_irradiance


def optional_switch(name):
    value = os.environ.get(name)
    if value is None:
        return None
    if value not in ("0", "1"):
        raise ValueError(f"{name} requires 0 or 1, detected {value!r}")
    return value == "1"


def json_value(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, Sdf.AssetPath):
        return {"path": value.path, "resolved_path": value.resolvedPath}
    if isinstance(value, Sdf.Path):
        return str(value)
    if hasattr(value, "GetReal"):
        return [float(value.GetReal()), *map(float, value.GetImaginary())]
    if isinstance(value, np.generic):
        return value.item()
    try:
        return [json_value(item) for item in value]
    except TypeError:
        return str(value)


def stage_points(points_m, runtime):
    return ((np.asarray(points_m, dtype=float) - runtime.origin) @ runtime.frame_r / runtime.units).astype(np.float32)


def verify_settings(settings, expected):
    actual = {key: settings.get(key) for key in expected}
    if actual != expected:
        raise RuntimeError(f"solar settings restoration differs: expected={expected} actual={actual}")
    return actual


class SolarOpinions:
    def __init__(self, stage):
        self.stage = stage
        self.target = stage.GetEditTarget()
        self.backup = Sdf.Layer.CreateAnonymous()
        self.entries = []
        self.metadata = []
        self.absent_ancestors = []
        self.namespaces = []

    def retain_namespace(self, prim, prefix, target):
        layer = target.GetLayer()
        mapped = target.MapToSpecPath(prim.GetPath())
        spec = layer.GetPrimAtPath(mapped)
        names = {prop.name for prop in spec.properties if prop.name.startswith(prefix)} if spec else set()
        self.namespaces.append((prim.GetPath(), prefix, target, names))
        ancestor = prim.GetPath()
        while ancestor != Sdf.Path.absoluteRootPath:
            mapped_ancestor = target.MapToSpecPath(ancestor)
            if not layer.GetPrimAtPath(mapped_ancestor):
                self.absent_ancestors.append((layer, target, ancestor, mapped_ancestor))
            ancestor = ancestor.GetParentPath()
        for name in names:
            self.retain(prim.GetPath().AppendProperty(name), target)

    def retain_metadata(self, spec, key):
        self.metadata.append((spec, key, spec.HasInfo(key), spec.GetInfo(key) if spec.HasInfo(key) else None))

    def retain(self, path, target=None, prim=False):
        target = target or self.target
        layer = target.GetLayer()
        path = Sdf.Path(path)
        mapped = target.MapToSpecPath(path)
        if any(entry[0] == layer and entry[2] == mapped for entry in self.entries):
            return
        ancestor = path.GetParentPath() if prim else path.GetPrimPath()
        while ancestor != Sdf.Path.absoluteRootPath:
            mapped_ancestor = target.MapToSpecPath(ancestor)
            if not layer.GetPrimAtPath(mapped_ancestor):
                self.absent_ancestors.append((layer, target, ancestor, mapped_ancestor))
            ancestor = ancestor.GetParentPath()
        present = bool(layer.GetObjectAtPath(mapped))
        backup = Sdf.Path("/Saved" + str(len(self.entries)))
        if not prim:
            backup = backup.AppendProperty(path.name)
        if backup.GetParentPath() != Sdf.Path.absoluteRootPath:
            Sdf.CreatePrimInLayer(self.backup, backup.GetParentPath())
        if present and not Sdf.CopySpec(layer, mapped, self.backup, backup):
            raise RuntimeError(f"cannot retain solar opinion: {mapped}")
        self.entries.append((layer, target, mapped, path, backup, present, prim))

    def override_attribute(self, prim, name, type_name, value):
        if prim.GetStage() != self.stage:
            raise ValueError("solar diagnostic opinion belongs to another stage")
        target = Usd.EditTarget(self.stage.GetSessionLayer())
        path = prim.GetPath().AppendProperty(name)
        before = attribute_opinions(prim.GetAttribute(name))
        self.retain(path, target)
        with Usd.EditContext(self.stage, target):
            attr = prim.GetAttribute(name) or prim.CreateAttribute(name, type_name)
            if not attr.Clear() or not attr.Set(value):
                raise RuntimeError(f"cannot author solar diagnostic opinion: {path}")
        after = attribute_opinions(attr)
        if after["value"] != value:
            raise RuntimeError(f"solar diagnostic opinion did not take effect: {path}")
        return {"path": str(path), "target_layer": target.GetLayer().identifier, "before": before, "after": after}

    def restore(self):
        failures = []
        namespaces = [(path, prefix, target.GetLayer(), target.MapToSpecPath(path), names) for path, prefix, target, names in self.namespaces]

        def remove_prim(layer, path):
            if not layer.GetPrimAtPath(path):
                return
            edit = Sdf.BatchNamespaceEdit()
            edit.Add(path, Sdf.Path.emptyPath)
            if not layer.Apply(edit):
                raise RuntimeError(f"cannot remove owned prim spec: {path}")

        # Restore complete owned specs before downstream light registries receive one change notice.
        with Sdf.ChangeBlock():
            for path, prefix, layer, mapped, names in namespaces:
                try:
                    spec = layer.GetPrimAtPath(mapped)
                    for prop in list(spec.properties) if spec else ():
                        if prop.name.startswith(prefix) and prop.name not in names:
                            spec.RemoveProperty(prop)
                except BaseException as exc:
                    failures.append(f"namespace {path}:{prefix}: {type(exc).__name__}: {exc}")
            for spec, key, present, value in self.metadata:
                try:
                    spec.SetInfo(key, value) if present else spec.ClearInfo(key)
                except BaseException as exc:
                    failures.append(f"{key}: {type(exc).__name__}: {exc}")
            for layer, target, mapped, path, backup, present, prim in reversed(self.entries):
                try:
                    if present:
                        if not Sdf.CopySpec(self.backup, backup, layer, mapped):
                            raise RuntimeError("CopySpec returned false")
                    elif prim:
                        remove_prim(layer, mapped)
                    else:
                        prop = layer.GetPropertyAtPath(mapped)
                        if prop:
                            prop.owner.RemoveProperty(prop)
                except BaseException as exc:
                    failures.append(f"{layer.identifier}:{mapped}: {type(exc).__name__}: {exc}")
            for layer, target, path, mapped in sorted(self.absent_ancestors, key=lambda row: len(str(row[2])), reverse=True):
                spec = layer.GetPrimAtPath(mapped)
                if spec and not spec.properties and not spec.nameChildren and set(spec.ListInfoKeys()) <= {"specifier"} and spec.specifier == Sdf.SpecifierOver:
                    try:
                        remove_prim(layer, mapped)
                    except BaseException as exc:
                        failures.append(f"empty ancestor {mapped}: {type(exc).__name__}: {exc}")
        for layer, _, mapped, _, backup, present, _ in self.entries:
            try:
                if bool(layer.GetObjectAtPath(mapped)) != present:
                    raise RuntimeError("authored opinion presence changed")
                if present:
                    restored = Sdf.Layer.CreateAnonymous()
                    if backup.GetParentPath() != Sdf.Path.absoluteRootPath:
                        Sdf.CreatePrimInLayer(restored, backup.GetParentPath())
                    if not Sdf.CopySpec(layer, mapped, restored, backup):
                        raise RuntimeError("readback CopySpec returned false")
                    expected = Sdf.Layer.CreateAnonymous()
                    if backup.GetParentPath() != Sdf.Path.absoluteRootPath:
                        Sdf.CreatePrimInLayer(expected, backup.GetParentPath())
                    Sdf.CopySpec(self.backup, backup, expected, backup)
                    if restored.ExportToString() != expected.ExportToString():
                        raise RuntimeError("authored opinion differs on readback")
            except BaseException as exc:
                failures.append(f"{layer.identifier}:{mapped}: {type(exc).__name__}: {exc}")
        for spec, key, present, value in self.metadata:
            if (not spec and present) or (spec and (spec.HasInfo(key) != present or (present and spec.GetInfo(key) != value))):
                failures.append(f"metadata readback differs: {key}")
        for path, prefix, target, names in self.namespaces:
            spec = target.GetLayer().GetPrimAtPath(target.MapToSpecPath(path))
            actual = {prop.name for prop in spec.properties if prop.name.startswith(prefix)} if spec else set()
            if actual != names:
                failures.append(f"namespace property presence differs: {path}:{prefix}")
        if failures:
            raise RuntimeError(f"solar opinion restoration failed: {failures}")
        return {"property_and_render_var_specs_verified": True, "count": len(self.entries)}


def attribute_opinions(attr):
    if not attr:
        return {"value": None, "stack": []}
    return {
        "value": json_value(attr.Get()),
        "stack": [
            {"layer": spec.layer.identifier, "path": str(spec.path), "fields": {key: json_value(spec.GetInfo(key)) for key in spec.ListInfoKeys()}}
            for spec in attr.GetPropertyStack()
        ],
    }


def visibility_contract(prims, expected=None):
    rows = []
    expected = expected or {}
    for prim in prims:
        path = str(prim.GetPath())
        image = UsdGeom.Imageable(prim)
        ancestors = []
        ancestor = prim.GetParent()
        while ancestor and not ancestor.IsPseudoRoot():
            if ancestor.IsA(UsdGeom.Imageable):
                ancestors.append({"path": str(ancestor.GetPath()), "opinion": attribute_opinions(UsdGeom.Imageable(ancestor).GetVisibilityAttr())})
            ancestor = ancestor.GetParent()
        computed = str(image.ComputeVisibility())
        wanted = expected.get(path)
        rows.append(
            {
                "path": path,
                "local": attribute_opinions(image.GetVisibilityAttr()),
                "computed": computed,
                "expected": wanted,
                "matches": wanted is None or computed == wanted,
                "ancestors": ancestors,
            }
        )
    return {
        "prims": rows,
        "matches": all(row["matches"] for row in rows),
        "qualification": "Resolved USD visibility and authored ancestor opinions; internal RTX visibility buffers remain unobserved",
    }


def surface_visibility_override(opinions, sun, emitter, value):
    if value is None:
        return None
    if emitter != "sphere":
        raise ValueError("OBS_SOLAR_TEST_SURFACE_VISIBILITY requires the sphere diagnostic emitter")
    if type(value) is not bool:
        raise ValueError("solar surface visibility override must be a boolean or absent")
    token = UsdGeom.Tokens.inherited if value else UsdGeom.Tokens.invisible
    return opinions.override_attribute(sun, "visibility", Sdf.ValueTypeNames.Token, token)


def verify_surface_visibility(sun, value):
    if value is None:
        return
    expected = UsdGeom.Tokens.inherited if value else UsdGeom.Tokens.invisible
    if UsdGeom.Imageable(sun).GetVisibilityAttr().Get() != expected:
        raise RuntimeError("solar surface visibility override changed while capturing")


def geometry_contract(runtime, prims, expected):
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    result = {
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(runtime.stage),
        "origin_m": runtime.origin.tolist(),
        "frame_to_inertial": runtime.frame_r.tolist(),
        "expected_physical": expected,
        "objects": {},
        "qualification": "Fabric reads existing data without prefetch or synchronization; internal RTX buffers remain unobserved",
    }
    try:
        import omni.usd
        from usdrt import Usd as RtUsd

        context = omni.usd.get_context()
        if context.get_stage() != runtime.stage:
            raise RuntimeError("diagnostic and active USD stages differ")
        fabric = RtUsd.Stage.Attach(context.get_stage_id())
        result["fabric_attached"] = True
    except Exception as exc:
        fabric = None
        result["fabric_error"] = f"{type(exc).__name__}: {exc}"
    for label, prim in prims.items():
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
        local = np.zeros(3)
        if label == "plate":
            local = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float).mean(axis=0)
        world = np.r_[local, 1.0] @ matrix
        row = {
            "path": str(prim.GetPath()),
            "usd_world_matrix": matrix.tolist(),
            "usd_center_stage": world[:3].tolist(),
            "usd_center_physical_m": (runtime.origin + runtime.frame_r @ world[:3] * runtime.units).tolist(),
        }
        row["usd_visibility"] = {
            "local": attribute_opinions(UsdGeom.Imageable(prim).GetVisibilityAttr()),
            "computed": str(UsdGeom.Imageable(prim).ComputeVisibility()),
        }
        if label == "light":
            radius = prim.GetAttribute("inputs:radius").Get()
            row["usd_radius_stage"] = radius
            row["usd_radius_axes_m"] = (float(radius) * np.linalg.norm(matrix[:3, :3], axis=1) * runtime.units).tolist()
            row["usd_attributes"] = {
                attr.GetName(): {"value": json_value(attr.Get()), "authored": attr.HasAuthoredValueOpinion(), "type": str(attr.GetTypeName())}
                for attr in prim.GetAttributes()
            }
            row["usd_relationships"] = {rel.GetName(): list(map(str, rel.GetTargets())) for rel in prim.GetRelationships()}
        observed = {"available": False, "prefetch_from_usd": False}
        if fabric is not None:
            native = fabric.GetPrimAtPath(str(prim.GetPath()), False)
            if native and native.IsValid():
                names = [
                    "omni:fabric:worldMatrix",
                    "omni:fabric:localMatrix",
                    "_worldPosition",
                    "_worldOrientation",
                    "_worldScale",
                    "_localMatrix",
                    "visibility",
                ]
                if label == "light":
                    names += list(row["usd_attributes"])
                if label == "plate":
                    names += ["points"]
                values = {}
                for name in names:
                    attr = native.GetAttribute(name)
                    if attr and attr.IsValid():
                        values[name] = json_value(attr.Get())
                observed.update(available=True, attributes=values)
                native_matrix = values.get("omni:fabric:worldMatrix")
                if native_matrix is not None and (label != "plate" or values.get("points") is not None):
                    native_local = (
                        np.asarray(values["points"], dtype=float).mean(axis=0) if label == "plate" and values.get("points") is not None else np.zeros(3)
                    )
                    point = (np.r_[native_local, 1.0] @ np.asarray(native_matrix, dtype=float))[:3]
                    observed["center_stage"] = point.tolist()
                    observed["center_physical_m"] = (runtime.origin + runtime.frame_r @ point * runtime.units).tolist()
                    if label == "light" and values.get("inputs:radius") is not None:
                        observed["radius_axes_m"] = (
                            float(values["inputs:radius"]) * np.linalg.norm(np.asarray(native_matrix)[:3, :3], axis=1) * runtime.units
                        ).tolist()
        row["fabric"] = observed
        result["objects"][label] = row
    return result


def retain_sources(directory):
    executed = globals().get("observatory_validation_source")
    if executed is None or hashlib.sha256(executed["text"].encode("utf-8")).hexdigest() != executed["sha256"]:
        raise RuntimeError("solar diagnostic requires exact execution-source provenance from the maintained runner")
    original = Path(executed["path"])
    study = original.parents[3]
    paths = [
        study / "src/observatory/cli/validate/analyze_solar_irradiance.py",
        study / "src/observatory/cli/validate/analyze_solar_texture.py",
        study / "tools/observatory/cpu_lane.py",
        *[
            study / "src/observatory" / name
            for name in ("common.py", "calibration.py", "colorimetry.py", "solar.py", "frames.py", "hdr_capture.py", "recorder.py")
        ],
    ]
    sources = []
    for path, data in [(original, executed["text"].encode("utf-8")), *[(path, path.read_bytes()) for path in paths]]:
        retained = directory / "source" / path.relative_to(study)
        retained.parent.mkdir(parents=True, exist_ok=True)
        retained.write_bytes(data)
        sources.append({"path": str(retained), "sha256": sha256(retained), "original_path": str(path)})
    return sources


class IrradianceCapture(MultiAOVFileCapture):
    def __init__(self, filename, illuminance):
        super().__init__(["HdrColor"], [str(filename)], {"format": "exr", "compression": "zip"})
        self.filename = filename
        self.illuminance = illuminance
        self.observed = {}
        self.selected = None
        self.error = None
        self.files = {"HdrColor": filename}
        self.saved_names = []

    def _set_completed(self, result):
        super()._set_completed(list(self.saved_names) if result else result)

    def capture(self, aov_map, frame_info, hydra_texture, result_handle):
        self.observed = {"names": list(aov_map), "frame_info": json_value({key: value for key, value in frame_info.items() if key != "metadata"})}
        try:
            if "HdrColor" not in aov_map:
                raise RuntimeError("native capture has no HdrColor")
            if self.illuminance:
                names = [name for name in aov_map if "illuminance" in name.lower()]
                if len(names) != 1:
                    raise RuntimeError(f"expected one produced incident illuminance AOV; found {names}; available={list(aov_map)}")
                self.selected = aov_map[names[0]]
                self.files[names[0]] = self.filename.with_name(self.filename.stem + "_incident_illuminance.exr")
            for name in self.files:
                if aov_map[name].get("texture", {}).get("rp_resource") is None:
                    raise RuntimeError(f"native AOV has no texture resource: {name}")
            super().capture(aov_map, frame_info, hydra_texture, result_handle)
        except BaseException as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self._set_completed([])

    def capture_aov(self, file_path, aov, format_desc=None):
        super().capture_aov(file_path, aov, format_desc)
        self.saved_names.append("HdrColor")
        if self.selected is not None:
            name = next(name for name in self.files if name != "HdrColor")
            self.save_aov_to_file(str(self.files[name]), self.selected, self.format_desc)
            self.saved_names.append(name)


def probe_module(out, name):
    source = out / "source/src/observatory" / name
    module = types.ModuleType("observatory._solar_probe_" + source.stem)
    module.__package__ = "observatory"
    module.__file__ = str(source)
    exec(compile(source.read_bytes(), str(source), "exec"), module.__dict__)
    return module


def probe_material(stage, path, kind, lambert):
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    if kind == "specular":
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1.0)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    else:
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath(str(lambert)), "mdl")
        shader.SetSourceAssetSubIdentifier("LambertReference", "mdl")
        shader.CreateInput("reflectance", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0 if kind == "black" else knob("OBS_SOLAR_TEST_PLATE_REFLECTANCE", 0.5)))
        material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return material


def probe_patch(runtime, path, patch, material):
    normal = np.asarray(patch["normal"])
    axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    w = patch["half_width_m"]
    center = np.asarray(patch["center_m"])
    mesh = UsdGeom.Mesh.Define(runtime.stage, path)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreatePointsAttr(stage_points(center + w * np.array([-u - v, u - v, u + v, -u + v]), runtime))
    mesh.CreateNormalsAttr([Gf.Vec3f(*(runtime.frame_r.T @ normal))] * 4)
    mesh.SetNormalsInterpolation("vertex")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def probe_sample_count():
    required = knob("OBS_SOLAR_IRRADIANCE_SAMPLES", 512)
    if type(required) is not int or not 0 < required <= np.iinfo(np.uint32).max:
        raise ValueError("solar probe sample count must fit the positive UInt accumulation schema")
    return required


def probe_sampling_contract(runtime, settings, required):
    cap = settings.get("/rtx/pathtracing/totalSpp")
    product = runtime.stage.GetPrimAtPath(runtime.view.render_product_path).GetAttribute("omni:rtx:pt:samplesPerPixel").Get()
    if type(required) is not int or required <= 0 or cap != required or product != required:
        raise RuntimeError(f"solar probe cannot silently change accumulation quality: required={required} global={cap} product={product}")
    return {
        "required_samples": required,
        "accumulation_cap": cap,
        "product_cap": product,
        "samples_per_iteration": settings.get("/rtx/pathtracing/spp"),
        "iteration_clamp": settings.get("/rtx/pathtracing/clampSpp"),
    }


class SolarProbeProgress:
    def __init__(self, required, renderer, frame_info, stall, clock=None):
        if not np.isfinite(stall) or stall <= 0:
            raise ValueError("solar probe stall window must be finite and positive")
        self.required = required
        self.renderer = renderer
        self.stall = stall
        self.clock = clock or time.perf_counter
        self.frame_progress = self.clock()
        self.sample_progress = self.frame_progress
        self.previous_frame = frame_info.get("frame_number")
        self.initial = self.count(frame_info) if renderer == "PathTracing" else None
        self.current = self.initial
        self.highwater = 0
        self.frames = 0
        self.initial_reset = False

    @staticmethod
    def count(info):
        value = info.get("progression")
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise RuntimeError(f"solar probe renderer has invalid accumulation count: {value}")
        return int(value)

    def update(self, info):
        now = self.clock()
        frame = info.get("frame_number")
        if frame != self.previous_frame:
            self.frames += 1
            self.previous_frame = frame
            self.frame_progress = now
        if self.renderer == "PathTracing":
            self.current = self.count(info)
            if self.current < self.initial and not self.initial_reset:
                self.highwater = 0
                self.initial_reset = True
                self.sample_progress = now
            if self.current <= self.required and self.current > self.highwater:
                self.highwater = self.current
                self.sample_progress = now
            if self.current != self.required and now - self.sample_progress > self.stall:
                raise RuntimeError(f"solar probe accumulation stalled despite frame activity: {self.status()}")
        if now - self.frame_progress > self.stall:
            raise RuntimeError(f"solar probe renderer stopped producing frames: {self.status()}")
        return self.frames >= self.required and (self.renderer != "PathTracing" or self.current == self.required)

    def status(self):
        return {
            "renderer": self.renderer,
            "rendered_frames_observed": self.frames,
            "actual_accumulated_samples": self.current,
            "accumulation_high_water": self.highwater,
            "required_samples": self.required,
            "initial_accumulation": self.initial,
            "initial_reset_observed": self.initial_reset,
        }


class SolarProbePrecision:
    def __init__(self, runtime, settings, opinions, enabled, output):
        self.enabled = enabled is True
        self.settings = settings
        self.opinions = opinions
        self.attribute = None
        self.before = {}
        self.witness = None
        if enabled not in (None, False, True) or (enabled is not None and type(enabled) is not bool):
            raise ValueError("solar probe precision requires a boolean or absence")
        if not self.enabled:
            return
        self.keys = ("/rtx/rtpt/fp32Target", "/rtx/raytracing/fp32Target")
        self.before = {key: settings.get(key) for key in self.keys}
        if any(type(value) is not bool for value in self.before.values()):
            raise RuntimeError("solar probe precision controls must be registered booleans")
        path = Path(os.environ.get("OBS_SOLAR_PRECISION_SCHEMA", ""))
        layer = Sdf.Layer.FindOrOpen(str(path)) if path.is_file() else None
        name = "omni:rtx:rt:fp32Target"
        spec = layer.GetAttributeAtPath("/OmniRtxDebugSettingsAPI_1." + name) if layer else None
        if not spec or spec.typeName != Sdf.ValueTypeNames.Bool or "/rtx/raytracing/fp32Target" not in spec.GetInfo("documentation"):
            raise RuntimeError("solar probe requires the installed precision schema witness")
        self.attribute = runtime.stage.GetPrimAtPath(runtime.view.render_product_path).GetAttribute(name)
        if not self.attribute or self.attribute.GetTypeName() != Sdf.ValueTypeNames.Bool or type(self.attribute.Get()) is not bool:
            raise RuntimeError("solar probe render product precision is not registered as a boolean")
        copy = output / "source/precision_schema.usda"
        copy.write_bytes(path.read_bytes())
        self.witness = {"path": str(copy), "sha256": sha256(copy), "original_path": str(path)}
        self.original_product = attribute_opinions(self.attribute)
        opinions.retain(self.attribute.GetPath(), Usd.EditTarget(runtime.stage.GetSessionLayer()))

    def apply(self):
        if not self.enabled:
            return self.verify()
        self.opinions.override_attribute(self.attribute.GetPrim(), self.attribute.GetName(), Sdf.ValueTypeNames.Bool, True)
        for key in self.keys:
            self.settings.set(key, True)
        return self.verify()

    def verify(self, capture=None):
        if not self.enabled:
            return {"requested": False, "scope": "original precision preserved"}
        observed = {key: self.settings.get(key) for key in self.keys}
        product = attribute_opinions(self.attribute)
        if any(value is not True for value in observed.values()) or product["value"] is not True:
            raise RuntimeError("solar probe FP32 setting or product opinion changed")
        if capture is not None and np.dtype(capture["dtype"]) != np.dtype(np.float32):
            raise RuntimeError(f"solar probe FP32 request produced native dtype {capture['dtype']}")
        return {
            "requested": True,
            "settings": observed,
            "product": product,
            "original_settings": self.before,
            "original_product": self.original_product,
            "schema": self.witness,
            "native_dtype": None if capture is None else capture["dtype"],
            "scope": "precision-only diagnostic; storage scale, source radiance, exposure and numerical gates unchanged",
        }

    def restore_settings(self):
        for key, value in self.before.items():
            self.settings.set(key, value)
        verify_settings(self.settings, self.before)
        if self.attribute and attribute_opinions(self.attribute) != self.original_product:
            raise RuntimeError("solar probe product precision opinions did not restore exactly")


def probe_exposure_contract(camera):
    return {attr.GetName(): attribute_opinions(attr) for attr in camera.GetPrim().GetAttributes() if attr.GetName().startswith("exposure")}


async def camera_probe_checks():
    r = Runtime.active_instance
    out = r.root / "outputs/validation/solar_camera_probe" / r.session / uuid.uuid4().hex
    out.mkdir(parents=True)
    progress = {
        "schema": "observatory-solar-probe-preflight-v1",
        "status": "preparing",
        "phase": "preparation",
        "scene_mutation_started": False,
        "created_at": utc(),
        "session": r.session,
        "identity": r.identity(),
        "active_stage": r.stage.GetRootLayer().realPath,
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(r.stage),
        "simulation_utc": r.snapshot["clock"]["utc"],
        "candidate_path": os.environ.get("OBS_SOLAR_CANDIDATE_MANIFEST"),
        "execution_source_sha256": globals().get("observatory_validation_source", {}).get("sha256"),
    }
    snapshot = r.snapshot
    atomic_json(out / "preflight.json", progress)
    try:
        result = await _camera_probe_checks(r, out, progress)
        progress.update(status="completed", manifest=str(result), completed_at=utc())
        atomic_json(out / "preflight.json", progress)
        return result
    except BaseException as exc:
        progress.update(
            status="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            physical_snapshot_preserved=r.snapshot is snapshot,
            completed_at=utc(),
        )
        try:
            atomic_json(out / "preflight.json", progress)
            if not (out / "failure.json").exists():
                atomic_json(out / "failure.json", progress)
            if not (out / "manifest.json").exists():
                atomic_json(
                    out / "manifest.json",
                    {
                        "schema": "observatory-solar-camera-probe-v1",
                        "status": progress["status"],
                        "phase": progress["phase"],
                        "scene_mutation_started": progress["scene_mutation_started"],
                        "captures": [],
                        "preflight": str(out / "preflight.json"),
                        "primary_error": progress["error"],
                        "physical_snapshot_preserved": r.snapshot is snapshot,
                    },
                )
        except BaseException as persistence:
            exc.add_note(f"solar probe preparation/failure receipt could not be retained: {persistence}")
        raise


def probe_recorder_identity(recorder, directory):
    """Retain the loaded writer methods and their source origins without hot reloading."""
    import marshal

    methods = {
        name: getattr(recorder, name)
        for name in dir(type(recorder))
        if callable(getattr(recorder, name, None)) and hasattr(getattr(recorder, name), "__code__")
    }
    functions = {
        f"global.{name}": value
        for method in methods.values()
        for name, value in method.__globals__.items()
        if callable(value) and hasattr(value, "__code__") and str(getattr(value, "__module__", "")).startswith("observatory.")
    }
    methods.update(functions)
    sources = {}
    rows = []
    output = directory / "source/loaded_recorder"
    output.mkdir(parents=True)
    for name, method in sorted(methods.items()):
        origin = Path(method.__code__.co_filename)
        if not origin.is_file():
            raise RuntimeError(f"loaded recorder source is unavailable: {origin}")
        if str(origin) not in sources:
            data = origin.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            retained = output / (digest + "_" + origin.name)
            retained.write_bytes(data)
            sources[str(origin)] = {"original_path": str(origin), "path": str(retained), "sha256": digest}
        code = marshal.dumps(method.__code__)
        destination = output / (name + ".code")
        destination.write_bytes(code)
        rows.append({"method": name, "source": str(origin), "code": str(destination), "code_sha256": sha256(destination)})
    return {
        "methods": rows,
        "sources": list(sources.values()),
        "qualification": "exact loaded Python code objects and their source-origin bytes; current personal source is not substituted for loaded methods",
    }


async def probe_scientific_capture(r, app, observe):
    """Guard and drain the existing persistent scientific writer without a second product."""
    r.recorder.busy = True
    r.capture_hold = {"matrix": Gf.Matrix4d(r.camera_op.Get()), "started": time.perf_counter()}
    task = asyncio.ensure_future(r.recorder.capture(keep_attached=True))
    try:
        while not task.done():
            await app.next_update_async()
            observe("scientific capture")
        result = await task
        observe("scientific capture complete")
        manifest = Path(result["manifest"])
        return {
            "directory": result["directory"],
            "manifest": str(manifest),
            "manifest_sha256": sha256(manifest),
            "synchronization": "RGB, depth, labels and calibration share one persistent writer payload; separate HDR retains the same held physical packet and camera",
        }
    finally:
        if not task.done():
            task.cancel()
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except BaseException:
                    break
        if task.done() and not task.cancelled():
            task.exception()


async def _camera_probe_checks(r, out, progress):
    from omni.gpu_foundation_factory import TextureFormat

    from observatory.inspectors import physics_authoring_status

    app = omni.kit.app.get_app()
    settings = carb.settings.get_settings()
    if (
        not r.first_frame
        or r.playing
        or r.transition
        or r.tour
        or r.flyover
        or r.physics.future
        or r.encounter.busy
        or r.capture_hold
        or r.recorder.busy
        or r.recording.active
    ):
        raise RuntimeError("solar appearance probe requires a settled paused session without capture")
    if str(r.view.camera_path) != str(r.camera.GetPath()):
        raise RuntimeError("solar appearance probe requires the active operator camera")
    status = physics_authoring_status(r)
    if status["blocked"]:
        raise RuntimeError(status["reason"])
    if not os.environ.get("OBS_SOLAR_CANDIDATE_MANIFEST"):
        raise ValueError("solar appearance probe requires a freshly prepared source-qualified candidate manifest")
    sources = retain_sources(out)
    solar = probe_module(out, "solar.py")
    hdr = probe_module(out, "hdr_capture.py")
    reader, reader_identity = hdr.openexr_reader()
    preparation_guard = CalibrationGuard(r)
    preparation_guard.camera_ready()
    candidate = await asyncio.to_thread(solar.load_appearance, os.environ["OBS_SOLAR_CANDIDATE_MANIFEST"])
    preparation_guard.check()
    if r.playing or r.encounter.busy or r.physics.future:
        raise RuntimeError("solar probe propagation started during source preparation")
    path = "/ObservatorySolarCameraProbe"
    if r.stage.GetPrimAtPath(path):
        raise RuntimeError("solar appearance diagnostic path is already owned")
    opinions = SolarOpinions(r.stage)
    session_target = Usd.EditTarget(r.stage.GetSessionLayer())
    opinions.retain(path, session_target, prim=True)
    probe = solar.SolarCameraAppearanceProbe(r.stage, candidate, opinions, path + "/Photosphere")
    keys = [
        "/rtx/rendermode",
        "/rtx/pathtracing/ris/meshLights",
        "/rtx/rtpt/ris/meshLights",
        "/rtx/pathtracing/radianceBias",
        "/rtx/pathtracing/optixDenoiser/enabled",
        "/rtx/pathtracing/fireflyFilter/enabled",
        "/rtx/rtpt/fireflyFilter/enabled",
        "/rtx/raytracing/fp16RadianceScaleFactor",
        "/rtx/rtpt/fp32Target",
        "/rtx/raytracing/fp32Target",
        "/rtx/pathtracing/cached/enabled",
        "/rtx/rtpt/cached/enabled",
    ]
    keys += ["/rtx/pathtracing/totalSpp", "/rtx/pathtracing/spp", "/rtx/pathtracing/clampSpp"]
    keys += ["/rtx/post/tonemap/" + name for name in ("fNumber", "filmIso", "exposureTime", "responsivity")]
    saved_settings = {key: settings.get(key) for key in keys}
    camera = {key: getattr(r, key).copy() for key in ("eye", "target", "origin", "rotation")}
    owned = r.camera_owned
    focus = r.focus
    preset = r.preset
    sky_suspended = r.sky.suspended
    guard = CalibrationGuard(r)
    guard.camera_ready()
    product = UsdRender.Product(r.stage.GetPrimAtPath(r.view.render_product_path))
    camera_properties = [
        r.camera_op.GetAttr(),
        r.camera.GetClippingRangeAttr(),
        r.camera.GetFocusDistanceAttr(),
        r.camera.GetPrim().GetAttribute("omni:kit:centerOfInterest"),
    ]
    exposure_attrs = [attr for attr in r.camera.GetPrim().GetAttributes() if attr.GetName().startswith("exposure")]
    exposure_before = probe_exposure_contract(r.camera)
    for target in (opinions.target, session_target):
        for prop in [*camera_properties, *exposure_attrs]:
            opinions.retain(prop.GetPath(), target)
        opinions.retain(product.GetOrderedVarsRel().GetPath(), target)
        opinions.retain_namespace(product.GetPrim(), "omni:rtx:", target)
        opinions.retain("/Render/Vars/HdrColor", target, prim=True)
    preserve = [probe.light.GetPath(), probe.surface.GetPath()]
    hidden = []
    pending = list(r.stage.GetPrimAtPath("/World").GetChildren())
    while pending:
        prim = pending.pop()
        prim_path = prim.GetPath()
        if prim_path in preserve:
            continue
        if any(item.HasPrefix(prim_path) for item in preserve) or str(prim_path) == "/World/Inspector" or not UsdGeom.Imageable(prim):
            pending.extend(prim.GetChildren())
        else:
            hidden.append(prim)
    background = {attr.GetName(): json_value(attr.Get()) for attr in product.GetPrim().GetAttributes() if attr.GetName().startswith("omni:rtx:background:")}
    precision = SolarProbePrecision(r, settings, opinions, optional_switch("OBS_SOLAR_PROBE_FP32"), out)
    surface_scope = optional_switch("OBS_SOLAR_PROBE_SURFACE") is True
    rows = []
    failure = None
    required = probe_sample_count()
    renderers = json.loads(knob("OBS_SOLAR_PROBE_RENDERERS", '["PathTracing","RealTimePathTracing"]'))
    if len(set(renderers)) != len(renderers) or any(mode not in ("PathTracing", "RealTimePathTracing") for mode in renderers) or not renderers:
        raise ValueError("solar probe requires unique supported renderer modes")
    recorder_last = r.recorder.last
    recorder_used = False
    directions = None
    recorder_identity = None
    if surface_scope:
        import omni.replicator.core as rep

        if renderers != ["PathTracing"] or r.recorder.attached or rep.orchestrator.get_status() != rep.orchestrator.Status.STOPPED:
            raise RuntimeError("solar surface acceptance requires PathTracing only and an idle detached scientific recorder")
        recorder_identity = probe_recorder_identity(r.recorder, out)
        directions = solar.surface_probe_directions(json.loads(knob("OBS_SOLAR_TEST_VIEW_DIRECTIONS", "[[0,-1,0],[1,0,0],[0,0,1]]")))
        for target in (opinions.target, session_target):
            opinions.retain("/Render/Vars", target, prim=True)
    sampling = probe_sampling_contract(r, settings, required) if "PathTracing" in renderers else {"required_rendered_frames": required}
    model = candidate["model"]
    center = r.snapshot["states"][r.ref.indices["Sun"], :3]
    radius = model["radius_m"]
    reference = model["reference_distance_m"]
    distance_scope = knob("OBS_SOLAR_PROBE_DISTANCE_SCOPE", "complete")
    distances = (
        [reference]
        if distance_scope == "reference"
        else [radius * knob("OBS_SOLAR_TEST_NEAR_RADII", 4.0), reference, reference * knob("OBS_SOLAR_TEST_FAR_AU", 2.0)]
    )
    if distance_scope not in ("reference", "complete") or min(distances) <= radius or len(set(distances)) != len(distances):
        raise ValueError("solar probe requires unique external source distances and reference or complete scope")
    manifest = {
        "schema": "observatory-solar-camera-probe-v1",
        "status": "in progress",
        "session": r.session,
        "identity": r.identity(),
        "created_at": utc(),
        "simulation_utc": r.snapshot["clock"]["utc"],
        "sources": sources,
        "captures": rows,
        "candidate": {"path": candidate["manifest_path"], "sha256": candidate["manifest_sha256"], "identity": candidate["identity"]},
        "model": model,
        "observation_mode": candidate["mode"],
        "reader": reader_identity,
        "sampling": sampling,
        "camera_exposure": exposure_before,
        "reflectance": knob("OBS_SOLAR_TEST_PLATE_REFLECTANCE", 0.5),
        "distance_scope": distance_scope,
        "renderers": renderers,
        "distances_m": distances,
        "production_eligible": False,
        "renderer_isolation_proven": False,
        "scope": "diagnostic receiver exclusion and secondary-ray invisibility hypothesis; no source light, radius, radiance or global gain changes; native gates required",
        "required_gates": [
            "matched diffuse energy",
            "matched specular energy",
            "matched indirect energy",
            "receiver occlusion",
            "primary photosphere opacity and angular size",
            "registered HMI contrast and limb response",
            "primary body occultation",
            "exact ownership restoration",
        ],
        "appearance_acceptance": "raw images retained for independent source projection; schema and capture completion cannot establish appearance acceptance",
    }
    if surface_scope:
        mesh = UsdGeom.Mesh(probe.surface)
        points = np.asarray(mesh.GetPointsAttr().Get()) * r.units
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        envelope = await asyncio.to_thread(solar.surface_mesh_envelope, points, counts, indices, radius)
        preparation_guard.check()
        surface_distance = solar.surface_probe_distance(
            radius, [r.camera.GetHorizontalApertureAttr().Get(), r.camera.GetVerticalApertureAttr().Get()], r.camera.GetFocalLengthAttr().Get()
        )
        if (
            r.playing
            or r.encounter.busy
            or r.physics.future
            or r.capture_hold
            or r.recorder.busy
            or r.recorder.attached
            or r.recording.active
            or rep.orchestrator.get_status() != rep.orchestrator.Status.STOPPED
        ):
            raise RuntimeError("solar scientific ownership changed during source preparation")
        manifest.update(
            schema="observatory-solar-surface-probe-v1",
            directions=directions.tolist(),
            scientific_recorder=recorder_identity,
            surface_camera_distance_m=surface_distance,
            scope="PathTracing-only complete-disc source appearance and persistent scientific depth; realtime and production gates remain separate",
            source_mesh_envelope=envelope,
        )
    progress.update(phase="authoring", scene_mutation_started=True)
    atomic_json(out / "preflight.json", progress)
    try:
        manifest["precision"] = precision.apply()
        r.sky.suspended = True
        probe.author()
        for prim in hidden:
            opinions.override_attribute(prim, "visibility", Sdf.ValueTypeNames.Token, "invisible")
        with Usd.EditContext(r.stage, session_target):
            add_aov_to_viewport(r.view, "HdrColor")
            lambert = Path(globals()["observatory_validation_source"]["path"]).parents[3] / "assets/materials/observatory/LambertReference.mdl"
            lambert_copy = out / "source/LambertReference.mdl"
            lambert_copy.write_bytes(lambert.read_bytes())
            manifest["lambert_source"] = {"path": str(lambert_copy), "sha256": sha256(lambert_copy)}
            materials = {kind: probe_material(r.stage, path + "/" + kind, kind, lambert_copy) for kind in ("diffuse", "specular", "black")}
        for renderer in renderers:
            settings.set("/rtx/rendermode", renderer)
            expected_settings = {**saved_settings, **(dict.fromkeys(precision.before, True) if precision.enabled else {}), "/rtx/rendermode": renderer}
            verify_settings(settings, expected_settings)
            cases = [(kind, distance, False, None) for distance in distances for kind in ("diffuse", "specular", "indirect", "occluded")] + [
                ("photosphere", radius * knob("OBS_SOLAR_TEST_CAMERA_RADII", 3.5), occulted, None) for occulted in (False, True)
            ]
            if surface_scope:
                cases = [("photosphere", surface_distance, occulted, direction) for direction in directions for occulted in (False, True)]
            for kind, distance, occulted, direction in cases:
                fixture_path = path + "/Fixture"
                with Usd.EditContext(r.stage, session_target):
                    r.stage.RemovePrim(fixture_path)
                if kind == "photosphere":
                    direction = np.array([0.0, -1.0, 0.0]) if direction is None else direction
                    fixture = {
                        "kind": kind,
                        "distance_m": distance,
                        "eye_m": (center + direction * distance).tolist(),
                        "target_m": center.tolist(),
                        "occulted": occulted,
                        "direction": direction.tolist(),
                    }
                else:
                    fixture = solar.camera_probe_fixture(kind, center, distance, distance * knob("OBS_SOLAR_TEST_PLATE_DISTANCE_FRACTION", 1e-4))
                up = np.eye(3)[np.argmin(abs(direction))] if surface_scope else [0, 0, 1]
                r.eye = np.asarray(fixture["eye_m"])
                r.target = np.asarray(fixture["target_m"])
                r.origin = r.eye.copy()
                r.rotation = look_rotation(r.eye, r.target, up)
                r.previous_guard_eye = r.eye.copy()
                r.camera_owned = True
                r.focus = "Sun"
                r.preset = "body"
                r._render()
                guard.camera_ready()
                with Usd.EditContext(r.stage, session_target):
                    UsdGeom.Xform.Define(r.stage, fixture_path)
                    if kind == "photosphere" and occulted:
                        fraction = knob("OBS_SOLAR_PROBE_OCCULTOR_DISTANCE_FRACTION", 0.5)
                        if not 0 < fraction < 1:
                            raise ValueError("solar foreground fraction must be strictly between camera and source")
                        if surface_scope:
                            patch = {
                                "center_m": (r.eye + (center - r.eye) * fraction).tolist(),
                                "normal": direction.tolist(),
                                "half_width_m": radius * knob("OBS_SOLAR_PROBE_OCCULTOR_ANGULAR_FRACTION", 0.5) * fraction,
                            }
                            fixture["foreground_plane"] = patch
                            probe_patch(r, fixture_path + "/Occultor", patch, materials["black"])
                        else:
                            sphere = UsdGeom.Sphere.Define(r.stage, fixture_path + "/Occultor")
                            sphere.CreateRadiusAttr(radius * knob("OBS_SOLAR_PROBE_OCCULTOR_ANGULAR_FRACTION", 0.5) * fraction / r.units)
                            sphere.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
                                Gf.Vec3d(*((center + (r.eye - center) * (1 - fraction) - r.origin) @ r.frame_r / r.units))
                            )
                            UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(materials["black"])
                    elif kind != "photosphere":
                        for patch in fixture["patches"]:
                            probe_patch(r, fixture_path + "/" + patch["role"], patch, materials[patch["material"]])
                for enabled in (True,) if surface_scope else (False, True):
                    probe.set_enabled(enabled)

                    def observe(phase, *args):
                        guard.check()
                        probe.verify(full=False)
                        precision.verify()
                        verify_settings(settings, expected_settings)
                        if probe_exposure_contract(r.camera) != exposure_before:
                            raise RuntimeError("solar probe camera exposure changed")
                        if renderer == "PathTracing":
                            probe_sampling_contract(r, settings, required)
                        if str(r.view.camera_path) != str(r.camera.GetPath()) or not r.sky.suspended:
                            raise RuntimeError("solar probe camera or sky ownership changed")
                        if any(UsdGeom.Imageable(prim).ComputeVisibility() != "invisible" for prim in hidden):
                            raise RuntimeError("solar probe scene isolation changed")
                        actual = {
                            attr.GetName(): json_value(attr.Get())
                            for attr in product.GetPrim().GetAttributes()
                            if attr.GetName().startswith("omni:rtx:background:")
                        }
                        if actual != background:
                            raise RuntimeError("solar probe background controls changed")

                    scientific = None
                    if surface_scope:
                        recorder_used = True
                        scientific = await probe_scientific_capture(r, app, observe)
                    accumulation = SolarProbeProgress(required, renderer, r.view.frame_info, knob("OBS_SOLAR_RENDER_STALL_S", 30.0))
                    reported = time.perf_counter()
                    while True:
                        await app.next_update_async()
                        observe("settle")
                        complete = accumulation.update(r.view.frame_info)
                        if complete:
                            break
                        if time.perf_counter() - reported >= knob("OBS_SOLAR_PROBE_PROGRESS_S", 5.0):
                            reported = time.perf_counter()
                            r.activity.emit("validation.solar_probe.rendering", fixture=kind, distance_m=distance, enabled=enabled, **accumulation.status())
                    contract = probe.verify()
                    filename = out / f"{len(rows):03d}.exr"
                    capture = await hdr.capture_hdr(r.view, filename, app, observe, reader, MultiAOVFileCapture, TextureFormat)
                    probe.verify()
                    precision_record = precision.verify(capture)
                    if renderer == "PathTracing" and SolarProbeProgress.count(r.view.frame_info) != required:
                        raise RuntimeError("solar probe accumulation changed during capture")
                    row = {
                        "renderer": renderer,
                        "fixture": fixture,
                        "enabled": enabled,
                        "path": str(filename),
                        "sha256": sha256(filename),
                        "native_hdr": capture,
                        "precision": precision_record,
                        "sampling": accumulation.status(),
                        "camera_exposure": probe_exposure_contract(r.camera),
                        "probe": contract,
                        "model": probe.model,
                        "distance_m": distance,
                        "linear_exposure_scale": float(r.camera.ComputeLinearExposureScale()),
                        "luminance_weights": candidate["luminance_weights"],
                        "camera_to_sun_m": (center - r.eye).tolist(),
                        "camera_rotation": r.rotation.tolist(),
                        "body_to_eclipj2000": r.snapshot["orientations"]["Sun"].tolist(),
                        "focal_length": float(r.camera.GetFocalLengthAttr().Get()),
                        "horizontal_aperture": float(r.camera.GetHorizontalApertureAttr().Get()),
                        "vertical_aperture": float(r.camera.GetVerticalApertureAttr().Get()),
                        "contrast_sha256": sha256(model["continuum_contrast_map"]),
                        "renderer_settings": expected_settings,
                        "geometry": geometry_contract(
                            r,
                            {"light": probe.light, "surface": probe.surface, "camera": r.camera.GetPrim()},
                            {"light_center_m": center.tolist(), "light_radius_m": radius},
                        ),
                    }
                    if scientific:
                        row.update(scientific=scientific, physical_epoch_tdb_s=r.snapshot["et"])
                    rows.append(row)
                    atomic_json(out / "manifest.json", manifest)
                    r.activity.emit(
                        "validation.solar_probe.progress", capture=str(filename), renderer=renderer, fixture=kind, enabled=enabled, completed=len(rows)
                    )
        manifest["status"] = "captures ready; restoration pending"
    except BaseException as exc:
        failure = exc
        manifest["status"] = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
        manifest["primary_error"] = f"{type(exc).__name__}: {exc}"
        atomic_json(out / "failure.json", {"error": manifest["primary_error"], "captures": rows})
        raise
    finally:
        errors = []

        def cleanup(label, fn):
            try:
                return fn()
            except BaseException as exc:
                errors.append(f"{label}: {type(exc).__name__}: {exc}")

        if recorder_used:
            task = asyncio.ensure_future(r.recorder.release())
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except BaseException as exc:
                    errors.append(f"scientific recorder cleanup: {type(exc).__name__}: {exc}")
                    break
            r.recorder.busy = False
            r.recorder.last = recorder_last
            if r.recorder.attached or r.capture_hold is not None:
                errors.append("scientific recorder retains capture ownership after cleanup")
            if task.cancelled():
                errors.append("scientific recorder cleanup was cancelled")
            if task.done() and not task.cancelled() and task.exception() is not None and not any("scientific recorder cleanup" in item for item in errors):
                errors.append(f"scientific recorder cleanup: {task.exception()}")
            try:
                guard.check()
            except BaseException as exc:
                if failure is None:
                    errors.append(f"camera ownership after recorder: {exc}")
        if not guard.interrupted:
            for key, value in camera.items():
                setattr(r, key, value)
            r.camera_owned = owned
            r.focus = focus
            r.preset = preset
            r.previous_guard_eye = r.eye.copy()
            cleanup("camera", r._render)
        else:
            opinions.entries = [entry for entry in opinions.entries if entry[3] not in [prop.GetPath() for prop in camera_properties]]
        manifest["restoration"] = cleanup("owned opinions", opinions.restore)
        cleanup("precision restoration", precision.restore_settings)
        cleanup("renderer selection", lambda: settings.set("/rtx/rendermode", saved_settings["/rtx/rendermode"]))
        cleanup("settings readback", lambda: verify_settings(settings, saved_settings))
        r.sky.suspended = sky_suspended
        cleanup("sky restoration", lambda: r.sky.update(force=True))
        cleanup("settings after sky restoration", lambda: verify_settings(settings, saved_settings))
        if probe_exposure_contract(r.camera) != exposure_before:
            errors.append("camera exposure restoration differs")
        if probe.light_contract() != probe.light_before or probe.geometry_contract() != probe.geometry_before:
            errors.append("source light or Sun physical geometry changed")
        if r.stage.GetPrimAtPath(path):
            errors.append("diagnostic prim remains after restoration")
        if r.snapshot is not guard.snapshot:
            errors.append("physical snapshot changed")
        manifest.update(physical_snapshot_preserved=r.snapshot is guard.snapshot, interrupted=guard.interrupted)
        if errors:
            manifest["status"] = "restoration failed"
            manifest["restoration_errors"] = errors
        else:
            manifest["restored_at"] = utc()
            if failure is None:
                manifest["status"] = "captures complete"
        atomic_json(out / "manifest.json", manifest)
        if errors and failure is None:
            raise RuntimeError(f"solar camera probe restoration failed: {errors}")
    return out / "manifest.json"


async def checks():
    if optional_switch("OBS_SOLAR_CAMERA_PROBE") is True:
        return await camera_probe_checks()
    r = Runtime.active_instance
    app = omni.kit.app.get_app()
    settings = carb.settings.get_settings()
    if not r.first_frame or r.playing or r.transition or r.tour or r.flyover or r.physics.future or r.capture_hold or r.recorder.busy or r.recording.active:
        raise RuntimeError("solar irradiance validation requires a ready settled paused session without capture")
    out = r.root / "outputs/validation/solar_irradiance" / r.session / uuid.uuid4().hex
    out.mkdir(parents=True)
    path = "/ObservatorySolarIrradiance"
    if r.stage.GetPrimAtPath(path):
        raise RuntimeError("solar irradiance diagnostic already exists")
    primary_visibility = optional_switch("OBS_SOLAR_TEST_PRIMARY_VISIBILITY")
    surface_override = optional_switch("OBS_SOLAR_TEST_SURFACE_VISIBILITY")
    illuminance_aov = optional_switch("OBS_SOLAR_IRRADIANCE_AOV") is True
    sources = retain_sources(out)
    light = r.stage.GetPrimAtPath("/World/Bodies/Sun/SolarRadiance")
    sun = r.stage.GetPrimAtPath("/World/Bodies/Sun/Surface")
    light_illuminance = light.GetAttribute("photometric:illuminance")
    binding = UsdShade.MaterialBindingAPI(sun).GetDirectBindingRel()
    shadow_name = "primvars:doNotCastShadows"
    link_name = "collection:shadowLink:excludes"
    original_units = r.units
    solar_points = UsdGeom.Mesh(sun).GetPointsAttr()
    original_points = solar_points.Get()
    solar_normals = UsdGeom.Mesh(sun).GetNormalsAttr()
    original_normals = solar_normals.Get()
    hidden = [light, r.stage.GetPrimAtPath("/World/Environment")] + [r.stage.GetPrimAtPath("/World/Bodies/" + name) for name in r.ref.names if name != "Sun"]
    visibility = [UsdGeom.Imageable(prim).GetVisibilityAttr() for prim in hidden]
    attrs = [r.camera.GetExposureFStopAttr(), r.camera.GetExposureIsoAttr(), r.camera.GetExposureTimeAttr(), r.camera.GetExposureResponsivityAttr()]
    keys = [
        "/rtx/rendermode",
        "/rtx/pathtracing/ris/meshLights",
        "/rtx/pathtracing/radianceBias",
        "/rtx/pathtracing/optixDenoiser/enabled",
        "/rtx/pathtracing/fireflyFilter/enabled",
    ]
    keys += [
        "/rtx/pathtracing/fireflyFilter/" + name
        for name in ("maxUnexposedIntensityPerSample", "maxUnexposedIntensityPerSampleDiffuse", "maxPerEmissiveUnexposedIntensity")
    ]
    keys += [
        "/rtx/raytracing/fp16RadianceScaleFactor",
        "/rtx/pathtracing/cached/enabled",
        "/rtx/pathtracing/lightcache/cached/enabled",
        "/rtx/pathtracing/meshLights/risCount",
        "/rtx/raytracing/meshLights/samplingMode",
    ]
    keys += ["/rtx/mdltranslator/mdlDistilling"]
    keys += ["/rtx/rtpt/" + name for name in ("ris/meshLights", "fireflyFilter/enabled", "cached/enabled", "lightcache/cached/enabled")]
    keys += ["/rtx/pathtracing/illuminanceAOV"]
    saved_settings = {key: settings.get(key) for key in keys}
    camera = {key: getattr(r, key).copy() for key in ("eye", "target", "origin", "rotation")}
    owned = r.camera_owned
    focus = r.focus
    preset = r.preset
    product = UsdRender.Product(r.stage.GetPrimAtPath(r.view.render_product_path))
    rows = []
    opinions = SolarOpinions(r.stage)
    opinions.retain_metadata(r.stage.GetRootLayer().pseudoRoot, "metersPerUnit")
    opinions.retain_metadata(Sdf.CreatePrimInLayer(opinions.target.GetLayer(), opinions.target.MapToSpecPath(sun.GetPath())), "apiSchemas")
    for prop in [light_illuminance, binding, solar_points, solar_normals, *visibility, *attrs, product.GetOrderedVarsRel()]:
        opinions.retain(prop.GetPath())
    for name in (shadow_name, link_name):
        opinions.retain(sun.GetPath().AppendProperty(name))
    for target in (opinions.target, Usd.EditTarget(r.stage.GetSessionLayer())):
        opinions.retain_namespace(product.GetPrim(), "omni:rtx:", target)
        opinions.retain(product.GetOrderedVarsRel().GetPath(), target)
        opinions.retain("/Render/Vars/HdrColor", target, prim=True)
    guard = CalibrationGuard(r)
    unit_factor = 1.0
    failure = None
    manifest = {
        "schema": "observatory-solar-irradiance-v2",
        "status": "in progress",
        "session": r.session,
        "identity": r.identity(),
        "started_at": utc(),
        "sources": sources,
        "captures": rows,
        "incident_illuminance_requested": illuminance_aov,
        "primary_visibility_override": primary_visibility,
        "surface_visibility_override": surface_override,
        "surface_visibility_qualification": "Optional sphere-only occlusion diagnostic; absent preserves the original surface visibility; this is not a production photosphere representation",
        "scope": "independent Lambertian plate with one finite solar emitter; native generated AOV discovery and settled USD/Fabric geometry evidence",
    }
    manifest["visibility_before"] = visibility_contract([*hidden, sun])
    surface_visibility = str(UsdGeom.Imageable(sun).ComputeVisibility())
    atomic_json(out / "manifest.json", manifest)
    try:
        candidate = (
            await asyncio.to_thread(load_appearance, os.environ["OBS_SOLAR_CANDIDATE_MANIFEST"]) if os.environ.get("OBS_SOLAR_CANDIDATE_MANIFEST") else None
        )
        guard.check()
        if candidate and (Path(r.stage.GetRootLayer().realPath) != Path(candidate["base_stage"]) or r.units != candidate["meters_per_unit"]):
            raise ValueError("solar candidate scene identity or units differ from the active stage")
        if candidate and (
            knob("OBS_SOLAR_TEST_EMITTER", "custom") != "custom"
            or knob("OBS_SOLAR_TEST_RADIANCE_SCALE", 1.0) != 1.0
            or knob("OBS_SOLAR_TEST_STANDARD_INPUTS", 0)
            or knob("OBS_SOLAR_TEST_UNIT_FACTOR", 1.0) != 1.0
        ):
            raise ValueError("source-qualified irradiance requires the unchanged full-radiance candidate emitter and scene units")
        emitter = knob("OBS_SOLAR_TEST_EMITTER", "custom")
        manifest["surface_visibility_opinion"] = surface_visibility_override(opinions, sun, emitter, surface_override)
        if surface_override is not None:
            surface_visibility = str(UsdGeom.Tokens.inherited if surface_override else UsdGeom.Tokens.invisible)
        renderer = knob("OBS_SOLAR_IRRADIANCE_RENDERER", "PathTracing")
        if renderer not in ("PathTracing", "RealTimePathTracing"):
            raise ValueError("unsupported solar irradiance renderer")
        if illuminance_aov:
            if renderer != "PathTracing" or not isinstance(settings.get("/rtx/pathtracing/illuminanceAOV"), bool):
                raise RuntimeError("incident illuminance requires the registered PathTracing AOV setting")
            settings.set("/rtx/pathtracing/illuminanceAOV", True)
            if settings.get("/rtx/pathtracing/illuminanceAOV") is not True:
                raise RuntimeError("incident illuminance AOV setting did not take effect")
        if primary_visibility is not None:
            manifest["primary_visibility_opinion"] = opinions.override_attribute(light, "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool, primary_visibility)
        unit_factor = knob("OBS_SOLAR_TEST_UNIT_FACTOR", 1.0)
        if not np.isfinite(unit_factor) or unit_factor <= 0:
            raise ValueError("diagnostic unit factor must be finite and positive")
        manifest["unit_factor_qualification"] = (
            "unchanged physical units"
            if unit_factor == 1.0
            else "diagnostic scene-unit distortion: SphereLight radius is not rescaled, so its physical radius changes; no physical irradiance acceptance claim"
        )
        r.units = original_units * unit_factor
        UsdGeom.SetStageMetersPerUnit(r.stage, r.units)
        if unit_factor != 1:
            with Sdf.ChangeBlock():
                solar_points.Set((np.asarray(original_points, dtype=np.float64) / unit_factor).astype(np.float32))
                solar_normals.Set(original_normals)
        r.rendered_snapshot = None
        if knob("OBS_SOLAR_TEST_MESH_LIGHT_API", 0):
            UsdLux.MeshLightAPI.Apply(sun)
        if knob("OBS_SOLAR_TEST_DISABLE_SELF_SHADOW", 0):
            sun.CreateAttribute(shadow_name, Sdf.ValueTypeNames.Bool).Set(True)
        if knob("OBS_SOLAR_TEST_EXCLUDE_SELF_SHADOW", 0):
            UsdLux.MeshLightAPI.Apply(sun)
            UsdLux.LightAPI(sun).GetShadowLinkCollectionAPI().CreateExcludesRel().SetTargets([sun.GetPath()])
        for prim in hidden:
            opinions.override_attribute(prim, "visibility", Sdf.ValueTypeNames.Token, UsdGeom.Tokens.invisible)
        settings.set("/rtx/rendermode", renderer)
        settings.set("/rtx/pathtracing/ris/meshLights", True)
        settings.set("/rtx/pathtracing/radianceBias", 0.0)
        settings.set("/rtx/rtpt/ris/meshLights", True)
        settings.set("/rtx/rtpt/fireflyFilter/enabled", False)
        settings.set("/rtx/rtpt/cached/enabled", bool(knob("OBS_SOLAR_TEST_RADIANCE_CACHE", 0)))
        settings.set("/rtx/rtpt/lightcache/cached/enabled", bool(knob("OBS_SOLAR_TEST_LIGHT_CACHE", 0)))
        settings.set("/rtx/pathtracing/optixDenoiser/enabled", False)
        settings.set("/rtx/pathtracing/fireflyFilter/enabled", False)
        settings.set("/rtx/pathtracing/cached/enabled", bool(knob("OBS_SOLAR_TEST_RADIANCE_CACHE", 0)))
        settings.set("/rtx/pathtracing/lightcache/cached/enabled", bool(knob("OBS_SOLAR_TEST_LIGHT_CACHE", 0)))
        if "OBS_SOLAR_TEST_DISTILLING" in os.environ:
            key = "/rtx/mdltranslator/mdlDistilling"
            if not isinstance(settings.get(key), bool):
                raise RuntimeError("native MDL distillation setting is unavailable")
            settings.set(key, bool(knob("OBS_SOLAR_TEST_DISTILLING", 1)))
        if "OBS_SOLAR_TEST_FP16_RADIANCE_SCALE" in os.environ:
            key = "/rtx/raytracing/fp16RadianceScaleFactor"
            value = knob("OBS_SOLAR_TEST_FP16_RADIANCE_SCALE", 128.0)
            if not isinstance(settings.get(key), (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError("a registered positive finite solar storage-scale diagnostic is required")
            settings.set(key, value)
        for key in keys:
            if "/fireflyFilter/max" in key:
                settings.set(key, knob("OBS_SOLAR_TEST_INTENSITY_CEILING", 1e20))
        index = r.ref.indices["Sun"]
        center = r.snapshot["states"][index, :3]
        radius = float(r.ref.radii[index, 0])
        weights = Colorimetry(r.root).rgb_to_xyz[1]
        illum = float(light.GetAttribute("photometric:illuminance").Get())
        reference = float(light.GetAttribute("photometric:illuminance:distance").Get())
        color = light.GetAttribute("inputs:color").Get()
        radiance_scale = knob("OBS_SOLAR_TEST_RADIANCE_SCALE", 1.0)
        if not np.isfinite(radiance_scale) or radiance_scale <= 0:
            raise ValueError("diagnostic radiance scale must be finite and positive")
        directory = Path(os.environ["OBS_PACKAGE_ROOT"]) / "assets/materials/observatory"
        plate = UsdGeom.Mesh.Define(r.stage, path + "/Plate")
        plate.CreateFaceVertexCountsAttr([4])
        plate.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        plate.CreateSubdivisionSchemeAttr("none")
        material = UsdShade.Material.Define(r.stage, path + "/Lambert")
        shader = UsdShade.Shader.Define(r.stage, path + "/Lambert/Shader")
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath(str(directory / "LambertReference.mdl")), "mdl")
        shader.SetSourceAssetSubIdentifier("LambertReference", "mdl")
        reflectance = knob("OBS_SOLAR_TEST_PLATE_REFLECTANCE", 0.5)
        shader.CreateInput("reflectance", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(reflectance))
        material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(material)
        units = UsdGeom.GetStageMetersPerUnit(r.stage)
        r.focus = "Sun"
        r.preset = "body"
        r.camera_owned = True
        add_aov_to_viewport(r.view, "HdrColor")
        for coefficient in (
            (candidate["model"]["limb_coefficient"],) if candidate else ((0.0,) if emitter in ("omnisurface", "omniemissive", "sphere") else (0.0, 3 / 5))
        ):
            mdl = Path(knob("OBS_SOLAR_TEST_MDL", str(directory / "SolarPhotosphere.mdl")))
            if candidate:
                mdl = Path(next(row["path"] for row in candidate["files"] if row["path"].endswith(".mdl")))
            solar, model = (
                author_appearance(r.stage, path + "/SunMaterial", candidate)
                if candidate
                else author(r.stage, path + "/SunMaterial", mdl, illum * radiance_scale, reference, radius, color, coefficient, weights)
            )
            if knob("OBS_SOLAR_TEST_STANDARD_INPUTS", 0):
                named = UsdShade.Shader(r.stage.GetPrimAtPath(path + "/SunMaterial/Shader"))
                named.GetPrim().RemoveProperty("inputs:disk_center_luminance")
                named.GetPrim().RemoveProperty("inputs:solar_color")
                named.CreateInput(knob("OBS_SOLAR_TEST_INTENSITY_INPUT", "emission_intensity"), Sdf.ValueTypeNames.Float).Set(
                    model["disk_center_luminance_cd_m2"]
                )
                named.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*model["normalized_color"]))
                named.CreateInput("emission_mode", Sdf.ValueTypeNames.Int).Set(1)
                named.CreateInput("emission_weight", Sdf.ValueTypeNames.Float).Set(1.0)
            if emitter in ("omnisurface", "omniemissive"):
                emitter_shader = UsdShade.Shader(r.stage.GetPrimAtPath(path + "/SunMaterial/Shader"))
                for name in ("disk_center_luminance", "limb_coefficient", "solar_color", "use_continuum_contrast", "continuum_contrast_map"):
                    emitter_shader.GetPrim().RemoveProperty("inputs:" + name)
            if emitter == "omnisurface":
                emitter_shader.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"), "mdl")
                emitter_shader.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
                for name, value in [
                    ("diffuse_reflection_weight", 0.0),
                    ("specular_reflection_weight", 0.0),
                    ("coat_weight", 0.0),
                    ("emission_weight", 1.0),
                    ("emission_intensity", model["disk_center_luminance_cd_m2"]),
                ]:
                    emitter_shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)
                emitter_shader.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*model["normalized_color"]))
                emitter_shader.CreateInput("emission_mode", Sdf.ValueTypeNames.Int).Set(1)
            elif emitter == "omniemissive":
                emitter_shader.SetSourceAsset(Sdf.AssetPath("OmniEmissive.mdl"), "mdl")
                emitter_shader.SetSourceAssetSubIdentifier("OmniEmissive", "mdl")
                emitter_shader.CreateInput("emission_intensity", Sdf.ValueTypeNames.Float).Set(model["disk_center_luminance_cd_m2"])
                emitter_shader.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*model["normalized_color"]))
                emitter_shader.CreateInput("compensate_camera_exposure", Sdf.ValueTypeNames.Bool).Set(False)
                emitter_shader.CreateInput("backface_emission", Sdf.ValueTypeNames.Bool).Set(False)
            elif emitter == "sphere":
                black = UsdShade.Shader(r.stage.GetPrimAtPath(path + "/SunMaterial/Shader"))
                for name in ("disk_center_luminance", "limb_coefficient", "solar_color", "use_continuum_contrast", "continuum_contrast_map"):
                    black.GetPrim().RemoveProperty("inputs:" + name)
                black.SetSourceAsset(Sdf.AssetPath(str(directory / "LambertReference.mdl")), "mdl")
                black.SetSourceAssetSubIdentifier("LambertReference", "mdl")
                black.CreateInput("reflectance", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0))
                light_illuminance.Set(illum * radiance_scale)
            elif emitter != "custom":
                raise ValueError("unknown diagnostic emitter")
            UsdShade.MaterialBindingAPI.Apply(sun).Bind(solar)
            resolved_material = UsdShade.MaterialBindingAPI(sun).ComputeBoundMaterial()[0]
            manifest["surface_binding"] = {"expected": str(solar.GetPath()), "resolved": str(resolved_material.GetPath())}
            if resolved_material.GetPath() != solar.GetPath():
                raise RuntimeError("stronger material opinion prevents solar diagnostic ownership")
            expected_visibility = {str(prim.GetPath()): str(UsdGeom.Tokens.invisible) for prim in hidden}
            expected_visibility[str(light.GetPath())] = str(UsdGeom.Tokens.inherited if emitter == "sphere" else UsdGeom.Tokens.invisible)
            expected_visibility[str(sun.GetPath())] = surface_visibility if emitter == "sphere" else str(UsdGeom.Tokens.inherited)
            for distance in (radius * knob("OBS_SOLAR_TEST_NEAR_RADII", 4.0), reference, reference * knob("OBS_SOLAR_TEST_FAR_AU", 2.0)):
                expected_illuminance = illum * radiance_scale * (reference / distance) ** 2
                if candidate:
                    source_values = np.load(Path(candidate["source_surface_manifest"]).parent / "contrast.npy", mmap_mode="r")
                    observer_body = np.asarray(r.snapshot["orientations"]["Sun"]).T @ np.array([0.0, -distance, 0.0])
                    expected_illuminance = await asyncio.to_thread(reference_irradiance, model, observer_body, source_values)
                    guard.check()
                width = distance * knob("OBS_SOLAR_TEST_PLATE_DISTANCE_FRACTION", 1e-4)
                plate_center = center + np.array([0.0, -distance, 0.0])
                r.eye = plate_center + np.array([0.0, width * knob("OBS_SOLAR_TEST_PLATE_CAMERA_FACTOR", 3.0), 0.0])
                r.target = plate_center
                r.rotation = look_rotation(r.eye, r.target, [0, 0, 1])
                r.origin = r.eye.copy()
                r.previous_guard_eye = r.eye.copy()
                r._render()
                for prim in hidden:
                    opinions.override_attribute(prim, "visibility", Sdf.ValueTypeNames.Token, expected_visibility[str(prim.GetPath())])
                guard.camera_ready()
                local = np.array([[-width, 0.0, -width], [-width, 0.0, width], [width, 0.0, width], [width, 0.0, -width]])
                plate.CreatePointsAttr(stage_points(local + plate_center, r))
                for attr, value in zip(
                    attrs,
                    [
                        knob("OBS_EXPOSURE_FNUMBER", 16.0),
                        knob("OBS_EXPOSURE_ISO", 100.0),
                        1 / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0),
                        (distance / reference) ** 2 / radiance_scale,
                    ],
                    strict=False,
                ):
                    attr.Set(value)
                required = knob("OBS_SOLAR_IRRADIANCE_SAMPLES", 512)
                previous = r.view.frame_info.get("frame_number")
                progress = time.perf_counter()
                settled = 0
                while settled < required or (renderer == "PathTracing" and r.view.frame_info.get("progression", 0) < required):
                    await app.next_update_async()
                    current = r.view.frame_info.get("frame_number")
                    guard.check()
                    if current != previous:
                        settled += 1
                        previous = current
                        progress = time.perf_counter()
                    if time.perf_counter() - progress > knob("OBS_SOLAR_RENDER_STALL_S", 30.0):
                        raise RuntimeError("solar irradiance renderer stopped producing frames")
                expected = {
                    "light_center_m": center.tolist(),
                    "light_radius_m": radius,
                    "plate_center_m": plate_center.tolist(),
                    "camera_center_m": r.eye.tolist(),
                    "center_distance_m": distance,
                    "plate_width_m": 2 * width,
                }
                manifest["visibility_current"] = visibility_contract([*hidden, sun], expected_visibility)
                if not manifest["visibility_current"]["matches"]:
                    raise RuntimeError("solar diagnostic resolved visibility differs from the isolated emitter contract")
                verify_surface_visibility(sun, surface_override)
                geometry = geometry_contract(r, {"light": light, "surface": sun, "plate": plate.GetPrim(), "camera": r.camera.GetPrim()}, expected)
                filename = out / f"{len(rows):03d}.exr"
                capture = IrradianceCapture(filename, illuminance_aov)
                result = await r.view.schedule_capture(capture).wait_for_result()
                guard.check()
                visibility_after = visibility_contract([*hidden, sun], expected_visibility)
                atomic_json(
                    out / f"{len(rows):03d}_capture_contract.json",
                    {
                        "geometry": geometry,
                        "visibility": manifest["visibility_current"],
                        "visibility_after_capture": visibility_after,
                        "surface_binding": manifest["surface_binding"],
                        "aovs": capture.observed,
                        "capture_error": capture.error,
                    },
                )
                if capture.error:
                    raise RuntimeError(capture.error)
                if not visibility_after["matches"]:
                    raise RuntimeError("solar diagnostic visibility changed while capturing")
                verify_surface_visibility(sun, surface_override)
                if "HdrColor" not in result:
                    raise RuntimeError(f"irradiance capture failed: {result}")
                start = time.perf_counter()
                while any(not item.is_file() or not item.stat().st_size for item in capture.files.values()):
                    if time.perf_counter() - start > knob("OBS_CAPTURE_WRITE_STALL_S", 30.0):
                        raise RuntimeError("irradiance writer stalled")
                    await app.next_update_async()
                    guard.check()
                rows.append(
                    {
                        "path": str(filename),
                        "sha256": sha256(filename),
                        "model": model,
                        "distance_m": distance,
                        "reflectance": reflectance,
                        "expected_center_illuminance_lux": expected_illuminance,
                        "linear_exposure_scale": float(r.camera.ComputeLinearExposureScale()),
                        "luminance_weights": weights.tolist(),
                        "renderer_settings": {key: settings.get(key) for key in keys},
                        "frame_info": {key: value for key, value in r.view.frame_info.items() if key != "metadata"},
                    }
                )
                rows[-1].update(
                    geometry=geometry,
                    native_aov_capture=capture.observed,
                    aov_files={name: {"path": str(item), "sha256": sha256(item), "bytes": item.stat().st_size} for name, item in capture.files.items()},
                    renderer_contract=json_value(settings.get("/rtx")),
                    render_product_attributes={
                        attr.GetName(): {"value": json_value(attr.Get()), "authored": attr.HasAuthoredValueOpinion(), "type": str(attr.GetTypeName())}
                        for attr in product.GetPrim().GetAttributes()
                    },
                    camera_attributes={attr.GetName(): json_value(attr.Get()) for attr in attrs},
                )
                rows[-1]["visibility"] = manifest["visibility_current"]
                rows[-1]["surface_binding"] = manifest["surface_binding"]
                if primary_visibility is not None and light.GetAttribute("visibleInPrimaryRay").Get() != primary_visibility:
                    raise RuntimeError("primary visibility changed while capturing")
                if illuminance_aov and settings.get("/rtx/pathtracing/illuminanceAOV") is not True:
                    raise RuntimeError("incident illuminance setting changed while capturing")
                if candidate:
                    rows[-1]["irradiance_reference"] = {
                        "method": "independent finite-surface integration over source contrast grid",
                        "observer_body_m": observer_body.tolist(),
                        "appearance_identity": candidate["identity"],
                        "contrast_normalization": model["contrast_normalization"],
                        "shape": list(source_values.shape),
                    }
                rows[-1]["diagnostic_radiance_scale"] = radiance_scale
                rows[-1]["physical_center_illuminance_lux"] = illum * (reference / distance) ** 2
                rows[-1]["emitter"] = emitter
                rows[-1]["standard_emission_inputs"] = bool(knob("OBS_SOLAR_TEST_STANDARD_INPUTS", 0))
                rows[-1]["emission_intensity_input"] = knob("OBS_SOLAR_TEST_INTENSITY_INPUT", "emission_intensity")
                rows[-1]["mdl_path"] = str(mdl)
                rows[-1]["mdl_sha256"] = sha256(mdl)
                rows[-1]["mesh_light_api"] = bool(sun.HasAPI(UsdLux.MeshLightAPI))
                rows[-1]["diagnostic_self_shadow_disabled"] = bool(sun.GetAttribute(shadow_name).Get()) if sun.GetAttribute(shadow_name) else False
                rows[-1]["shadow_link_excludes"] = (
                    [str(target) for target in sun.GetRelationship(link_name).GetTargets()] if sun.GetRelationship(link_name) else []
                )
                rows[-1]["meters_per_unit"] = r.units
                rows[-1]["diagnostic_unit_factor"] = unit_factor
                r.activity.emit(
                    "validation.solar_irradiance.progress",
                    emitter=emitter,
                    coefficient=coefficient,
                    distance_m=distance,
                    capture=str(filename),
                    frame_number=r.view.frame_info.get("frame_number"),
                )
                atomic_json(out / "manifest.json", manifest)
        manifest["status"] = "captures complete"
        atomic_json(out / "manifest.json", manifest)
        r.activity.emit("validation.solar_irradiance.captured", path=str(out / "manifest.json"))
    except BaseException as exc:
        failure = exc
        manifest["status"] = "interrupted" if guard.interrupted else "failed"
        atomic_json(out / "failure.json", {"error": f"{type(exc).__name__}: {exc}", "captures": rows})
        raise
    finally:
        failures = []

        def restore_one(label, operation):
            try:
                return operation()
            except BaseException as exc:
                failures.append(f"{label}: {type(exc).__name__}: {exc}")

        def remove_diagnostic():
            with Usd.EditContext(r.stage, opinions.target):
                r.stage.RemovePrim(path)

        restore_one("diagnostic prim", remove_diagnostic)
        r.units = original_units
        r.rendered_snapshot = None
        for key, value in saved_settings.items():
            restore_one(key, lambda key=key, value=value: settings.destroy_item(key) if value is None else settings.set(key, value))
        manifest["restoration"] = restore_one("authored opinions", opinions.restore)
        manifest["restored_settings"] = restore_one("settings readback", lambda: verify_settings(settings, saved_settings))
        if not guard.interrupted:
            for key, value in camera.items():
                setattr(r, key, value)
            r.camera_owned = owned
            r.focus = focus
            r.preset = preset
        r.previous_guard_eye = r.eye.copy()
        restore_one("render restoration", r._render)
        manifest.update(restored_at=utc(), physical_snapshot_preserved=r.snapshot is guard.snapshot, interrupted=guard.interrupted)
        if failures:
            manifest["status"] = "restoration failed"
            manifest["restoration_errors"] = failures
            if failure is not None:
                manifest["primary_error"] = f"{type(failure).__name__}: {failure}"
        atomic_json(out / "manifest.json", manifest)
        if failures and failure is None:
            raise RuntimeError(f"solar diagnostic restoration failed: {failures}")


if not globals().get("OBS_CALIBRATION_LIBRARY", False):
    validation_task = Runtime.active_instance.track_task(checks(), "native_solar_irradiance")
