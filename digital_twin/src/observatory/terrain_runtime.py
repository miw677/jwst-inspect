"""Stream measured surface tiles while keeping all live-stage mutations on Kit's thread."""

import hashlib
import json
import os
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade

from .coastal_navigation import CoastalNavigation
from .common import PendingAction, atomic_json, knob, sha256, utc
from .frames import look_rotation
from .ocean_material import OceanMaterial
from .ocean_material import author as author_ocean
from .ocean_selection import create_selection, selection_path, validate_selection
from .provider_runtime import serializable
from .terrain_planner import TerrainPlanner
from .terrain_preparation import prepare_boundaries, prepare_geometry
from .terrain_stitch import stitch_boundaries
from .terrain_tiles import TileFactory, children, roots


def _array_evidence(value):
    if value is None:
        return {"available": False}
    array = np.asarray(value)
    canonical = np.ascontiguousarray(array, dtype="<f4" if array.dtype.kind == "f" else "<i8")
    return {
        "available": True,
        "shape": list(canonical.shape),
        "dtype": canonical.dtype.str,
        "sha256": hashlib.sha256(canonical.tobytes()).hexdigest(),
        "finite": bool(np.isfinite(canonical).all()),
    }


def _attribute_agrees(fabric_value, usd_value):
    """Compare authored USD values with their available Fabric counterparts."""
    if not usd_value.get("available"):
        return not fabric_value.get("available")
    return bool(fabric_value.get("available")) and fabric_value == usd_value


def _mesh_evidence(shape):
    return {
        "path": str(shape.GetPath()),
        "points": _array_evidence(shape.GetPointsAttr().Get()),
        "normals": _array_evidence(shape.GetNormalsAttr().Get()),
        "normals_interpolation": str(shape.GetNormalsInterpolation()),
        "face_vertex_indices": _array_evidence(shape.GetFaceVertexIndicesAttr().Get()),
        "face_vertex_counts": _array_evidence(shape.GetFaceVertexCountsAttr().Get()),
    }


def _mesh_at_evidence(stage, path):
    prim = stage.GetPrimAtPath(path)
    return _mesh_evidence(UsdGeom.Mesh(prim)) if prim and prim.IsA(UsdGeom.Mesh) else {"path": str(path), "available": False}


def _fabric_mesh_evidence(runtime, path):
    try:
        import omni.usd
        from usdrt import Usd as RtUsd

        context = omni.usd.get_context()
        if context.get_stage().GetRootLayer().identifier != runtime.stage.GetRootLayer().identifier:
            raise RuntimeError("active native stage differs from the diagnostic source stage")
        stage = RtUsd.Stage.Attach(context.get_stage_id())
        prim = stage.GetPrimAtPath(path, False)
        if not prim or not prim.IsValid():
            return {"available": False, "reason": "prim is absent in Fabric; prefetch is disabled"}
        values = {}
        for name in ("points", "normals", "primvars:normals", "faceVertexIndices", "faceVertexCounts"):
            attr = prim.GetAttribute(name)
            values[name] = _array_evidence(attr.Get()) if attr and attr.IsValid() else {"available": False}
        return {
            "available": True,
            "prefetch_from_usd": False,
            "attributes": values,
            "qualification": "existing Fabric data only; no synchronization or authoring; internal RTX buffers remain unobserved",
        }
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}", "prefetch_from_usd": False}


def mesh(stage, path, data, units, points="points_m", normals="normals"):
    """Author a polygonal tile with explicit vertex normals when supplied."""
    shape = UsdGeom.Mesh.Define(stage, path)
    prepared = data.get("_usd_arrays")
    shape.CreatePointsAttr(prepared[points] if prepared is not None else (data[points] / units).astype(np.float32))
    shape.CreateFaceVertexCountsAttr(prepared["counts"] if prepared is not None else np.full(len(data["indices"]) // 4, 4, dtype=np.int32))
    shape.CreateFaceVertexIndicesAttr(prepared["indices"] if prepared is not None else data["indices"].astype(np.int32))
    shape.CreateSubdivisionSchemeAttr("none")
    if normals is not None:
        shape.CreateNormalsAttr(prepared[normals] if prepared is not None else data[normals].astype(np.float32))
        shape.SetNormalsInterpolation("vertex")
    UsdGeom.PrimvarsAPI(shape).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        prepared["uv"] if prepared is not None else data["uv"].astype(np.float32)
    )
    return shape


def texture_input(stage, material, name, path, color_space):
    shader = UsdShade.Shader.Define(stage, material + "/" + name)
    shader.CreateIdAttr("UsdUVTexture")
    shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
    shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(color_space)
    shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    uv = UsdShade.Shader.Define(stage, material + "/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    shader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    return shader


def default_ocean_roughness():
    """The tile's water roughness before a dated wind field is applied: the Cox-Munk slope standard deviation at a climatological open-ocean wind (OBS_OCEAN_DEFAULT_WIND_M_S), so the sea glints like water and not like a polished sphere; an explicit OBS_OCEAN_ROUGHNESS overrides it."""
    explicit = os.environ.get("OBS_OCEAN_ROUGHNESS")
    if explicit is not None:
        return float(explicit)
    from .ocean_material import beckmann_alpha

    return float(beckmann_alpha(knob("OBS_OCEAN_DEFAULT_WIND_M_S", 7.0)))


def night_texture_path(directory):
    """The tile's night-light crop when the tile factory produced one."""
    path = Path(directory) / "night.png"
    return path if path.exists() else None


def author_tile(stage, base, directory, data, units, manifest, atmosphere_record=None, sun_direction=None):
    # Compose a complete tile away from live-stage observers; with an atmosphere shell record the land is lit through that atmosphere.
    transform = UsdGeom.Xform.Define(stage, base)
    operations = transform.GetOrderedXformOps()
    if operations and (len(operations) != 1 or operations[0].GetOpType() != UsdGeom.XformOp.TypeTranslate):
        raise ValueError(f"unexpected terrain transform ownership at {base}")
    translation = operations[0] if operations else transform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    translation.Set(Gf.Vec3d(*(data["center_m"] / units)))
    transform.GetPrim().CreateAttribute("observatory:terrainManifest", Sdf.ValueTypeNames.String).Set(str(directory / "manifest.json"))
    transform.GetPrim().CreateAttribute("observatory:sourceErrorBoundM", Sdf.ValueTypeNames.Double).Set(manifest["conservative_error_m"])
    shape = mesh(stage, base + "/Surface", data, units)
    path = base + "/Looks/Land"
    roughness = float(knob("OBS_TERRAIN_ROUGHNESS", 0.85))
    night = night_texture_path(directory)
    # city lights are emission: present by day too, outshone by sunlight, visible on the night side and under the dark-sky camera; full scale maps to the luminance of a bright city core seen from orbit (VIIRS DNB radiances near 1e-7 W cm-2 sr-1, about 0.7 cd/m2 photopic), a reference value recorded as such
    night_scale = float(knob("OBS_NIGHT_LIGHTS_EMISSION", 0.7))
    if atmosphere_record is not None:
        from .atmosphere import author_vertical, bind_surface

        # the geocentric direction of each vertex, within a fifth of a degree of the geodetic vertical; the tile frame is the body frame translated to the tile centre
        if "_usd_arrays" in data:
            from .atmosphere import VERTICAL_PRIMVAR

            UsdGeom.PrimvarsAPI(shape).CreatePrimvar(VERTICAL_PRIMVAR, Sdf.ValueTypeNames.Float3Array, UsdGeom.Tokens.vertex).Set(
                data["_usd_arrays"]["vertical"]
            )
        else:
            author_vertical(shape, np.asarray(data["points_m"], dtype=float) + np.asarray(data["center_m"], dtype=float))
        textures = [("albedo", directory / "color.png", "sRGB")] + ([("night", night, "sRGB")] if night is not None else [])
        values = [("roughness", Sdf.ValueTypeNames.Float, roughness)] + ([("night_scale", Sdf.ValueTypeNames.Float, night_scale)] if night is not None else [])
        bind_surface(stage, shape.GetPrim(), path, atmosphere_record, "EarthLand", sun_direction, textures, values)
    else:
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        texture = texture_input(stage, path, "Color", directory / "color.png", "sRGB")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
        if night is not None:
            lights = texture_input(stage, path, "Night", night, "sRGB")
            lights.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(night_scale, night_scale, night_scale, 1.0))
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(lights.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
    if "ocean_points_m" in data:
        # Polygonal meshes without normals render faceted; retain the measured geoid's smooth field.
        water = mesh(stage, base + "/Ocean", data, units, "ocean_points_m", "ocean_normals")
        path = base + "/Looks/Ocean"
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        color = texture_input(stage, path, "WaterLeaving", directory / "ocean_color.tif", "raw")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color.ConnectableAPI(), "rgb")
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(knob("OBS_OCEAN_IOR", 1.333))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(default_ocean_roughness())
        texture = texture_input(stage, path, "OceanMask", directory / "ocean.png", "raw")
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(), "r")
        shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(knob("OBS_OCEAN_MASK_THRESHOLD", 0.5))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(water.GetPrim()).Bind(material)
        water.GetPrim().CreateAttribute("observatory:materialModel", Sdf.ValueTypeNames.String).Set(
            "monthly source-derived Lambert-equivalent water-leaving colour under dielectric interface; no daily ocean state, waves, tides, angular retrieval correction or atmosphere; native radiometry pending"
        )
        water.GetPrim().CreateAttribute("observatory:oceanReferencePeriod", Sdf.ValueTypeNames.String).Set(manifest["ocean_color"]["reference_period"])
        water.GetPrim().CreateAttribute("observatory:oceanMissingMode", Sdf.ValueTypeNames.String).Set(manifest["ocean_color"]["missing_mode"])
    return transform


class TerrainRuntime:
    def __init__(self, runtime):
        self.runtime = runtime
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observatory-terrain")
        self.preparation_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observatory-terrain-gpu")
        self.external_uploads = {}
        self.authored_geometry = {}
        self.stitch_future = None
        self.stitch_visible = set()
        self.prepared_tile = None
        self.commit_started = 0.0
        self.committed_this_update = False
        self.future = self.pool.submit(TileFactory, runtime.root)
        self.factory = None
        self.ready = False
        self.closed = False
        self.coastal_future = self.pool.submit(CoastalNavigation, runtime.root)
        self.initialize_ocean()
        self.loaded = {}
        self.visible = set()
        self.geometry = {}
        self.descriptors = {}
        self.last_plan = 0.0
        self.plan = None
        self.queue = []
        self.pinned = set()
        self.failure = None
        self.route_tiles = set()
        self.route_desired = set()
        self.route_body = None
        self.route_release_started = None
        self.pending_key = None
        self.atmosphere_resolved = False
        self.atmosphere = None
        self.sun_direction = None
        self.sun_checked = 0.0
        self.lit_shaders = set()
        self.metrics = {"tiles_loaded": 0, "tiles_visible": 0, "pending": 0, "source_resolution_limited": 0}
        runtime.activity.emit(
            "terrain.started", backend="source I/O worker; CUDA geometry and boundaries; Kit stage commits", source_workers=1, gpu_preparation_workers=1
        )

    def atmosphere_record(self, body):
        """The atmosphere shell the build bound around Earth, when it carries surface illumination; tiles follow the stage, never a separate knob."""
        if body != "Earth":
            return None
        if not self.atmosphere_resolved:
            from .atmosphere import shell_manifest

            prim = self.runtime.stage.GetPrimAtPath("/World/Bodies/Earth/Atmosphere")
            attribute = prim.GetAttribute("observatory:atmosphere") if prim else None
            if attribute and attribute.Get():
                bound = json.loads(attribute.Get())["shell"]
                record = shell_manifest(self.runtime.root)
                if record["identity_key"] != bound:
                    raise ValueError(
                        f"stage atmosphere shell {bound[:16]} differs from the attempt's current shell {record['identity_key'][:16]}; rebuild the scene"
                    )
                self.atmosphere = record if record.get("surface", {}).get("enabled") else None
                if self.atmosphere is not None:
                    from .atmosphere import sun_direction_world

                    self.sun_direction = sun_direction_world(self.runtime.stage)
                    clouds = self.runtime.stage.GetPrimAtPath("/World/Bodies/Earth/Clouds")
                    lighting = clouds.GetAttribute("observatory:atmosphereLighting") if clouds else None
                    if lighting and lighting.Get():
                        self.lit_shaders.add(json.loads(lighting.Get())["shader"])
                print(
                    f"[terrain atmosphere] shell={bound[:16]} surface_lighting={self.atmosphere is not None} sun_direction={None if self.sun_direction is None else np.round(self.sun_direction, 6).tolist()} lit_shaders={len(self.lit_shaders)}",
                    flush=True,
                )
            else:
                print("[terrain atmosphere] stage has no Earth atmosphere shell; tiles keep preview-surface lighting", flush=True)
            self.atmosphere_resolved = True
        return self.atmosphere

    def refresh_atmosphere_sun(self):
        """Write the current Earth-to-Sun direction to the atmosphere-lit shaders once the Earth's motion has turned it past the tolerance."""
        if self.atmosphere is None or not self.lit_shaders:
            return
        now = time.perf_counter()
        if now - self.sun_checked < float(knob("OBS_ATMOSPHERE_SUN_CHECK_S", 1.0)):
            return
        self.sun_checked = now
        from .atmosphere import sun_direction_world, update_sun_direction

        direction = sun_direction_world(self.runtime.stage)
        turned = float(np.degrees(np.arccos(np.clip(np.dot(direction, self.sun_direction), -1.0, 1.0))))
        # the Earth's orbit turns the direction about a degree a day; a tolerance of hundredths of a degree moves the lit terminator by kilometres
        if turned < float(knob("OBS_ATMOSPHERE_SUN_TOLERANCE_DEG", 0.05)):
            return
        stamp = time.perf_counter()
        updated = update_sun_direction(self.runtime.stage, self.lit_shaders, direction)
        self.lit_shaders = {path for path in self.lit_shaders if self.runtime.stage.GetPrimAtPath(path)}
        self.sun_direction = direction
        print(f"[terrain atmosphere] sun direction turned {turned:.4f} deg; updated {updated} shaders in {time.perf_counter() - stamp:.3f} s", flush=True)

    def initialize_ocean(self, color_manifest=None):
        if not hasattr(self, "ocean_bound_manifests"):
            self.ocean_bound_manifests = {}
            self.ocean_work_kind = None
            self.ocean_work_token = None
            self.ocean_hold = None
            self.ocean_color_manifest = None
        if not hasattr(self, "ocean_selection"):
            self.ocean_selection = None
            self.ocean_selection_error = None
            self.ocean_init_resolved = self.ocean_service is not None if hasattr(self, "ocean_service") else False
        if hasattr(self, "ocean_init"):
            if color_manifest is not None:
                raise RuntimeError("use set_ocean to replace an initialized color source")
            return
        self.ocean_init = self.pool.submit(self._initialize_ocean_service, color_manifest)
        self.ocean_service = None
        self.ocean_future = None
        self.ocean_prepared = None
        self.ocean_request = None
        self.ocean_apply_queue = []
        self.ocean_failure = None
        self.ocean_status = "initializing"
        self.ocean_startup_utc = self.runtime.snapshot["clock"]["utc"]
        self.ocean_reference_utc = None
        self.ocean_startup_checked = False
        self.ocean_applied_tiles = 0
        self.ocean_last_report = 0.0
        self.manifests = {}
        self.ocean_color_manifest = str(color_manifest) if color_manifest is not None else None

    def _initialize_ocean_service(self, color_manifest):
        path = selection_path(self.runtime.root)
        record = None
        if color_manifest is None and path.exists():
            try:
                record = validate_selection(json.loads(path.read_text()))
            except Exception as exc:
                return {
                    "service": None,
                    "selection": None,
                    "error": f"{type(exc).__name__}: {exc}; explicitly select a reviewed color_manifest and reference_utc to replace this saved choice",
                }
        service = OceanMaterial(
            self.runtime.root,
            color_manifest=record["color_manifest"]["path"] if record else color_manifest,
            **({"wind_manifest": record["wind_manifest"]["path"]} if record else {}),
        )
        return {"service": service, "selection": record, "error": None}

    def set_ocean(self, reference_utc=None, color_manifest=None):
        if self.closed:
            raise RuntimeError("terrain has closed")
        self.initialize_ocean()
        if self.ocean_request is not None or self.ocean_future is not None or self.ocean_apply_queue:
            raise RuntimeError("wait for the pending ocean material operation")
        if getattr(self.runtime, "capture_hold", None):
            raise RuntimeError("wait for synchronized capture before changing ocean materials")
        if self.ocean_selection_error and (color_manifest is None or reference_utc in (None, "nearest")):
            raise RuntimeError(self.ocean_selection_error)
        simulation_utc = self.runtime.snapshot["clock"]["utc"]
        if reference_utc is not None and reference_utc != "nearest" and np.isnat(np.datetime64(reference_utc, "us")):
            raise ValueError("ocean reference must be a finite UTC epoch or nearest")
        path = str(Path(color_manifest).resolve()) if color_manifest is not None else None
        expected = sha256(path) if path else None
        future = Future()
        self.ocean_request = {
            "future": future,
            "simulation_utc": simulation_utc,
            "reference_utc": reference_utc,
            "color_manifest": path,
            "color_sha256": expected,
        }
        self.ocean_status = "queued"
        self.ocean_failure = None
        self.ocean_startup_checked = True
        try:
            if hasattr(self.runtime, "acquire_transport_hold"):
                self.ocean_hold = self.runtime.acquire_transport_hold(
                    "ocean_material", "retain the physical epoch while source-bound water and wind materials are prepared and applied"
                )
            self.runtime.activity.emit(
                "ocean.requested",
                simulation_utc=simulation_utc,
                reference_utc=reference_utc,
                color_manifest=path,
                color_sha256=expected,
                selection="nearest retained center to startup UTC"
                if reference_utc == "nearest"
                else "explicit reference"
                if reference_utc is not None
                else "simulation epoch",
            )
        except Exception as exc:
            self.ocean_request = None
            self.ocean_status = "failed"
            self.ocean_failure = f"{type(exc).__name__}: {exc}"
            future.set_exception(exc)
            self._release_ocean_hold()
            raise
        return PendingAction(
            future,
            {
                "simulation_utc": simulation_utc,
                "reference_utc": reference_utc,
                "color_manifest": path,
                "color_sha256": expected,
                "phase": "queued CPU preparation; application completes on Kit thread",
            },
        )

    def _prepare_ocean_request(self, request, service):
        selected = service
        try:
            restored = request.get("restored_selection")
            if restored is not None:
                validate_selection(restored)
            path = request["color_manifest"]
            if path is not None:
                if sha256(path) != request["color_sha256"]:
                    raise ValueError("selected ocean color manifest changed before preparation")
                wind_path = (
                    restored["wind_manifest"]["path"]
                    if restored
                    else str(Path(service.wind.identity["directory"]) / "manifest.json")
                    if service is not None
                    else None
                )
                selected = OceanMaterial(self.runtime.root, color_manifest=path, wind_manifest=wind_path)
                if selected.color_identity["sha256"] != request["color_sha256"]:
                    raise ValueError("ocean color identity changed during service construction")
            if selected is None:
                raise RuntimeError(self.ocean_selection_error or "select an explicit ocean color source and reference UTC")
            reference = request["reference_utc"]
            selection = None
            if reference == "nearest":
                times = selected.wind.times
                target = np.datetime64(self.ocean_startup_utc, "us")
                reference = str(times[int(np.argmin(abs(times - target)))])
                selection = "nearest retained center to startup UTC"
            if restored is not None:
                selection = "restored validated observation selection"
            prepared = selected.prepare(request["simulation_utc"], reference)
            record = create_selection(selected, prepared, reference, self.runtime.session, selection)
            return {"service": selected, "prepared": prepared, "reference_utc": reference, "reference_selection": selection, "selection": record}
        except BaseException:
            if selected is not service and selected is not None:
                selected.close()
            raise

    def _release_ocean_hold(self):
        if self.ocean_hold is not None:
            self.runtime.release_transport_hold(self.ocean_hold)
            self.ocean_hold = None

    def _ocean_manifest(self, token):
        manifest = self.manifests.get(token)
        return manifest if manifest is not None else json.loads(Path(self.loaded[token].GetAttribute("observatory:terrainManifest").Get()).read_text())

    def ocean_tile_ready(self, token):
        if token[0] != "Earth" or self.ocean_prepared is None:
            return True
        manifest = self.manifests.get(token)
        if manifest is None:
            return True
        expected = self.ocean_prepared["water_leaving"]["sha256"]
        bound = self.ocean_bound_manifests.get(token, manifest)
        return bound["ocean_color"]["source"]["sha256"] == expected

    def apply_ocean(self, body, key, manifest):
        if body != "Earth" or self.ocean_prepared is None:
            return False
        base = f"/World/Bodies/{body}/Terrain/T_{key[0]}_{key[1]}_{key[2]}"
        water = self.runtime.stage.GetPrimAtPath(base + "/Ocean")
        if not water:
            return False
        lighting = self.atmosphere_record(body)
        mdl_path = lighting["surface"]["ocean_module"]["path"] if lighting is not None else None
        material, record = author_ocean(self.runtime.stage, base + "/Looks/Ocean", manifest, self.ocean_prepared, mdl_path=mdl_path)
        if lighting is not None:
            from .atmosphere import light_shader

            shader = UsdShade.Shader(self.runtime.stage.GetPrimAtPath(base + "/Looks/Ocean/WindSurface"))
            summary = light_shader(water, shader, lighting, "OceanSurface", lighting["surface"]["ocean_module"], self.sun_direction)
            self.lit_shaders.add(summary["shader"])
        UsdShade.MaterialBindingAPI.Apply(water).Bind(material)
        water.CreateAttribute("observatory:oceanWindUtc", Sdf.ValueTypeNames.String).Set(record["wind_utc"])
        water.CreateAttribute("observatory:oceanWindEpochMode", Sdf.ValueTypeNames.String).Set(record["epoch_mode"])
        return True

    def update_ocean(self):
        if self.closed:
            return
        if getattr(self.runtime, "capture_hold", None):
            return
        self.initialize_ocean()
        if self.ocean_service is None and self.ocean_status == "failed" and self.ocean_request is None:
            return
        request = self.ocean_request
        try:
            if not self.ocean_init_resolved:
                if not self.ocean_init.done():
                    return
                result = self.ocean_init.result()
                self.ocean_init_resolved = True
                if isinstance(result, dict):
                    self.ocean_service = result["service"]
                    self.ocean_selection = result["selection"]
                    self.ocean_selection_error = result["error"]
                else:
                    self.ocean_service = result
                if self.ocean_selection_error:
                    self.ocean_startup_checked = True
                    self.ocean_status = "selection invalid"
                    self.ocean_failure = self.ocean_selection_error
                    self.runtime.activity.emit("ocean.selection.invalid", path=str(selection_path(self.runtime.root)), message=self.ocean_selection_error)
                    if self.ocean_request is not None:
                        request = self.ocean_request
                        if request["color_manifest"] is None or request["reference_utc"] in (None, "nearest"):
                            raise RuntimeError(self.ocean_selection_error)
                        self.ocean_status = "queued"
                elif self.ocean_service is not None:
                    wind = self.ocean_service.wind
                    self.runtime.activity.emit(
                        "ocean.ready",
                        time_centers_utc=[str(wind.times[0]), str(wind.times[-1])],
                        source=wind.identity,
                        color=self.ocean_service.color_identity,
                        restored_selection=self.ocean_selection,
                    )
                    if self.ocean_selection is not None and self.ocean_request is None:
                        record = self.ocean_selection
                        self.set_ocean(record["reference_utc"], record["color_manifest"]["path"])
                        self.ocean_request["restored_selection"] = record
            if self.ocean_service is None and self.ocean_request is None:
                return
            if not self.ocean_startup_checked:
                self.ocean_startup_checked = True
                epoch = np.datetime64(self.runtime.snapshot["clock"]["utc"], "us")
                wind = self.ocean_service.wind
                if wind.times[0] <= epoch <= wind.times[-1]:
                    self.set_ocean()
                else:
                    self.ocean_status = "unavailable"
                    self.ocean_failure = "simulation date outside retained wind; select additional data or an explicit reference"
                    self.runtime.activity.emit(
                        "ocean.warning", message=self.ocean_failure, simulation_utc=str(epoch), retained_centers=[str(wind.times[0]), str(wind.times[-1])]
                    )
            request = self.ocean_request
            if request is not None and self.ocean_future is None and self.ocean_status == "queued":
                self.ocean_future = self.pool.submit(self._prepare_ocean_request, dict(request), self.ocean_service)
                self.ocean_work_kind = "request"
                self.ocean_status = "preparing"
            if self.ocean_future is not None and self.ocean_future.done():
                work = self.ocean_work_kind
                future = self.ocean_future
                self.ocean_future = None
                self.ocean_work_kind = None
                result = future.result()
                if work == "request":
                    prepared = result["prepared"]
                    candidate = result["service"]
                    if prepared["epoch_mode"] == "simulation epoch" and prepared["simulation_utc"] != str(
                        np.datetime64(self.runtime.snapshot["clock"]["utc"], "us")
                    ):
                        if candidate is not self.ocean_service:
                            self.pool.submit(candidate.close)
                        raise RuntimeError(
                            "simulation epoch changed during ocean preparation; pause at the requested epoch and retry or choose an explicit reference"
                        )
                    previous = self.ocean_service
                    self.ocean_service = candidate
                    if previous is not candidate and previous is not None:
                        self.pool.submit(previous.close)
                    self.ocean_prepared = prepared
                    self.ocean_reference_utc = result["reference_utc"]
                    self.ocean_color_manifest = candidate.color_identity["path"]
                    self.ocean_status = "applying"
                    self.ocean_applied_tiles = 0
                    self.ocean_bound_manifests = {}
                    request["reference_utc"] = result["reference_utc"]
                    request["reference_selection"] = result["reference_selection"]
                    request["selection"] = result["selection"]
                    self.ocean_apply_queue = [token for token in self.loaded if token[0] == "Earth"]
                    self.runtime.activity.emit(
                        "ocean.prepared",
                        manifest=prepared["manifest"],
                        manifest_sha256=prepared["manifest_sha256"],
                        water_leaving=prepared["water_leaving"],
                        wind_utc=prepared["wind_utc"],
                        simulation_utc=prepared["simulation_utc"],
                        epoch_mode=prepared["epoch_mode"],
                        tiles_pending=len(self.ocean_apply_queue),
                    )
                elif work == "tile":
                    token = self.ocean_work_token
                    self.ocean_work_token = None
                    if token in self.loaded:
                        if not self.apply_ocean(*token, result):
                            raise RuntimeError("prepared ocean color has no matching native water mesh")
                        self.ocean_bound_manifests[token] = result
                        self.ocean_applied_tiles += 1
                    if token in self.ocean_apply_queue:
                        self.ocean_apply_queue.remove(token)
            if self.ocean_prepared is not None and self.ocean_future is None:
                limit = knob("OBS_OCEAN_MATERIAL_TILES_PER_UPDATE", 2)
                if limit < 1:
                    raise ValueError("ocean tile application budget must be positive")
                for _ in range(min(limit, len(self.ocean_apply_queue))):
                    token = self.ocean_apply_queue[0]
                    if token not in self.loaded:
                        self.ocean_apply_queue.pop(0)
                        continue
                    manifest = self._ocean_manifest(token)
                    if manifest["ocean_color"]["source"]["sha256"] != self.ocean_prepared["water_leaving"]["sha256"]:
                        self.ocean_future = self.pool.submit(self.ocean_service.prepare_tile, manifest)
                        self.ocean_work_kind = "tile"
                        self.ocean_work_token = token
                        break
                    self.ocean_apply_queue.pop(0)
                    self.ocean_applied_tiles += int(self.apply_ocean(*token, manifest))
                if not self.ocean_apply_queue and self.ocean_future is None and self.ocean_status in ("applying", "streaming"):
                    self.ocean_status = "applied"
                    self._release_ocean_hold()
                    record = self.ocean_state()
                    record["applied_at"] = utc()
                    record["reference_selection"] = request.get("reference_selection") if request else None
                    record["caller_cancelled"] = request["future"].cancelled() if request else False
                    save_selection = request is not None and not request["future"].cancelled()
                    if save_selection:
                        record["selection"] = request["selection"]
                        record["selection_error"] = None
                    path = self.runtime.root / "outputs/ocean/material/sessions" / f"{self.runtime.session}.json"
                    atomic_json(path, record)
                    if save_selection:
                        atomic_json(selection_path(self.runtime.root), request["selection"])
                        self.ocean_selection = request["selection"]
                        self.ocean_selection_error = None
                    self.ocean_request = None
                    self.runtime.activity.emit("ocean.applied", record=str(path), **record)
                    if request is not None and not request["future"].done():
                        request["future"].set_result(record)
            if (self.ocean_request is not None or self.ocean_apply_queue) and time.perf_counter() - self.ocean_last_report >= knob(
                "OBS_ACTION_PROGRESS_INTERVAL_S", 0.5
            ):
                self.ocean_last_report = time.perf_counter()
                details = {
                    "phase": self.ocean_status,
                    "tiles_applied": self.ocean_applied_tiles,
                    "tiles_pending": len(self.ocean_apply_queue),
                    "color_manifest": self.ocean_color_manifest,
                }
                if self.ocean_request is not None:
                    self.runtime.activity.progress(request["future"], **details)
                else:
                    self.runtime.activity.emit("ocean.streaming.progress", **details)
        except Exception as exc:
            self.ocean_future = None
            self.ocean_work_kind = None
            self.ocean_apply_queue = []
            self.ocean_failure = f"{type(exc).__name__}: {exc}"
            self.ocean_status = "failed"
            self.ocean_startup_checked = True
            request = self.ocean_request or request
            self.ocean_request = None
            if request is not None and not request["future"].done():
                request["future"].set_exception(exc)
            try:
                self._release_ocean_hold()
            except Exception as release_error:
                print(f"Ocean transport hold release failed error={type(release_error).__name__}: {release_error} original={self.ocean_failure}", flush=True)
            try:
                self.runtime.activity.emit(
                    "ocean.error", message=self.ocean_failure, previous_prepared=self.ocean_prepared["manifest"] if self.ocean_prepared else None
                )
            except Exception as log_error:
                print(f"Ocean activity logging failed error={type(log_error).__name__}: {log_error} original={self.ocean_failure}", flush=True)

    def ocean_state(self):
        prepared = self.ocean_prepared
        current = self.runtime.snapshot["clock"]["utc"]
        matched = prepared is not None and (prepared["epoch_mode"] == "explicit reference" or prepared["simulation_utc"] == str(np.datetime64(current, "us")))
        return {
            "status": self.ocean_status,
            "failure": self.ocean_failure,
            "selection_error": getattr(self, "ocean_selection_error", None),
            "selection": getattr(self, "ocean_selection", None),
            "selection_path": str(selection_path(self.runtime.root)),
            "simulation_utc": current,
            "prepared_simulation_utc": prepared["simulation_utc"] if prepared else None,
            "wind_utc": prepared["wind_utc"] if prepared else None,
            "epoch_mode": prepared["epoch_mode"] if prepared else None,
            "reference_utc": self.ocean_reference_utc,
            "epoch_matched_or_explicit_reference": matched,
            "stale": prepared is not None and not matched,
            "prepared_manifest": prepared["manifest"] if prepared else None,
            "prepared_manifest_sha256": prepared["manifest_sha256"] if prepared else None,
            "water_leaving": prepared["water_leaving"] if prepared else None,
            "color_manifest": self.ocean_color_manifest,
            "color_bindings": len(self.ocean_bound_manifests),
            "pending_work": self.ocean_work_kind,
            "transport_hold": self.ocean_hold,
            "tiles_applied": self.ocean_applied_tiles,
            "tiles_pending": len(self.ocean_apply_queue),
            "acceptance": "authored; native MDL compilation, texture response and glint radiometry require retained validation",
        }

    def descriptor(self, body, key):
        return self.planner.descriptor(body, key)

    def retry_after_repair(self):
        if self.closed:
            raise RuntimeError("terrain has closed")
        if not self.failure:
            raise RuntimeError("terrain has no retained failure to retry")
        asynchronous = [self.future, getattr(self, "stitch_future", None)]
        if getattr(self, "prepared_tile", None) is not None:
            asynchronous.append(self.prepared_tile[1])
        asynchronous.extend(row["worker"] for row in getattr(self, "external_uploads", {}).values())
        if any(future is not None and not future.done() for future in asynchronous):
            raise RuntimeError("terrain preparation is still running; preserve its worker")
        if self.factory is None:
            raise RuntimeError("terrain factory initialization failed; repair initialization before retrying selection")
        r = self.runtime
        if r.playing or r.transition or r.flyover or r.tour or r.capture_hold:
            raise RuntimeError("pause and settle navigation and recording before retrying terrain")
        before = {"failure": self.failure, "pending_key": self.pending_key, "tiles_loaded": len(self.loaded), "visible": len(self.visible)}
        self.future = None
        self.pending_key = None
        self.prepared_tile = None
        self.stitch_future = None
        self.stitch_visible = set()
        for row in getattr(self, "external_uploads", {}).values():
            if not row["receipt"].done():
                row["receipt"].set_exception(RuntimeError("terrain upload was interrupted by a failed preparation; retry the camera action"))
        self.external_uploads = {}
        self.failure = None
        self.planner = TerrainPlanner(self.factory)
        self.descriptors = self.planner.descriptors
        self.plan = None
        self.queue = [(body, key) for body in self.factory.models for key in roots() if (body, key) not in self.loaded]
        self.last_plan = 0.0
        self.runtime.activity.emit("terrain.retry_after_repair", before=before, source_cache_preserved=True, loaded_geometry_preserved=True)
        return before

    def select(self, poses, focal, tangents, loaded, destination=None):
        result = self.planner.select(poses, focal, tangents, loaded)
        if destination:
            upcoming = self.planner.select(destination, focal, tangents, loaded)
            current = set(result["requests"])
            result["requests"].extend(token for token in upcoming["requests"] if token not in current)
            result["prefetch_desired"] = upcoming["desired"]
        return result

    def prepare_tile(self, manifest, lighting, sun_direction):
        data, timing = prepare_geometry(manifest, self.runtime.units)
        started = time.perf_counter()
        staging = Usd.Stage.CreateInMemory()
        author_tile(staging, "/Tile", Path(manifest["directory"]), data, self.runtime.units, manifest, lighting, sun_direction)
        timing["staging_s"] = time.perf_counter() - started
        return {"manifest": manifest, "data": data, "staging": staging, "lighting": lighting, "timing": timing}

    def queue_prepared(self, body, key, manifest):
        """Prepare a retained route tile asynchronously and complete after its Kit commit."""
        token = (body, tuple(key))
        existing = self.external_uploads.get(token)
        if existing is not None:
            return existing["receipt"]
        receipt = Future()
        if token in self.loaded:
            receipt.set_result({"resident": True})
            return receipt
        lighting = self.atmosphere_record(body)
        sun = None if self.sun_direction is None else self.sun_direction.copy()
        worker = self.preparation_pool.submit(self.prepare_tile, manifest, lighting, sun)
        self.external_uploads[token] = {"worker": worker, "receipt": receipt}
        return receipt

    def commit_available(self):
        return not self.committed_this_update and time.perf_counter() - self.commit_started < knob("OBS_TERRAIN_COMMIT_BUDGET_S", 0.004)

    def record_commit(self, kind, started):
        elapsed = time.perf_counter() - started
        budget = knob("OBS_TERRAIN_COMMIT_BUDGET_S", 0.004)
        self.committed_this_update = True
        self.metrics.update(last_commit_kind=kind, last_commit_s=elapsed, commit_budget_s=budget)
        self.metrics["commit_overruns"] = self.metrics.get("commit_overruns", 0) + int(elapsed > budget)
        self.metrics["maximum_commit_s"] = max(self.metrics.get("maximum_commit_s", 0.0), elapsed)

    def commit_uploads(self):
        for token, work in list(self.external_uploads.items()):
            if not work["worker"].done() or not self.commit_available():
                continue
            try:
                result = work["worker"].result()
                started = time.perf_counter()
                if token not in self.loaded:
                    self.author(*token, result["manifest"], prepared=result)
                self.record_commit("route_tile", started)
                work["receipt"].set_result({"resident": True, "timing": result["timing"]})
            except BaseException as exc:
                work["receipt"].set_exception(exc)
                raise
            finally:
                del self.external_uploads[token]

    def author(self, body, key, manifest, prepared):
        started = time.perf_counter()
        r = self.runtime
        directory = Path(manifest["directory"])
        if prepared is None:
            with np.load(directory / "geometry.npz", allow_pickle=False) as archive:
                data = {name: archive[name] for name in archive.files}
        else:
            data = prepared["data"]
        base = f"/World/Bodies/{body}/Terrain/T_{key[0]}_{key[1]}_{key[2]}"
        existing = r.stage.GetPrimAtPath(base)
        visible = bool(existing) and UsdGeom.Imageable(existing).GetVisibilityAttr().Get() != "invisible"
        if prepared is None:
            staging = Usd.Stage.CreateInMemory()
            lighting = self.atmosphere_record(body)
            author_tile(staging, "/Tile", directory, data, r.units, manifest, lighting, self.sun_direction)
        else:
            staging, lighting = prepared["staging"], prepared["lighting"]
            self.metrics["last_preparation"] = prepared["timing"]
        diagnostic = None
        outcome = "failed"
        if knob("OBS_TERRAIN_NORMAL_DIAGNOSTICS", 0):
            try:
                diagnostic = self._begin_author_normal_diagnostics(staging, base, body, key, manifest)
            except Exception as exc:
                self._normal_diagnostic_error(exc)
        try:
            parent = str(Sdf.Path(base).GetParentPath())
            if not r.stage.GetPrimAtPath(parent):
                UsdGeom.Xform.Define(r.stage, parent)
            if diagnostic is not None:
                diagnostic["phase"] = "copy_spec"
            if not Sdf.CopySpec(staging.GetRootLayer(), "/Tile", r.stage.GetRootLayer(), base):
                raise RuntimeError(f"terrain tile composition failed: {body} {key}")
            if lighting is not None:
                # the tile was composed under /Tile; record and refresh the live shader path
                land = r.stage.GetPrimAtPath(base + "/Surface").GetAttribute("observatory:atmosphereLighting")
                summary = {**json.loads(land.Get()), "shader": base + "/Looks/Land/Surface"}
                land.Set(json.dumps(summary, sort_keys=True))
                self.lit_shaders.add(summary["shader"])
            if diagnostic is not None:
                try:
                    for row in diagnostic["meshes"]:
                        row["after_copy"] = _mesh_at_evidence(r.stage, row["before"]["path"])
                except Exception as exc:
                    diagnostic["errors"].append(f"after_copy: {type(exc).__name__}: {exc}")
                diagnostic["phase"] = "visibility"
            transform = UsdGeom.Xform(r.stage.GetPrimAtPath(base))
            if visible:
                UsdGeom.Imageable(transform).GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)
                if hasattr(self, "visible"):
                    self.visible.add((body, key))
            else:
                UsdGeom.Imageable(transform).MakeInvisible()
            self.loaded[(body, key)] = transform.GetPrim()
            if hasattr(self, "manifests"):
                self.manifests[(body, key)] = manifest
            if diagnostic is not None:
                diagnostic["phase"] = "ocean_material"
            if getattr(self, "ocean_prepared", None) is not None and body == "Earth":
                if manifest["ocean_color"]["source"]["sha256"] == self.ocean_prepared["water_leaving"]["sha256"]:
                    self.ocean_applied_tiles += int(self.apply_ocean(body, key, manifest))
                else:
                    token = (body, key)
                    if token not in self.ocean_apply_queue:
                        self.ocean_apply_queue.append(token)
                    if self.ocean_request is None:
                        self.ocean_status = "streaming"
            outcome = "completed"
        finally:
            if diagnostic is not None:
                diagnostic["active"] = False
                cleanup = {"status": "revoked"}
                try:
                    diagnostic["listener"].Revoke()
                except Exception as exc:
                    cleanup = {"status": "pending", "error": f"{type(exc).__name__}: {exc}"}
                    diagnostic["errors"].append(f"listener cleanup: {cleanup['error']}")
                    if not hasattr(self, "normal_diagnostics_cleanup"):
                        self.normal_diagnostics_cleanup = []
                    self.normal_diagnostics_cleanup.append(diagnostic)
                else:
                    diagnostic.pop("callback", None)
                try:
                    context = {
                        **diagnostic["context"],
                        "author_outcome": outcome,
                        "last_phase": diagnostic["phase"],
                        "observation_errors": diagnostic["errors"],
                        "listener_cleanup": cleanup,
                    }
                    diagnostic["receipt"] = self._record_stitch_diagnostics(
                        diagnostic["meshes"], diagnostic["notices"], operation="author_copy", context=context
                    )
                    if diagnostic["errors"]:
                        self._normal_diagnostic_error(RuntimeError("; ".join(diagnostic["errors"])))
                except Exception as exc:
                    self._normal_diagnostic_error(exc)
        self.geometry[(body, key)] = {name: value for name, value in data.items() if name not in ("indices", "_usd_arrays")}
        if hasattr(self, "authored_geometry"):
            self.authored_geometry[(body, key)] = {
                name: data["_usd_arrays"][name] if "_usd_arrays" in data else ((value / r.units) if name.endswith("points_m") else value).astype(np.float32)
                for name, value in data.items()
                if name in ("points_m", "normals", "ocean_points_m", "ocean_normals")
            }
        self.metrics["tiles_loaded"] = len(self.loaded)
        self.metrics["last_author_s"] = time.perf_counter() - started
        self.metrics["total_author_s"] = self.metrics.get("total_author_s", 0.0) + self.metrics["last_author_s"]

    def _begin_author_normal_diagnostics(self, staging, base, body, key, manifest):
        diagnostic = {
            "meshes": [],
            "notices": [],
            "errors": [],
            "active": True,
            "phase": "parent",
            "context": {
                "body": body,
                "tile": list(key),
                "manifest": str(Path(manifest["directory"]) / "manifest.json"),
                "geometry_sha256": sha256(Path(manifest["directory"]) / "geometry.npz"),
                "copy_source_layer": staging.GetRootLayer().identifier,
                "copy_source_path": "/Tile",
                "copy_destination_layer": self.runtime.stage.GetRootLayer().identifier,
                "copy_destination_path": base,
            },
        }
        for prim in Usd.PrimRange(staging.GetPrimAtPath("/Tile")):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            expected = _mesh_evidence(UsdGeom.Mesh(prim))
            path = str(prim.GetPath().ReplacePrefix("/Tile", base))
            before = _mesh_at_evidence(self.runtime.stage, path)
            fields = ("points", "normals", "normals_interpolation", "face_vertex_indices", "face_vertex_counts")
            diagnostic["meshes"].append(
                {
                    "before": before,
                    "expected": expected,
                    "expected_points": expected["points"],
                    "expected_normals": expected["normals"],
                    "geometry_changed": any(before.get(name) != expected[name] for name in fields),
                    "normals_changed": before.get("normals") != expected["normals"],
                }
            )

        def changed(notice, sender):
            if not diagnostic["active"]:
                return
            row = {"phase": diagnostic["phase"]}
            try:
                row.update(
                    changed_info_only=[str(path) for path in notice.GetChangedInfoOnlyPaths()], resynced=[str(path) for path in notice.GetResyncedPaths()]
                )
                row["meshes"] = [_mesh_at_evidence(sender, mesh["before"]["path"]) for mesh in diagnostic["meshes"]]
            except Exception as exc:
                diagnostic["errors"].append(f"notice: {type(exc).__name__}: {exc}")
            diagnostic["notices"].append(row)

        diagnostic["callback"] = changed
        diagnostic["listener"] = Tf.Notice.Register(Usd.Notice.ObjectsChanged, changed, self.runtime.stage)
        return diagnostic

    def retry_normal_diagnostic_cleanup(self):
        results = []
        for diagnostic in list(getattr(self, "normal_diagnostics_cleanup", [])):
            result = {"schema": "observatory-terrain-normal-cleanup-v1", "utc": utc(), "authored_record": diagnostic.get("receipt"), "status": "revoked"}
            try:
                diagnostic["listener"].Revoke()
            except Exception as exc:
                result.update(status="pending", error=f"{type(exc).__name__}: {exc}")
                self._normal_diagnostic_error(exc)
            else:
                self.normal_diagnostics_cleanup.remove(diagnostic)
                diagnostic.pop("callback", None)
            if result["authored_record"]:
                try:
                    atomic_json(Path(result["authored_record"]).parent / f"cleanup_{uuid.uuid4().hex}.json", result)
                except Exception as exc:
                    result["reporting_error"] = f"{type(exc).__name__}: {exc}"
                    self._normal_diagnostic_error(exc)
            results.append(result)
        return results

    def stitch(self, visible, prepared=None):
        links = []
        changes = []
        diagnostics = []
        enabled = bool(knob("OBS_TERRAIN_NORMAL_DIAGNOSTICS", 0))
        if prepared is not None:
            links = prepared["boundaries"]
            for token, surface, points, normals, points_changed, normals_changed in prepared["changes"]:
                path = str(self.loaded[token].GetPath())
                shape = UsdGeom.Mesh(self.runtime.stage.GetPrimAtPath(path + "/" + surface))
                changes.append((shape.GetPointsAttr(), points, shape.GetNormalsAttr(), normals, points_changed))
                if enabled and points_changed:
                    diagnostics.append(
                        {
                            "before": _mesh_evidence(shape),
                            "expected_points": _array_evidence(points),
                            "expected_normals": _array_evidence(normals),
                            "normals_changed": normals_changed,
                        }
                    )
            self.metrics["last_stitch_prepare_s"] = prepared["prepare_s"]
        else:
            for body in self.factory.models:
                tiles = {key: self.geometry[(name, key)] for name, key in visible if name == body}
                updated, boundaries = stitch_boundaries(tiles)
                links.extend(boundaries)
                for key, data in updated.items():
                    path = str(self.loaded[(body, key)].GetPath())
                    for surface, point, normal in [("Surface", "points_m", "normals"), ("Ocean", "ocean_points_m", "ocean_normals")]:
                        if point not in data:
                            continue
                        shape = UsdGeom.Mesh(self.runtime.stage.GetPrimAtPath(path + "/" + surface))
                        points = (data[point] / self.runtime.units).astype(np.float32)
                        points_changed = not np.array_equal(np.asarray(shape.GetPointsAttr().Get()), points)
                        normals = data[normal].astype(np.float32)
                        normals_changed = not np.array_equal(np.asarray(shape.GetNormalsAttr().Get()), normals)
                        if points_changed or normals_changed:
                            changes.append((shape.GetPointsAttr(), points, shape.GetNormalsAttr(), normals, points_changed))
                        if enabled and points_changed:
                            diagnostics.append(
                                {
                                    "before": _mesh_evidence(shape),
                                    "expected_points": _array_evidence(points),
                                    "expected_normals": _array_evidence(normals),
                                    "normals_changed": normals_changed,
                                }
                            )
        notices = []
        listener = None
        if diagnostics:

            def changed(notice, sender):
                notices.append(
                    {
                        "changed_info_only": [str(path) for path in notice.GetChangedInfoOnlyPaths()],
                        "resynced": [str(path) for path in notice.GetResyncedPaths()],
                        "meshes": [_mesh_evidence(UsdGeom.Mesh(sender.GetPrimAtPath(row["before"]["path"]))) for row in diagnostics],
                    }
                )

            listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, changed, self.runtime.stage)
        try:
            with Sdf.ChangeBlock():
                for points, value, normals, normal_value, points_changed in changes:
                    if points_changed:
                        points.Set(value)
                    if normal_value is not None:
                        # Republish unchanged normals when stitching moves points so Hydra receives both dirty fields.
                        if points_changed:
                            normals.Clear()
                        normals.Set(normal_value)
        finally:
            if listener is not None:
                listener.Revoke()
        if diagnostics:
            try:
                self._record_stitch_diagnostics(diagnostics, notices)
            except Exception as exc:
                self._normal_diagnostic_error(exc)
        if prepared is not None:
            self.authored_geometry.update(prepared["committed"])
        self.metrics["stitched_boundaries"] = len(links)

    def _record_stitch_diagnostics(self, meshes, notices, operation="stitch", context=None):
        r = self.runtime
        identifier = uuid.uuid4().hex
        for row in meshes:
            row["after"] = _mesh_at_evidence(r.stage, row["before"]["path"])
        record = {
            "schema": "observatory-terrain-normal-diagnostic-v1",
            "id": identifier,
            "session": r.session,
            "authored_at_utc": utc(),
            "status": "awaiting later viewport frame",
            "operation": operation,
            "context": context or {},
            "stage": r.stage.GetRootLayer().identifier,
            "epoch": serializable(r.snapshot["clock"]),
            "viewport_frame_at_authoring": r.view.frame_info.get("frame_number"),
            "usd_notices": notices,
            "meshes": meshes,
            "qualification": "diagnostic observation only; unchanged source geometry algorithm; native normal fallback remains unresolved",
        }
        path = r.root / "outputs/validation/terrain_normals" / r.session / identifier / "authored.json"
        atomic_json(path, record)
        if not hasattr(self, "normal_diagnostics_pending"):
            self.normal_diagnostics_pending = {}
        self.normal_diagnostics_pending[identifier] = {"path": str(path), "record": record}
        try:
            r.activity.emit(
                "terrain.normals.authored", diagnostic=identifier, path=str(path), mesh_count=len(meshes), viewport_frame=record["viewport_frame_at_authoring"]
            )
        except Exception as exc:
            self._normal_diagnostic_error(exc)
        return str(path)

    def poll_normal_diagnostics(self):
        pending = getattr(self, "normal_diagnostics_pending", {})
        if not pending or getattr(self.runtime, "capture_hold", None):
            return
        frame = self.runtime.view.frame_info.get("frame_number")
        for identifier, entry in list(pending.items()):
            authored = entry["record"]
            previous = authored["viewport_frame_at_authoring"]
            if frame is None or previous is None or frame <= previous:
                continue
            rows = []
            for mesh in authored["meshes"]:
                path = mesh["after"]["path"]
                current = _mesh_at_evidence(self.runtime.stage, path)
                fabric = _fabric_mesh_evidence(self.runtime, path)
                matches = {name: _attribute_agrees(fabric.get("attributes", {}).get(name, {}), current.get(name, {})) for name in ("points", "normals")}
                superseded = any(
                    current.get(name) != mesh["after"].get(name)
                    for name in ("points", "normals", "normals_interpolation", "face_vertex_indices", "face_vertex_counts")
                )
                rows.append(
                    {
                        "path": path,
                        "current_usd": current,
                        "fabric": fabric,
                        "source_superseded_before_observation": superseded,
                        "fabric_matches_current_usd": matches,
                    }
                )
            result = {
                "schema": "observatory-terrain-normal-observation-v1",
                "id": identifier,
                "session": self.runtime.session,
                "observed_at_utc": utc(),
                "authored_record": entry["path"],
                "operation": authored.get("operation", "stitch"),
                "viewport_frame": frame,
                "previous_viewport_frame": previous,
                "meshes": rows,
                "qualification": "sample after the viewport frame counter advanced; Fabric may differ from final RTX buffers; equality does not establish shading acceptance",
            }
            path = Path(entry["path"]).with_name("observed.json")
            atomic_json(path, result)
            del pending[identifier]
            self.runtime.activity.emit("terrain.normals.observed", diagnostic=identifier, path=str(path), mesh_count=len(rows), viewport_frame=frame)

    def _normal_diagnostic_error(self, exc):
        self.normal_diagnostics_failure = f"{type(exc).__name__}: {exc}"
        try:
            self.runtime.activity.emit("terrain.normals.error", message=self.normal_diagnostics_failure)
        except Exception as log_error:
            try:
                print(f"Terrain normal diagnostic reporting failed error={log_error} original={self.normal_diagnostics_failure}", flush=True)
            except Exception as print_error:
                self.normal_diagnostics_failure += f"; activity reporting: {log_error}; console reporting: {print_error}"

    def preload(self, requests):
        """Pin and author every requested tile ahead of time so a film never authors terrain while it records; returns what is queued and what is already resident."""
        if self.factory is None:
            raise RuntimeError("terrain is not ready; preload after the tile factory has loaded")
        tokens = []
        for body, keys in requests.items():
            if body not in self.factory.models:
                raise ValueError(f"terrain preload names an unknown surface model: {body}")
            for key in keys:
                level, x, y = (int(value) for value in key)
                tokens.append((body, (level, x, y)))
        self.pinned.update(tokens)
        missing = [token for token in tokens if token not in self.loaded]
        for token in missing:
            if token not in self.queue:
                self.queue.append(token)
        self.metrics["pending"] = len(self.queue) + int(self.future is not None)
        self.runtime.activity.emit("terrain.preload", requested=len(tokens), resident=len(tokens) - len(missing), queued=len(missing))
        print(f"Terrain preload requested={len(tokens)} resident={len(tokens) - len(missing)} queued={len(missing)}", flush=True)
        return {"requested": len(tokens), "resident": len(tokens) - len(missing), "queued": len(missing), "pinned": len(self.pinned)}

    def pinned_pending(self):
        return [token for token in self.pinned if token not in self.loaded]

    def evict(self):
        protected = set(self.visible) | self.route_tiles | self.pinned | getattr(self, "stitch_visible", set()) | set(getattr(self, "external_uploads", {}))
        if self.plan:
            protected.update(self.plan["desired"])
            protected.update(self.plan.get("prefetch_desired", ()))
        for body, key in list(protected):
            level, x, y = key
            for parent in range(level):
                protected.add((body, (parent, x // 2 ** (level - parent), y // 2 ** (level - parent))))
        for body in self.factory.models:
            protected.update((body, key) for key in roots())
        candidates = [key for key in self.loaded if key not in protected and key != self.pending_key]
        excess = max(0, len(candidates) - knob("OBS_TERRAIN_KEEP_HIDDEN_TILES", 64))
        if excess and not self.commit_available():
            return
        # each removal recomposes the stage; one update removing a whole backlog stalled a frame 112 ms (session 24a0b310), so the backlog drains over several updates
        removed = min(excess, int(knob("OBS_TERRAIN_EVICT_PER_UPDATE", 8)))
        started = time.perf_counter()
        for key in candidates[:removed]:
            self.runtime.stage.RemovePrim(self.loaded[key].GetPath())
            del self.loaded[key]
            del self.geometry[key]
            self.authored_geometry.pop(key, None)
            self.manifests.pop(key, None)
            self.ocean_bound_manifests.pop(key, None)
        if removed:
            self.record_commit("eviction", started)
            self.runtime.activity.emit("terrain.evicted", tiles=removed, retained=len(self.loaded), pending=excess - removed, source_cache_preserved=True)
        self.metrics["tiles_loaded"] = len(self.loaded)

    def coverage(self, desired):
        eligible = {token for token in self.loaded if self.ocean_tile_ready(token)}
        signature = (frozenset(desired), frozenset(eligible))
        if signature == getattr(self, "coverage_signature", None):
            return self.coverage_result.copy()
        visible = set()

        def visit(body, key):
            descendants = [
                token
                for token in desired
                if token[0] == body
                and token[1][0] >= key[0]
                and token[1][1] // (2 ** (token[1][0] - key[0])) == key[1]
                and token[1][2] // (2 ** (token[1][0] - key[0])) == key[2]
            ]
            if not descendants:
                return
            branch = children(key)
            needed = [
                child
                for child in branch
                if any(
                    t[1][0] >= child[0] and t[1][1] // (2 ** (t[1][0] - child[0])) == child[1] and t[1][2] // (2 ** (t[1][0] - child[0])) == child[2]
                    for t in descendants
                )
            ]
            if (body, key) in desired or not all((body, child) in eligible for child in needed):
                visible.add((body, key))
            else:
                for child in needed:
                    visit(body, child)

        for body in self.factory.models:
            if not any(token[0] == body for token in desired):
                visible.update((body, key) for key in roots())
            else:
                for key in roots():
                    visit(body, key)
        self.coverage_signature = signature
        self.coverage_result = visible.copy()
        return visible

    def update(self):
        if self.closed:
            return
        self.commit_started = time.perf_counter()
        self.committed_this_update = False
        self.refresh_atmosphere_sun()
        if getattr(self, "normal_diagnostics_pending", None):
            try:
                self.poll_normal_diagnostics()
            except Exception as exc:
                self._normal_diagnostic_error(exc)
        self.update_ocean()
        if self.failure or self.ocean_request is not None:
            return
        try:
            r = self.runtime
            self.commit_uploads()
            if self.prepared_tile is not None and self.prepared_tile[1].done() and self.commit_available():
                token, worker = self.prepared_tile
                prepared = worker.result()
                started = time.perf_counter()
                if token not in self.loaded:
                    self.author(*token, prepared["manifest"], prepared=prepared)
                self.record_commit("camera_tile", started)
                self.prepared_tile = None
            if self.future and self.future.done():
                future = self.future
                self.future = None
                result = future.result()
                if self.factory is None:
                    self.factory = result
                    self.planner = TerrainPlanner(result)
                    self.descriptors = self.planner.descriptors
                    self.queue = [(body, key) for body in result.models for key in roots()]
                elif self.pending_key:
                    body, key = self.pending_key
                    lighting = self.atmosphere_record(body)
                    sun = None if self.sun_direction is None else self.sun_direction.copy()
                    self.prepared_tile = (self.pending_key, self.preparation_pool.submit(self.prepare_tile, result, lighting, sun))
                    self.pending_key = None
                else:
                    self.last_plan = time.perf_counter()
                    self.plan = result
                    # a new plan replaces the camera-driven queue but never drops tiles pinned by a film preload
                    self.queue = list(result["requests"]) + [token for token in self.pinned_pending() if token not in result["requests"]]
                    self.metrics.update({key: result[key] for key in ("source_resolution_limited", "maximum_bound_px")})
                    if self.route_release_started is not None and result["selection_started"] >= self.route_release_started:
                        self.route_tiles = set()
                        self.route_desired = set()
                        self.route_body = None
                        self.route_release_started = None
            if self.factory is None:
                return
            self.ready = all((body, key) in self.loaded and self.ocean_tile_ready((body, key)) for body in self.factory.models for key in roots())
            if self.ready:
                desired = self.plan["desired"] if self.plan else self.visible or {(body, key) for body in self.factory.models for key in roots()}
                if self.route_desired:
                    desired = {token for token in desired if token[0] != self.route_body} | self.route_desired
                visible = self.coverage(desired)
                if self.stitch_future is not None and self.stitch_future.done() and self.commit_available():
                    prepared = self.stitch_future.result()
                    started = time.perf_counter()
                    target = self.stitch_visible
                    self.stitch(target, prepared=prepared)
                    with Sdf.ChangeBlock():
                        for token in self.visible - target:
                            UsdGeom.Imageable(self.loaded[token]).MakeInvisible()
                        for token in target - self.visible:
                            UsdGeom.Imageable(self.loaded[token]).GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)
                    self.visible = target
                    self.stitch_visible = set()
                    self.stitch_future = None
                    self.record_commit("coverage", started)
                if visible != self.visible and self.stitch_future is None:
                    tiles = {body: {key: self.geometry[(name, key)] for name, key in visible if name == body} for body in self.factory.models}
                    previous = {token: self.authored_geometry[token] for token in visible}
                    self.stitch_visible = visible
                    self.stitch_future = self.preparation_pool.submit(prepare_boundaries, tiles, previous, r.units)
                self.metrics["tiles_visible"] = len(self.visible)
                self.metrics["boundary_preparation_pending"] = self.stitch_future is not None
                self.evict()
                for body in self.factory.models:
                    if not any(name == body for name, key in self.visible):
                        continue
                    old = UsdGeom.Imageable(r.stage.GetPrimAtPath("/World/Bodies/" + body + "/Surface"))
                    if old.GetVisibilityAttr().Get() != "invisible":
                        old.MakeInvisible()
            if self.future is None and self.prepared_tile is None:
                now = time.perf_counter()
                if self.ready and now - self.last_plan >= 1 / knob("OBS_TERRAIN_SELECTION_HZ", 2.0):
                    self.last_plan = now
                    poses = {}
                    destination = {}
                    transition = r.transition
                    destination_rotation = (
                        look_rotation(transition["eye1"], transition["target1"], transition.get("up1", r.rotation[:, 1])) if transition else None
                    )
                    snapshot = getattr(r, "display_snapshot", r.snapshot)
                    eye = getattr(r, "display_eye", r.eye)
                    rotation = getattr(r, "display_rotation", r.rotation)
                    for body in self.factory.models:
                        if body == self.route_body and self.route_release_started is None:
                            continue
                        index = r.ref.indices[body]
                        basis = snapshot["orientations"][body]
                        poses[body] = (basis.T @ (eye - snapshot["states"][index, :3]), basis.T @ rotation)
                        if transition:
                            destination[body] = (basis.T @ (transition["eye1"] - snapshot["states"][index, :3]), basis.T @ destination_rotation)
                    focal = r.camera.GetFocalLengthAttr().Get()
                    horizontal = r.camera.GetHorizontalApertureAttr().Get()
                    vertical = r.camera.GetVerticalApertureAttr().Get()
                    self.future = self.pool.submit(
                        self.select,
                        poses,
                        r.view.resolution[0] * focal / horizontal,
                        (horizontal / (2 * focal), vertical / (2 * focal)),
                        set(self.loaded),
                        destination,
                    )
                elif self.queue:
                    self.queue = [token for token in self.queue if token[0] != self.route_body and token not in self.loaded]
                    if not self.queue:
                        return
                    self.pending_key = self.queue.pop(0)
                    self.future = self.pool.submit(self.factory.build, *self.pending_key)
            self.metrics["pending"] = len(self.queue) + int(self.future is not None) + int(self.prepared_tile is not None) + len(self.external_uploads)
        except Exception as exc:
            self.failure = f"{type(exc).__name__}: {exc}"
            self.runtime.activity.emit("terrain.error", message=self.failure)
            raise

    def state(self):
        ocean = (
            {
                "reference_period": self.factory.ocean.manifest["reference_period"],
                "source": self.factory.ocean.identity,
                "missing_mode": self.factory.ocean.missing,
                "material": self.factory.ocean.manifest["material"],
            }
            if self.factory
            else None
        )
        coast = {
            "ready": self.coastal_future.done(),
            "failure": str(self.coastal_future.exception()) if self.coastal_future.done() and self.coastal_future.exception() else None,
        }
        if coast["ready"] and not coast["failure"]:
            coast["manifest"] = str(self.coastal_future.result().path)
        return {
            "ready": self.ready,
            "failure": self.failure,
            "metrics": self.metrics,
            "cache": str(self.factory.directory) if self.factory else None,
            "pinned": len(self.pinned),
            "pinned_pending": len(self.pinned_pending()),
            "ocean": ocean,
            "ocean_material": self.ocean_state(),
            "coastal_navigation": coast,
            "surface_acceptance": "native visual, LOD continuity and photometry pending",
        }

    def close(self):
        self.closed = True
        if self.ocean_request is not None:
            self.ocean_request["future"].cancel()
            self.ocean_request = None
        self._release_ocean_hold()
        if self.factory:
            self.pool.submit(self.factory.close)
        service = self.ocean_service
        initial = self.ocean_init
        pending = self.ocean_future
        kind = self.ocean_work_kind

        def close_ocean():
            services = [service]
            for future, work in ((initial, "initial"), (pending, kind)):
                if future is None:
                    continue
                try:
                    result = future.result()
                except Exception:
                    continue
                if work == "initial":
                    services.append(result["service"] if isinstance(result, dict) else result)
                elif work == "request":
                    services.append(result["service"])
            unique = {id(value): value for value in services if value is not None}
            for value in unique.values():
                value.close()

        self.pool.submit(close_ocean)
        self.pool.shutdown(wait=False, cancel_futures=False)
        self.preparation_pool.shutdown(wait=True, cancel_futures=True)
        for work in self.external_uploads.values():
            if not work["receipt"].done():
                work["receipt"].cancel()
