"""Present Group 1 orbital data around a fixed local JWST inspection scene.

The data stage is sampled explicitly in TDB seconds, never attached to Isaac's timeline. Only background
bodies, lighting and display guides are written. The Inspector, JWST geometry and physics are not moved.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


SOLAR_GUIDES_PATH = "/World/FlightVisuals/SolarSystem"
GUIDE_MIN_DISTANCE_M = 100_000.0
BODY_PATHS = {
    **{name: f"/World/Bodies/{name}" for name in ("Sun", "Earth", "Moon")},
    **{name: f"/World/Heliocentric/Bodies/{name}" for name in ("Mercury", "Venus", "Mars", "Jupiter")},
}


class SolarSystemScene:
    """Sample the packaged orbit data and express it in fixed, JWST-centred local axes."""

    def __init__(self, stage, background_path: str, *, target_center_m):
        """Bind the authored background and build one display curve per source path/chunk."""
        from pxr import Gf, Usd, UsdGeom

        self.stage = stage
        self.background_path = background_path
        self.target_center = np.asarray(target_center_m, dtype=np.float64)
        background = stage.GetPrimAtPath(background_path)
        data_asset = background.GetAttribute("background:dataFile").Get()
        data_path = str(data_asset.resolvedPath or data_asset.path) if data_asset else ""
        if not data_path or not Path(data_path).is_file():
            raise FileNotFoundError("Group 1 background needs its packaged solar_system_data.usdc")
        self.data = Usd.Stage.Open(data_path)
        root = self.data.GetPrimAtPath("/World")
        self.epoch_code = float(root.GetAttribute("display:epochCode").Get())
        self.seconds_per_code = float(root.GetAttribute("astro:secondsPerTimeCode").Get())
        self.epoch_tdb = str(root.GetAttribute("display:epochTdb").Get())
        self._fixed_frame = Gf.Matrix4d(root.GetAttribute("display:localToInertial").Get())
        self._reference_offset = Gf.Vec3d(root.GetAttribute("display:referenceOffsetM").Get())
        self._body_transforms = {
            name: self._matrix_attribute(stage.GetPrimAtPath(f"{background_path}/Bodies/{name}"))
            for name in BODY_PATHS
        }
        self._light_transforms = {
            name: self._matrix_attribute(stage.GetPrimAtPath(f"{background_path}/Lighting/{name}"))
            for name in ("Sun", "StarDome")
        }
        self._sun_intensity = stage.GetPrimAtPath(f"{background_path}/Lighting/Sun").GetAttribute("inputs:intensity")
        self._guide_root = UsdGeom.Xform.Define(stage, SOLAR_GUIDES_PATH)
        self._guide_root.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        self.positions = {}
        self._curves = []
        self._markers = {}
        self._make_guides()
        self.update(0.0)
        # Include the full authored orbit paths, not only the planets' current positions.
        sun = self.positions["Sun"]
        self.solar_radius_m = max(
            float(np.linalg.norm(record["world_points"] - sun, axis=1).max()) for record in self._curves
        )

    def update(self, simulation_seconds: float) -> None:
        """Advance background time at 1:1 simulation speed; keep local axes and the physical target fixed."""
        from pxr import Gf, Usd, UsdGeom

        seconds = float(simulation_seconds)
        code = self.epoch_code + seconds / self.seconds_per_code
        if not math.isfinite(seconds) or seconds < 0 or not self.data.GetStartTimeCode() <= code <= self.data.GetEndTimeCode():
            raise ValueError("Orbital display time is outside the packaged Group 1 ephemeris")
        self.simulation_seconds = seconds
        self.time_code = code
        time = Usd.TimeCode(code)
        cache = UsdGeom.XformCache(time)
        rotating_to_inertial = cache.GetLocalToWorldTransform(self.data.GetPrimAtPath("/World/Heliocentric")).GetInverse()
        reference = cache.GetLocalToWorldTransform(self.data.GetPrimAtPath("/World/Spacecraft/JWST"))
        reference = (reference * rotating_to_inertial).ExtractTranslation() + self._reference_offset
        local_to_inertial = Gf.Matrix4d(self._fixed_frame)
        local_to_inertial.SetTranslateOnly(reference)
        world_to_local = rotating_to_inertial * local_to_inertial.GetInverse()
        self.local_to_inertial = local_to_inertial

        for name, source_path in BODY_PATHS.items():
            matrix = cache.GetLocalToWorldTransform(self.data.GetPrimAtPath(source_path)) * world_to_local
            self._body_transforms[name].Set(matrix)
            self.positions[name] = np.asarray(matrix.ExtractTranslation(), dtype=np.float64)
        for name, attribute in self._light_transforms.items():
            matrix = cache.GetLocalToWorldTransform(self.data.GetPrimAtPath(f"/World/Environment/{name}")) * world_to_local
            matrix.SetTranslateOnly(Gf.Vec3d(0))
            attribute.Set(matrix)
        self._sun_intensity.Set(self.data.GetPrimAtPath("/World/Environment/Sun").GetAttribute("inputs:intensity").Get(time))

        for record in self._curves:
            source = record["source"]
            matrix = cache.GetLocalToWorldTransform(source) * world_to_local
            record["transform"].Set(matrix)
            points = source.GetAttribute("points").Get(time)
            if record["animated"]:
                record["points"].Set(points)
                array = np.asarray(points)
                record["extent"].Set([Gf.Vec3f(*array.min(axis=0).tolist()), Gf.Vec3f(*array.max(axis=0).tolist())])
            array = np.asarray(points, dtype=np.float64)
            transform = np.asarray(matrix)
            record["world_points"] = array @ transform[:3, :3] + transform[3, :3]
        for name, record in self._markers.items():
            matrix = cache.GetLocalToWorldTransform(record["source"]) * world_to_local
            position = self.target_center if name == "JWST" else np.asarray(matrix.ExtractTranslation())
            self.positions[name] = np.asarray(position, dtype=np.float64)
            record["position"].Set(Gf.Vec3d(*position))

    def update_guides(self, eye_m, *, vertical_fov_rad: float, height_px: int) -> set[str]:
        """Size orbit lines and unresolved-body markers for the current overview; return visible marker names."""
        from pxr import UsdGeom

        eye = np.asarray(eye_m, dtype=np.float64)
        enabled = np.linalg.norm(eye - self.target_center) >= GUIDE_MIN_DISTANCE_M
        self._guide_root.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if enabled else UsdGeom.Tokens.invisible)
        if not enabled:
            return set()
        pixel_scale = 2.0 * math.tan(vertical_fov_rad / 2) / max(1, height_px)
        for record in self._curves:
            points = record["world_points"]
            # Closest segment distance avoids a huge line when the camera is between sparse orbit samples.
            start, vector = points[:-1], points[1:] - points[:-1]
            fraction = np.sum((eye - start) * vector, axis=1) / np.maximum(np.sum(vector * vector, axis=1), 1e-20)
            closest = start + np.clip(fraction, 0, 1)[:, None] * vector
            distance = max(1.0, float(np.linalg.norm(closest - eye, axis=1).min()))
            record["width"].Set([max(0.05, 1.5 * pixel_scale * distance)])
        visible = set()
        for name, record in self._markers.items():
            radius = 3.0 * pixel_scale * float(np.linalg.norm(self.positions[name] - eye))
            unresolved = radius > record["body_radius"]
            record["radius"].Set(max(1e-6, radius))
            record["visibility"].Set(UsdGeom.Tokens.inherited if unresolved else UsdGeom.Tokens.invisible)
            if unresolved:
                visible.add(name)
        return visible

    def metadata(self) -> dict:
        """Describe the display clock and local-frame approximation in the run manifest."""
        return {
            "epoch_tdb": self.epoch_tdb, "seconds_per_simulation_second": 1.0,
            "local_frame": "JWST-centred translation; fixed axes and fixed target attitude",
            "dynamics": "local inspection only; no differential orbital gravity",
            "body_names": list(BODY_PATHS), "orbit_curve_chunks": len(self._curves),
        }

    def _make_guides(self) -> None:
        """Build display-only copies of the authored paths, grid and markers; never copy animation onto Isaac's clock."""
        from pxr import Usd, UsdGeom

        time = Usd.TimeCode(self.epoch_code)
        for source in self.data.Traverse():
            if not source.IsA(UsdGeom.BasisCurves):
                continue
            path = SOLAR_GUIDES_PATH + str(source.GetPath()).removeprefix("/World")
            curve = UsdGeom.BasisCurves.Define(self.stage, path)
            for name in ("type", "basis", "wrap", "curveVertexCounts", "points", "extent"):
                value = source.GetAttribute(name).Get(time)
                if value is not None:
                    curve.GetPrim().GetAttribute(name).Set(value)
            width = curve.CreateWidthsAttr([1.0])
            curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            self._bind_guide_material(source, curve.GetPrim())
            self._curves.append({
                "source": source, "transform": self._matrix_attribute(curve.GetPrim()),
                "points": curve.GetPointsAttr(), "extent": curve.GetExtentAttr(), "width": width,
                "animated": source.GetAttribute("points").GetNumTimeSamples() > 1,
            })

        for parent in ("/World/Markers", "/World/Heliocentric/Markers"):
            for source in self.data.GetPrimAtPath(parent).GetChildren():
                name = source.GetName()
                if name in self._markers:
                    continue
                sphere = UsdGeom.Sphere.Define(self.stage, f"{SOLAR_GUIDES_PATH}/Markers/{name}")
                radius = float(source.GetAttribute("demo:bodyRadiusM").Get() or 0)
                self._bind_guide_material(source, sphere.GetPrim())
                self._markers[name] = {
                    "source": source, "body_radius": radius, "radius": sphere.CreateRadiusAttr(1),
                    "position": sphere.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble),
                    "visibility": sphere.CreateVisibilityAttr(UsdGeom.Tokens.invisible),
                }

    def _bind_guide_material(self, source, destination) -> None:
        """Use each source guide's colour with a shared emissive material for clear overview lines."""
        from pxr import Gf, Sdf, UsdShade

        material, _ = UsdShade.MaterialBindingAPI(source).ComputeBoundMaterial()
        colour = (0.4, 0.7, 1.0)
        material_name = "Guide"
        if material:
            material_name = material.GetPrim().GetName()
            shader = self.data.GetPrimAtPath(str(material.GetPath()) + "/Surface")
            emission = shader.GetAttribute("inputs:emissiveColor").Get() if shader else None
            if emission is not None and max(emission) > 0:
                colour = tuple(float(value) / max(emission) for value in emission)
        path = f"{SOLAR_GUIDES_PATH}/Looks/{material_name}"
        output = UsdShade.Material.Get(self.stage, path)
        if not output:
            output = UsdShade.Material.Define(self.stage, path)
            shader = UsdShade.Shader.Define(self.stage, path + "/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(v * 10_000 for v in colour)))
            output.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        UsdShade.MaterialBindingAPI.Apply(destination).Bind(output)

    @staticmethod
    def _matrix_attribute(prim):
        """Use one double-precision transform opinion on a background prim."""
        from pxr import Gf, UsdGeom

        xform = UsdGeom.Xformable(prim)
        operation = xform.MakeMatrixXform()
        operation.Set(Gf.Matrix4d(1))
        return operation
