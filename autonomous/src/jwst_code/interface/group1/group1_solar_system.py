"""Display the published Solar observatory v3 ephemeris around a fixed local inspection scene.

Only background bodies, guides and sunlight move. No orbital acceleration, target motion or second controller
is imported. ET is TDB seconds from J2000; source coordinates are SSB ECLIPJ2000 metres.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from interface.runtime_assets import runtime_asset_path, verify_runtime_assets


SOLAR_GUIDES_PATH = "/World/FlightVisuals/SolarSystem"
GUIDE_MIN_DISTANCE_M = 100_000.0
BODY_PATHS = {name: f"/Bodies/{name}" for name in
              ("Sun", "Mercury", "Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune")}
BODY_RADII_M = dict(Sun=695700000, Mercury=2439700, Venus=6051800, Earth=6371000, Moon=1737400,
                    Mars=3389500, Jupiter=69911000, Saturn=58232000, Uranus=25362000, Neptune=24622000)


class SolarReferencePaths:
    """Validate one immutable reference package and interpolate positions without extrapolating."""

    def __init__(self, manifest_path=None):
        if manifest_path is None:
            # Verify our complete retained package before trusting its rewritten manifest or data paths.
            verify_runtime_assets("solar")
            manifest_path = runtime_asset_path("solar_reference")
        manifest_path = Path(manifest_path)
        self.manifest = json.loads(manifest_path.read_text())
        if (self.manifest.get("schema") != "observatory-reference-paths-v2"
                or self.manifest.get("frame") != "SSB ECLIPJ2000"):
            raise ValueError("Unsupported Solar v3 ephemeris contract")
        path = Path(self.manifest["path"])
        if not path.is_absolute():
            path = manifest_path.parent / path
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.manifest["sha256"]:
            raise ValueError("Solar v3 ephemeris checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            self.data = {key: data[key].copy() for key in data.files
                         if key in (*BODY_PATHS, "et", "JWST", "JWST_et", "Roman", "Roman_et")
                         or key.endswith("_cycle")}
        for name in (*BODY_PATHS, "JWST", "Roman"):
            times, positions = self.data.get(name + "_et", self.data["et"]), self.data[name]
            if (times.ndim != 1 or len(times) < 2 or positions.shape != (len(times), 3)
                    or not np.isfinite(times).all() or not np.isfinite(positions).all()
                    or not np.all(np.diff(times) > 0)):
                raise ValueError(f"Invalid Solar ephemeris samples for {name}")

    def position(self, name, et):
        """Return a linearly interpolated SSB position in metres within this body's recorded interval."""
        times = self.data.get(name + "_et", self.data["et"])
        if not math.isfinite(et) or not times[0] <= et <= times[-1]:
            raise ValueError(f"Time outside published {name} ephemeris")
        return np.array([np.interp(et, times, self.data[name][:, axis]) for axis in range(3)])


class SolarSystemScene:
    """Keep existing overview controls while using v3 reference positions and dated orbit curves."""

    def __init__(self, stage, background_path, *, target_center_m, manifest_path=None):
        from pxr import Gf, UsdGeom

        self.stage, self.background_path = stage, background_path
        self.target_center = np.asarray(target_center_m, dtype=float)
        self.reference = SolarReferencePaths(manifest_path)
        self.epoch_tdb = str(stage.GetPrimAtPath(background_path).GetAttribute("background:epochTdb").Get())
        self.epoch_et = (datetime.fromisoformat(self.epoch_tdb) - datetime(2000, 1, 1, 12)).total_seconds()
        # Fixed display frame: +Z away from the Sun at epoch; +X is projected ecliptic north.
        # This is an explicitly constructed visual attitude, not recovered spacecraft attitude telemetry.
        z = self.reference.position("JWST", self.epoch_et) - self.reference.position("Sun", self.epoch_et)
        z /= np.linalg.norm(z)
        x = np.array([0., 0., 1.]) - z[2] * z
        if np.linalg.norm(x) < 1e-8:
            x = np.array([1., 0., 0.]) - z[0] * z
        x /= np.linalg.norm(x)
        self._rotation = np.column_stack((x, np.cross(z, x), z))
        self._body_transforms = {}
        for name in BODY_PATHS:
            path = f"{background_path}/Bodies/{name}"
            sphere = UsdGeom.Sphere.Get(stage, path)
            if not sphere:
                sphere = UsdGeom.Sphere.Define(stage, path)
                sphere.CreateRadiusAttr(BODY_RADII_M[name])
                sphere.CreateDisplayColorAttr([(0.45, 0.65, 0.8)])
            self._body_transforms[name] = self._matrix_attribute(sphere.GetPrim())
        self._sun_transform = self._matrix_attribute(stage.GetPrimAtPath(background_path + "/Lighting/Sun"))
        self._sun_intensity = stage.GetPrimAtPath(background_path + "/Lighting/Sun").GetAttribute("inputs:intensity")
        self._guide_root = UsdGeom.Xform.Define(stage, SOLAR_GUIDES_PATH)
        self._guide_root.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        self.positions, self._curves, self._markers = {}, [], {}
        self._make_guides()
        self.update(0)
        self.solar_radius_m = max(np.linalg.norm(r["world_points"] - self.positions["Sun"], axis=1).max()
                                  for r in self._curves)

    def update(self, simulation_seconds):
        """Sample v3 positions at 1:1 simulation time; translate by JWST and keep local axes fixed."""
        from pxr import Gf

        seconds = float(simulation_seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid ephemeris display time")
        et = self.epoch_et + seconds
        origin = self.reference.position("JWST", et)
        positions = {name: (self.reference.position(name, et) - origin) @ self._rotation + self.target_center
                     for name in (*BODY_PATHS, "JWST", "Roman")}
        self.simulation_seconds, self.time_code = seconds, et
        self.positions = positions
        matrix = np.eye(4)
        matrix[:3, :3] = self._rotation.T
        matrix[3, :3] = origin - self.target_center @ self._rotation.T
        self.local_to_inertial = Gf.Matrix4d(matrix.tolist())
        for name, attribute in self._body_transforms.items():
            attribute.Set(Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*positions[name])))
        sunlight = positions["Sun"] - self.target_center
        distance = np.linalg.norm(sunlight)
        self._sun_transform.Set(Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, -1),
                                                                   Gf.Vec3d(*(-sunlight / distance)))))
        self._sun_intensity.Set(132100.046875 * (149597870700.0 / distance) ** 2)
        for record in self._curves:
            record["world_points"] = (record["source_points"] - origin) @ self._rotation + self.target_center
            transform = np.eye(4)
            transform[:3, :3] = self._rotation.T
            transform[3, :3] = self.target_center - origin @ self._rotation
            record["transform"].Set(Gf.Matrix4d(transform.tolist()))
        for name, record in self._markers.items():
            record["position"].Set(Gf.Vec3d(*positions[name]))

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

    def metadata(self):
        """Record the consumed asset, coordinates, approximation and fixed-frame matrix in run evidence."""
        return {"asset": "solar_system_observatory/v3", "reference_sha256": self.reference.manifest["sha256"],
                "epoch_tdb": self.epoch_tdb, "seconds_per_simulation_second": 1.0,
                "source_frame": "SSB ECLIPJ2000 metres", "local_to_inertial_rotation": self._rotation.tolist(),
                "local_frame": "JWST-centred fixed visual axes; +Z away from Sun at epoch, +X projected ecliptic north",
                "dynamics": "local inspection only; no differential orbital gravity",
                "body_names": list(BODY_PATHS), "orbit_curve_chunks": len(self._curves)}

    def _make_guides(self):
        """Use only published curve coordinates; decimate long display paths without inventing closure."""
        from pxr import UsdGeom

        for name in (*BODY_PATHS, "JWST", "Roman"):
            source = self.reference.data.get(name + "_cycle", self.reference.data[name])
            if not len(source) or not np.isfinite(source).all():
                raise ValueError(f"Invalid Solar reference curve for {name}")
            indices = np.unique(np.linspace(0, len(source) - 1, min(len(source), 4096), dtype=int))
            points = source[indices]
            curve = UsdGeom.BasisCurves.Define(self.stage, f"{SOLAR_GUIDES_PATH}/Paths/{name}")
            curve.CreateTypeAttr(UsdGeom.Tokens.linear)
            curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
            curve.CreateCurveVertexCountsAttr([len(points)])
            curve.CreatePointsAttr(points.tolist())
            curve.CreateExtentAttr([points.min(axis=0).tolist(), points.max(axis=0).tolist()])
            self._bind_guide_material(curve.GetPrim(), name)
            self._curves.append({"source_points": points, "world_points": points.copy(),
                                 "width": curve.CreateWidthsAttr([1.]),
                                 "transform": self._matrix_attribute(curve.GetPrim())})
            sphere = UsdGeom.Sphere.Define(self.stage, f"{SOLAR_GUIDES_PATH}/Markers/{name}")
            self._bind_guide_material(sphere.GetPrim(), name)
            self._markers[name] = {"body_radius": BODY_RADII_M.get(name, 10), "radius": sphere.CreateRadiusAttr(1),
                                   "position": sphere.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble),
                                   "visibility": sphere.CreateVisibilityAttr(UsdGeom.Tokens.invisible)}

    def _bind_guide_material(self, prim, name):
        """Share one emissive material between each orbit line and its unresolved-body marker."""
        from pxr import Gf, Sdf, UsdShade

        path = f"{SOLAR_GUIDES_PATH}/Looks/{name}"
        material = UsdShade.Material.Get(self.stage, path)
        if not material:
            material = UsdShade.Material.Define(self.stage, path)
            shader = UsdShade.Shader.Define(self.stage, path + "/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            colour = (1., .25, .6) if name == "JWST" else (.4, .7, 1.)
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(v * 10000 for v in colour)))
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    @staticmethod
    def _matrix_attribute(prim):
        """Keep one double-precision transform opinion; never animate the physics timeline."""
        from pxr import Gf, UsdGeom

        operation = UsdGeom.Xformable(prim).MakeMatrixXform()
        operation.Set(Gf.Matrix4d(1))
        return operation
