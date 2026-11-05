"""Demo scene authoring: display-scaled overview stages (heliocentric context and the rotating Earth-L2 map) with trails, glyphs, and time-sampled markers on the flight-stage time grid, plus the pure camera-preset geometry the director evaluates live in the close view."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from dtlib import demotelemetry, flightstate
from dtlib.demogeometry import CLOSE_PRESETS, OVERVIEW_PRESETS, CloseFrame, close_preset, look_at_rotation, sphere_fit_distance  # noqa: F401

SECONDS_PER_DAY = 86400.0


@dataclass(frozen=True)
class OverviewSpec:
    """Display choices for the overview stage; every value is a declared presentation parameter, never physics."""

    display_metres_per_metre: float = 1.0e-6
    timecodes_per_second: float = 24.0
    sun_glyph_m: float = 6000.0
    earth_glyph_helio_m: float = 3500.0
    earth_glyph_map_m: float = 110.0
    moon_glyph_map_m: float = 40.0
    l2_glyph_m: float = 45.0
    craft_marker_helio_m: float = 3000.0
    craft_marker_map_m: float = 70.0
    helio_trail_width_m: float = 500.0
    map_trail_width_m: float = 18.0
    fov_deg: float = 30.0
    helio_camera_elevation: float = 1.6
    map_margin: float = 1.25
    map_group_offset_m: tuple[float, float, float] = (0.0, 0.0, 5.0e6)
    helio_frame_margin: float = 1.45
    craft_colors: dict[str, tuple[float, float, float]] = field(default_factory=lambda: {"JWST": (1.0, 0.72, 0.1), "Roman": (0.25, 0.65, 1.0)})


def _sphere(stage: Usd.Stage, path: str, radius: float, color: tuple[float, float, float]) -> UsdGeom.Sphere:
    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(float(radius))
    sphere.CreateExtentAttr([(-radius, -radius, -radius), (radius, radius, radius)])
    sphere.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return sphere


def tube_vertices(points: np.ndarray, width: float) -> np.ndarray:
    """Square-section tube vertices around a polyline: four ring vertices per point, so the trail renders as a mesh in every route."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 2:
        raise ValueError("a tube needs at least two points")
    tangents = np.gradient(p, axis=0)
    tangents = tangents / np.maximum(np.linalg.norm(tangents, axis=1), 1e-300)[:, None]
    reference = np.array([0.0, 0.0, 1.0])
    rings = []
    for tangent in tangents:
        side = np.cross(tangent, reference)
        if np.linalg.norm(side) < 1e-9:
            side = np.cross(tangent, np.array([0.0, 1.0, 0.0]))
        side = side / np.linalg.norm(side)
        up = np.cross(side, tangent)
        rings.append(np.stack((side, up, -side, -up)) * (0.5 * width))
    return (p[:, None, :] + np.asarray(rings)).reshape(-1, 3)


def tube_topology(point_count: int) -> tuple[list[int], list[int]]:
    """Face counts and indices for the square tube around a polyline of the given length."""
    counts, indices = [], []
    for i in range(point_count - 1):
        for j in range(4):
            a, b = i * 4 + j, i * 4 + (j + 1) % 4
            indices.extend([a, b, b + 4, a + 4])
            counts.append(4)
    return counts, indices


def _curve(stage: Usd.Stage, path: str, points: np.ndarray, width: float, color: tuple[float, float, float]) -> UsdGeom.Mesh:
    """A trail as a square mesh tube; the width is a display size in stage metres."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    vertices = tube_vertices(points, width)
    counts, indices = tube_topology(len(points))
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreatePointsAttr([Gf.Vec3f(*[float(v) for v in row]) for row in vertices])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    mesh.CreateExtentAttr([Gf.Vec3f(*[float(v) for v in lo]), Gf.Vec3f(*[float(v) for v in hi])])
    mesh.GetPrim().CreateAttribute("demo:trailWidthM", Sdf.ValueTypeNames.Double).Set(float(width))
    mesh.GetPrim().CreateAttribute("demo:sourcePoints", Sdf.ValueTypeNames.Int).Set(int(len(points)))
    return mesh


def _translate_op(prim: Usd.Prim) -> UsdGeom.XformOp:
    return UsdGeom.Xformable(prim).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)


def _camera(stage: Usd.Stage, path: str, eye: np.ndarray, target: np.ndarray, up: np.ndarray, fov_deg: float, near: float, far: float, note: str) -> UsdGeom.Camera:
    camera = UsdGeom.Camera.Define(stage, path)
    xf = UsdGeom.Xformable(camera.GetPrim())
    xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*[float(v) for v in eye]), Gf.Vec3d(*[float(v) for v in target]), Gf.Vec3d(*[float(v) for v in up])).GetInverse())
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    horizontal_mm = 20.955
    focal_mm = horizontal_mm / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    camera.CreateFocalLengthAttr(flightstate.camera_tenths(focal_mm, meters_per_unit))
    camera.CreateHorizontalApertureAttr(flightstate.camera_tenths(horizontal_mm, meters_per_unit))
    camera.CreateVerticalApertureAttr(flightstate.camera_tenths(horizontal_mm * 9.0 / 16.0, meters_per_unit))
    camera.CreateClippingRangeAttr(Gf.Vec2f(float(near), float(far)))
    camera.GetPrim().CreateAttribute("demo:preset", Sdf.ValueTypeNames.String).Set(note)
    camera.GetPrim().CreateAttribute("demo:eyeDisplay", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(v) for v in eye]))
    camera.GetPrim().CreateAttribute("demo:targetDisplay", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*[float(v) for v in target]))
    return camera


def shared_grid(crafts: dict[str, pd.DataFrame]) -> np.ndarray:
    """The TDB grid every craft covers; time code i of the overview stage is grid[i]."""
    grids = [set(np.round(frame["jd_tdb"].to_numpy(), 8)) for frame in crafts.values()]
    common = sorted(set.intersection(*grids))
    if not common:
        raise ValueError("the crafts share no ephemeris epochs")
    return np.array(common, dtype=np.float64)


def build_overview_stage(path: Path, crafts: dict[str, pd.DataFrame], moon_earth: pd.DataFrame | None, constants: demotelemetry.Constants, spec: OverviewSpec, *, title: str) -> dict:
    """Author the overview stage: heliocentric group at the Sun with inertial ecliptic axes and a rotating Earth-L2 map group, both display-scaled, with trails for every sample and markers time-sampled on the shared grid."""
    k = spec.display_metres_per_metre
    grid = shared_grid(crafts)
    reference = next(iter(crafts.values()))
    reference_rows = reference[np.isin(np.round(reference["jd_tdb"].to_numpy(), 8), np.round(grid, 8))].reset_index(drop=True)
    stage = flightstate.open_clean_stage(path, up_axis="Z", meters_per_unit=1.0)
    stage.SetTimeCodesPerSecond(float(spec.timecodes_per_second))
    world_xf = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world_xf.GetPrim())
    world = world_xf.GetPrim()
    world.CreateAttribute("astro:frame", Sdf.ValueTypeNames.String).Set("Heliocentric group: sun-centred J2000 ecliptic axes, display-scaled; RotatingL2 group: rotating sun-earth frame at the instantaneous L2 marker, display-scaled")
    world.CreateAttribute("astro:timeScale", Sdf.ValueTypeNames.String).Set("TDB; time code i maps to astro:jdTdb[i] on the shared grid")
    world.CreateAttribute("astro:jdTdbFirst", Sdf.ValueTypeNames.Double).Set(float(grid[0]))
    world.CreateAttribute("astro:jdTdbLast", Sdf.ValueTypeNames.Double).Set(float(grid[-1]))
    world.CreateAttribute("astro:sampleCount", Sdf.ValueTypeNames.Int).Set(int(len(grid)))
    world.CreateAttribute("astro:secondsPerTimeCode", Sdf.ValueTypeNames.Double).Set(float((grid[1] - grid[0]) * SECONDS_PER_DAY) if len(grid) > 1 else 0.0)
    world.CreateAttribute("demo:displayMetresPerMetre", Sdf.ValueTypeNames.Double).Set(float(k))
    world.CreateAttribute("demo:displayScaleNote", Sdf.ValueTypeNames.String).Set(f"1 stage metre is {1.0 / k / 1e3:,.0f} km; glyph radii are enlarged for visibility and are not body sizes; positions are physical")
    world.CreateAttribute("demo:title", Sdf.ValueTypeNames.String).Set(title)
    world.CreateAttribute("demo:crafts", Sdf.ValueTypeNames.String).Set(",".join(crafts))
    stage.SetStartTimeCode(0.0)
    stage.SetEndTimeCode(float(len(grid) - 1))
    light = UsdLux.DistantLight.Define(stage, "/World/DisplayLight")
    light.CreateIntensityAttr(3000.0)
    light.GetPrim().CreateAttribute("demo:note", Sdf.ValueTypeNames.String).Set("display illumination for glyphs only; not the calibrated sun")
    sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
    sky.CreateIntensityAttr(0.0)
    sky.CreateColorAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    sky.GetPrim().CreateAttribute("demo:note", Sdf.ValueTypeNames.String).Set("black environment so the map reads against space; contributes no light")

    # heliocentric group: the Sun at the origin, Earth and the crafts on their physical paths
    helio = UsdGeom.Xform.Define(stage, "/World/Overview/Heliocentric")
    helio.GetPrim().CreateAttribute("demo:originNote", Sdf.ValueTypeNames.String).Set("origin at the Sun; axes parallel to J2000 ecliptic")
    _sphere(stage, "/World/Overview/Heliocentric/Sun", spec.sun_glyph_m, (1.0, 0.9, 0.5)).GetPrim().CreateAttribute("demo:glyphNote", Sdf.ValueTypeNames.String).Set(f"radius {spec.sun_glyph_m} display metres = {spec.sun_glyph_m / k / 1e3:,.0f} km, enlarged")
    earth_sun_ref = flightstate.positions(reference_rows, "earth_sun")
    earth_curve_source = flightstate.positions(reference, "earth_sun")
    _curve(stage, "/World/Overview/Heliocentric/EarthOrbit", earth_curve_source * k, spec.helio_trail_width_m, (0.35, 0.55, 1.0))
    earth = _sphere(stage, "/World/Overview/Heliocentric/Earth", spec.earth_glyph_helio_m, (0.3, 0.5, 1.0))
    earth_t = _translate_op(earth.GetPrim())
    for i, p in enumerate(earth_sun_ref * k):
        earth_t.Set(Gf.Vec3d(*[float(v) for v in p]), Usd.TimeCode(i))
    earth_t.Set(Gf.Vec3d(*[float(v) for v in (earth_sun_ref[0] * k)]))
    sun_earth_line = UsdGeom.Mesh.Define(stage, "/World/Overview/Heliocentric/SunEarthLine")
    line_counts, line_indices = tube_topology(2)
    sun_earth_line.CreateFaceVertexCountsAttr(line_counts)
    sun_earth_line.CreateFaceVertexIndicesAttr(line_indices)
    sun_earth_line.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    sun_earth_line.CreateDoubleSidedAttr(True)
    sun_earth_line.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.8, 0.8)])
    points_attr = sun_earth_line.CreatePointsAttr()
    for i, p in enumerate(earth_sun_ref * k):
        points_attr.Set([Gf.Vec3f(*[float(v) for v in row]) for row in tube_vertices(np.array([[0.0, 0.0, 0.0], p]), spec.helio_trail_width_m * 0.5)], Usd.TimeCode(i))
    points_attr.Set([Gf.Vec3f(*[float(v) for v in row]) for row in tube_vertices(np.array([[0.0, 0.0, 0.0], earth_sun_ref[0] * k]), spec.helio_trail_width_m * 0.5)])
    markers = {}
    for name, frame in crafts.items():
        color = spec.craft_colors.get(name, (0.9, 0.9, 0.9))
        rows = frame[np.isin(np.round(frame["jd_tdb"].to_numpy(), 8), np.round(grid, 8))].reset_index(drop=True)
        full_sun = flightstate.positions(frame, "sc_sun")
        _curve(stage, f"/World/Overview/Heliocentric/{name}Trail", full_sun * k, spec.helio_trail_width_m, color).GetPrim().CreateAttribute("demo:trailNote", Sdf.ValueTypeNames.String).Set("every source sample; reconstructed and predicted segments are not distinguished here, see the sidecar")
        marker = _sphere(stage, f"/World/Overview/Heliocentric/{name}Marker", spec.craft_marker_helio_m, color)
        op = _translate_op(marker.GetPrim())
        grid_sun = flightstate.positions(rows, "sc_sun")
        for i, p in enumerate(grid_sun * k):
            op.Set(Gf.Vec3d(*[float(v) for v in p]), Usd.TimeCode(i))
        op.Set(Gf.Vec3d(*[float(v) for v in (grid_sun[0] * k)]))
        markers[name] = {"helio": grid_sun}

    # rotating map group: the L2 marker at the origin, Earth on the -x axis, trails and markers in the rotating frame
    rot_group = UsdGeom.Xform.Define(stage, "/World/Overview/RotatingL2")
    rot_group.GetPrim().CreateAttribute("demo:originNote", Sdf.ValueTypeNames.String).Set("origin at the instantaneous small-mass L2 marker; x toward anti-sun along the Sun-Earth line, z along the Earth orbit normal; the marker is approximate")
    map_offset = np.asarray(spec.map_group_offset_m, dtype=np.float64)
    rot_group.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*[float(v) for v in map_offset]))
    rot_group.GetPrim().CreateAttribute("demo:groupOffsetNote", Sdf.ValueTypeNames.String).Set("the map group is parked far from the heliocentric group so neither camera sees the other; the offset is display bookkeeping, not geometry")
    _sphere(stage, "/World/Overview/RotatingL2/L2", spec.l2_glyph_m, (0.9, 0.9, 0.9))
    ref_rot = demotelemetry.rotating_frame_positions(flightstate.positions(reference_rows, "sc_sun"), earth_sun_ref, flightstate.velocities(reference_rows, "earth_sun"), constants)
    earth_map = _sphere(stage, "/World/Overview/RotatingL2/Earth", spec.earth_glyph_map_m, (0.3, 0.5, 1.0))
    earth_map_t = _translate_op(earth_map.GetPrim())
    for i, d in enumerate(ref_rot["d_l2_m"]):
        earth_map_t.Set(Gf.Vec3d(float(-d * k), 0.0, 0.0), Usd.TimeCode(i))
    earth_map_t.Set(Gf.Vec3d(float(-ref_rot["d_l2_m"][0] * k), 0.0, 0.0))
    axis_len = float(np.max(ref_rot["d_l2_m"]) * k * 1.6)
    _curve(stage, "/World/Overview/RotatingL2/SunEarthLine", np.array([[-axis_len, 0.0, 0.0], [0.0, 0.0, 0.0]]), spec.map_trail_width_m * 0.5, (0.8, 0.8, 0.8)).GetPrim().CreateAttribute("demo:note", Sdf.ValueTypeNames.String).Set("the Sun lies far along -x beyond Earth")
    map_extent = 0.0
    for name, frame in crafts.items():
        color = spec.craft_colors.get(name, (0.9, 0.9, 0.9))
        rows = frame[np.isin(np.round(frame["jd_tdb"].to_numpy(), 8), np.round(grid, 8))].reset_index(drop=True)
        full_rot = demotelemetry.rotating_frame_positions(flightstate.positions(frame, "sc_sun"), flightstate.positions(frame, "earth_sun"), flightstate.velocities(frame, "earth_sun"), constants)["p_rot_m"]
        grid_rot = demotelemetry.rotating_frame_positions(flightstate.positions(rows, "sc_sun"), flightstate.positions(rows, "earth_sun"), flightstate.velocities(rows, "earth_sun"), constants)["p_rot_m"]
        _curve(stage, f"/World/Overview/RotatingL2/{name}Trail", full_rot * k, spec.map_trail_width_m, color)
        marker = _sphere(stage, f"/World/Overview/RotatingL2/{name}Marker", spec.craft_marker_map_m, color)
        op = _translate_op(marker.GetPrim())
        for i, p in enumerate(grid_rot * k):
            op.Set(Gf.Vec3d(*[float(v) for v in p]), Usd.TimeCode(i))
        op.Set(Gf.Vec3d(*[float(v) for v in (grid_rot[0] * k)]))
        markers[name]["rot"] = grid_rot
        map_extent = max(map_extent, float(np.max(np.linalg.norm(full_rot, axis=1))), float(np.max(ref_rot["d_l2_m"])))
    if moon_earth is not None:
        joined = demotelemetry.align_on_grid(reference_rows[["jd_tdb"]], moon_earth)
        moon_e = joined[[f"moon_earth_{axis}_m" for axis in ("x", "y", "z")]].to_numpy()
        if not np.isnan(moon_e).any():
            axes = flightstate.rotating_frame_axes(earth_sun_ref, flightstate.velocities(reference_rows, "earth_sun"))
            moon_rot = np.einsum("nij,ni->nj", axes, moon_e) + np.column_stack((-ref_rot["d_l2_m"], np.zeros(len(moon_e)), np.zeros(len(moon_e))))
            moon = _sphere(stage, "/World/Overview/RotatingL2/Moon", spec.moon_glyph_map_m, (0.75, 0.75, 0.7))
            moon_t = _translate_op(moon.GetPrim())
            for i, p in enumerate(moon_rot * k):
                moon_t.Set(Gf.Vec3d(*[float(v) for v in p]), Usd.TimeCode(i))
            moon_t.Set(Gf.Vec3d(*[float(v) for v in (moon_rot[0] * k)]))
            _curve(stage, "/World/Overview/RotatingL2/MoonTrail", moon_rot * k, spec.map_trail_width_m * 0.5, (0.6, 0.6, 0.55))

    # context cameras: static, framing each group as a whole
    half = math.radians(spec.fov_deg) / 2.0
    au_disp = float(np.max(np.linalg.norm(earth_curve_source, axis=1))) * k
    d_helio = au_disp / math.tan(half) * spec.helio_frame_margin
    _camera(stage, "/World/Overview/Cameras/SolarOverview", np.array([0.0, -d_helio * 0.55, d_helio * spec.helio_camera_elevation * 0.55]), np.zeros(3), np.array([0.0, 0.0, 1.0]), spec.fov_deg, au_disp * 1e-3, d_helio * 4.0, "Solar Overview: heliocentric, above the ecliptic, Sun at the centre, Earth's orbit and the crafts' paths")
    d_map = map_extent * k * spec.map_margin / math.tan(half)
    _camera(stage, "/World/Overview/Cameras/OrbitTop", map_offset + np.array([0.0, 0.0, d_map]), map_offset, np.array([0.0, 1.0, 0.0]), spec.fov_deg, d_map * 1e-3, d_map * 4.0, "Orbit Top: rotating Earth-L2 map viewed along ecliptic north")
    _camera(stage, "/World/Overview/Cameras/OrbitSide", map_offset + np.array([0.0, -d_map, 0.0]), map_offset, np.array([0.0, 0.0, 1.0]), spec.fov_deg, d_map * 1e-3, d_map * 4.0, "Orbit Side: rotating Earth-L2 map viewed across the ecliptic, vertical excursions visible")
    oblique = np.array([-0.55, -0.7, 0.45])
    _camera(stage, "/World/Overview/Cameras/OrbitOblique", map_offset + oblique / np.linalg.norm(oblique) * d_map, map_offset, np.array([0.0, 0.0, 1.0]), spec.fov_deg, d_map * 1e-3, d_map * 4.0, "Orbit Oblique: elevated view of the loop or transfer geometry about L2")
    stage.GetRootLayer().Save()
    return {"path": str(path), "samples": int(len(grid)), "jd_first": float(grid[0]), "jd_last": float(grid[-1]), "display_metres_per_metre": k, "map_extent_m": map_extent, "markers": {name: {key: value.tolist() for key, value in table.items()} for name, table in markers.items()}, "cameras": ["/World/Overview/Cameras/SolarOverview", "/World/Overview/Cameras/OrbitOblique", "/World/Overview/Cameras/OrbitTop", "/World/Overview/Cameras/OrbitSide"]}


def write_camera_presets(path: Path, *, fov_deg: float, occupancy: float, alpha_deg: float) -> dict:
    """The preset catalogue the seat tools and the director read: close presets by construction rule, overview presets by camera path."""
    payload = {
        "schema": "digital-twin-camera-presets-v1",
        "close": {name: {"rule": name, "fov_deg": fov_deg, "occupancy": occupancy, "alpha_deg": alpha_deg} for name in CLOSE_PRESETS},
        "overview": dict(OVERVIEW_PRESETS),
        "note": "close presets are evaluated live from the spacecraft-only bound, the current sun direction, and the calibrated body axes; overview presets are static cameras in the overview stage",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)
    return payload


# ----------------------------------------------------------------------------------------------------------------------
# True-scale unified scene (2026-09-16). One stage carries the Sun, Earth, Moon, and the telescopes at their physical
# radii and physical positions in the rotating Sun-Earth frame centred on Earth, so a camera can fly continuously from
# the Sun-Earth scale down to the spacecraft. Nothing here is enlarged: bodies that fall below a pixel are marked by
# constant-pixel markers the director scales per frame and hides once the true body is resolved.
@dataclass(frozen=True)
class TrueScaleSpec:
    """Physical constants and presentation choices for the true-scale scene; every non-physical value is a declared display parameter."""

    timecodes_per_second: float = 24.0
    sun_radius_m: float = 6.957e8
    earth_radius_m: float = 6.371e6
    moon_radius_m: float = 1.7374e6
    sun_base_intensity_lux: float = 132100.05
    sun_emissive: tuple[float, float, float] = (60000.0, 55000.0, 48000.0)
    trail_emissive_scale: float = 40.0
    marker_emissive_scale: float = 60.0
    body_marker_emissive_scale: float = 30.0
    moon_path_window_days: float = 29.530589
    initial_trail_width_m: float = 2.0e6
    # RTX keeps the curve width it loaded with, so each path is a bank of copies at log-spaced widths and the director
    # shows the one nearest the constant screen width it wants; widths run base * factor**k
    path_width_base_m: float = 2.0e3
    path_width_factor: float = 2.0
    path_width_count: int = 18
    moon_path_width_base_m: float = 5.0e5
    moon_path_width_factor: float = 2.0
    moon_path_width_count: int = 10
    # heliocentric paths span 0.4 to 30 au, so their bank starts coarser and reaches wider
    helio_path_width_base_m: float = 1.0e5
    helio_path_width_factor: float = 2.0
    helio_path_width_count: int = 17
    initial_marker_radius_m: float = 4.0e6
    earth_color: tuple[float, float, float] = (0.16, 0.32, 0.75)
    moon_color: tuple[float, float, float] = (0.42, 0.42, 0.40)
    # path and marker colours (owner decision 2026-09-16): Sun yellow, Earth blue, Moon gray, JWST pink, Roman red
    path_colors: dict[str, tuple[float, float, float]] = field(default_factory=lambda: {
        "Sun": (1.0, 0.85, 0.2), "Earth": (0.25, 0.5, 1.0), "Moon": (0.55, 0.55, 0.5), "JWST": (1.0, 0.45, 0.75), "Roman": (0.95, 0.2, 0.2),
        "Mercury": (0.62, 0.58, 0.52), "Venus": (0.92, 0.82, 0.55), "Mars": (0.9, 0.45, 0.25), "Jupiter": (0.85, 0.7, 0.5), "Saturn": (0.9, 0.82, 0.6), "Uranus": (0.5, 0.8, 0.9), "Neptune": (0.3, 0.4, 0.9)})
    craft_colors: dict[str, tuple[float, float, float]] = field(default_factory=lambda: {"JWST": (1.0, 0.45, 0.75), "Roman": (0.95, 0.2, 0.2)})
    # the inertial group: Sun-centred J2000 ecliptic axes, composed onto the rotating scene through a per-sample orient
    heliocentric: bool = True
    # Horizons body ids to names and IAU 2015 nominal mean radii (metres) for the planets drawn at true size
    planet_names: dict[str, str] = field(default_factory=lambda: {"199": "Mercury", "299": "Venus", "499": "Mars", "599": "Jupiter", "699": "Saturn", "799": "Uranus", "899": "Neptune"})
    planet_radii_m: dict[str, float] = field(default_factory=lambda: {"Mercury": 2.4397e6, "Venus": 6.0518e6, "Mars": 3.3895e6, "Jupiter": 6.9911e7, "Saturn": 5.8232e7, "Uranus": 2.5362e7, "Neptune": 2.4622e7})
    # ecliptic reference grid: ring radii in au and the radial spoke step; a display aid the director toggles
    grid_ring_radii_au: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0)
    grid_radial_step_deg: float = 30.0
    grid_color: tuple[float, float, float] = (0.35, 0.4, 0.45)
    grid_ring_points: int = 240
    grid_path_width_base_m: float = 2.0e5
    grid_path_width_count: int = 12
    # paths seen only from afar (outer planets, outer grid rings) carry a short, coarse bank
    far_path_width_base_m: float = 1.0e8
    far_path_width_count: int = 6
    far_path_threshold_au: float = 2.5
    # renderer bounding-box limit (RTX warns at 2^40 m) and the fraction of it one chunk may span
    rtx_extent_limit_m: float = 1.0e12
    chunk_extent_fraction: float = 0.5
    grid_spoke_extent_au: float = 2.0
    # constructed target-constrained attitude (the same construction the validation scores): boresight at a fixed
    # J2000 target, +X rolled toward the Sun; the flight-stage sidecars declare the same convention
    target_ra_deg: float = 270.0
    target_dec_deg: float = 66.5607206
    roll_deg: float = 0.0
    obliquity_deg: float = 23.4392794444


def _material(stage: Usd.Stage, path: str, *, diffuse: tuple[float, float, float] = (0.0, 0.0, 0.0), emissive: tuple[float, float, float] = (0.0, 0.0, 0.0), roughness: float = 0.8) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _bind(prim: Usd.Prim, material: UsdShade.Material) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def _camera_only(prim: Usd.Prim) -> None:
    """A glyph or path is drawn for the camera alone: no shadow cast, no secondary ray sees it, so its emission never
    lights a body or a sunshield (paths were reflecting on the spacecraft, 2026-09-17)."""
    prim.CreateAttribute("primvars:invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool).Set(True)
    prim.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)


def _set_visibility_window(prim: Usd.Prim, first_code: int, last_code: int) -> None:
    """Hide a prim outside the codes its ephemeris covers; token samples hold, so two or three samples suffice."""
    vis = UsdGeom.Imageable(prim).CreateVisibilityAttr()
    if first_code > 0:
        vis.Set(UsdGeom.Tokens.invisible, Usd.TimeCode(0))
        vis.Set(UsdGeom.Tokens.invisible, Usd.TimeCode(first_code - 1))
    vis.Set(UsdGeom.Tokens.inherited, Usd.TimeCode(first_code))
    vis.Set(UsdGeom.Tokens.inherited, Usd.TimeCode(last_code))


def _rotating_quats(quats_ecl_wxyz: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Body-to-ecliptic attitudes re-expressed in the rotating frame: M_rot = axes^T M_ecl per sample."""
    out = np.empty_like(quats_ecl_wxyz)
    for i, q in enumerate(quats_ecl_wxyz):
        out[i] = flightstate.quat_wxyz_from_matrix(axes[i].T @ flightstate.matrix_from_quat_wxyz(q))
    return out


def _flight_stage_attitude(flight_stage: Path, craft: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """The flight stage's constrained attitude samples (ecliptic frame) with their TDB grid, plus the inertial dome orient."""
    stage = Usd.Stage.Open(str(flight_stage))
    world = stage.GetPrimAtPath("/World")
    first, last, n = float(world.GetAttribute("astro:jdTdbFirst").Get()), float(world.GetAttribute("astro:jdTdbLast").Get()), int(world.GetAttribute("astro:sampleCount").Get())
    grid = np.linspace(first, last, n) if n > 1 else np.array([first])
    orient = stage.GetPrimAtPath(f"/World/Spacecraft/{craft}/State").GetAttribute("xformOp:orient")
    quats = np.array([[*(lambda q: (q.GetReal(), *q.GetImaginary()))(orient.Get(Usd.TimeCode(i)))] for i in range(n)], dtype=np.float64)
    dome = stage.GetPrimAtPath("/World/Environment/StarDome").GetAttribute("xformOp:orient")
    dome_quat = None
    if dome and dome.Get() is not None:
        q = dome.Get()
        dome_quat = np.array([q.GetReal(), *q.GetImaginary()], dtype=np.float64)
    return grid, quats, dome_quat


def union_grid(crafts: dict[str, pd.DataFrame]) -> np.ndarray:
    """The TDB grid any craft covers; time code i of the true-scale stage is grid[i], and a craft is visible only over its own rows."""
    grids = [set(np.round(frame["jd_tdb"].to_numpy(), 8)) for frame in crafts.values()]
    every = sorted(set.union(*grids))
    if not every:
        raise ValueError("the crafts carry no ephemeris epochs")
    return np.array(every, dtype=np.float64)


def _earth_sun_on_grid(crafts: dict[str, pd.DataFrame], grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Earth-from-Sun position and velocity on every grid epoch, taken from whichever craft table carries that epoch."""
    frames = [frame[["jd_tdb"] + [f"earth_sun_{a}_m" for a in "xyz"] + [f"earth_sun_v{a}_m_s" for a in "xyz"]] for frame in crafts.values()]
    table = pd.concat(frames, ignore_index=True)
    table["jd_key"] = np.round(table["jd_tdb"].to_numpy(), 8)
    table = table.drop_duplicates("jd_key").set_index("jd_key").reindex(np.round(grid, 8))
    if table.isna().any().any():
        raise ValueError("no craft table carries the Earth state for every grid epoch")
    return table[[f"earth_sun_{a}_m" for a in "xyz"]].to_numpy(dtype=np.float64), table[[f"earth_sun_v{a}_m_s" for a in "xyz"]].to_numpy(dtype=np.float64)


def _grid_codes(grid: np.ndarray, jd: np.ndarray) -> np.ndarray:
    """Time codes of the given epochs on the grid; every epoch must lie on it."""
    codes = np.searchsorted(grid, jd)
    codes = np.clip(codes, 0, len(grid) - 1)
    if not np.allclose(grid[codes], jd, atol=1e-6):
        raise ValueError("an ephemeris epoch is off the stage grid")
    return codes


def _visibility_window(prim: Usd.Prim, first_code: int, last_code: int, n: int) -> None:
    """Hide a prim outside [first_code, last_code]; token samples hold, so a few samples suffice."""
    vis = UsdGeom.Imageable(prim).CreateVisibilityAttr()
    if first_code > 0:
        vis.Set(UsdGeom.Tokens.invisible, Usd.TimeCode(0))
        vis.Set(UsdGeom.Tokens.invisible, Usd.TimeCode(first_code - 1))
    vis.Set(UsdGeom.Tokens.inherited, Usd.TimeCode(first_code))
    vis.Set(UsdGeom.Tokens.inherited, Usd.TimeCode(last_code))
    if last_code < n - 1:
        vis.Set(UsdGeom.Tokens.invisible, Usd.TimeCode(last_code + 1))
        vis.Set(UsdGeom.Tokens.invisible, Usd.TimeCode(n - 1))


def build_truescale_stage(path: Path, crafts: dict[str, pd.DataFrame], moon_earth: pd.DataFrame | None, constants: demotelemetry.Constants, spec: TrueScaleSpec, *, flight_stages: dict[str, Path], environment_layer: Path, sidecars: dict[str, dict], title: str, planets: pd.DataFrame | None = None) -> dict:
    """Author the true-scale scene on the crafts' union TDB grid: rotating Sun-Earth frame, Earth at the origin, +x anti-sun (toward L2), +z along the Earth orbit normal, every position and radius physical, plus an inertial Sun-centred group carrying the heliocentric year orbits, the planets and the ecliptic grid."""
    grid = union_grid(crafts)
    n = len(grid)
    earth_sun, earth_sun_vel = _earth_sun_on_grid(crafts, grid)
    axes = flightstate.rotating_frame_axes(earth_sun, earth_sun_vel)

    def to_rot(vectors: np.ndarray, frame_axes: np.ndarray = axes) -> np.ndarray:
        return np.einsum("nij,ni->nj", frame_axes, vectors)

    stage = flightstate.open_clean_stage(path, up_axis="Z", meters_per_unit=1.0)
    stage.GetRootLayer().subLayerPaths = [str(environment_layer)]
    stage.SetTimeCodesPerSecond(float(spec.timecodes_per_second))
    stage.SetFramesPerSecond(float(spec.timecodes_per_second))
    stage.SetStartTimeCode(0.0)
    stage.SetEndTimeCode(float(n - 1))
    world_xf = UsdGeom.Xform.Define(stage, "/World")
    world = world_xf.GetPrim()
    stage.SetDefaultPrim(world)
    r_earth = np.linalg.norm(earth_sun, axis=1)
    d_l2 = demotelemetry.l2_distance_m(r_earth, constants)
    step_days = float(grid[1] - grid[0]) if n > 1 else 0.25
    world.CreateAttribute("astro:frame", Sdf.ValueTypeNames.String).Set("rotating sun-earth frame centred on Earth: +x anti-sun along the Sun-Earth line (toward L2), +z along the Earth orbit normal; metres; every radius and position physical; /World/Heliocentric is the inertial J2000 ecliptic group centred on the Sun")
    world.CreateAttribute("astro:timeScale", Sdf.ValueTypeNames.String).Set("TDB; time code i maps to astro:jdTdb[i] on the union grid")
    world.CreateAttribute("astro:jdTdbFirst", Sdf.ValueTypeNames.Double).Set(float(grid[0]))
    world.CreateAttribute("astro:jdTdbLast", Sdf.ValueTypeNames.Double).Set(float(grid[-1]))
    world.CreateAttribute("astro:sampleCount", Sdf.ValueTypeNames.Int).Set(int(n))
    world.CreateAttribute("astro:secondsPerTimeCode", Sdf.ValueTypeNames.Double).Set(float(step_days * SECONDS_PER_DAY) if n > 1 else 0.0)
    world.CreateAttribute("demo:sceneKind", Sdf.ValueTypeNames.String).Set("truescale")
    world.CreateAttribute("demo:title", Sdf.ValueTypeNames.String).Set(title)
    world.CreateAttribute("demo:crafts", Sdf.ValueTypeNames.String).Set(",".join(crafts))
    world.CreateAttribute("demo:l2DistanceMeanM", Sdf.ValueTypeNames.Double).Set(float(np.mean(d_l2)))
    world.CreateAttribute("demo:auM", Sdf.ValueTypeNames.Double).Set(float(constants.au_m))
    world.CreateAttribute("demo:heliocentric", Sdf.ValueTypeNames.Bool).Set(bool(spec.heliocentric))
    world.CreateAttribute("demo:scaleNote", Sdf.ValueTypeNames.String).Set("nothing is enlarged; sub-pixel bodies carry constant-pixel markers under /World/Markers and /World/Heliocentric/Markers that the director sizes per frame and hides once the true body resolves")
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(0.0)
    physics.GetPrim().CreateAttribute("physics:rationale", Sdf.ValueTypeNames.String).Set("free-fall frame for the live maneuver branch; solar and terrestrial gravity are shared by every co-moving body")

    # the calibrated sun: local +Z points at the sun, so in this frame it points along -x; intensity follows 1/r^2
    sun_rot = to_rot(-earth_sun)
    sun_light = UsdLux.DistantLight(stage.OverridePrim("/World/Environment/Sun"))
    sun_xf = UsdGeom.Xformable(sun_light.GetPrim())
    sun_xf.ClearXformOpOrder()
    sun_orient = sun_xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    sun_intensity = sun_light.CreateIntensityAttr()
    sun_angle = sun_light.CreateAngleAttr()
    for i in range(n):
        direction = sun_rot[i] / np.linalg.norm(sun_rot[i])
        rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*[float(v) for v in direction]))
        sun_orient.Set(Gf.Quatd(rotation.GetQuat()), Usd.TimeCode(i))
        sun_intensity.Set(float(spec.sun_base_intensity_lux * (constants.au_m / r_earth[i]) ** 2), Usd.TimeCode(i))
        sun_angle.Set(float(np.degrees(2.0 * np.arcsin(spec.sun_radius_m / r_earth[i]))), Usd.TimeCode(i))
    sun_light.GetPrim().CreateAttribute("astro:orientationSource", Sdf.ValueTypeNames.String).Set("Earth-to-sun unit vector from the Horizons Earth state, rotated into the rotating frame per sample; angle = 2 asin(R_sun / r) per sample")

    # the inertial star dome turns once per year in this frame
    dome_prim = stage.GetPrimAtPath("/World/Environment/StarDome")
    _grid_att, _quats_att, dome_quat = _flight_stage_attitude(flight_stages[next(iter(crafts))], next(iter(crafts)))
    if dome_prim and dome_quat is not None:
        dome_xf = UsdGeom.Xformable(stage.OverridePrim("/World/Environment/StarDome"))
        dome_xf.ClearXformOpOrder()
        dome_orient = dome_xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        m_dome = flightstate.matrix_from_quat_wxyz(dome_quat)
        for i in range(n):
            q = flightstate.quat_wxyz_from_matrix(axes[i].T @ m_dome)
            dome_orient.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(*[float(v) for v in q[1:]])), Usd.TimeCode(i))
        dome_prim.CreateAttribute("astro:orientation", Sdf.ValueTypeNames.String).Set("equatorial J2000 star map, inertially fixed, expressed in the rotating frame per sample")

    looks = "/World/Looks"
    UsdGeom.Scope.Define(stage, looks)
    colors = dict(spec.path_colors)
    sun_mat = _material(stage, f"{looks}/Sun", emissive=spec.sun_emissive)
    earth_mat = _material(stage, f"{looks}/Earth", diffuse=spec.earth_color, roughness=0.55)
    moon_mat = _material(stage, f"{looks}/Moon", diffuse=spec.moon_color, roughness=0.95)

    bodies = "/World/Bodies"
    UsdGeom.Xform.Define(stage, bodies)
    sun = _sphere(stage, f"{bodies}/Sun", spec.sun_radius_m, (1.0, 0.95, 0.85))
    _bind(sun.GetPrim(), sun_mat)
    sun_t = _translate_op(sun.GetPrim())
    for i in range(n):
        sun_t.Set(Gf.Vec3d(*[float(v) for v in sun_rot[i]]), Usd.TimeCode(i))
    sun.GetPrim().CreateAttribute("astro:radiusM", Sdf.ValueTypeNames.Double).Set(spec.sun_radius_m)
    earth = _sphere(stage, f"{bodies}/Earth", spec.earth_radius_m, spec.earth_color)
    _bind(earth.GetPrim(), earth_mat)
    earth.GetPrim().CreateAttribute("astro:radiusM", Sdf.ValueTypeNames.Double).Set(spec.earth_radius_m)
    moon_rot = None
    if moon_earth is not None:
        joined = demotelemetry.align_on_grid(pd.DataFrame({"jd_tdb": grid}), moon_earth)
        moon_e = joined[[f"moon_earth_{axis}_m" for axis in ("x", "y", "z")]].to_numpy()
        if not np.isnan(moon_e).any():
            moon_rot = to_rot(moon_e)
            moon = _sphere(stage, f"{bodies}/Moon", spec.moon_radius_m, spec.moon_color)
            _bind(moon.GetPrim(), moon_mat)
            moon_t = _translate_op(moon.GetPrim())
            for i in range(n):
                moon_t.Set(Gf.Vec3d(*[float(v) for v in moon_rot[i]]), Usd.TimeCode(i))
            moon.GetPrim().CreateAttribute("astro:radiusM", Sdf.ValueTypeNames.Double).Set(spec.moon_radius_m)

    paths_root, markers_root, craft_root = "/World/Paths", "/World/Markers", "/World/Spacecraft"
    UsdGeom.Xform.Define(stage, paths_root)
    UsdGeom.Xform.Define(stage, markers_root)
    UsdGeom.Xform.Define(stage, craft_root)

    def trail(root: str, name: str, points: np.ndarray, color: tuple[float, float, float], *, base_m: float | None = None, factor: float | None = None, count: int | None = None, owner: str = "", frame_note: str = "rotating frame") -> list[UsdGeom.BasisCurves]:
        """A bank of identical paths at log-spaced widths under one parent; the director shows exactly one. A path whose extent exceeds the renderer's limit is cut into chunks, each under a double-precision pivot at its centroid."""
        base = spec.path_width_base_m if base_m is None else base_m
        fac = spec.path_width_factor if factor is None else factor
        cnt = spec.path_width_count if count is None else count
        parent = UsdGeom.Xform.Define(stage, f"{root}/{name}").GetPrim()
        parent.CreateAttribute("demo:screenWidthPx", Sdf.ValueTypeNames.Double).Set(1.5)
        parent.CreateAttribute("demo:widthBaseM", Sdf.ValueTypeNames.Double).Set(float(base))
        parent.CreateAttribute("demo:widthFactor", Sdf.ValueTypeNames.Double).Set(float(fac))
        parent.CreateAttribute("demo:widthCount", Sdf.ValueTypeNames.Int).Set(int(cnt))
        parent.CreateAttribute("demo:owner", Sdf.ValueTypeNames.String).Set(owner)
        material = _material(stage, f"{looks}/Trail{name}", emissive=tuple(c * spec.trail_emissive_scale for c in color))
        points = np.asarray(points, dtype=np.float64)
        lo_all, hi_all = points.min(axis=0), points.max(axis=0)
        diagonal = float(np.linalg.norm(hi_all - lo_all))
        # RTX warns above 2^40 m of bounding-box extent and segfaulted with many such instances (direct session,
        # 2026-09-17); chunks keep every prim well inside, and the pivot keeps float32 points small
        target = spec.rtx_extent_limit_m * spec.chunk_extent_fraction
        chunks = 1
        if diagonal > target:
            # grow the chunk count until every chunk's own bounding box (with its overlap samples) fits the target
            chunks = max(1, int(math.ceil(diagonal / target)))
            while chunks < max(len(points) // 2, 1):
                edges = np.linspace(0, len(points), chunks + 1).astype(int)
                spans = [points[max(edges[j] - 1, 0) : min(edges[j + 1] + 1, len(points))] for j in range(chunks)]
                if all(len(seg) < 2 or float(np.linalg.norm(seg.max(axis=0) - seg.min(axis=0))) <= target for seg in spans):
                    break
                chunks += 1
        parent.CreateAttribute("demo:chunks", Sdf.ValueTypeNames.Int).Set(int(chunks))
        parent.CreateAttribute("demo:note", Sdf.ValueTypeNames.String).Set(f"physical path in the {frame_note}; copies w00.. differ only in width, the director shows the one nearest a constant screen width, chosen from the eye's distance to the nearest path point; chunked under double pivots when the extent exceeds the renderer limit")
        bounds = np.linspace(0, len(points), chunks + 1).astype(int)
        curves = []
        for j in range(chunks):
            # two samples of overlap keep the pinned Catmull-Rom continuous across the cut
            a, b = max(bounds[j] - (1 if j > 0 else 0), 0), min(bounds[j + 1] + (1 if j < chunks - 1 else 0), len(points))
            segment = points[a:b]
            if len(segment) < 2:
                continue
            if chunks > 1:
                pivot = segment.mean(axis=0)
                holder = UsdGeom.Xform.Define(stage, f"{root}/{name}/c{j:02d}")
                holder.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*[float(v) for v in pivot]))
                holder.GetPrim().CreateAttribute("demo:chunk", Sdf.ValueTypeNames.Int).Set(int(j))
                bank_root = f"{root}/{name}/c{j:02d}"
                local = segment - pivot
            else:
                bank_root = f"{root}/{name}"
                local = segment
            pts = [Gf.Vec3f(*[float(v) for v in q]) for q in local]
            lo, hi = local.min(axis=0), local.max(axis=0)
            for k in range(cnt):
                curve = UsdGeom.BasisCurves.Define(stage, f"{bank_root}/w{k:02d}")
                # RTX draws only the vertices of linear curves; a pinned cubic Catmull-Rom passes through every sample as a line
                curve.CreateTypeAttr(UsdGeom.Tokens.cubic)
                curve.CreateBasisAttr(UsdGeom.Tokens.catmullRom)
                curve.CreateWrapAttr(UsdGeom.Tokens.pinned)
                curve.CreatePointsAttr(pts)
                curve.CreateCurveVertexCountsAttr([int(len(local))])
                # RTX honours per-vertex widths and ignores constant ones (verified on the seat 2026-09-16)
                curve.CreateWidthsAttr([float(base * fac**k)] * len(pts))
                curve.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
                curve.CreateDisplayColorAttr([Gf.Vec3f(*color)])
                curve.CreateExtentAttr([Gf.Vec3f(*[float(v) for v in lo]), Gf.Vec3f(*[float(v) for v in hi])])
                _bind(curve.GetPrim(), material)
                _camera_only(curve.GetPrim())
                if k != 0:
                    curve.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                curves.append(curve)
        return curves

    def marker(root: str, name: str, color: tuple[float, float, float], body_radius_m: float, target: str, px: float, *, body: bool = False) -> UsdGeom.Sphere:
        sphere = _sphere(stage, f"{root}/{name}", spec.initial_marker_radius_m, color)
        scale = spec.body_marker_emissive_scale if body else spec.marker_emissive_scale
        _bind(sphere.GetPrim(), _material(stage, f"{looks}/Marker{name}", emissive=tuple(c * scale for c in color)))
        prim = sphere.GetPrim()
        _camera_only(prim)
        prim.CreateAttribute("demo:markerFor", Sdf.ValueTypeNames.String).Set(target)
        prim.CreateAttribute("demo:bodyRadiusM", Sdf.ValueTypeNames.Double).Set(float(body_radius_m))
        prim.CreateAttribute("demo:screenRadiusPx", Sdf.ValueTypeNames.Double).Set(float(px))
        prim.CreateAttribute("demo:hideAboveBodyPx", Sdf.ValueTypeNames.Double).Set(4.0)
        return sphere

    # the Sun is a speck from the outer system, so it carries a marker like every other body
    sun_marker = marker(markers_root, "Sun", colors["Sun"], spec.sun_radius_m, f"{bodies}/Sun", 3.0, body=True)
    op = _translate_op(sun_marker.GetPrim())
    for i in range(n):
        op.Set(Gf.Vec3d(*[float(v) for v in sun_rot[i]]), Usd.TimeCode(i))
    marker(markers_root, "Earth", (0.35, 0.6, 1.0), spec.earth_radius_m, f"{bodies}/Earth", 3.0, body=True)
    if moon_rot is not None:
        moon_marker = marker(markers_root, "Moon", (0.75, 0.75, 0.7), spec.moon_radius_m, f"{bodies}/Moon", 2.0, body=True)
        op = _translate_op(moon_marker.GetPrim())
        for i in range(n):
            op.Set(Gf.Vec3d(*[float(v) for v in moon_rot[i]]), Usd.TimeCode(i))
        # the Moon's orbit precesses in this frame, so a year of it is a band of twelve interleaved loops; the path
        # shown is the single lunation centred on the current epoch, as time-sampled points, so the Moon is always on it
        half = max(int(round(0.5 * spec.moon_path_window_days / step_days)), 2)
        moon_bank = trail(paths_root, "MoonPath", moon_rot[: 2 * half + 1] if n >= 2 * half + 1 else moon_rot, colors["Moon"], base_m=spec.moon_path_width_base_m, factor=spec.moon_path_width_factor, count=spec.moon_path_width_count, owner="Moon")
        stride = 2  # every second sample keeps the window at ~60 points per copy
        # constant topology: the window is clamped at the coverage ends by repeating the end sample, so the vertex
        # count never changes with time and only the points animate (RTX curve re-sync stays cheap and safe)
        idx_all = np.arange(-half, half + 1, stride)
        count = int(len(idx_all))
        for k, moon_path in enumerate(moon_bank):
            moon_path.GetCurveVertexCountsAttr().Set([count])
            moon_path.GetWidthsAttr().Set([float(spec.moon_path_width_base_m * spec.moon_path_width_factor**k)] * count)
        for i in range(n):
            idx = np.clip(i + idx_all, 0, n - 1)
            window = [Gf.Vec3f(*[float(v) for v in p]) for p in moon_rot[idx]]
            for moon_path in moon_bank:
                moon_path.GetPointsAttr().Set(window, Usd.TimeCode(i))
        stage.GetPrimAtPath(f"{paths_root}/MoonPath").CreateAttribute("demo:windowDays", Sdf.ValueTypeNames.Double).Set(float(spec.moon_path_window_days))
    l2 = marker(markers_root, "L2", (0.85, 0.85, 0.85), 1.0, "", 1.5, body=True)
    l2_t = _translate_op(l2.GetPrim())
    for i in range(n):
        l2_t.Set(Gf.Vec3d(float(d_l2[i]), 0.0, 0.0), Usd.TimeCode(i))
    l2.GetPrim().CreateAttribute("demo:note", Sdf.ValueTypeNames.String).Set("small-mass L2 marker at d = r (mu/3)^(1/3) from Earth along +x; approximate")

    # constructed attitude: boresight on the fixed J2000 target, +X rolled toward the Sun, per row of each craft
    target_ecl = flightstate.equatorial_to_ecliptic_matrix(spec.obliquity_deg) @ flightstate.radec_unit(spec.target_ra_deg, spec.target_dec_deg)
    summary: dict[str, dict] = {}
    for name, frame in crafts.items():
        color = colors.get(name, spec.craft_colors.get(name, (0.9, 0.9, 0.9)))
        rows = frame.sort_values("jd_tdb").reset_index(drop=True)
        codes = _grid_codes(grid, np.round(rows["jd_tdb"].to_numpy(), 8))
        rows_axes = axes[codes]
        rows_rot = to_rot(flightstate.positions(rows, "sc_earth"), rows_axes)
        trail(paths_root, f"{name}Path", rows_rot, color, owner=name)
        sun_dirs = -flightstate.positions(rows, "sc_sun") / np.linalg.norm(flightstate.positions(rows, "sc_sun"), axis=1)[:, None]
        q_ecl, _elong = flightstate.attitude_series(sun_dirs, target_ecl, np.radians(spec.roll_deg))
        q_rot = _rotating_quats(q_ecl, rows_axes)
        craft_xf = UsdGeom.Xform.Define(stage, f"{craft_root}/{name}")
        craft_t = craft_xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        state = UsdGeom.Xform.Define(stage, f"{craft_root}/{name}/State")
        state_orient = state.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        for i, code in enumerate(codes):
            craft_t.Set(Gf.Vec3d(*[float(v) for v in rows_rot[i]]), Usd.TimeCode(int(code)))
            state_orient.Set(Gf.Quatd(float(q_rot[i][0]), Gf.Vec3d(*[float(v) for v in q_rot[i][1:]])), Usd.TimeCode(int(code)))
        state.GetPrim().CreateAttribute("astro:stateConvention", Sdf.ValueTypeNames.String).Set("orient maps adapter body axes (+Z boresight, +X sunward transverse) into the rotating frame; the parent translate is the physical Earth-centred position; attitude constructed from the fixed J2000 target and the per-epoch Sun direction")
        state.GetPrim().CreateAttribute("astro:attitudeKind", Sdf.ValueTypeNames.String).Set("constructed target-constrained frame")
        alignment = stage.DefinePrim(f"{craft_root}/{name}/State/GeometryAlignment", "Xform")
        alignment.GetReferences().AddReference(str(flight_stages[name]), Sdf.Path(f"/World/Spacecraft/{name}/State/GeometryAlignment"))
        sidecar = sidecars.get(name, {})
        bound = sidecar.get("body_bound_m")
        body_radius = 0.5 * float(np.linalg.norm(np.asarray(bound[1]) - np.asarray(bound[0]))) if bound else 15.0
        craft_marker = marker(markers_root, name, color, body_radius, f"{craft_root}/{name}", 4.0)
        op = _translate_op(craft_marker.GetPrim())
        for i, code in enumerate(codes):
            op.Set(Gf.Vec3d(*[float(v) for v in rows_rot[i]]), Usd.TimeCode(int(code)))
        first_code, last_code = int(codes[0]), int(codes[-1])
        if first_code > 0 or last_code < n - 1:
            _visibility_window(craft_xf.GetPrim(), first_code, last_code, n)
            _visibility_window(craft_marker.GetPrim(), first_code, last_code, n)
        # the director sizes markers through the session layer, which would override the authored window, so it reads these
        craft_marker.GetPrim().CreateAttribute("demo:firstCode", Sdf.ValueTypeNames.Int).Set(first_code)
        craft_marker.GetPrim().CreateAttribute("demo:lastCode", Sdf.ValueTypeNames.Int).Set(last_code)
        craft_xf.GetPrim().CreateAttribute("demo:bodyRadiusM", Sdf.ValueTypeNames.Double).Set(float(body_radius))
        craft_xf.GetPrim().CreateAttribute("demo:firstCode", Sdf.ValueTypeNames.Int).Set(first_code)
        craft_xf.GetPrim().CreateAttribute("demo:lastCode", Sdf.ValueTypeNames.Int).Set(last_code)
        summary[name] = {"samples": int(len(rows)), "first_code": first_code, "last_code": last_code, "body_radius_m": body_radius, "l2_offset_first_km": float(np.linalg.norm(rows_rot[0] - np.array([d_l2[first_code], 0.0, 0.0])) / 1e3), "earth_distance_first_km": float(np.linalg.norm(rows_rot[0]) / 1e3)}

    helio_summary = {}
    if spec.heliocentric:
        helio_summary = _author_heliocentric(stage, grid, axes, sun_rot, earth_sun, crafts, planets, spec, constants, trail, marker, looks)

    stage.GetRootLayer().Save()
    return {"path": str(path), "samples": int(n), "jd_first": float(grid[0]), "jd_last": float(grid[-1]), "l2_distance_mean_km": float(np.mean(d_l2) / 1e3), "moon": moon_rot is not None, "crafts": summary, "heliocentric": helio_summary}


def _author_heliocentric(stage: Usd.Stage, grid: np.ndarray, axes: np.ndarray, sun_rot: np.ndarray, earth_sun: np.ndarray, crafts: dict[str, pd.DataFrame], planets: pd.DataFrame | None, spec: TrueScaleSpec, constants: demotelemetry.Constants, trail, marker, looks: str) -> dict:
    """The inertial group: an Xform at the Sun whose per-sample orient is the rotating frame's inverse, so J2000 ecliptic coordinates inside it compose exactly onto the rotating scene."""
    n = len(grid)
    root = "/World/Heliocentric"
    group = UsdGeom.Xform.Define(stage, root)
    group_prim = group.GetPrim()
    group_t = group.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    group_o = group.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    for i in range(n):
        group_t.Set(Gf.Vec3d(*[float(v) for v in sun_rot[i]]), Usd.TimeCode(i))
        q = flightstate.quat_wxyz_from_matrix(axes[i].T)
        group_o.Set(Gf.Quatd(float(q[0]), Gf.Vec3d(*[float(v) for v in q[1:]])), Usd.TimeCode(i))
    group_prim.CreateAttribute("astro:frame", Sdf.ValueTypeNames.String).Set("Sun-centred J2000 ecliptic axes; translate = the Sun in the rotating frame, orient = the rotating frame's inverse per sample, so a heliocentric point here composes onto its rotating-frame position exactly")
    group_prim.CreateAttribute("demo:note", Sdf.ValueTypeNames.String).Set("heliocentric year orbits, planets at true size, and the ecliptic reference grid; positions are Horizons states, nothing is enlarged")
    paths_root, markers_root, bodies_root, grid_root = f"{root}/Paths", f"{root}/Markers", f"{root}/Bodies", f"{root}/Grid"
    for scope in (paths_root, markers_root, bodies_root, grid_root):
        UsdGeom.Xform.Define(stage, scope)
    colors = dict(spec.path_colors)
    bank = {"base_m": spec.helio_path_width_base_m, "factor": spec.helio_path_width_factor, "count": spec.helio_path_width_count}
    # Earth's heliocentric orbit over the whole grid, and each craft's heliocentric track over its own rows
    trail(paths_root, "EarthOrbit", earth_sun, colors["Earth"], owner="Earth", frame_note="Sun-centred J2000 ecliptic frame", **bank)
    summary = {"earth_orbit_points": int(n), "crafts": {}, "planets": {}}
    for name, frame in crafts.items():
        rows = frame.sort_values("jd_tdb").reset_index(drop=True)
        trail(paths_root, f"{name}Orbit", flightstate.positions(rows, "sc_sun"), colors.get(name, (0.9, 0.9, 0.9)), owner=name, frame_note="Sun-centred J2000 ecliptic frame", **bank)
        summary["crafts"][name] = int(len(rows))
    # the renderer's envelope: RTX warns once world coordinates pass 2^40 m and segfaulted with many such instances
    # (2026-09-17), and the world origin rides on the Earth-side focus, so a body may sit at most this far from the Sun
    au = float(constants.au_m)
    helio_max_au = spec.rtx_extent_limit_m / au - 1.0
    summary["helio_max_au"] = helio_max_au
    summary["excluded"] = {}
    # planets: Horizons heliocentric states on the grid, spheres at IAU nominal radii, constant-pixel markers, year paths
    if planets is not None and len(planets):
        for body_id, body_name in spec.planet_names.items():
            table = planets[planets["body"].astype(str) == body_id].sort_values("jd_tdb")
            # only the epochs this stage's grid carries (the Roman-only stage spans 43 days of the planet tables)
            table = table[np.isin(np.round(table["jd_tdb"].to_numpy(), 8), np.round(grid, 8))]
            if table.empty:
                continue
            codes = _grid_codes(grid, np.round(table["jd_tdb"].to_numpy(), 8))
            pos = table[["x_m", "y_m", "z_m"]].to_numpy(dtype=np.float64)
            farthest_au = float(np.linalg.norm(pos, axis=1).max()) / au
            if farthest_au > helio_max_au:
                summary["excluded"][body_name] = {"farthest_au": farthest_au, "limit_au": helio_max_au, "reason": "beyond the renderer's 2^40 m envelope at true scale"}
                continue
            color = colors.get(body_name, (0.7, 0.7, 0.7))
            radius = float(spec.planet_radii_m[body_name])
            sphere = _sphere(stage, f"{bodies_root}/{body_name}", radius, color)
            _bind(sphere.GetPrim(), _material(stage, f"{looks}/{body_name}", diffuse=color, roughness=0.8))
            sphere.GetPrim().CreateAttribute("astro:radiusM", Sdf.ValueTypeNames.Double).Set(radius)
            sphere.GetPrim().CreateAttribute("astro:horizonsId", Sdf.ValueTypeNames.String).Set(body_id)
            op = _translate_op(sphere.GetPrim())
            glyph = marker(markers_root, body_name, color, radius, f"{bodies_root}/{body_name}", 2.0, body=True)
            op_m = _translate_op(glyph.GetPrim())
            for i, code in enumerate(codes):
                op.Set(Gf.Vec3d(*[float(v) for v in pos[i]]), Usd.TimeCode(int(code)))
                op_m.Set(Gf.Vec3d(*[float(v) for v in pos[i]]), Usd.TimeCode(int(code)))
            if int(codes[0]) > 0 or int(codes[-1]) < n - 1:
                _visibility_window(sphere.GetPrim(), int(codes[0]), int(codes[-1]), n)
                _visibility_window(glyph.GetPrim(), int(codes[0]), int(codes[-1]), n)
            glyph.GetPrim().CreateAttribute("demo:firstCode", Sdf.ValueTypeNames.Int).Set(int(codes[0]))
            glyph.GetPrim().CreateAttribute("demo:lastCode", Sdf.ValueTypeNames.Int).Set(int(codes[-1]))
            far = float(np.linalg.norm(pos, axis=1).max()) > spec.far_path_threshold_au * float(constants.au_m)
            planet_bank = {"base_m": spec.far_path_width_base_m, "factor": spec.helio_path_width_factor, "count": spec.far_path_width_count} if far else bank
            trail(paths_root, f"{body_name}Orbit", pos, color, owner=body_name, frame_note="Sun-centred J2000 ecliptic frame", **planet_bank)
            summary["planets"][body_name] = {"points": int(len(pos)), "first_code": int(codes[0]), "last_code": int(codes[-1]), "far_bank": far}
    # ecliptic reference grid: one prim per ring and per spoke (RTX draws a BasisCurves prim with several curves as
    # nothing, measured 2026-09-17 on the direct session), each a width bank, hidden until the director asks for it
    theta = np.linspace(0.0, 2.0 * np.pi, spec.grid_ring_points, endpoint=True)
    grid_bank = {"base_m": spec.grid_path_width_base_m, "factor": spec.helio_path_width_factor, "count": spec.grid_path_width_count}
    far_bank = {"base_m": spec.far_path_width_base_m, "factor": spec.helio_path_width_factor, "count": spec.far_path_width_count}
    r_max = min(spec.grid_spoke_extent_au, helio_max_au) * au
    spoke_count = 0
    for index, radius_au in enumerate(spec.grid_ring_radii_au):
        if radius_au > helio_max_au:
            summary["excluded"][f"Ring{index:02d}"] = {"radius_au": radius_au, "limit_au": helio_max_au, "reason": "beyond the renderer's 2^40 m envelope at true scale"}
            continue
        ring = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta))) * radius_au * au
        curves = trail(grid_root, f"Ring{index:02d}", ring, spec.grid_color, owner="Grid", frame_note="Sun-centred J2000 ecliptic plane", **(far_bank if radius_au > spec.far_path_threshold_au else grid_bank))
        for curve in curves:
            curve.GetPrim().CreateAttribute("demo:radiusAu", Sdf.ValueTypeNames.Double).Set(float(radius_au))
    for angle in np.arange(0.0, 360.0, spec.grid_radial_step_deg):
        a = np.radians(angle)
        # a spoke is straight, so it is sampled sparsely; the pinned cubic still passes through every sample
        spoke = np.linspace(0.0, 1.0, 8)[:, None] * np.array([[np.cos(a) * r_max, np.sin(a) * r_max, 0.0]])
        trail(grid_root, f"Spoke{spoke_count:02d}", spoke, spec.grid_color, owner="Grid", frame_note="Sun-centred J2000 ecliptic plane", **grid_bank)
        spoke_count += 1
    spoke_counts = list(range(spoke_count))
    grid_prim = stage.GetPrimAtPath(grid_root)
    # the root stays visible in the file: Hydra never populates the subtree of an ancestor authored invisible, so a
    # later session-layer MakeVisible drew nothing (measured 2026-09-17); the director hides the copies instead
    grid_prim.CreateAttribute("demo:hiddenByDefault", Sdf.ValueTypeNames.Bool).Set(True)
    for child in grid_prim.GetChildren():
        for bank in ([child] if child.GetChild("w00") else child.GetChildren()):
            first = bank.GetChild("w00")
            if first:
                UsdGeom.Imageable(first).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    grid_prim.CreateAttribute("demo:ringRadiiAu", Sdf.ValueTypeNames.DoubleArray).Set([float(r) for r in spec.grid_ring_radii_au])
    grid_prim.CreateAttribute("demo:radialStepDeg", Sdf.ValueTypeNames.Double).Set(float(spec.grid_radial_step_deg))
    grid_prim.CreateAttribute("demo:note", Sdf.ValueTypeNames.String).Set("ecliptic reference grid; a display aid toggled by the director's grid button, never a physical object")
    summary["grid"] = {"rings": len(spec.grid_ring_radii_au), "spokes": len(spoke_counts)}
    return summary
