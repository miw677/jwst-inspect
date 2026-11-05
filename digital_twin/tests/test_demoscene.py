"""Overview stage authoring and close-view preset geometry: markers reproduce the scaled source states on the shared grid, trails carry every sample, cameras frame their groups, and presets keep the sphere fit and the sunward construction."""

from pathlib import Path

import numpy as np
import pandas as pd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from dtlib import demoscene, demotelemetry, flightstate

C = demotelemetry.Constants()


def synthetic_craft(jd0: float, samples: int, offset_m: np.ndarray, phase: float = 0.0) -> pd.DataFrame:
    omega = np.sqrt(C.gm_sun / C.au_m**3)
    t = np.arange(samples) * 21600.0
    earth = np.column_stack((C.au_m * np.cos(omega * t + phase), C.au_m * np.sin(omega * t + phase), np.zeros_like(t)))
    v_earth = np.column_stack((-C.au_m * omega * np.sin(omega * t + phase), C.au_m * omega * np.cos(omega * t + phase), np.zeros_like(t)))
    sc = earth + offset_m
    frame = pd.DataFrame({"jd_tdb": jd0 + t / 86400.0, "datetime_tdb": pd.to_datetime("2026-08-31") + pd.to_timedelta(t, unit="s")})
    for prefix, p, v in (("sc_sun", sc, v_earth), ("earth_sun", earth, v_earth), ("sc_earth", sc - earth, np.zeros_like(v_earth))):
        for i, axis in enumerate("xyz"):
            frame[f"{prefix}_{axis}_m"] = p[:, i]
            frame[f"{prefix}_v{axis}_m_s"] = v[:, i]
    return frame


def test_overview_stage_markers_reproduce_scaled_states(tmp_path: Path):
    jwst = synthetic_craft(2461283.5, 12, np.array([1.5e9, 2.0e8, 1.0e8]))
    roman = synthetic_craft(2461283.5 + 1.0, 6, np.array([6.0e8, -1.0e8, 5.0e7]))
    spec = demoscene.OverviewSpec()
    out = tmp_path / "overview.usda"
    result = demoscene.build_overview_stage(out, {"JWST": jwst, "Roman": roman}, None, C, spec, title="test dual")
    # the shared grid is Roman's six epochs, which start one day into JWST's twelve
    assert result["samples"] == 6
    stage = Usd.Stage.Open(str(out))
    world = stage.GetPrimAtPath("/World")
    assert world.GetAttribute("astro:sampleCount").Get() == 6
    assert np.isclose(world.GetAttribute("astro:jdTdbFirst").Get(), 2461284.5)
    assert np.isclose(world.GetAttribute("astro:secondsPerTimeCode").Get(), 21600.0)
    k = spec.display_metres_per_metre
    marker = stage.GetPrimAtPath("/World/Overview/Heliocentric/JWSTMarker")
    op = UsdGeom.Xformable(marker).GetOrderedXformOps()[0]
    for code in range(6):
        shown = np.asarray(op.Get(Usd.TimeCode(code)))
        expected = jwst[["sc_sun_x_m", "sc_sun_y_m", "sc_sun_z_m"]].to_numpy()[4 + code] * k
        # a display metre is 1000 km, so 1 km of physical error is 1e-3 display metres
        assert np.allclose(shown, expected, atol=1e-3)
    trail = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Overview/Heliocentric/JWSTTrail"))
    assert trail.GetPrim().GetAttribute("demo:sourcePoints").Get() == 12
    assert len(trail.GetPointsAttr().Get()) == 12 * 4
    assert len(trail.GetFaceVertexCountsAttr().Get()) == 11 * 4
    # the tube's ring centres are the scaled source points
    ring = np.asarray(trail.GetPointsAttr().Get()).reshape(12, 4, 3).mean(axis=1)
    assert np.allclose(ring, jwst[["sc_sun_x_m", "sc_sun_y_m", "sc_sun_z_m"]].to_numpy() * k, atol=1e-3)
    rot_marker = stage.GetPrimAtPath("/World/Overview/RotatingL2/RomanMarker")
    rot_op = UsdGeom.Xformable(rot_marker).GetOrderedXformOps()[0]
    rows = roman.reset_index(drop=True)
    p_rot = demotelemetry.rotating_frame_positions(rows[["sc_sun_x_m", "sc_sun_y_m", "sc_sun_z_m"]].to_numpy(), rows[["earth_sun_x_m", "earth_sun_y_m", "earth_sun_z_m"]].to_numpy(), rows[["earth_sun_vx_m_s", "earth_sun_vy_m_s", "earth_sun_vz_m_s"]].to_numpy(), C)["p_rot_m"]
    for code in range(6):
        assert np.allclose(np.asarray(rot_op.Get(Usd.TimeCode(code))), p_rot[code] * k, atol=1e-3)
    for path in result["cameras"]:
        prim = stage.GetPrimAtPath(path)
        assert prim.IsA(UsdGeom.Camera)
        assert np.isclose(prim.GetAttribute("focalLength").Get(), demoscene.flightstate.camera_tenths(20.955 / (2.0 * np.tan(np.radians(spec.fov_deg) / 2.0)), 1.0))
    earth_map = stage.GetPrimAtPath("/World/Overview/RotatingL2/Earth")
    earth_op = UsdGeom.Xformable(earth_map).GetOrderedXformOps()[0]
    d_l2 = demotelemetry.l2_distance_m(np.array([C.au_m]), C)[0]
    assert np.allclose(np.asarray(earth_op.Get(Usd.TimeCode(0))), [-d_l2 * k, 0.0, 0.0], atol=1e-3)


def test_sphere_fit_and_presets():
    d = demoscene.sphere_fit_distance(15.0, 40.0, 0.7)
    assert np.isclose(d, 15.0 / np.sin(np.arctan(0.7 * np.tan(np.radians(20.0)))))
    frame = demoscene.CloseFrame(center_m=np.array([0.0, 0.0, 4.4]), radius_m=17.1, sun_dir=np.array([0.0, -1.0, 0.0]), boresight=np.array([0.0, 0.0, 1.0]), sunward_axis=np.array([0.0, -1.0, 0.0]), orbit_normal=np.array([0.0, 0.0, 1.0]), velocity_dir=np.array([1.0, 0.0, 0.0]))
    preset = demoscene.close_preset("sunward_three_quarter", frame, fov_deg=40.0, occupancy=0.7, alpha_deg=45.0)
    eye = np.asarray(preset["eye_m"])
    rel = eye - frame.center_m
    assert np.isclose(np.linalg.norm(rel), preset["distance_m"])
    # 45 degrees between the sun line and the boresight, on the sunward side
    assert np.isclose(np.degrees(np.arccos(np.dot(rel / np.linalg.norm(rel), frame.sun_dir))), 45.0)
    assert np.dot(rel, frame.sun_dir) > 0.0
    rotation = np.asarray(preset["rotation_columns"]).T
    assert np.allclose(-rotation[:, 2], (frame.center_m - eye) / np.linalg.norm(frame.center_m - eye))
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    for name in demoscene.CLOSE_PRESETS:
        out = demoscene.close_preset(name, frame, fov_deg=40.0, occupancy=0.7)
        assert np.isclose(np.linalg.norm(np.asarray(out["eye_m"]) - frame.center_m), out["distance_m"])
    edge = demoscene.close_preset("shield_edge", frame, fov_deg=40.0, occupancy=0.7)
    rel_edge = np.asarray(edge["eye_m"]) - frame.center_m
    assert 60.0 < np.degrees(np.arccos(np.dot(rel_edge / np.linalg.norm(rel_edge), frame.sun_dir))) < 90.0


def test_camera_presets_file(tmp_path: Path):
    payload = demoscene.write_camera_presets(tmp_path / "presets.json", fov_deg=40.0, occupancy=0.7, alpha_deg=45.0)
    assert set(payload["close"]) == set(demoscene.CLOSE_PRESETS)
    assert payload["overview"]["orbit_top"] == "/World/Overview/Cameras/OrbitTop"
    assert (tmp_path / "presets.json").exists()


def _mini_flight_stage(path: Path, craft: str, jd0: float, samples: int) -> Path:
    """A stand-in flight stage: the attitude and dome prims the true-scale builder reads, plus a referenceable body."""
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    world.CreateAttribute("astro:jdTdbFirst", Sdf.ValueTypeNames.Double).Set(jd0)
    world.CreateAttribute("astro:jdTdbLast", Sdf.ValueTypeNames.Double).Set(jd0 + 0.25 * (samples - 1))
    world.CreateAttribute("astro:sampleCount", Sdf.ValueTypeNames.Int).Set(samples)
    dome = UsdGeom.Xform.Define(stage, "/World/Environment/StarDome")
    dome.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, Gf.Vec3d(0, 0, 0)))
    state = UsdGeom.Xform.Define(stage, f"/World/Spacecraft/{craft}/State")
    orient = state.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    for i in range(samples):
        orient.Set(Gf.Quatd(1.0, Gf.Vec3d(0, 0, 0)), Usd.TimeCode(i))  # body axes parallel to the ecliptic axes
    body = UsdGeom.Cube.Define(stage, f"/World/Spacecraft/{craft}/State/GeometryAlignment/Asset")
    body.CreateSizeAttr(10.0)
    stage.GetRootLayer().Save()
    return path


def test_truescale_stage_is_physical_and_frame_consistent(tmp_path: Path):
    """Positions are Earth-centred rotating-frame metres with nothing enlarged; the sun sits on -x; attitude is re-expressed in the frame."""
    jwst = synthetic_craft(2461283.5, 12, np.array([1.5e9, 2.0e8, 1.0e8]))
    flight = _mini_flight_stage(tmp_path / "flight_jwst.usda", "JWST", 2461283.5, 12)
    env = tmp_path / "env.usda"
    env_stage = Usd.Stage.CreateNew(str(env))
    UsdLux.DistantLight.Define(env_stage, "/World/Environment/Sun")
    UsdLux.DomeLight.Define(env_stage, "/World/Environment/StarDome")
    env_stage.GetRootLayer().Save()
    spec = demoscene.TrueScaleSpec(path_width_count=3, moon_path_width_count=2)
    out = tmp_path / "truescale.usdc"
    result = demoscene.build_truescale_stage(out, {"JWST": jwst}, None, C, spec, flight_stages={"JWST": flight}, environment_layer=env, sidecars={"JWST": {"body_bound_m": [[-10, -10, -10], [10, 10, 10]]}}, title="test")
    assert result["samples"] == 12 and result["crafts"]["JWST"]["first_code"] == 0
    stage = Usd.Stage.Open(str(out))
    world = stage.GetPrimAtPath("/World")
    assert world.GetAttribute("demo:sceneKind").Get() == "truescale"
    # physical radii, nothing enlarged
    assert np.isclose(UsdGeom.Sphere(stage.GetPrimAtPath("/World/Bodies/Earth")).GetRadiusAttr().Get(), 6.371e6)
    assert np.isclose(UsdGeom.Sphere(stage.GetPrimAtPath("/World/Bodies/Sun")).GetRadiusAttr().Get(), 6.957e8)
    # the sun lies on -x at one Earth-Sun distance; the craft's Earth distance is the physical one
    sun = np.asarray(stage.GetPrimAtPath("/World/Bodies/Sun").GetAttribute("xformOp:translate").Get(Usd.TimeCode(3)))
    earth_sun = jwst[["earth_sun_x_m", "earth_sun_y_m", "earth_sun_z_m"]].to_numpy()[3]
    assert np.isclose(np.linalg.norm(sun), np.linalg.norm(earth_sun), rtol=1e-9)
    assert sun[0] < 0 and abs(sun[1]) < 1e-3 * abs(sun[0]) and abs(sun[2]) < 1e-3 * abs(sun[0])
    craft = np.asarray(stage.GetPrimAtPath("/World/Spacecraft/JWST").GetAttribute("xformOp:translate").Get(Usd.TimeCode(3)))
    sc_earth = jwst[["sc_earth_x_m", "sc_earth_y_m", "sc_earth_z_m"]].to_numpy()[3]
    assert np.isclose(np.linalg.norm(craft), np.linalg.norm(sc_earth), rtol=1e-9)
    # the authored attitude points at the configured target with its transverse axis toward the Sun
    q = stage.GetPrimAtPath("/World/Spacecraft/JWST/State").GetAttribute("xformOp:orient").Get(Usd.TimeCode(3))
    axes = flightstate.rotating_frame_axes(earth_sun[None, :], jwst[["earth_sun_vx_m_s", "earth_sun_vy_m_s", "earth_sun_vz_m_s"]].to_numpy()[3][None, :])[0]
    m = flightstate.matrix_from_quat_wxyz(np.array([q.GetReal(), *q.GetImaginary()]))
    target_ecl = flightstate.equatorial_to_ecliptic_matrix(spec.obliquity_deg) @ flightstate.radec_unit(spec.target_ra_deg, spec.target_dec_deg)
    sun_ecl = -jwst[["sc_sun_x_m", "sc_sun_y_m", "sc_sun_z_m"]].to_numpy()[3]
    transverse_ecl = sun_ecl - np.dot(sun_ecl, target_ecl) * target_ecl
    transverse_ecl /= np.linalg.norm(transverse_ecl)
    assert np.allclose(axes @ m[:, 2], target_ecl, atol=1e-9)
    assert np.allclose(axes @ m[:, 0], transverse_ecl, atol=1e-9)
    assert np.allclose(m.T @ m, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(m), 1.0)
    # a width bank per path, one copy visible at load, per-vertex widths at log-spaced values
    bank = stage.GetPrimAtPath("/World/Paths/JWSTPath").GetChildren()
    assert len(bank) == 3
    widths = [UsdGeom.BasisCurves(c).GetWidthsAttr().Get()[0] for c in bank]
    assert np.allclose(widths, [2.0e3, 4.0e3, 8.0e3])
    assert [UsdGeom.Imageable(c).GetVisibilityAttr().Get() for c in bank] == ["inherited", "invisible", "invisible"]
    assert UsdGeom.BasisCurves(bank[0]).GetWidthsInterpolation() == "vertex"
    # the marker carries what the director needs to size and hide it
    marker = stage.GetPrimAtPath("/World/Markers/JWST")
    assert marker.GetAttribute("demo:markerFor").Get() == "/World/Spacecraft/JWST"
    assert np.isclose(marker.GetAttribute("demo:bodyRadiusM").Get(), 0.5 * np.linalg.norm([20, 20, 20]))
