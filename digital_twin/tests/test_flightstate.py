"""Flight-state math and authoring: frames, attitude, ephemeris merging, Horizons parsing, and the composed flight stage."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pxr import Gf, Usd, UsdGeom, UsdLux

from dtlib import flightstate

OBLIQUITY_DEG = 23.4392794444
RNG = np.random.default_rng(50)


def random_rotation() -> np.ndarray:
    """One uniform random rotation matrix from the seeded generator."""
    q = RNG.normal(size=4)
    return flightstate.matrix_from_quat_wxyz(q / np.linalg.norm(q))


def test_equatorial_to_ecliptic_maps_reference_directions():
    m = flightstate.equatorial_to_ecliptic_matrix(OBLIQUITY_DEG)
    eps = np.radians(OBLIQUITY_DEG)
    # The vernal equinox is the shared x axis; the celestial pole tilts toward ecliptic +y by the obliquity.
    assert np.allclose(m @ np.array([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(m @ np.array([0.0, 0.0, 1.0]), [0.0, np.sin(eps), np.cos(eps)], atol=1e-12)
    assert np.allclose(m @ m.T, np.eye(3), atol=1e-12)


def test_north_ecliptic_pole_lands_on_scene_up():
    target_eq = flightstate.radec_unit(270.0, 90.0 - OBLIQUITY_DEG)
    target_ecl = flightstate.equatorial_to_ecliptic_matrix(OBLIQUITY_DEG) @ target_eq
    assert np.allclose(target_ecl, [0.0, 0.0, 1.0], atol=1e-9)


def test_target_frame_is_orthonormal_and_points_at_target():
    sun = flightstate.unit([1.0, 0.2, -0.1])
    target = flightstate.unit([0.1, -0.9, 0.3])
    r = flightstate.target_frame(sun, target)
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r), 1.0, atol=1e-12)
    assert np.allclose(r[:, 2], target, atol=1e-12)
    # The transverse x axis leans toward the sun within the sun-target plane.
    assert float(np.dot(r[:, 0], sun)) > 0.0
    assert np.isclose(float(np.dot(r[:, 0], target)), 0.0, atol=1e-12)


def test_target_frame_roll_rotates_transverse_axes():
    sun, target = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    base = flightstate.target_frame(sun, target, 0.0)
    rolled = flightstate.target_frame(sun, target, np.radians(30.0))
    angle = np.degrees(np.arccos(np.clip(np.dot(base[:, 0], rolled[:, 0]), -1.0, 1.0)))
    assert np.isclose(angle, 30.0, atol=1e-9)
    assert np.allclose(rolled[:, 2], target, atol=1e-12)


def test_target_frame_refuses_parallel_sun_and_target():
    with pytest.raises(ValueError, match="parallel"):
        flightstate.target_frame([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])


def test_elongation_matches_reference_angles():
    assert np.isclose(flightstate.elongation_deg([1, 0, 0], [0, 1, 0]), 90.0, atol=1e-12)
    assert np.isclose(flightstate.elongation_deg([1, 0, 0], [-1, 0, 0]), 180.0, atol=1e-12)


def test_quaternion_round_trip_and_gf_convention():
    for _ in range(20):
        m = random_rotation()
        q = flightstate.quat_wxyz_from_matrix(m)
        assert np.allclose(flightstate.matrix_from_quat_wxyz(q), m, atol=1e-11)
    # Scalar-first ordering matches Gf: rotating +Z by 90 degrees about +X sends it to -Y... verified through Gf directly.
    gf_quat = Gf.Rotation(Gf.Vec3d(1, 0, 0), 90.0).GetQuat()
    q = np.array([gf_quat.GetReal(), *gf_quat.GetImaginary()])
    rotated = flightstate.matrix_from_quat_wxyz(q) @ np.array([0.0, 0.0, 1.0])
    gf_rotated = Gf.Rotation(Gf.Vec3d(1, 0, 0), 90.0).TransformDir(Gf.Vec3d(0, 0, 1))
    assert np.allclose(rotated, [float(part) for part in gf_rotated], atol=1e-12)


def test_attitude_series_tracks_sun_motion():
    angles = np.radians(np.linspace(0.0, 180.0, 7)[1:-1])
    sun_dirs = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
    quats, elongations = flightstate.attitude_series(sun_dirs, np.array([0.0, 0.0, 1.0]), 0.0)
    for q, sun_dir in zip(quats, sun_dirs, strict=True):
        r = flightstate.matrix_from_quat_wxyz(q)
        assert np.allclose(r[:, 2], [0.0, 0.0, 1.0], atol=1e-12)
        assert float(np.dot(r[:, 0], sun_dir)) > 0.99
    assert np.allclose(elongations, 90.0, atol=1e-9)


def synthetic_horizons(jd: np.ndarray, offset: float) -> pd.DataFrame:
    """A tiny Horizons-shaped table on a shared grid."""
    n = len(jd)
    stamps = pd.to_datetime(jd - 2440587.5, unit="D", origin="unix")
    return pd.DataFrame({
        "targetname": ["synthetic"] * n,
        "datetime_jd": jd,
        "datetime_str": ["A.D. " + stamp.strftime("%Y-%b-%d %H:%M:%S.0000") for stamp in stamps],
        "x": np.linspace(0.9, 1.1, n) + offset,
        "y": np.linspace(-0.1, 0.1, n),
        "z": np.full(n, 0.001),
        "vx": np.full(n, -0.017),
        "vy": np.full(n, 0.002),
        "vz": np.zeros(n),
        "lighttime": np.full(n, 0.0057),
        "range": np.full(n, 1.0),
        "range_rate": np.zeros(n),
        "datetime_tdb": stamps,
    })


def test_merge_states_derives_earth_from_sun():
    jd = np.linspace(2461293.5, 2461294.5, 5)
    sun_frame = synthetic_horizons(jd, 0.0)
    earth_frame = synthetic_horizons(jd, 0.01)
    merged = flightstate.merge_states(sun_frame, earth_frame, au_m=flightstate.SECONDS_PER_DAY)
    sc_sun = flightstate.positions(merged, "sc_sun")
    sc_earth = flightstate.positions(merged, "sc_earth")
    assert np.allclose(flightstate.positions(merged, "earth_sun"), sc_sun - sc_earth, atol=1e-9)
    # With au metres set to one day of seconds the AU-per-day velocities pass through unchanged.
    assert np.allclose(flightstate.velocities(merged, "sc_sun"), np.column_stack((sun_frame["vx"], sun_frame["vy"], sun_frame["vz"])), atol=1e-12)


def test_merge_states_refuses_grid_mismatch():
    jd = np.linspace(2461293.5, 2461294.5, 5)
    with pytest.raises(ValueError, match="grid"):
        flightstate.merge_states(synthetic_horizons(jd, 0.0), synthetic_horizons(jd + 0.1, 0.0), au_m=1.0)


HORIZONS_SNIPPET = """API VERSION: 1.2
Target body name: Synthetic Craft (spacecraft) (-999) {source: TEST}
Output units    : AU-D
$$SOE
2461293.500000000, A.D. 2026-Sep-10 00:00:00.0000, -9.94E-01, 1.36E-01, 5.5E-04, -2.7E-03, -1.7E-02, 1.1E-06, 5.8E-03, 1.00E+00, 1.0E-05,
2461293.750000000, A.D. 2026-Sep-10 06:00:00.0000, -9.95E-01, 1.32E-01, 5.6E-04, -2.6E-03, -1.7E-02, 1.2E-06, 5.8E-03, 1.00E+00, 1.1E-05,
$$EOE
"""


def test_parse_horizons_vectors_reads_the_block():
    frame = flightstate.parse_horizons_vectors(HORIZONS_SNIPPET)
    assert len(frame) == 2
    assert frame.loc[0, "targetname"] == "Synthetic Craft (spacecraft) (-999)"
    assert np.isclose(frame.loc[1, "datetime_jd"], 2461293.75)
    assert np.isclose(frame.loc[0, "x"], -0.994)
    assert frame.loc[0, "datetime_str"].startswith("A.D. 2026-Sep-10")


def test_parse_horizons_vectors_refuses_missing_block():
    with pytest.raises(RuntimeError, match="no vector block"):
        flightstate.parse_horizons_vectors("No ephemeris for target prior to launch")


def test_l2_marker_track_vanishes_at_the_marker():
    mu_ratio = 3.04e-6
    a = 1.496e11
    earth = np.array([[a, 0.0, 0.0], [0.0, a, 0.0]])
    velocity = 29780.0
    earth_vel = np.array([[0.0, velocity, 0.0], [-velocity, 0.0, 0.0]])
    d_l2 = a * (mu_ratio / 3.0) ** (1.0 / 3.0)
    sc = earth * (1.0 + d_l2 / a)
    track = flightstate.l2_marker_track(sc, earth, earth_vel, mu_ratio)
    assert np.allclose(track, 0.0, atol=1.0)
    # A spacecraft displaced along the orbit normal reads back as a pure rotating-frame z offset.
    offset = sc + np.array([[0.0, 0.0, 5.0e8], [0.0, 0.0, 5.0e8]])
    track = flightstate.l2_marker_track(offset, earth, earth_vel, mu_ratio)
    assert np.allclose(track[:, 2], 5.0e8, atol=1.0)
    assert np.allclose(track[:, :2], 0.0, atol=1.0)


@pytest.fixture
def fake_package(tmp_path: Path) -> dict:
    """A miniature scene package and environment layer shaped like the published ones."""
    environment = tmp_path / "environment_epoch.usda"
    env_stage = Usd.Stage.CreateNew(str(environment))
    UsdGeom.SetStageUpAxis(env_stage, "Z")
    UsdGeom.SetStageMetersPerUnit(env_stage, 1.0)
    env_world = UsdGeom.Xform.Define(env_stage, "/World")
    env_stage.SetDefaultPrim(env_world.GetPrim())
    UsdGeom.Xform.Define(env_stage, "/World/Environment")
    sun = UsdLux.DistantLight.Define(env_stage, "/World/Environment/Sun")
    sun.CreateIntensityAttr().Set(132100.05)
    sun.CreateNormalizeAttr().Set(True)
    dome = UsdLux.DomeLight.Define(env_stage, "/World/Environment/StarDome")
    dome.CreateIntensityAttr().Set(1.0)
    env_stage.GetRootLayer().Save()

    package = tmp_path / "scene_package.usda"
    pkg_stage = Usd.Stage.CreateNew(str(package))
    UsdGeom.SetStageUpAxis(pkg_stage, "Z")
    UsdGeom.SetStageMetersPerUnit(pkg_stage, 1.0)
    pkg_world = UsdGeom.Xform.Define(pkg_stage, "/World")
    pkg_stage.SetDefaultPrim(pkg_world.GetPrim())
    cube = UsdGeom.Cube.Define(pkg_stage, "/World/Target")
    cube.AddTranslateOp().Set(Gf.Vec3d(2.0, 0.0, 1.0))
    # The package carries its own environment and physics scene exactly as the published scenes do.
    pkg_sun = UsdLux.DistantLight.Define(pkg_stage, "/World/Environment/Sun")
    pkg_sun.CreateIntensityAttr().Set(1.0)
    UsdLux.DomeLight.Define(pkg_stage, "/World/Environment/StarDome")
    pkg_stage.DefinePrim("/World/PhysicsScene", "PhysicsScene")
    pkg_stage.GetRootLayer().Save()
    return {"package": package, "environment": environment}


def test_author_flight_stage_composes_one_sun_and_replay_state(tmp_path: Path, fake_package: dict):
    jd = np.array([2461293.5, 2461293.75, 2461294.0])
    stamps = ["2026-09-10 00:00", "2026-09-10 06:00", "2026-09-10 12:00"]
    sun_dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    sun_distances = np.full(3, 1.5e11)
    target = flightstate.unit([0.0, -0.6, 0.8])
    quats, _ = flightstate.attitude_series(sun_dirs[:2], target, 0.0)
    quats = np.vstack((quats, quats[-1]))
    earth_dirs = np.array([[0.0, 1.0, 0.0]] * 3)
    earth_distances = np.full(3, 1.6e9)
    out = tmp_path / "flight_stage_test.usda"
    result = flightstate.author_flight_stage(
        out,
        name="Test",
        scene_package=fake_package["package"],
        scene_default_prim="/World",
        environment_layer=fake_package["environment"],
        jd_tdb=jd,
        datetime_tdb=stamps,
        epoch_index=1,
        sun_dirs=sun_dirs,
        sun_distances_m=sun_distances,
        state_quats_wxyz=quats,
        earth_dirs=earth_dirs,
        earth_distances_m=earth_distances,
        moon_dirs=None,
        moon_distances_m=None,
        sun_base_intensity_lux=132100.05,
        solar_constant_w_m2=1361.0,
        au_m=149597870700.0,
        sun_radius_m=6.957e8,
        earth_radius_m=6378137.0,
        moon_radius_m=1737400.0,
        proxy_distance_m=50000.0,
        obliquity_deg=OBLIQUITY_DEG,
        stardome_ra_offset_deg=0.0,
        timecodes_per_second=24.0,
    )
    assert result["deactivated_under_asset"] == ["Environment", "PhysicsScene"]
    # The cube spans -1..3 in x after its translate, so the recomputed centre is at x=2, z=1.
    assert np.allclose(result["bbox_center_m"], [2.0, 0.0, 1.0], atol=1e-9)

    audit = flightstate.audit_flight_stage(out, "Test")
    assert audit["active_distant_lights"] == ["/World/Environment/Sun"]
    assert audit["active_dome_lights"] == ["/World/Environment/StarDome"]
    assert audit["active_physics_scenes"] == ["/World/PhysicsScene"]
    assert audit["dome_orient_time_samples"] == 0
    assert audit["state_orient_time_samples"] == 3
    boresight = np.array(audit["boresight_world"])
    assert np.allclose(boresight, target, atol=1e-9)
    # The sun light default orientation carries the epoch sample: local +Z rotated onto the epoch sun direction.
    assert np.allclose(audit["sun_direction_world"], sun_dirs[1], atol=1e-9)
    # The dome maps the celestial pole to its ecliptic direction.
    eps = np.radians(OBLIQUITY_DEG)
    pole = flightstate.matrix_from_quat_wxyz(np.array(audit["dome_quat_wxyz"])) @ np.array([0.0, 0.0, 1.0])
    assert np.allclose(pole, [0.0, np.sin(eps), np.cos(eps)], atol=1e-9)

    # The earth proxy is angularly exact: radius over display distance equals body radius over true distance.
    stage = Usd.Stage.Open(str(out))
    proxy = UsdGeom.Sphere(stage.GetPrimAtPath("/World/Environment/EarthProxy"))
    radius = float(proxy.GetRadiusAttr().Get())
    translate = np.array(UsdGeom.Xformable(proxy.GetPrim()).GetOrderedXformOps()[0].Get())
    assert np.isclose(radius / np.linalg.norm(translate), 6378137.0 / 1.6e9, rtol=1e-9)


def test_author_flight_stage_applies_mission_frame_calibration(tmp_path: Path, fake_package: dict):
    # A 90 degree body rotation about z with an offset centre of mass: composed points must follow R (p - com).
    r_ba = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    calibration = {
        "alignment_quat_wxyz": flightstate.quat_wxyz_from_matrix(r_ba).tolist(),
        "com_m": [2.0, 0.0, 1.0],
        "boresight_asset": [0.0, 0.0, 1.0],
        "sunward_asset": [0.0, 1.0, 0.0],
        "mass_kg": 6161.0,
        "produced_by": {"run_id": "test"},
    }
    out = tmp_path / "flight_stage_calibrated.usda"
    result = flightstate.author_flight_stage(
        out,
        name="Test",
        scene_package=fake_package["package"],
        scene_default_prim="/World",
        environment_layer=fake_package["environment"],
        jd_tdb=np.array([2461293.5]),
        datetime_tdb=["2026-09-10 00:00"],
        epoch_index=0,
        sun_dirs=np.array([[1.0, 0.0, 0.0]]),
        sun_distances_m=np.array([1.5e11]),
        state_quats_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]]),
        earth_dirs=None,
        earth_distances_m=None,
        moon_dirs=None,
        moon_distances_m=None,
        sun_base_intensity_lux=132100.05,
        solar_constant_w_m2=1361.0,
        au_m=149597870700.0,
        sun_radius_m=6.957e8,
        earth_radius_m=6378137.0,
        moon_radius_m=1737400.0,
        proxy_distance_m=50000.0,
        obliquity_deg=OBLIQUITY_DEG,
        stardome_ra_offset_deg=0.0,
        timecodes_per_second=24.0,
        calibration=calibration,
    )
    assert result["alignment_method"] == "mission_frames_v1"
    assert np.allclose(result["alignment_center_m"], calibration["com_m"])
    stage = Usd.Stage.Open(str(out))
    alignment = stage.GetPrimAtPath("/World/Spacecraft/Test/State/GeometryAlignment")
    matrix = np.asarray(UsdGeom.Xformable(alignment).GetLocalTransformation())
    probe = np.array([3.0, 0.0, 1.0, 1.0])
    mapped = (probe @ matrix)[:3]
    expected = r_ba @ (probe[:3] - np.array(calibration["com_m"]))
    assert np.allclose(mapped, expected, atol=1e-12)
    assert alignment.GetAttribute("alignment:method").Get() == "mission_frames_v1"


def test_author_flight_stage_mounts_cameras_under_state(tmp_path: Path, fake_package: dict):
    out = tmp_path / "flight_stage_cameras.usda"
    result = flightstate.author_flight_stage(
        out,
        name="Test",
        scene_package=fake_package["package"],
        scene_default_prim="/World",
        environment_layer=fake_package["environment"],
        jd_tdb=np.array([2461293.5]),
        datetime_tdb=["2026-09-10 00:00"],
        epoch_index=0,
        sun_dirs=np.array([[1.0, 0.0, 0.0]]),
        sun_distances_m=np.array([1.5e11]),
        state_quats_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]]),
        earth_dirs=None,
        earth_distances_m=None,
        moon_dirs=None,
        moon_distances_m=None,
        sun_base_intensity_lux=132100.05,
        solar_constant_w_m2=1361.0,
        au_m=149597870700.0,
        sun_radius_m=6.957e8,
        earth_radius_m=6378137.0,
        moon_radius_m=1737400.0,
        proxy_distance_m=50000.0,
        obliquity_deg=OBLIQUITY_DEG,
        stardome_ra_offset_deg=0.0,
        timecodes_per_second=24.0,
        cameras=[
            {"name": "ChaseCam", "position_m": (40.0, 0.0, 0.0), "look_at_m": (0.0, 0.0, 0.0), "focal_mm": 35.0},
            {"name": "BoresightCam", "along_axis": (0.0, 0.0, 1.0), "clearance_m": 4.0, "look_at_m": (0.0, 0.0, 1.0e6), "focal_mm": 24.0},
        ],
    )
    assert result["cameras"] == ["/World/Spacecraft/Test/State/Cameras/ChaseCam", "/World/Spacecraft/Test/State/Cameras/BoresightCam"]
    stage = Usd.Stage.Open(str(out))
    camera = stage.GetPrimAtPath(result["cameras"][0])
    assert camera.GetTypeName() == "Camera"
    # Intrinsics are tenths of a stage unit: a 35 mm lens in a metre stage is raw 0.35, and the field of view
    # computed from raw values equals the one computed from millimetres.
    assert np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0)
    assert np.isclose(camera.GetAttribute("focalLength").Get(), 0.35)
    assert np.isclose(camera.GetAttribute("horizontalAperture").Get(), 0.20955)
    assert np.isclose(camera.GetAttribute("verticalAperture").Get(), 0.152908)
    assert np.isclose(camera.GetAttribute("camera:focalLengthMm").Get(), 35.0)
    fov_raw = 2.0 * np.arctan(camera.GetAttribute("horizontalAperture").Get() / (2.0 * camera.GetAttribute("focalLength").Get()))
    fov_mm = 2.0 * np.arctan(20.955 / (2.0 * 35.0))
    assert np.isclose(fov_raw, fov_mm)
    # The camera's local -Z axis must point from its mount toward the look-at target.
    matrix = np.asarray(UsdGeom.Xformable(camera).GetLocalTransformation())
    forward_world = -matrix[2, :3] / np.linalg.norm(matrix[2, :3])
    assert np.allclose(forward_world, [-1.0, 0.0, 0.0], atol=1e-9)
    assert np.allclose(matrix[3, :3], [40.0, 0.0, 0.0], atol=1e-12)
    assert camera.GetAttribute("camera:mounting").Get() == "state_fixed"
    # The hull-clearance mount sits beyond the body bound along its axis: the centred unit cube reaches z = 1,
    # so a 4 m clearance puts the boresight camera at z = 5, looking further out along +Z.
    boresight = stage.GetPrimAtPath(result["cameras"][1])
    assert np.allclose(result["body_bound_m"], [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
    bmatrix = np.asarray(UsdGeom.Xformable(boresight).GetLocalTransformation())
    assert np.allclose(bmatrix[3, :3], [0.0, 0.0, 5.0], atol=1e-9)
    assert np.isclose(boresight.GetAttribute("camera:hullClearanceM").Get(), 4.0)
    assert np.allclose(-bmatrix[2, :3] / np.linalg.norm(bmatrix[2, :3]), [0.0, 0.0, 1.0], atol=1e-9)


def test_camera_tenths_and_hull_extent():
    assert np.isclose(flightstate.camera_tenths(24.0, 1.0), 0.24)
    assert np.isclose(flightstate.camera_tenths(24.0, 0.01), 24.0)
    with pytest.raises(ValueError):
        flightstate.camera_tenths(24.0, 0.0)
    box = Gf.Range3d(Gf.Vec3d(-1.0, -2.0, -3.0), Gf.Vec3d(4.0, 5.0, 6.0))
    assert np.isclose(flightstate.hull_extent_along(box, np.array([0.0, 0.0, 1.0])), 6.0)
    assert np.isclose(flightstate.hull_extent_along(box, np.array([-1.0, 0.0, 0.0])), 1.0)
    assert np.isclose(flightstate.hull_extent_along(box, np.array([1.0, 1.0, 0.0])), (4.0 + 5.0) / np.sqrt(2.0))


def test_fetch_horizons_vectors_cache_hit(tmp_path: Path, monkeypatch):
    out_csv = tmp_path / "cached.csv"
    manifest = tmp_path / "manifest.csv"
    frame = flightstate.parse_horizons_vectors(HORIZONS_SNIPPET)
    frame[list(flightstate.HORIZONS_COLUMNS)].to_csv(out_csv, index=False)
    manifest.write_text(
        ",".join(flightstate.MANIFEST_FIELDS) + "\n" + f"cached,{out_csv},1,abc,url,2026-09-10T00:00:00Z,2\n",
        encoding="utf-8",
    )

    def refuse_network(*args, **kwargs):
        raise AssertionError("a cache hit must not touch the network")

    monkeypatch.setattr(flightstate.requests, "get", refuse_network)
    loaded = flightstate.fetch_horizons_vectors(
        api_url="https://example.invalid", command="-999", center="500@10", start_tdb="2026-09-10", stop_tdb="2026-09-11",
        step="6 h", dataset="cached", out_csv=out_csv, raw_dir=tmp_path, manifest_csv=manifest, timeout_s=1.0,
    )
    assert len(loaded) == 2
