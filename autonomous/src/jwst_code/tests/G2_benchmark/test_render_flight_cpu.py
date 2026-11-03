"""render_flight's per-frame loop, outputs, receipts, calibration, tone and camera conversion with a fake renderer, and
the Renderer's pose updates and shadow-map conventions on a CPU stand-in for nvdiffrast (no GPU)."""
from __future__ import annotations

import json
import math
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from G2_benchmark.capture import material_stage  # noqa: E402
from G2_benchmark.capture.pose_restore import MATRIX_CONVENTION, QUATERNION_ORDER, body_matrix  # noqa: E402
from G2_benchmark.capture.source_index import file_sha256  # noqa: E402
from G2_benchmark.raster import nvdiffrast_capture as arm  # noqa: E402
from G2_benchmark.raster import render_flight as rf  # noqa: E402


WIDTH, HEIGHT = 32, 24
INSPECTOR = "/World/envs/env_0/Inspector"
SUN = "/World/envs/env_0/Environment/Sun"
LAMP = f"{INSPECTOR}/Visual/Lamp/Light"
CAMERA_IN_BODY = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [-0.2745, -0.312, 0.025, 1]], dtype=np.float64)
STAGE_INSPECTOR = np.eye(4)
STAGE_INSPECTOR[3, :3] = (37.5, 0.0, 0.0)
OPTICS = {"focal_length": 0.16, "horizontal_aperture": 0.085008, "vertical_aperture": 0.085008 * HEIGHT / WIDTH,
          "projection": "perspective", "horizontal_aperture_offset": 0.0, "vertical_aperture_offset": 0.0,
          "clipping_range": [0.01, 1e6]}
# Fake image after the exposure gain: bus (4) at 0.4 on the left half, ignore (255) at 2.0 top right, background 0.
LEFT, TOP = WIDTH // 2, HEIGHT // 2


# ========================================================================================================
# FAKE CAPTURE SOURCE AND RENDERER
# ========================================================================================================
def _pose(frame_id: int) -> list[float]:
    half = math.radians(20.0 * frame_id) / 2
    return [35.0 + frame_id, 4.7, -0.745, 0.0, 0.0, math.sin(half), math.cos(half)]


def _row(frame_id: int, lighting: str = "L0") -> dict:
    body = body_matrix(_pose(frame_id))
    lamp_in_body = np.eye(4)
    lamp_in_body[3, :3] = (-0.1414, -0.696, 1.1745)
    frame = {"frame_id": frame_id, "capture_run_id": "capture_test", "source_flight_id": "flight_test",
             "camera_prim": "/Group2CaptureCamera_test", "scene": {"inspector_prim": INSPECTOR},
             "body_world_pose_xyzw_gt": _pose(frame_id), "camera_in_body_transform": CAMERA_IN_BODY.tolist(),
             "camera_world_transform_gt": (CAMERA_IN_BODY @ body).tolist(), "camera_calibration": dict(OPTICS),
             "quaternion_order": QUATERNION_ORDER, "matrix_convention": MATRIX_CONVENTION}
    return {"frame": frame, "lighting_state_sha256": lighting,
            "light_world_transforms": {SUN: np.eye(4).tolist(), LAMP: (lamp_in_body @ body).tolist()}}


MANIFEST = {"resolution": [WIDTH, HEIGHT], "capture_run_id": "capture_test", "source_flight_id": "flight_test",
            "scene_sha256": "scene"}


class FakeRenderer:
    """Records what the driver asks for and returns fixed device-like tensors; fails on the frame named fail_at."""

    device = torch.device("cpu")

    def __init__(self):
        self.frames, self.views, self.fail_at, self.subset = [], [], None, None

    def model(self):
        return {"schema": arm.SCHEMA}

    def set_light_subset(self, prims=None):
        self.subset = prims

    def set_frame(self, delta, light_world):
        self.frames.append((np.asarray(delta), light_world))
        return {"pose_update_ms": 1.0, "shadow_update_ms": 2.0, "static_maps_rebuilt": 0, "inspector_maps": 1}

    def render(self, view, width, height, near, far, *, gain=None):
        if view["name"] == self.fail_at:
            raise RuntimeError("device lost")
        self.views.append((view, width, height, near, far, gain))
        hdr = torch.zeros(height, width, 3)
        hdr[:, :LEFT] = 0.4
        hdr[:TOP, LEFT:] = 2.0
        mask = torch.zeros(height, width, dtype=torch.uint8)
        mask[:, :LEFT] = 4
        mask[:TOP, LEFT:] = 255
        return {"color": hdr / gain, "hdr": hdr.half(), "mask": mask,
                "timing": {"geometry_pass_ms": 3.0, "shading_pass_ms": 4.0, "total_ms": 7.0}}


def _write_receipt(stage, **changes):
    """A completed material recovery's receipt next to the stage, bound to MANIFEST unless changed."""
    receipt = {"schema": material_stage.SCHEMA, "private_stage_sha256": file_sha256(stage), "normal_maps": False,
               "source_scene_sha256": MANIFEST["scene_sha256"], "source_capture_run_id": MANIFEST["capture_run_id"],
               **changes}
    (stage.parent / material_stage.RECEIPT_FILE).write_text(json.dumps(receipt), encoding="utf-8")
    return receipt


@pytest.fixture
def flight(tmp_path, monkeypatch):
    rows = [_row(0), _row(1), _row(2)]
    stage = tmp_path / "material" / "raster_material_stage.usdc"
    stage.parent.mkdir()
    stage.write_bytes(b"#usda 1.0\n")
    _write_receipt(stage)
    renderer, opened = FakeRenderer(), {}
    scene = {"meters_per_unit": 1.0, "inspector_world": STAGE_INSPECTOR.tolist(),
             "classes": {"spacecraft_bus": 1, "UNLABELLED": 2}, "instances": [{}, {}], "materials": [{}],
             "lights": [{"prim": SUN}, {"prim": LAMP}], "skipped_lights": {}, "inspector_prim": INSPECTOR,
             "inspector_tri": np.array([False, True])}

    def open_renderer(material_stage, inspector_prim, *, ssaa, lighting, normal_maps):
        opened.update(material_stage=material_stage, inspector_prim=inspector_prim, ssaa=ssaa, lighting=lighting,
                      normal_maps=normal_maps)
        return scene, renderer, {"extract_s": 0.1, "upload_s": 0.2, "peak_allocated_mib": None,
                                 "device": {"name": "cpu"}}

    monkeypatch.setattr(rf, "load_source", lambda source_dir, verify=True: (MANIFEST, rows))
    monkeypatch.setattr(rf, "open_renderer", open_renderer)
    return {"rows": rows, "stage": stage, "source": tmp_path / "sources" / "capture_test", "renderer": renderer,
            "opened": opened, "out": tmp_path / "raster" / "capture_test" / "g3_raster_v1_1"}


def _index(out):
    return [json.loads(line) for line in (out / rf.INDEX_NAME).read_text(encoding="utf-8").splitlines()]


# ========================================================================================================
# PER-FRAME LOOP, OUTPUT FILES, INDEX ROWS AND REPORT
# ========================================================================================================
def test_render_flight_writes_every_frame_index_row_and_report(flight):
    report = rf.render_flight(flight["stage"], flight["source"], flight["out"])
    out = flight["out"]

    rows = _index(out)
    assert [row["frame_id"] for row in rows] == [0, 1, 2] == report["frames"]["ids"]
    for row in rows:
        frame_dir = out / f"frame_{row['frame_id']:06d}"
        rgb = np.asarray(Image.open(frame_dir / "rgb_raster.png"))
        assert rgb.shape == (HEIGHT, WIDTH, 3) and rgb.dtype == np.uint8
        assert (rgb[:, :LEFT] == 102).all() and (rgb[:TOP, LEFT:] == 255).all() and (rgb[TOP:, LEFT:] == 0).all()
        mask = np.asarray(Image.open(frame_dir / "component_ids.png"))
        assert mask.dtype == np.uint8 and set(np.unique(mask)) == {0, 4, 255}
        with np.load(frame_dir / "hdr_raster.npz") as stored:
            assert stored["hdr"].dtype == np.float16 and stored["hdr"].shape == (HEIGHT, WIDTH, 3)
            assert float(stored["hdr"].max()) == 2.0
        assert row["files"] == {key: f"{frame_dir.name}/{name}" for key, name in rf.FRAME_FILES.items()}
        assert set(row["timings"]) == set(rf.TIMING_KEYS) and row["capture_run_id"] == "capture_test"
        assert row["mask_counts"]["bus"] == HEIGHT * LEFT and row["mask_counts"]["ignore"] == TOP * (WIDTH - LEFT)
        assert row["mask_counts"]["background"] == (HEIGHT - TOP) * (WIDTH - LEFT)
        assert row["foreground_pixels"] == HEIGHT * LEFT + TOP * (WIDTH - LEFT)
        assert row["foreground_clipped_fraction"] == pytest.approx(1 / 3)
        assert row["foreground_black_fraction"] == 0.0
        assert row["shadow_maps"] == {"static_maps_rebuilt": 0, "inspector_maps": 1}

    stored = json.loads((out / rf.REPORT_NAME).read_text(encoding="utf-8"))
    assert stored["schema"] == rf.REPORT_SCHEMA and stored["status"] == "complete"
    assert stored["calibration"]["exposure_gain"] == pytest.approx(rf.DEFAULT_EXPOSURE_GAIN)
    assert stored["calibration"]["defaults_used"] == sorted(
        ["exposure_gain", "distant_unnormalized_factor", "lamp_intensity_mode", "ambient_rgb", "tone", "source"])
    assert stored["calibration"]["file"] is None
    assert stored["mask_totals"]["bus"] == 3 * HEIGHT * LEFT
    assert stored["scene"]["class_family"] == {"spacecraft_bus": 4, "UNLABELLED": 255}
    assert stored["raster_camera"]["clipping_range"][0] == pytest.approx(0.1)
    stage = flight["stage"]
    assert stored["material_stage"] == {
        "path": str(stage), "receipt": str(stage.parent / material_stage.RECEIPT_FILE),
        "schema": material_stage.SCHEMA, "private_stage_sha256": file_sha256(stage), "normal_maps": False,
        "source_scene_sha256": "scene", "source_capture_run_id": "capture_test",
        "calibration_normal_maps": {"fitted": None, "material_name": None, "matches": None,
                                    "mismatch_allowed": False}}
    assert sorted(stored["implementation"]) == ["families", "nvdiffrast_capture", "pose_restore", "render_flight"]
    assert stored["implementation"]["render_flight"]["sha256"] == file_sha256(rf.__file__)
    assert stored["implementation"]["nvdiffrast_capture"]["sha256"] == file_sha256(arm.__file__)
    assert flight["opened"] == {"material_stage": stage, "inspector_prim": INSPECTOR, "ssaa": 2, "normal_maps": False,
                                "lighting": {"distant_unnormalized_factor": "usdlux",
                                             "lamp_intensity_mode": "power_over_cone", "ambient_rgb": [0.0, 0.0, 0.0]}}


def test_each_frame_moves_the_inspector_and_camera_to_its_recorded_pose(flight):
    rf.render_flight(flight["stage"], flight["source"], flight["out"], frames=[2, 0])
    renderer = flight["renderer"]
    assert len(renderer.frames) == 2
    for (delta, light_world), (view, width, height, near, far, gain), frame_id in zip(
            renderer.frames, renderer.views, (0, 2), strict=True):
        body = body_matrix(_pose(frame_id))
        assert np.allclose(delta, np.linalg.inv(STAGE_INSPECTOR) @ body, atol=1e-12)
        assert np.allclose(light_world[LAMP], flight["rows"][frame_id]["light_world_transforms"][LAMP])
        assert np.allclose(view["camera_to_world"], CAMERA_IN_BODY @ body, atol=1e-6)
        assert view["name"] == f"frame_{frame_id:06d}"
        assert (width, height, near, far) == (WIDTH, HEIGHT, float(np.float32(0.1)), 1e6)
        assert gain == pytest.approx(rf.DEFAULT_EXPOSURE_GAIN)
        assert view["focal_length_mm"] == pytest.approx(16.0)


def test_cli_frames_calibration_and_no_hdr(flight, tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"schema": rf.CALIBRATION_SCHEMA, "exposure_gain": 0.5, "source": "unit test",
                                       "tone": {"type": "lut", "lut": [[0.0, 0.0], [0.5, 128.0], [1.0, 255.0]]}}))
    assert rf.main(["--source", str(flight["source"]), "--material-stage", str(flight["stage"]),
                    "--output", str(flight["out"]), "--frames", "1", "--calibration", str(calibration),
                    "--ssaa", "1", "--no-hdr"]) == 0
    out = flight["out"]
    assert sorted(path.name for path in out.iterdir()) == ["frame_000001", rf.INDEX_NAME, rf.REPORT_NAME]
    assert sorted(path.name for path in (out / "frame_000001").iterdir()) == ["component_ids.png", "rgb_raster.png"]
    report = json.loads((out / rf.REPORT_NAME).read_text(encoding="utf-8"))
    assert report["calibration"]["file"] == str(calibration) and report["ssaa"] == 1
    assert report["calibration"]["defaults_used"] == ["ambient_rgb", "distant_unnormalized_factor",
                                                     "lamp_intensity_mode"]
    assert report["output"]["frame_files"] == {"rgb": "rgb_raster.png", "mask": "component_ids.png"}
    assert flight["renderer"].views[0][5] == 0.5 and flight["opened"]["ssaa"] == 1
    rgb = np.asarray(Image.open(out / "frame_000001" / "rgb_raster.png"))
    assert (rgb[:, :LEFT] == 102).all() and (rgb[:TOP, LEFT:] == 255).all()


def test_cli_lights_shade_only_the_named_lights_and_are_recorded(flight):
    assert rf.main(["--source", str(flight["source"]), "--material-stage", str(flight["stage"]),
                    "--output", str(flight["out"]), "--frames", "0", "--lights", "sun"]) == 0
    report = json.loads((flight["out"] / rf.REPORT_NAME).read_text(encoding="utf-8"))
    assert report["light_subset"] == {"keys": ["sun"], "prims": [SUN]}
    assert flight["renderer"].subset == [SUN]
    # Without --lights every light shades, as before.
    renderer = flight["renderer"]
    renderer.subset = "untouched"
    report = rf.render_flight(flight["stage"], flight["source"], flight["out"].parent / "all_lights", frames=[0])
    assert report["light_subset"] is None and renderer.subset == "untouched"


def test_lights_refuse_unknown_repeated_missing_and_unshaded_keys(flight):
    base = ["--source", str(flight["source"]), "--material-stage", str(flight["stage"]), "--output",
            str(flight["out"])]
    for lights in (["moon"], ["sun", "sun"], []):
        with pytest.raises(SystemExit):
            rf.main([*base, "--lights", *lights])
    with pytest.raises(ValueError, match="Unknown light keys"):
        rf.render_flight(flight["stage"], flight["source"], flight["out"], lights=["moon"])
    # The scene has a Sun and an unnamed lamp, so a fill matches none of its lights.
    with pytest.raises(ValueError, match="matches 0"):
        rf.render_flight(flight["stage"], flight["source"], flight["out"], lights=["fill_pos_x"])
    assert not flight["out"].exists() and not flight["renderer"].frames


def test_light_subset_names_why_the_raster_left_a_light_out():
    dome = "/World/envs/env_0/Environment/StarDome"
    scene = {"lights": [{"prim": SUN}], "skipped_lights": {dome: "dome light: lights only the background in RTX"}}
    assert rf.light_subset(scene, None) is None
    assert rf.light_subset(scene, ("sun",)) == {"keys": ["sun"], "prims": [SUN]}
    with pytest.raises(ValueError, match="does not shade.*dome light"):
        rf.light_subset(scene, ["dome"])


def test_render_flight_refuses_bad_requests(flight, monkeypatch):
    flight["out"].mkdir(parents=True)
    (flight["out"] / "old.txt").write_text("x")
    with pytest.raises(FileExistsError):
        rf.render_flight(flight["stage"], flight["source"], flight["out"])
    fresh = flight["out"].parent / "fresh"
    with pytest.raises(ValueError, match="not captured"):
        rf.render_flight(flight["stage"], flight["source"], fresh, frames=[7])
    monkeypatch.setattr(rf, "load_source", lambda source_dir, verify=True: (MANIFEST, [_row(0), _row(1, "other")]))
    with pytest.raises(ValueError, match="lighting"):
        rf.render_flight(flight["stage"], flight["source"], fresh)
    with pytest.raises(SystemExit):
        rf.main(["--source", "s", "--material-stage", "m", "--output", "o", "--ssaa", "0"])
    with pytest.raises(SystemExit):
        rf.main(["--source", "s", "--output", "o"])


# ========================================================================================================
# MATERIAL STAGE RECEIPT AND FAILURE RECORD
# ========================================================================================================
def test_material_stage_needs_a_receipt_bound_to_this_source(flight):
    stage, receipt_path = flight["stage"], flight["stage"].parent / material_stage.RECEIPT_FILE
    out = flight["out"]
    for changes, error, match in (({"source_capture_run_id": "capture_other"}, ValueError, "recovered for"),
                                  ({"source_scene_sha256": "other scene"}, ValueError, "recovered for"),
                                  ({"private_stage_sha256": "0" * 64}, ValueError, "differ"),
                                  ({"schema": "other"}, ValueError, "receipt")):
        _write_receipt(stage, **changes)
        with pytest.raises(error, match=match):
            rf.render_flight(stage, flight["source"], out)
    receipt_path.unlink()
    with pytest.raises(FileNotFoundError, match="receipt"):
        rf.render_flight(stage, flight["source"], out)
    assert not out.exists() and not flight["renderer"].frames


def test_normal_maps_come_from_the_receipt(flight):
    # A normal-mapped stage recovered before the target detail maps were wired lacks detail_normal: refused.
    _write_receipt(flight["stage"], normal_maps=True, materials=[{"destination": "/World/Looks/Kapton"}])
    with pytest.raises(ValueError, match="predates the detail normal maps"):
        rf.render_flight(flight["stage"], flight["source"], flight["out"], frames=[0])
    assert not flight["out"].exists()
    _write_receipt(flight["stage"], normal_maps=True,
                   materials=[{"destination": "/World/Looks/Kapton", "detail_normal": {"path": "kapton.png"}},
                              {"destination": "/World/Looks/Gold", "detail_normal": None}])
    report = rf.render_flight(flight["stage"], flight["source"], flight["out"], frames=[0])
    assert flight["opened"]["normal_maps"] is True and report["material_stage"]["normal_maps"] is True


NM_MATERIALS = [{"destination": "/World/Looks/Kapton", "detail_normal": {"path": "kapton.png"}}]


def test_a_calibration_fitted_with_the_other_normal_map_choice_is_refused_unless_allowed(flight, tmp_path):
    fitted = {"schema": rf.CALIBRATION_SCHEMA, "source": "fit without normal maps", "exposure_gain": 1e-4}
    # A calibration that predates the record counts as fitted without normal maps: refused on a normal-mapped stage.
    _write_receipt(flight["stage"], normal_maps=True, materials=NM_MATERIALS)
    with pytest.raises(ValueError, match=r"normal_maps=False \(not recorded.*holds normal_maps=True.*allow-calib"):
        rf.render_flight(flight["stage"], flight["source"], flight["out"], frames=[0], calibration=fitted)
    assert not flight["out"].exists() and not flight["opened"]
    # The explicit opt-in renders and the report says so next to the receipt's choice.
    report = rf.render_flight(flight["stage"], flight["source"], flight["out"], frames=[0], calibration=fitted,
                              allow_calibration_normal_maps_mismatch=True)
    assert report["material_stage"]["normal_maps"] is True
    assert report["material_stage"]["calibration_normal_maps"] == {
        "fitted": None, "material_name": None, "matches": False, "mismatch_allowed": True}
    # A normal-mapped fit matches a normal-mapped stage, and is refused on a plain one.
    nm_fit = {**fitted, "source": "fit with normal maps", "material_normal_maps": True, "material_name": "material_nm"}
    report = rf.render_flight(flight["stage"], flight["source"], tmp_path / "nm", frames=[0], calibration=nm_fit)
    assert report["material_stage"]["calibration_normal_maps"] == {
        "fitted": True, "material_name": "material_nm", "matches": True, "mismatch_allowed": False}
    assert report["calibration"]["material_normal_maps"] is True
    _write_receipt(flight["stage"])
    with pytest.raises(ValueError, match=r"fitted on a material stage with normal_maps=True, but"):
        rf.render_flight(flight["stage"], flight["source"], tmp_path / "plain", calibration=nm_fit)
    calibration = tmp_path / "nm_fit.json"
    calibration.write_text(json.dumps(nm_fit), encoding="utf-8")
    assert rf.main(["--source", str(flight["source"]), "--material-stage", str(flight["stage"]), "--output",
                    str(tmp_path / "cli"), "--frames", "0", "--calibration", str(calibration),
                    "--allow-calibration-normal-maps-mismatch"]) == 0
    stored = json.loads((tmp_path / "cli" / rf.REPORT_NAME).read_text(encoding="utf-8"))
    assert stored["material_stage"]["calibration_normal_maps"]["mismatch_allowed"] is True
    assert stored["material_stage"]["calibration_normal_maps"]["matches"] is False
    # Uncalibrated defaults were fitted on no stage and pass either way; bad records are refused.
    assert rf.render_flight(flight["stage"], flight["source"], tmp_path / "defaults", frames=[0])[
        "material_stage"]["calibration_normal_maps"]["matches"] is None
    for bad in ({"material_normal_maps": "yes"}, {"material_normal_maps": 1}, {"material_name": " "},
                {"material_name": 3}):
        with pytest.raises(ValueError, match="material_"):
            rf.load_calibration({**fitted, **bad})


def test_a_failed_frame_loop_leaves_a_failure_report(flight, monkeypatch):
    monkeypatch.setattr(rf, "MAX_PENDING_FRAMES", 0)
    flight["renderer"].fail_at = "frame_000002"
    with pytest.raises(RuntimeError, match="device lost"):
        rf.render_flight(flight["stage"], flight["source"], flight["out"])
    report = json.loads((flight["out"] / rf.REPORT_NAME).read_text(encoding="utf-8"))
    assert report["status"] == "failed" and report["error"] == "RuntimeError: device lost"
    assert "device lost" in report["traceback"] and report["frames"] == {"count": 2, "ids": [0, 1]}
    assert report["material_stage"]["source_capture_run_id"] == "capture_test" and "timing" not in report
    assert [row["frame_id"] for row in _index(flight["out"])] == [0, 1]
    with pytest.raises(FileExistsError):
        rf.render_flight(flight["stage"], flight["source"], flight["out"])


# ========================================================================================================
# CALIBRATION AND TONE
# ========================================================================================================
def test_load_calibration_defaults_and_validation():
    resolved = rf.load_calibration()
    assert resolved["tone"] == {"type": "linear_clip"} and resolved["distant_unnormalized_factor"] == "usdlux"
    assert resolved["exposure_gain"] == pytest.approx(3.90625e-5 * 3.13498)
    assert resolved["source"] == rf.DEFAULT_CALIBRATION["source"] and "source" in resolved["defaults_used"]
    named = {"schema": rf.CALIBRATION_SCHEMA, "source": "unit test"}
    given = rf.load_calibration({**named, "exposure_gain": 1e-4, "lamp_intensity_mode": {"candela": 5000.0}})
    assert given["lamp_intensity_mode"] == {"candela": 5000.0} and "exposure_gain" not in given["defaults_used"]
    assert given["source"] == "unit test" and "source" not in given["defaults_used"]
    for unnamed in ({"exposure_gain": 1e-4}, {"schema": rf.CALIBRATION_SCHEMA}, {**named, "source": " "},
                    {**named, "source": 7}, {"source": "unit test"}):
        with pytest.raises(ValueError):
            rf.load_calibration(unnamed)
    for bad in ({"schema": "other"}, {"gain": 1.0}, {"exposure_gain": 0.0}, {"exposure_gain": True},
                {"tone": {"type": "aces"}}, {"tone": {"type": "lut", "lut": [[1.0, 0.0], [0.5, 255.0]]}},
                {"tone": {"type": "lut", "lut": [[0.0, 0.0], [1.0, 300.0]]}}, {"ambient_rgb": [1.0]},
                {"ambient_rgb": 0.1}):
        with pytest.raises(ValueError):
            rf.load_calibration({**named, **bad})


def test_tone_map_linear_clip_and_luts():
    hdr = np.array([[[0.0, 0.5, 1.2], [-0.1, 0.25, 2.0]]], dtype=np.float16)
    assert rf.tone_map(hdr, {"type": "linear_clip"}).tolist() == [[[0, 128, 255], [0, 64, 255]]]
    shared = {"type": "lut", "lut": [[0.0, 0.0], [1.0, 100.0], [2.0, 255.0]]}
    assert rf.tone_map(hdr, shared).tolist() == [[[0, 50, 131], [0, 25, 255]]]
    per_channel = {"type": "lut", "lut": [[[0.0, 0.0], [1.0, 255.0]], [[0.0, 10.0], [1.0, 10.0]],
                                          [[0.0, 0.0], [4.0, 255.0]]]}
    assert rf.tone_map(hdr, per_channel).tolist() == [[[0, 10, 77], [0, 10, 128]]]


# ========================================================================================================
# CAMERA: RECORDED POSE TO RENDERER BASIS AND PROJECTION
# ========================================================================================================
def test_camera_view_uses_the_recorded_matrix_and_checks_optics():
    camera_world = CAMERA_IN_BODY @ body_matrix(_pose(1))
    view = rf.camera_view(1, camera_world, OPTICS, WIDTH, HEIGHT, 1.0)
    eye, axes = arm.camera_frame(view, [0.0, 0.0, 1.0])
    assert np.allclose(eye, camera_world[3, :3]) and np.allclose(axes, camera_world[:3, :3])
    assert view["horizontal_aperture_mm"] == pytest.approx(8.5008)
    with pytest.raises(ValueError, match="rows"):
        rf.camera_view(1, camera_world, OPTICS, WIDTH, HEIGHT + 2, 1.0)
    with pytest.raises(ValueError, match="offsets"):
        rf.camera_view(1, camera_world, {**OPTICS, "vertical_aperture_offset": 0.01}, WIDTH, HEIGHT, 1.0)


def test_clip_projects_the_optical_axis_to_the_image_centre_like_the_look_at_view():
    camera_world = CAMERA_IN_BODY @ body_matrix(_pose(1))
    right, up, back, eye = camera_world[0, :3], camera_world[1, :3], camera_world[2, :3], camera_world[3, :3]
    points = np.stack([eye - 5 * back, eye - 5 * back + 0.5 * right, eye - 5 * back + 0.5 * up])
    renderer = arm.Renderer.__new__(arm.Renderer)
    renderer.torch, renderer.device, renderer.stage_up = torch, torch.device("cpu"), [0.0, 0.0, 1.0]
    renderer.pos = torch.tensor(points, dtype=torch.float32)

    matrix_view = rf.camera_view(1, camera_world, OPTICS, WIDTH, HEIGHT, 1.0)
    clip, _, intrinsics = renderer._clip(matrix_view, WIDTH, HEIGHT, 0.1, 1e6)
    x, y = arm.Renderer.pixel_coords(clip, WIDTH, HEIGHT)
    assert (float(x[0]), float(y[0])) == pytest.approx((WIDTH / 2, HEIGHT / 2), abs=1e-3)
    assert float(x[1]) > WIDTH / 2 and float(y[1]) == pytest.approx(HEIGHT / 2, abs=1e-3)
    assert float(y[2]) < HEIGHT / 2 and float(x[2]) == pytest.approx(WIDTH / 2, abs=1e-3)
    assert intrinsics["fx"] == pytest.approx(intrinsics["fy"], rel=1e-9)

    look_at_view = {key: value for key, value in matrix_view.items() if key != "camera_to_world"}
    look_at_view.update(position=eye.tolist(), look_at=(eye - back).tolist(), up=up.tolist())
    assert torch.allclose(renderer._clip(look_at_view, WIDTH, HEIGHT, 0.1, 1e6)[0], clip, atol=1e-4)


# ========================================================================================================
# CPU STAND-IN FOR NVDIFFRAST: PIXEL CENTRES, BOTTOM ROW FIRST, NEAREST Z/W WINS
# ========================================================================================================
def _rasterize(context, clip, tri, resolution, grad_db=False):
    """nvdiffrast.rasterize's output convention on the CPU: (u, v, z/w, triangle index + 1) per pixel centre.

    Row 0 is clip y = -1 (OpenGL, bottom first), pixel centres sit at half-integers, the smallest z/w in [-1, 1]
    wins, and (u, v) are perspective-correct weights of corners 0 and 1.
    """
    height, width = resolution
    clip = clip[0].double()
    rast = torch.zeros(height, width, 4, dtype=torch.float64)
    nearest = torch.full((height, width), float("inf"), dtype=torch.float64)
    ys = 2 * (torch.arange(height, dtype=torch.float64) + 0.5) / height - 1
    xs = 2 * (torch.arange(width, dtype=torch.float64) + 0.5) / width - 1
    py, px = torch.meshgrid(ys, xs, indexing="ij")
    for index, corners in enumerate(tri.long()):
        w = clip[corners, 3]
        if bool((w <= 0).any()):
            continue
        ndc = clip[corners, :3] / w[:, None]
        (x0, y0), (x1, y1), (x2, y2) = ndc[:, :2].tolist()
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-15:
            continue
        b1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / area
        b2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / area
        screen = torch.stack([1 - b1 - b2, b1, b2])
        z = (screen * ndc[:, 2, None, None]).sum(0)
        wins = (screen >= 0).all(0) & (z.abs() <= 1) & (z < nearest)
        weights = screen / w[:, None, None]
        weights = weights / weights.sum(0)
        nearest = torch.where(wins, z, nearest)
        for channel, value in enumerate((weights[0], weights[1], z, torch.full_like(z, index + 1.0))):
            rast[..., channel] = torch.where(wins, value, rast[..., channel])
    return rast[None].float(), None


def _interpolate(attr, rast, tri, rast_db=None, diff_attrs=None):
    """nvdiffrast.interpolate on the CPU: u a0 + v a1 + (1 - u - v) a2 of the covering triangle, 0 elsewhere.

    With diff_attrs the image-space derivatives come back as zeros of nvdiffrast's shape (two per attribute).
    """
    values = attr[0] if attr.dim() == 3 else attr
    ids = rast[0, ..., 3].long() - 1
    corners = tri.long()[ids.clamp(min=0)]
    u, v = rast[0, ..., 0:1], rast[0, ..., 1:2]
    out = u * values[corners[..., 0]] + v * values[corners[..., 1]] + (1 - u - v) * values[corners[..., 2]]
    out = (out * (ids >= 0)[..., None])[None]
    return out, (torch.zeros(*out.shape[:-1], 2 * out.shape[-1]) if diff_attrs else None)


def _texture(tex, uv, uv_da=None, mip=None, filter_mode="auto", boundary_mode="wrap"):
    """nvdiffrast.texture on the CPU: the nearest level-0 texel, repeating, row 0 of tex at v = 0; checks the call
    against nvdiffrast's mip-mapped contract (uv_da and a custom stack of the right sizes)."""
    assert tex.dim() == 4 and uv.dim() == 4 and uv.shape[-1] == 2 and boundary_mode == "wrap"
    if "mipmap" in filter_mode:
        assert uv_da.shape == (*uv.shape[:-1], 4) and isinstance(mip, list) and mip[-1].shape[1:3] == (1, 1)
    height, width = tex.shape[1:3]
    x = (torch.remainder(uv[..., 0], 1.0) * width).long().clamp(max=width - 1)
    y = (torch.remainder(uv[..., 1], 1.0) * height).long().clamp(max=height - 1)
    return tex[0][y, x]


def _stub_nvdiffrast(monkeypatch, map_px):
    stub = types.SimpleNamespace(RasterizeCudaContext=lambda device=None: None, rasterize=_rasterize,
                                 interpolate=_interpolate, texture=_texture)
    monkeypatch.setitem(sys.modules, "nvdiffrast", types.SimpleNamespace(torch=stub))
    monkeypatch.setitem(sys.modules, "nvdiffrast.torch", stub)
    for name in ("SHADOW_MAP_PX", "WIDE_SHADOW_MAP_PX", "SPOT_SHADOW_MAP_PX", "INSPECTOR_SHADOW_MAP_PX"):
        monkeypatch.setattr(arm, name, map_px)


def _cpu_scene(triangles, lights, inspector_tri):
    """A Renderer scene of grey, shadow-casting triangles with z-up normals."""
    count = len(triangles)
    return {"positions": np.asarray(triangles, dtype=np.float32),
            "normals": np.tile(np.float32([0, 0, 1]), (count, 3, 1)),
            "uvs": np.zeros((count, 3, 2), np.float32), "has_uv": np.zeros(count, np.float32),
            "material_ids": np.zeros(count, np.int64), "instance_ids": np.arange(count),
            "casts_shadows": np.ones(count, bool), "inspector_tri": np.asarray(inspector_tri, bool),
            "materials": [arm._material_fallback((0.5, 0.5, 0.5))],
            "instances": [{"class": "spacecraft_bus"} for _ in range(count)], "classes": {"spacecraft_bus": 1},
            "lights": lights, "meters_per_unit": 1.0, "up_axis": "Z"}


def _distant_light(prim, toward, angle_deg):
    return {"prim": prim, "type": "distant", "intensity": 1000.0, "exposure": 0.0, "color": [1.0, 1.0, 1.0],
            "diffuse": 1.0, "specular": 1.0, "normalize": True, "shadow_enable": True, "angle_deg": angle_deg,
            "toward_light": list(toward)}


def _lamp_light(world_matrix):
    return {"prim": LAMP, "type": "sphere", "intensity": 1.0, "exposure": 0.0, "color": [1.0, 1.0, 1.0],
            "diffuse": 1.0, "specular": 1.0, "normalize": True, "shadow_enable": True, "radius": 0.1,
            "treat_as_point": True, "cone_angle_deg": 22.0, "cone_softness": 0.3, "focus": 0.0,
            "photometric_power": 1000.0, "world_matrix": np.asarray(world_matrix).tolist()}


def _square(x0, x1, y0, y1, z):
    return [[[x0, y0, z], [x1, y0, z], [x1, y1, z]], [[x0, y0, z], [x1, y1, z], [x0, y1, z]]]


# ========================================================================================================
# SHADOW-MAP CONVENTIONS: DEPTH ALONG THE LIGHT, TEXEL MAPPING AND ROW ORDER, SPOT DISTANCE
# ========================================================================================================
# A receiver floor at z = 0 and an off-centre blocker at z = 1.5 over x 0.1-0.7, y 0-0.6. Each probe has three
# mirror images that must stay lit, so a sign or row flip in the map-to-texel mapping shows as a wrong shadow.
SHADOW_PX = 128
BLOCKER = _square(0.1, 0.7, 0.0, 0.6, 1.5)


@pytest.fixture
def shadow_renderer(monkeypatch):
    _stub_nvdiffrast(monkeypatch, SHADOW_PX)
    lights = [_distant_light(SUN, (0.0, 0.0, 1.0), 0.53), _distant_light("/World/Fill", (0.0, 0.0, 1.0), 10.0),
              _lamp_light(_translation(0.0, 0.0, 3.0))]
    triangles = _square(-1.5, 1.5, -1.5, 1.5, 0.0) + BLOCKER
    return arm.Renderer(_cpu_scene(triangles, lights, [False] * 4), torch.device("cpu"))


def _visibility(renderer, light_index, points):
    p = torch.tensor(points, dtype=torch.float32)
    return renderer._light_visibility(renderer.lights[light_index], renderer.shadows[light_index], p,
                                      torch.ones(len(p))).tolist()


def _mirrors(x, y):
    return [[x, y, 0.0], [-x, y, 0.0], [x, -y, 0.0], [-x, -y, 0.0]]


def test_ortho_map_stores_depth_along_the_light_with_inf_where_empty(shadow_renderer):
    shadow = shadow_renderer.shadows[0]["static"]
    depth = shadow["depth"]
    assert shadow["kind"] == "ortho" and depth.shape == (SHADOW_PX, SHADOW_PX)
    # the bounds' centre sits at z = 0.75 and the light travels down -Z: blocker -0.75, floor +0.75, corners empty
    assert torch.isinf(depth).any() and torch.isinf(depth[0, 0]) and torch.isinf(depth[-1, -1])
    finite = depth[torch.isfinite(depth)]
    assert float(finite.min()) == pytest.approx(-0.75, abs=1e-5)
    assert float(finite.max()) == pytest.approx(0.75, abs=1e-5)
    assert shadow_renderer.shadows[0]["inspector"] is None


def test_blocker_shadows_only_the_point_beneath_it_from_a_distant_light(shadow_renderer):
    assert shadow_renderer.shadows[0]["static"]["kernel_px"] <= 1.0
    assert _visibility(shadow_renderer, 0, _mirrors(0.4, 0.3)) == [0.0, 1.0, 1.0, 1.0]


def test_wide_light_has_a_soft_edge_and_a_dark_core(shadow_renderer):
    assert shadow_renderer.shadows[1]["static"]["kernel_px"] > 1.0
    assert _visibility(shadow_renderer, 1, _mirrors(0.4, 0.3)) == [0.0, 1.0, 1.0, 1.0]
    edge = _visibility(shadow_renderer, 1, [[0.4, 0.0, 0.0]])[0]
    assert 0.2 < edge < 0.8


def test_lamp_spot_map_stores_distance_along_its_axis_and_shadows_through_the_blocker(shadow_renderer):
    spot = shadow_renderer.shadows[2]["spot"]
    finite = spot["depth"][torch.isfinite(spot["depth"])]
    assert spot["kind"] == "spot" and float(finite.min()) == pytest.approx(1.5, abs=1e-4)
    assert float(finite.max()) == pytest.approx(3.0, abs=1e-4)
    # the ray from the lamp at (0, 0, 3) to (0.8, 0.6, 0) crosses z = 1.5 at the blocker's centre (0.4, 0.3)
    assert _visibility(shadow_renderer, 2, _mirrors(0.8, 0.6)) == [0.0, 1.0, 1.0, 1.0]


def test_light_subsets_add_up_to_every_light_and_leave_the_shadow_maps_alone(shadow_renderer):
    renderer = shadow_renderer
    view = {"name": "top", "position": [0.3, 0.2, 6.0], "look_at": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0],
            "focal_length_mm": 18.0, "horizontal_aperture_mm": 36.0}
    clip, eye, _ = renderer._clip(view, 16, 12, 0.1, 100.0)
    shadows = [dict(shadow) for shadow in renderer.shadows]
    every, _ = renderer._shade(clip, eye, 16, 12)
    assert float(every.max()) > 0 and renderer.model()["light_subset"] is None
    singles = []
    for light in renderer.lights:
        renderer.set_light_subset([light["prim"]])
        assert renderer.model()["light_subset"] == [light["prim"]]
        single, _ = renderer._shade(clip, eye, 16, 12)
        assert float(single.max()) > 0
        singles.append(single)
    assert torch.allclose(sum(singles), every, rtol=1e-5, atol=1e-6)
    renderer.set_light_subset([SUN, LAMP])
    assert torch.allclose(renderer._shade(clip, eye, 16, 12)[0], singles[0] + singles[2], rtol=1e-5, atol=1e-6)
    # No light: emission and ambient only, which the grey, non-emissive test material leaves black.
    renderer.set_light_subset([])
    assert renderer.model()["light_subset"] == [] and float(renderer._shade(clip, eye, 16, 12)[0].abs().max()) == 0
    renderer.set_light_subset(None)
    assert torch.equal(renderer._shade(clip, eye, 16, 12)[0], every)
    assert all(after is before for shadow, original in zip(renderer.shadows, shadows, strict=True)
               for after, before in zip(shadow.values(), original.values(), strict=True))
    with pytest.raises(ValueError, match="light subset"):
        renderer.set_light_subset(["/World/NoSuchLight"])


# ========================================================================================================
# RENDERER POSE UPDATES: INSPECTOR VERTICES, LAMPS AND SHADOW-MAP BOOKKEEPING
# ========================================================================================================
def _translation(x, y, z):
    matrix = np.eye(4)
    matrix[3, :3] = (x, y, z)
    return matrix


def _toward(direction):
    """A distant light's row-vector world matrix whose +Z row points toward the light."""
    z = np.asarray(direction, dtype=np.float64)
    x = np.cross([0.0, 1.0, 0.0] if abs(z[1]) < 0.9 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    matrix = np.eye(4)
    matrix[:3, :3] = np.stack([x, np.cross(z, x), z])
    return matrix


@pytest.fixture
def stub_renderer(monkeypatch):
    _stub_nvdiffrast(monkeypatch, 16)
    triangle = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    lights = [_distant_light(SUN, (1.0, 0.0, 0.0), 0.53), _lamp_light(_translation(37.0, 0.0, 1.0))]
    scene = _cpu_scene([triangle, [[x + 37.5, y, z] for x, y, z in triangle]], lights, [False, True])
    scene["instances"][1]["class"] = "UNLABELLED"
    scene["classes"]["UNLABELLED"] = 2
    return arm.Renderer(scene, torch.device("cpu"), class_family=[0, 4, 255])


def test_set_frame_moves_only_the_inspector_and_its_lamps(stub_renderer):
    renderer = stub_renderer
    assert len(renderer.tri_static) == 1 and len(renderer.tri_inspector) == 1
    assert renderer.shadows[0]["static"]["px"] == 16 and renderer.shadows[1]["spot"]["px"] == 16
    # the Inspector sits upstream of the target along the Sun's light, so it gets a caster map
    assert renderer.shadows[0]["inspector"] is not None
    json.dumps(renderer.model())

    # 45 degrees about Y, placed so the Inspector stays on the Sun's line through the target
    body = body_matrix([10.0, 0.0, 0.35, 0.0, math.sin(math.pi / 8), 0.0, math.cos(math.pi / 8)])
    lamp_world = _translation(0.5, 0.0, 1.2) @ body
    step = renderer.set_frame(np.linalg.inv(STAGE_INSPECTOR) @ body, {SUN: _toward([1.0, 0.0, 0.0]), LAMP: lamp_world})
    local = np.c_[np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64), np.ones(3)]
    assert np.allclose(renderer.pos[3:].numpy(), (local @ body)[:, :3], atol=1e-5)
    assert np.allclose(renderer.nrm[3:].numpy(), np.tile([0.0, 0.0, 1.0] @ body[:3, :3], (3, 1)), atol=1e-6)
    assert np.allclose(renderer.pos[:3].numpy(), local[:, :3])
    assert np.allclose(renderer.light_state[1]["position"].numpy(), lamp_world[3, :3], atol=1e-6)
    assert np.allclose(renderer.light_state[1]["axis"].numpy(), -lamp_world[2, :3], atol=1e-6)
    assert step["static_maps_rebuilt"] == 0 and step["inspector_maps"] == 1
    assert step["pose_update_ms"] >= 0 and step["shadow_update_ms"] >= 0

    # light from the far side: the Inspector is downstream of the target and casts nothing onto it
    step = renderer.set_frame(np.linalg.inv(STAGE_INSPECTOR) @ body, {SUN: _toward([-1.0, 0.0, 0.0]), LAMP: lamp_world})
    assert step["static_maps_rebuilt"] == 1 and step["inspector_maps"] == 0
    assert np.allclose(renderer.light_state[0]["toward"].numpy(), [-1.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="rigid"):
        renderer.set_frame(np.diag([2.0, 1.0, 1.0, 1.0]), {SUN: np.eye(4), LAMP: lamp_world})
    with pytest.raises(ValueError, match="no recorded world matrix"):
        renderer.set_frame(np.eye(4), {SUN: np.eye(4)})


# ========================================================================================================
# NORMAL MAPS ON THE CPU STAND-IN: TEXTURE ORIENTATION, MESH TANGENT FRAMES, TWO-SIDED FLIP AND INSPECTOR POSES
# ========================================================================================================
TILT = math.radians(30.0)
# Two texel rows, top row first: the top tilts toward +u, the bottom toward -u (8-bit levels).
TILTED_ROWS = [[[round(255 * (0.5 + 0.5 * math.sin(TILT))), 128, round(255 * (0.5 + 0.5 * math.cos(TILT)))]],
               [[round(255 * (0.5 - 0.5 * math.sin(TILT))), 128, round(255 * (0.5 + 0.5 * math.cos(TILT)))]]]
TOP_VIEW = {"name": "top", "position": [0.5, 0.5, 3.0], "look_at": [0.5, 0.5, 0.0], "up": [0.0, 1.0, 0.0],
            "focal_length_mm": 50.0, "horizontal_aperture_mm": 36.0}


def _normal_mapped(monkeypatch, png, *, normal_maps=True, inspector=False, toward=(0.0, 0.0, 1.0)):
    """A floor square over [0, 1]^2 at z = 0 with st = (x, y), its mesh tangents and one raw normal texture, lit by
    a sun from the direction toward."""
    _stub_nvdiffrast(monkeypatch, 16)
    toward = np.asarray(toward, dtype=np.float64) / np.linalg.norm(toward)
    scene = _cpu_scene(_square(0.0, 1.0, 0.0, 1.0, 0.0), [_distant_light(SUN, toward, 0.53)], [inspector] * 2)
    scene["uvs"], scene["has_uv"] = scene["positions"][..., :2].copy(), np.ones(2, np.float32)
    scene["tangents"] = arm.corner_tangents(scene["positions"], scene["normals"], scene["uvs"],
                                            np.array([[0, 1, 2], [0, 2, 3]]))
    scale, bias = material_stage.tangent_normal_decode("omnisurface", 1.0)
    scene["materials"][0]["textures"] = {"normal": arm.TextureRef(str(png), "rgb", scale, bias, False)}
    return arm.Renderer(scene, torch.device("cpu"), ssaa=1, normal_maps=normal_maps)


def _shading_normals(renderer, view):
    """Covered pixels' st and shading normals of one centre-sampled view."""
    buffers = renderer.stage_buffers(view, 16, 12, 0.1, 100.0)
    covered = buffers["triangle_id"] >= 0
    return buffers["uv"][covered], buffers["shading_normal"][covered]


def test_normal_texture_rows_follow_usd_st_and_tilt_along_the_mesh_tangent(monkeypatch, tmp_path):
    png = tmp_path / "tilted.png"
    Image.fromarray(np.asarray(TILTED_ROWS, dtype=np.uint8)).save(png)
    renderer = _normal_mapped(monkeypatch, png)
    assert renderer.normal_textures[str(png)]["size"] == [1, 2] and renderer.tan is not None
    st, normals = _shading_normals(renderer, TOP_VIEW)
    upper, lower = st[:, 1] > 0.55, st[:, 1] < 0.45
    assert upper.any() and lower.any()
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)
    # st v near 1 reads the image's top row (+u tilt), v near 0 its bottom row (-u tilt): 30 degrees each
    assert np.allclose(normals[upper], [math.sin(TILT), 0.0, math.cos(TILT)], atol=0.01)
    assert np.allclose(normals[lower], [-math.sin(TILT), 0.0, math.cos(TILT)], atol=0.01)
    # From below, the perturbed normal is turned toward the viewer as a whole.
    below = {**TOP_VIEW, "position": [0.5, 0.5, -3.0]}
    st, normals = _shading_normals(renderer, below)
    assert np.allclose(normals[st[:, 1] > 0.55], [-math.sin(TILT), 0.0, -math.cos(TILT)], atol=0.01)
    model = renderer.model()
    json.dumps(model)
    assert model["normal_maps"] is True
    assert model["normal_mapping"]["textures"] == [{"path": str(png), "sha256": file_sha256(png), "srgb": False,
                                                    "size": [1, 2], "mip_levels": 1}]
    assert model["normal_mapping"]["device_copies"] == 1
    assert {"shadows", "view_hemisphere"} <= set(model["normal_mapping"])
    assert "geometry_normal_roughness_strength" in model["normal_mapping"]["not_modelled"]
    assert any("per-vertex tangents" in change for change in model["changes_from_arm_v1"])


def test_normal_maps_off_or_flat_leave_the_interpolated_normal(monkeypatch, tmp_path):
    tilted, flat = tmp_path / "tilted.png", tmp_path / "flat.png"
    Image.fromarray(np.asarray(TILTED_ROWS, dtype=np.uint8)).save(tilted)
    Image.fromarray(np.full((4, 4, 3), (128, 128, 255), dtype=np.uint8)).save(flat)
    off = _normal_mapped(monkeypatch, tilted, normal_maps=False)
    assert off.normal_textures == {} and off.tan is None and off.model()["normal_mapping"] is None
    assert np.allclose(_shading_normals(off, TOP_VIEW)[1], [0.0, 0.0, 1.0], atol=1e-6)
    # 8-bit 128 is 0.502, so a flat map tilts by a fraction of a degree only
    assert np.allclose(_shading_normals(_normal_mapped(monkeypatch, flat), TOP_VIEW)[1], [0.0, 0.0, 1.0], atol=0.01)
    # An sRGB-tagged map is decoded per texel before its mip chain: 128 reads 0.216, so x and y decode to -0.57 and
    # +0.57 (green toward -v) and the flat map tilts by about 39 degrees, as RTX shows an unauthored membrane map.
    srgb = off._normal_texture(arm.TextureRef(str(flat), "rgb", (2, -2, 2, 1), (-1, 1, -1, 0), True))
    level = ((128 / 255 + 0.055) / 1.055) ** 2.4
    assert np.allclose(srgb["tex"].numpy(), [level, level, 1.0], atol=1e-6)
    assert np.allclose(srgb["mip"][-1].numpy(), [level, level, 1.0], atol=1e-6)
    with pytest.raises(ValueError, match="rgb output"):
        off._normal_texture(arm.TextureRef(str(flat), "r", (2, -2, 2, 1), (-1, 1, -1, 0), False))


def test_set_frame_turns_the_inspector_tangents_like_its_normals(monkeypatch, tmp_path):
    png = tmp_path / "tilted.png"
    Image.fromarray(np.asarray(TILTED_ROWS, dtype=np.uint8)).save(png)
    renderer = _normal_mapped(monkeypatch, png, inspector=True)
    assert np.allclose(renderer.tan.numpy(), [1.0, 0.0, 0.0, 1.0])
    quarter = np.eye(4)
    quarter[:3, :3] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]   # +x turns to +y (row vectors)
    quarter[3, :3] = (2.0, 0.0, 0.0)
    renderer.set_frame(quarter, {SUN: _toward([0.0, 0.0, 1.0])})
    assert np.allclose(renderer.tan.numpy(), [0.0, 1.0, 0.0, 1.0], atol=1e-6)
    assert np.allclose(renderer.nrm.numpy(), [0.0, 0.0, 1.0], atol=1e-6)
    assert np.allclose(renderer.inspector_stage_tan.numpy(), [1.0, 0.0, 0.0, 1.0])


def _uniform_png(path, tilt_deg):
    """A 4 x 4 raw normal texture whose every texel tilts by tilt_deg toward +u (negative: toward -u)."""
    tilt = math.radians(tilt_deg)
    texel = [round(255 * (0.5 + 0.5 * math.sin(tilt))), 128, round(255 * (0.5 + 0.5 * math.cos(tilt)))]
    Image.fromarray(np.full((4, 4, 3), texel, dtype=np.uint8)).save(path)
    return path


def _recorded_slopes(renderer, view):
    """The slopes the shadow test receives during one centre-sampled shading pass of the view."""
    slopes, original = [], renderer._visibility

    def recording(shadow, points, slope):
        slopes.append(slope.clone())
        return original(shadow, points, slope)

    renderer._visibility = recording
    clip, eye, _ = renderer._clip(view, 16, 12, 0.1, 100.0)
    renderer._shade(clip, eye, 16, 12)
    return torch.cat(slopes)


def test_the_shadow_bias_follows_the_geometric_normal_not_the_normal_map(monkeypatch, tmp_path):
    png = _uniform_png(tmp_path / "toward_light.png", 30.0)
    toward = (math.sin(math.radians(40.0)), 0.0, math.cos(math.radians(40.0)))
    mapped = _normal_mapped(monkeypatch, png, toward=toward)
    plain = _normal_mapped(monkeypatch, png, normal_maps=False, toward=toward)
    # The map tilts every pixel 30 degrees toward the sun, to 10 degrees from it ...
    normals = _shading_normals(mapped, TOP_VIEW)[1]
    assert np.allclose(normals @ np.asarray(toward), math.cos(math.radians(10.0)), atol=0.01)
    # ... but the shadow test sees the sheet's own 40-degree slope, exactly as without the map.
    slopes = _recorded_slopes(mapped, TOP_VIEW)
    assert len(slopes) and torch.equal(slopes, _recorded_slopes(plain, TOP_VIEW))
    assert torch.allclose(slopes, torch.full_like(slopes, math.tan(math.radians(40.0))), atol=1e-4)


def test_a_wrinkle_tilted_toward_a_sun_behind_its_sheet_stays_unlit(monkeypatch, tmp_path):
    png = _uniform_png(tmp_path / "toward_light.png", 30.0)
    # The sun is 10 degrees below the sheet's horizon on the +u side; the camera looks at the other face.
    toward = (math.cos(math.radians(10.0)), 0.0, -math.sin(math.radians(10.0)))
    buffers = _normal_mapped(monkeypatch, png, toward=toward).stage_buffers(TOP_VIEW, 16, 12, 0.1, 100.0)
    covered = buffers["triangle_id"] >= 0
    # The perturbed normal faces the sun, and the sheet's own depth would pass its shadow map ...
    assert covered.any() and (buffers["shading_normal"][covered] @ np.asarray(toward) > 0.3).all()
    # ... but the sheet faces away from it: no visibility and no sunlight.
    assert np.all(buffers["sun_visibility"][covered] == 0.0)
    assert np.all(buffers["diffuse"][covered] == 0.0) and np.all(buffers["specular"][covered] == 0.0)


GRAZING = math.radians(80.0)
# Every pixel sees the floor from about 80 degrees off its normal, from the +u side.
GRAZING_VIEW = {"name": "grazing", "position": [0.5 + 6 * math.sin(GRAZING), 0.5, 6 * math.cos(GRAZING)],
                "look_at": [0.5, 0.5, 0.0], "up": [0.0, 0.0, 1.0], "focal_length_mm": 120.0,
                "horizontal_aperture_mm": 36.0}


def _grazing(renderer):
    """Covered pixels' n.v and specular radiance (summed over RGB) seen from GRAZING_VIEW."""
    buffers = renderer.stage_buffers(GRAZING_VIEW, 24, 24, 0.1, 100.0)
    covered = buffers["triangle_id"] >= 0
    st = buffers["uv"][covered]   # st = (x, y) on the z = 0 floor, so it is the world point too
    view = np.asarray(GRAZING_VIEW["position"]) - np.c_[st, np.zeros(len(st))]
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    return (buffers["shading_normal"][covered] * view).sum(1), buffers["specular"][covered].sum(1)


def test_a_mapped_normal_facing_away_from_a_grazing_camera_is_bent_back_into_view(monkeypatch, tmp_path):
    png = _uniform_png(tmp_path / "away.png", -80.0)
    # The sun sits at the floor's mirror direction for this camera: the map-off highlight.
    toward = (-math.sin(GRAZING), 0.0, math.cos(GRAZING))
    plain_nv, plain_specular = _grazing(_normal_mapped(monkeypatch, png, normal_maps=False, toward=toward))
    nv, specular = _grazing(_normal_mapped(monkeypatch, png, toward=toward))
    assert len(nv) > 10 and np.all(plain_nv > 0.1)
    # The 80-degree tilt away would put the shading normal 160 degrees from the view; bent, n.v is about 0.02 ...
    assert np.all(nv >= 0.019) and np.all(nv < 0.1)
    # ... and its specular stays finite and of the unperturbed highlight's order: a grazing view, no firefly (a
    # clamped n.v would allow 1 / k = 8 x at this roughness; the bent normal's smaller n.v gives about 1.4 x).
    assert np.isfinite(specular).all() and 0 < specular.max() <= 1.5 * plain_specular.max()
    # Unbent, the normal faces away and the texel shades almost black.
    monkeypatch.setattr(arm, "MIN_MAPPED_N_DOT_V", -2.0)
    raw_nv, raw_specular = _grazing(_normal_mapped(monkeypatch, png, toward=toward))
    assert np.all(raw_nv < -0.9) and raw_specular.max() < 0.05 * plain_specular.max()


def test_normal_maps_with_the_same_bytes_share_one_device_copy(monkeypatch, tmp_path):
    first, second = _uniform_png(tmp_path / "membrane_a.png", 20.0), tmp_path / "membrane_b.png"
    second.write_bytes(first.read_bytes())
    _stub_nvdiffrast(monkeypatch, 16)
    scene = _cpu_scene(_square(0.0, 1.0, 0.0, 1.0, 0.0), [_distant_light(SUN, (0.0, 0.0, 1.0), 0.53)], [False] * 2)
    scene["uvs"], scene["has_uv"] = scene["positions"][..., :2].copy(), np.ones(2, np.float32)
    scene["tangents"] = arm.corner_tangents(scene["positions"], scene["normals"], scene["uvs"],
                                            np.array([[0, 1, 2], [0, 2, 3]]))
    scale, bias = material_stage.tangent_normal_decode("omnisurface", 1.0)
    scene["material_ids"] = np.array([0, 1])
    scene["materials"] = [{**arm._material_fallback((0.5, 0.5, 0.5)),
                           "textures": {"normal": arm.TextureRef(str(path), "rgb", scale, bias, False)}}
                          for path in (first, second)]
    cpu = torch.device("cpu")
    renderer = arm.Renderer(scene, cpu, ssaa=1, normal_maps=True)
    assert renderer.normal_textures[str(first)]["tex"] is renderer.normal_textures[str(second)]["tex"]
    mapping = renderer.model()["normal_mapping"]
    assert mapping["device_copies"] == 1 and [entry["path"] for entry in mapping["textures"]] == [str(first),
                                                                                                  str(second)]
    assert {entry["sha256"] for entry in mapping["textures"]} == {file_sha256(first)}
    # The same bytes read as sRGB decode differently, so they get their own device copy.
    scene["materials"][1]["textures"]["normal"] = arm.TextureRef(str(second), "rgb", scale, bias, True)
    mixed = arm.Renderer(scene, cpu, ssaa=1, normal_maps=True)
    assert mixed.normal_textures[str(first)]["tex"] is not mixed.normal_textures[str(second)]["tex"]
    assert [entry["srgb"] for entry in mixed.model()["normal_mapping"]["textures"]] == [False, True]
    assert mixed.model()["normal_mapping"]["device_copies"] == 2
    # Normal maps need the mesh tangents, which extract() only computes when asked; without maps none is needed.
    scene["materials"][1]["textures"]["normal"] = arm.TextureRef(str(second), "rgb", scale, bias, False)
    scene["tangents"] = None
    with pytest.raises(ValueError, match="tangents=True"):
        arm.Renderer(scene, cpu, ssaa=1, normal_maps=True)
    assert arm.Renderer(scene, cpu, ssaa=1).tan is None
