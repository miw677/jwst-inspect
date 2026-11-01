"""Domain randomization of the Raster: the configuration, reproducible draws, applying and restoring a draw on the
Renderer (on the CPU stand-in for nvdiffrast), and the per-flight driver end to end, whose output with nothing
randomized equals render_flight's frame byte for byte."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from G2_benchmark.capture.pose_restore import frame_pose  # noqa: E402
from G2_benchmark.capture.pose_rows import pose_rows  # noqa: E402
from G2_benchmark.dataset.variants import read_variants  # noqa: E402
from G2_benchmark.raster import nvdiffrast_capture as arm  # noqa: E402
from G2_benchmark.raster import randomize as R  # noqa: E402
from G2_benchmark.raster import render_flight as rf  # noqa: E402
from tests.G2_benchmark.test_render_flight_cpu import (  # noqa: E402
    INSPECTOR, LAMP, MANIFEST, STAGE_INSPECTOR, SUN, _cpu_scene, _distant_light, _lamp_light, _row, _square,
    _stub_nvdiffrast, _translation, _write_receipt)


FILL = "/World/envs/env_0/Environment/InspectionFillPositiveZ"
IDENTITY = {"sun_direction_deg": 0.0, "sun_intensity_scale": [1.0, 1.0], "fill_intensity_scale": [1.0, 1.0],
            "fill_specular_scale": [1.0, 1.0],
            "lamp_intensity_scale": [1.0, 1.0], "light_color_jitter": 0.0, "ambient_fraction": [0.0, 0.0],
            "roughness_scale": [1.0, 1.0], "metallic_resample_p": 0.0, "base_color_scale": [1.0, 1.0],
            "base_color_jitter": 0.0, "exposure_scale": [1.0, 1.0]}
GOLD = {**arm._material_fallback((1.0, 0.6557, 0.2219)), "metallic": 1.0, "roughness": 0.08}
GREY = arm._material_fallback((0.5, 0.5, 0.5))
TOP = {"name": "top", "position": [0.2, 0.1, 6.0], "look_at": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0],
       "focal_length_mm": 18.0, "horizontal_aperture_mm": 36.0}


# ========================================================================================================
# CONFIGURATION AND DRAWS
# ========================================================================================================
def test_defaults_resolve_and_every_range_is_checked(tmp_path):
    config = R.load_randomization()
    assert {key: config[key] for key in R.DEFAULT_RANDOMIZATION} == R.DEFAULT_RANDOMIZATION
    assert config["file"] is None and len(config["sha256"]) == 64
    path = tmp_path / "dr.json"
    path.write_text(json.dumps({"schema": R.SCHEMA, "sun_direction_deg": 10}), encoding="utf-8")
    from_file = R.load_randomization(path)
    assert from_file["file"] == str(path) and from_file["sun_direction_deg"] == 10.0
    assert from_file["sha256"] != config["sha256"]
    assert R.load_randomization(from_file)["sha256"] == from_file["sha256"]       # a resolved config reloads as itself
    for bad, match in (({"sun_scale": [1, 2]}, "unknown"), ({"schema": "other"}, "schema"),
                       ({"roughness_scale": [0.0, 2.0]}, "0 < low"), ({"lamp_intensity_scale": [2.0, 1.0]}, "low <="),
                       ({"ambient_fraction": [-0.1, 0.0]}, "0 <= low"), ({"fill_specular_scale": [0.5, 0.2]}, "0 <= low"),
                       ({"sun_direction_deg": 90}, r"\[0, 90\)"),
                       ({"light_color_jitter": 1.0}, r"\[0, 1\)"), ({"metallic_resample_p": 1.5}, r"\[0, 1\]"),
                       ({"exposure_scale": [1.0]}, "pair"), ({"base_color_jitter": True}, "number"),
                       ({"roughness_floor": 0.01}, "roughness_floor")):
        with pytest.raises(ValueError, match=match):
            R.load_randomization(bad)


def _lights():
    return [_distant_light(SUN, (0.3, 0.2, 0.93), 0.53), _distant_light(FILL, (0.0, 0.0, 1.0), 10.0),
            _lamp_light(_translation(0.0, 0.0, 3.0))]


def test_draws_repeat_per_frame_and_variant_and_stay_in_their_ranges():
    config, lights, materials = R.load_randomization(), _lights(), [GOLD, GREY]
    first = R.draw_variant(config, lights, materials, R.variant_rng(50, "capture_x", 7, 1))
    assert first == R.draw_variant(config, lights, materials, R.variant_rng(50, "capture_x", 7, 1))
    assert first != R.draw_variant(config, lights, materials, R.variant_rng(50, "capture_x", 7, 2))
    assert first != R.draw_variant(config, lights, materials, R.variant_rng(50, "capture_y", 7, 1))
    assert [entry["kind"] for entry in first["lights"]] == ["sun", "fill", "lamp"]
    for variant in range(1, 200):
        draw = R.draw_variant(config, lights, materials, R.variant_rng(50, "capture_x", 7, variant))
        sun, fill, lamp = draw["lights"]
        assert 0.0 <= sun["turn_deg"] <= 30.0 + 1e-9 and 0.0 <= sun["azimuth_deg"] < 360.0
        assert 0.5 <= sun["intensity_scale"] <= 2.0 and 0.25 <= fill["intensity_scale"] <= 2.0
        assert 0.25 <= lamp["intensity_scale"] <= 2.0 and "turn_deg" not in fill and "turn_deg" not in lamp
        assert 0.0 <= fill["specular_scale"] <= 1.5 and "specular_scale" not in sun and "specular_scale" not in lamp
        assert all(0.9 <= value <= 1.1 for entry in draw["lights"] for value in entry["color_scale"])
        gold, grey = draw["materials"]
        assert 0.035 <= gold["roughness"] <= 0.16 + 1e-12 and 0.05 - 1e-12 <= grey["roughness"] <= 1.0
        assert 0.0 <= gold["metallic"] <= 1.0 and all(0.0 <= c <= 1.0 for c in gold["base_color"])
        assert 0.0 <= draw["ambient_fraction"] <= 0.05 and draw["exposure_scale"] == 1.0


def test_every_drawn_number_is_a_python_float():
    """A numpy float64 would turn the Renderer's float32 constants into float64 and stop the shading pass."""
    draw = R.draw_variant(R.load_randomization(), _lights(), [GOLD, GREY], R.variant_rng(50, "capture_x", 7, 1))

    def numbers(value):
        if isinstance(value, dict):
            return [n for item in value.values() for n in numbers(item)]
        if isinstance(value, list):
            return [n for item in value for n in numbers(item)]
        return [] if isinstance(value, (str, int)) else [value]

    found = numbers(draw)
    assert found and all(type(value) is float for value in found)


def test_narrowing_one_range_moves_no_other_draw():
    lights, materials = _lights(), [GOLD, GREY]
    wide = R.draw_variant(R.load_randomization(), lights, materials, R.variant_rng(50, "capture_x", 3, 2))
    still = R.draw_variant(R.load_randomization({"sun_direction_deg": 0.0, "metallic_resample_p": 0.0}), lights,
                           materials, R.variant_rng(50, "capture_x", 3, 2))
    assert still["lights"][0]["turn_deg"] == 0.0
    assert [entry["intensity_scale"] for entry in still["lights"]] == [entry["intensity_scale"] for entry in wide["lights"]]
    assert [m["roughness"] for m in still["materials"]] == [m["roughness"] for m in wide["materials"]]
    assert [m["metallic"] for m in still["materials"]] == [GOLD["metallic"], GREY["metallic"]]
    assert still["ambient_fraction"] == wide["ambient_fraction"]


def test_nothing_randomized_draws_the_nominal_values_exactly():
    draw = R.draw_variant(R.load_randomization(IDENTITY), _lights(), [GOLD, GREY],
                          R.variant_rng(50, "capture_x", 0, 1))
    assert all(entry["intensity_scale"] == 1.0 and entry["color_scale"] == [1.0, 1.0, 1.0] for entry in draw["lights"])
    assert draw["lights"][0]["turn_deg"] == 0.0 and draw["lights"][1]["specular_scale"] == 1.0
    for entry, material in zip(draw["materials"], (GOLD, GREY), strict=True):
        assert entry["roughness"] == material["roughness"] and entry["metallic"] == material["metallic"]
        assert entry["base_color"] == [float(c) for c in material["diffuseColor"]]
    assert draw["ambient_fraction"] == 0.0 and draw["exposure_scale"] == 1.0


def test_randomized_roughness_never_goes_below_the_floor_that_keeps_the_lobe_finite():
    """At roughness below about 0.0316 the GGX term rounds to 0 in float32 at a highlight's centre (a NaN mirror pixel,
    2026-10-31); the floor keeps every randomized value above it, and a factor of 1 keeps any nominal value."""
    glass = {**GREY, "roughness": 0.015}                                    # the Inspector's lens glass
    config = R.load_randomization()
    floored = 0
    for variant in range(1, 400):
        draw = R.draw_variant(config, _lights(), [GOLD, glass], R.variant_rng(50, "capture_x", 0, variant))
        assert all(entry["roughness"] >= config["roughness_floor"] for entry in draw["materials"])
        floored += draw["materials"][0]["roughness"] == config["roughness_floor"]
    assert floored > 0 and R.ROUGHNESS_FLOOR_MIN ** 4 > 1e-6                 # alpha^2 clear of float32's step
    nominal = R.draw_variant(R.load_randomization(IDENTITY), _lights(), [GOLD, glass], R.variant_rng(50, "c", 0, 1))
    assert nominal["materials"][1]["roughness"] == 0.015


def test_a_non_finite_pixel_fails_the_variant_loudly(tmp_path):
    hdr = np.ones((4, 5, 3), dtype=np.float16)
    hdr[1, 2, 0] = np.nan
    (tmp_path / "frame_000003").mkdir()
    record = {"frame_id": 3, "variant": 2, "file": "frame_000003/rgb_raster_dr02.png", "timings": {}}
    with pytest.raises(RuntimeError, match="frame 3 variant 2: 1 pixels are not finite"):
        R._write_variant(tmp_path, record, hdr, np.zeros((4, 5), dtype=np.uint8), {"type": "linear_clip"})
    assert not (tmp_path / record["file"]).exists()


def test_textured_inputs_keep_their_texture():
    textured = {**GREY, "textures": {"roughness": object(), "diffuseColor": object(), "normal": object()}}
    draw = R.draw_variant(R.load_randomization(), _lights(), [textured], R.variant_rng(1, "c", 0, 1))
    assert set(draw["materials"][0]) == {"index", "metallic"}


def test_turned_moves_a_direction_by_the_drawn_angle():
    for direction in ((0.3, 0.2, 0.93), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)):
        unit = np.asarray(direction) / np.linalg.norm(direction)
        for turn, azimuth in ((0.0, 0.0), (12.5, 40.0), (30.0, 300.0)):
            out = R.turned(direction, turn, azimuth)
            assert math.isclose(np.linalg.norm(out), 1.0, abs_tol=1e-12)
            assert math.degrees(math.acos(min(1.0, float(out @ unit)))) == pytest.approx(turn, abs=1e-6)


def test_cap_angles_spread_over_the_cap_area():
    angles = np.array([R._cap_angle_deg(u, 30.0) for u in np.linspace(0.0, 1.0, 1001)])
    assert angles[0] == 0.0 and angles[-1] == pytest.approx(30.0)
    # uniform over the area: the median angle sits where the cap's area is halved, not at 15 degrees
    half = math.degrees(math.acos(1.0 - 0.5 * (1.0 - math.cos(math.radians(30.0)))))
    assert np.median(angles) == pytest.approx(half, abs=0.05) and half > 15.0


# ========================================================================================================
# APPLY AND RESTORE ON THE RENDERER (CPU STAND-IN)
# ========================================================================================================
@pytest.fixture
def scene_renderer(monkeypatch):
    """A gold floor under a grey blocker, lit by a Sun, a wide fill and a lamp, on the CPU stand-in."""
    _stub_nvdiffrast(monkeypatch, 64)
    triangles = _square(-1.5, 1.5, -1.5, 1.5, 0.0) + _square(0.1, 0.7, 0.0, 0.6, 1.5)
    scene = _cpu_scene(triangles, _lights(), [False] * 4)
    scene["materials"] = [GOLD, GREY]
    scene["material_ids"] = np.array([0, 0, 1, 1], dtype=np.int64)
    return arm.Renderer(scene, torch.device("cpu"), ssaa=1)


def _shade(renderer):
    clip, eye, _ = renderer._clip(TOP, 24, 18, 0.1, 100.0)
    return renderer._shade(clip, eye, 24, 18)[0]


def test_a_draw_that_changes_nothing_renders_the_nominal_image_bit_for_bit(scene_renderer):
    nominal = _shade(scene_renderer)
    randomizer = R.Randomizer(scene_renderer)
    draw = R.draw_variant(R.load_randomization(IDENTITY), scene_renderer.lights, scene_renderer.materials,
                          R.variant_rng(50, "capture_x", 0, 1))
    tensors = (scene_renderer.mat_diffuse, scene_renderer.mat_roughness, scene_renderer.mat_metallic)
    randomizer.apply(draw)
    assert torch.equal(_shade(scene_renderer), nominal)
    assert (scene_renderer.mat_diffuse, scene_renderer.mat_roughness, scene_renderer.mat_metallic) == tensors
    randomizer.restore()
    assert torch.equal(_shade(scene_renderer), nominal) and float(nominal.max()) > 0


def test_a_random_draw_changes_the_image_and_restore_returns_the_nominal_state(scene_renderer):
    renderer = scene_renderer
    nominal = _shade(renderer)
    states = [dict(state) for state in renderer.light_state]
    shadows = [(shadow, dict(shadow)) for shadow in renderer.shadows]
    columns = (renderer.mat_diffuse, renderer.mat_roughness, renderer.mat_metallic)
    ambient = renderer.lighting["ambient_rgb"]
    speculars = [light["specular"] for light in renderer.lights]
    randomizer = R.Randomizer(renderer)
    config = R.load_randomization({"metallic_resample_p": 1.0, "ambient_fraction": [0.02, 0.05]})
    for variant in (1, 2, 3):
        draw = R.draw_variant(config, renderer.lights, renderer.materials, R.variant_rng(50, "capture_x", 0, variant))
        randomizer.apply(draw)
        assert renderer.light_state[0]["toward_np"].tolist() != states[0]["toward_np"].tolist()
        assert renderer.shadows[0] is not shadows[0][0]                     # the Sun's static map was rebuilt
        assert renderer.lighting["ambient_rgb"] != ambient
        assert renderer.lights[1]["specular"] == speculars[1] * draw["lights"][1]["specular_scale"]
        assert not torch.equal(_shade(renderer), nominal)
        with pytest.raises(RuntimeError, match="restore"):
            randomizer.apply(draw)
        randomizer.restore()
        assert torch.equal(_shade(renderer), nominal)
        for state, saved in zip(renderer.light_state, states, strict=True):
            assert state.keys() == saved.keys() and all(state[key] is saved[key] for key in saved)
        for shadow, (saved, entries) in zip(renderer.shadows, shadows, strict=True):
            assert shadow is saved and all(shadow[key] is entries[key] for key in entries)
        assert (renderer.mat_diffuse, renderer.mat_roughness, renderer.mat_metallic) == columns
        assert renderer.lighting["ambient_rgb"] == ambient
        assert [light["specular"] for light in renderer.lights] == speculars


@pytest.mark.parametrize("change", [{"roughness": 0.4}, {"metallic": 0.0}, {"base_color": [0.2, 0.2, 0.2]}])
def test_each_material_input_changes_its_own_material_and_no_other(scene_renderer, change):
    renderer = scene_renderer
    nominal = _shade(renderer)
    gold, grey = _material_pixels(renderer, 0), _material_pixels(renderer, 1)
    assert gold.any() and grey.any()
    draw = R.draw_variant(R.load_randomization(IDENTITY), renderer.lights, renderer.materials,
                          R.variant_rng(50, "capture_x", 0, 1))
    draw["materials"][0].update(change)
    randomizer = R.Randomizer(renderer)
    randomizer.apply(draw)
    changed = _shade(renderer)
    randomizer.restore()
    assert not torch.equal(changed[gold], nominal[gold])
    assert torch.equal(changed[grey], nominal[grey])       # no global illumination: a material shades only itself
    assert torch.equal(_shade(renderer), nominal)


def test_a_fill_specular_weight_of_zero_renders_a_metal_lit_by_the_fills_black(scene_renderer):
    """The JWST mirror's case: on the Raster a metal away from the Sun's highlight shows only the fills' wide
    specular lobe, so it reads as gold; both RTX renderers show it dark. Weight 0 gives the dark one."""
    renderer = scene_renderer
    renderer.set_light_subset([FILL])
    gold = _material_pixels(renderer, 0)
    nominal = _shade(renderer)
    assert float(nominal[gold].mean()) > 0                                  # gold, from the fill's specular lobe
    draw = R.draw_variant(R.load_randomization(IDENTITY), renderer.lights, renderer.materials,
                          R.variant_rng(50, "capture_x", 0, 1))
    draw["lights"][1]["specular_scale"] = 0.0
    randomizer = R.Randomizer(renderer)
    randomizer.apply(draw)
    dark = _shade(renderer)
    randomizer.restore()
    assert float(dark[gold].abs().max()) == 0.0                             # a metal has no diffuse term
    assert torch.equal(_shade(renderer), nominal)


def _material_pixels(renderer, material):
    clip, eye, _ = renderer._clip(TOP, 24, 18, 0.1, 100.0)
    rast, _ = renderer.dr.rasterize(None, clip[None].contiguous(), renderer.tri, resolution=[18, 24])
    tri = rast[0, ..., 3].long() - 1
    return (tri >= 0) & (renderer.tri_material[tri.clamp(min=0)] == material)


def test_a_draw_for_other_lights_or_materials_is_refused(scene_renderer):
    randomizer = R.Randomizer(scene_renderer)
    draw = R.draw_variant(R.load_randomization(), scene_renderer.lights, scene_renderer.materials,
                          R.variant_rng(50, "capture_x", 0, 1))
    with pytest.raises(ValueError, match="lights"):
        randomizer.apply({**draw, "lights": draw["lights"][:2]})
    with pytest.raises(ValueError, match="materials"):
        randomizer.apply({**draw, "materials": draw["materials"][:1]})
    assert randomizer.saved is None


# ========================================================================================================
# THE PER-FLIGHT DRIVER, END TO END ON THE CPU STAND-IN
# ========================================================================================================
class _Event:
    def __init__(self, enable_timing=False):
        pass

    def record(self):
        pass

    def elapsed_time(self, other):
        return 0.0


@pytest.fixture
def flight(tmp_path, monkeypatch):
    """Two recorded frames of a gold plate facing the Inspector's camera, through the real Renderer on the CPU
    stand-in (CUDA timing calls are no-ops there), with a material stage and its receipt on disk."""
    _stub_nvdiffrast(monkeypatch, 64)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda *args, **kwargs: None)
    rows = [_row(0), _row(1)]
    stage = tmp_path / "material" / "raster_material_stage.usdc"
    stage.parent.mkdir()
    stage.write_bytes(b"#usda 1.0\n")
    _write_receipt(stage)
    # A plate in the plane x + z = 0 (normal toward +x and +z): the camera on the +x side sees it, the Sun lights it.
    plate = [[[-2.0, -2.0, 2.0], [2.0, -2.0, -2.0], [2.0, 2.0, -2.0]], [[-2.0, -2.0, 2.0], [2.0, 2.0, -2.0],
                                                                      [-2.0, 2.0, 2.0]]]
    lights = [_distant_light(SUN, (0.0, 0.0, 1.0), 0.53), _lamp_light(_translation(36.0, 0.0, 1.0))]
    opened = []

    def open_renderer(material_stage, inspector_prim, *, ssaa, lighting, normal_maps):
        scene = _cpu_scene(plate, lights, [False, False])
        scene["normals"] = np.tile(np.float32([1.0, 0.0, 1.0]) / np.float32(math.sqrt(2.0)), (2, 3, 1))
        scene["materials"] = [GOLD]
        scene.update(inspector_world=STAGE_INSPECTOR.tolist(), skipped_lights={}, inspector_prim=INSPECTOR)
        renderer = arm.Renderer(scene, torch.device("cpu"), ssaa=ssaa, lighting=lighting, class_family=[0, 4])
        opened.append(renderer)
        return scene, renderer, {"extract_s": 0.0, "upload_s": 0.0, "peak_allocated_mib": None,
                                 "device": {"name": "cpu"}}

    monkeypatch.setattr(rf, "load_source", lambda source_dir, verify=True: (MANIFEST, rows))
    monkeypatch.setattr(rf, "open_renderer", open_renderer)
    calibration = {"schema": rf.CALIBRATION_SCHEMA, "source": "unit test", "exposure_gain": 0.004}
    return {"stage": stage, "source": tmp_path / "sources" / "capture_test", "calibration": calibration,
            "tmp": tmp_path, "opened": opened}


def _png(path):
    return np.asarray(Image.open(path))


def test_nothing_randomized_reproduces_render_flight_byte_for_byte(flight):
    tmp = flight["tmp"]
    rf.render_flight(flight["stage"], flight["source"], tmp / "nominal", calibration=flight["calibration"], ssaa=1)
    report = R.render_randomized(flight["stage"], flight["source"], tmp / "identity", variants=2, seed=50,
                                 randomization=IDENTITY, calibration=flight["calibration"], ssaa=1)
    assert report["status"] == "complete" and report["images"] == 4
    assert _png(tmp / "nominal" / "frame_000000" / "rgb_raster.png").max() > 0      # the plate is in view
    for frame in (0, 1):
        nominal = _png(tmp / "nominal" / f"frame_{frame:06d}" / "rgb_raster.png")
        for variant in (1, 2):
            assert np.array_equal(_png(tmp / "identity" / f"frame_{frame:06d}" / f"rgb_raster_dr{variant:02d}.png"),
                                  nominal)


def test_random_variants_are_written_indexed_reproducible_and_readable_for_training(flight):
    tmp = flight["tmp"]
    rf.render_flight(flight["stage"], flight["source"], tmp / "nominal", calibration=flight["calibration"], ssaa=1)
    report = R.render_randomized(flight["stage"], flight["source"], tmp / "dr", variants=3, seed=50,
                                 calibration=flight["calibration"], ssaa=1)
    assert report["status"] == "complete" and report["images"] == 6 and report["variants"] == 3
    assert report["randomization"]["sha256"] == R.load_randomization()["sha256"] and report["seed"] == 50
    rows = [json.loads(line) for line in (tmp / "dr" / R.INDEX_NAME).read_text(encoding="utf-8").splitlines()]
    assert [(row["frame_id"], row["variant"]) for row in rows] == [(f, v) for f in (0, 1) for v in (1, 2, 3)]
    renderer = flight["opened"][-1]
    for row in rows:
        path = tmp / "dr" / row["file"]
        assert row["sha256"] == rf.file_sha256(path)
        assert row["draw"] == json.loads(json.dumps(R.draw_variant(
            R.load_randomization(), renderer.lights, renderer.materials,
            R.variant_rng(50, MANIFEST["capture_run_id"], row["frame_id"], row["variant"]))))
    images = [_png(tmp / "dr" / row["file"]) for row in rows]
    nominal = _png(tmp / "nominal" / "frame_000000" / "rgb_raster.png")
    assert all(image.shape == nominal.shape for image in images)
    assert sum(not np.array_equal(image, nominal) for image in images[:3]) == 3
    again = R.render_randomized(flight["stage"], flight["source"], tmp / "again", variants=3, seed=50,
                                calibration=flight["calibration"], ssaa=1)
    assert again["status"] == "complete"
    for row in rows:
        assert np.array_equal(_png(tmp / "again" / row["file"]), _png(tmp / "dr" / row["file"]))
    views, summary = read_variants([tmp / "dr"])
    assert sorted(views) == ["capture_test:0", "capture_test:1"]
    assert [entry["variant"] for entry in views["capture_test:0"]] == [1, 2, 3]
    assert summary["variants_per_view"] == 3 and summary["images"] == 6 and summary["seeds"] == [50]


def test_source_rows_render_poses_that_were_never_flown(flight):
    """A viewpoint atlas renders rows built on a template capture (capture.pose_rows): the source's own rows given as
    source_rows render exactly as the source, and new poses render their own views, numbered as the rows say."""
    tmp = flight["tmp"]
    template = [_row(0), _row(1)]
    settings = dict(variants=1, seed=50, randomization=IDENTITY, calibration=flight["calibration"], ssaa=1)
    R.render_randomized(flight["stage"], flight["source"], tmp / "source", **settings)
    R.render_randomized(flight["stage"], flight["source"], tmp / "given", source_rows=(MANIFEST, template), **settings)
    for frame in (0, 1):
        name = f"frame_{frame:06d}/rgb_raster_dr01.png"
        assert np.array_equal(_png(tmp / "given" / name), _png(tmp / "source" / name))
    body = frame_pose(template[0])["body_world"]
    position, rotation = body[3, :3], body[:3, :3].T
    atlas = pose_rows(template, np.stack([position + [0.0, 3.0, 0.0], position]), np.stack([rotation, rotation]),
                      capture_run_id="atlas_test")
    report = R.render_randomized(flight["stage"], flight["source"], tmp / "atlas", source_rows=(MANIFEST, atlas),
                                 **settings)
    assert report["status"] == "complete" and report["images"] == 2
    moved, same = (_png(tmp / "atlas" / f"frame_{k:06d}" / "rgb_raster_dr01.png") for k in (0, 1))
    assert moved.max() > 0 and not np.array_equal(moved, same)            # the plate is seen from elsewhere
    assert np.array_equal(same, _png(tmp / "source" / "frame_000000" / "rgb_raster_dr01.png"))


def test_the_driver_refuses_a_used_output_and_records_a_failure(flight, monkeypatch):
    tmp = flight["tmp"]
    (tmp / "used").mkdir()
    (tmp / "used" / "something").write_text("x")
    with pytest.raises(FileExistsError):
        R.render_randomized(flight["stage"], flight["source"], tmp / "used", variants=1, seed=50)
    with pytest.raises(ValueError, match="at least 1"):
        R.render_randomized(flight["stage"], flight["source"], tmp / "zero", variants=0, seed=50)

    def broken(self, draw):
        raise RuntimeError("device lost")

    monkeypatch.setattr(R.Randomizer, "apply", broken)
    with pytest.raises(RuntimeError, match="device lost"):
        R.render_randomized(flight["stage"], flight["source"], tmp / "failed", variants=1, seed=50,
                            calibration=flight["calibration"], ssaa=1)
    report = json.loads((tmp / "failed" / R.REPORT_NAME).read_text(encoding="utf-8"))
    assert report["status"] == "failed" and "device lost" in report["error"] and report["images"] == 0
    with pytest.raises(ValueError, match="not a complete"):
        read_variants([tmp / "failed"])


def test_read_variants_refuses_mixed_counts_and_a_view_from_two_runs(tmp_path):
    def run(name, entries):
        folder = tmp_path / name
        folder.mkdir()
        lines = [json.dumps({"schema": R.INDEX_SCHEMA, "capture_run_id": capture, "frame_id": frame, "variant": k,
                             "file": f"frame_{frame:06d}/rgb_raster_dr{k:02d}.png", "sha256": "0" * 64})
                 for capture, frame, k in entries]
        (folder / R.INDEX_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
        (folder / R.REPORT_NAME).write_text(json.dumps({"schema": R.REPORT_SCHEMA, "status": "complete",
                                                        "images": len(entries), "seed": 50,
                                                        "randomization": {"sha256": "a" * 64}}), encoding="utf-8")
        return folder

    good = run("good", [("c1", 0, 1), ("c1", 0, 2), ("c1", 1, 1), ("c1", 1, 2)])
    views, summary = read_variants([good])
    assert summary["views"] == 2 and summary["variants_per_view"] == 2
    with pytest.raises(ValueError, match="different numbers"):
        read_variants([good, run("short", [("c2", 0, 1)])])
    with pytest.raises(ValueError, match="two randomized runs"):
        read_variants([good, run("again", [("c1", 0, 1), ("c1", 0, 2)])])
    with pytest.raises(ValueError, match="1..K"):
        read_variants([run("gap", [("c3", 0, 1), ("c3", 0, 3)])])
