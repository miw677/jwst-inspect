"""The lane catalogue, the contract's lane fields, the trace accounting and the fixture geometry behave as declared on inputs with known answers."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import yaml

from dtlib import gputrace, kitcontract, lanefixtures, lanemetrics, lanes
from programs.exposure import ExposureSettings

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = ROOT / "config/lanes/raster_lanes_v1.yaml"
SENSOR_SPEC = Path("/data/shared/assets/digital_twin/inspector_microsat/versions/v2/inspector_spec.yaml")
RELEASE = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1/jwst_inspect_scene_v1_1.usda")


def test_catalogue_has_one_reference_and_valid_lanes() -> None:
    catalogue = lanes.load_catalogue(CATALOGUE)
    assert [lane.id for lane in catalogue.values() if lane.role == "reference"] == ["pt_mdl"]
    for lane in catalogue.values():
        if lane.backend == "rtx":
            assert lane.mode, lane.id
        else:
            assert lane.material_model == "preview" and not lane.launch_settings and not lane.runtime_settings, lane.id
    assert {"storm_preview", "nvdiffrast_preview"} <= {lane.id for lane in catalogue.values() if lane.role == "raster_control"}


def test_lane_refuses_kit_settings_off_rtx() -> None:
    with pytest.raises(lanes.LaneError):
        lanes.Lane(id="bad", backend="storm", description="x", mode=None, material_model="preview", runtime_settings={"/rtx/post/aa/op": 0})
    with pytest.raises(lanes.LaneError):
        lanes.Lane(id="bad", backend="rtx", description="x", mode=None, material_model="mdl")


def test_select_keeps_order_and_refuses_unknown() -> None:
    catalogue = lanes.load_catalogue(CATALOGUE)
    assert [lane.id for lane in lanes.select(catalogue, ["legacy", "pt_mdl"])] == ["legacy", "pt_mdl"]
    with pytest.raises(lanes.LaneError):
        lanes.select(catalogue, ["no_such_lane"])


def test_contract_records_lane_and_refuses_reserved_launch_config() -> None:
    lane = lanes.load_catalogue(CATALOGUE)["legacy_aa0_config"]
    exposure = ExposureSettings(exposure_time_s=0.001, f_number=8.0, film_iso=100.0)
    contract = kitcontract.build(exposure=exposure, denoiser=False, experience="/isaac-sim/apps/isaacsim.exp.base.kit", **lane.contract_kwargs())
    assert contract["lane"]["id"] == "legacy_aa0_config"
    assert "/rtx/post/aa/op" in contract["readback_paths"]
    assert contract["launch"]["anti_aliasing"] == 0
    with pytest.raises(ValueError):
        kitcontract.build(exposure=exposure, denoiser=False, experience="/isaac-sim/apps/isaacsim.exp.base.kit", launch_config={"renderer": "RaytracedLighting"})


@pytest.mark.parametrize(("label", "expected"), [
    ("GBuffer RT", "gbuffer_ray_traced"),
    ("GBuffer Repack", "gbuffer_other"),
    ("Synthetic Image Data RT", "synthetic_ray_generated"),
    ("nv.ngx.dlssd.Evaluate", "reconstruction"),
    ("Ambient Occlusion Denoiser", "denoising"),
    ("Reflections RT Sampled", "ray_traced_effect"),
    ("Draw Primitive", "overlay_raster"),
    ("CopyLinearDepth", "overlay_raster"),
    ("Tonemapping", "post_processing"),
])
def test_classify_reads_the_renderer_labels(label: str, expected: str) -> None:
    assert gputrace.classify(label) == expected


def _profile(path: Path, regions: list[tuple[int, int, str]], ranges: list[tuple[int, int]]) -> Path:
    connection = sqlite3.connect(str(path))
    connection.execute("create table StringIds (id integer, value text)")
    connection.execute("create table VULKAN_WORKLOAD (start integer, end integer, textId integer)")
    connection.execute("create table VULKAN_DEBUG_API (start integer, end integer, textId integer)")
    connection.execute("create table NVTX_EVENTS (text text, textId integer, start integer, end integer)")
    names = sorted({label for _, _, label in regions})
    ids = {name: index for index, name in enumerate(names, start=1)}
    connection.executemany("insert into StringIds values (?, ?)", [(i, n) for n, i in ids.items()])
    connection.executemany("insert into VULKAN_WORKLOAD values (?, ?, ?)", [(a, b, ids[n]) for a, b, n in regions])
    connection.executemany("insert into VULKAN_DEBUG_API values (?, ?, ?)", [(a, a, ids[n]) for a, _, n in regions])
    connection.executemany("insert into NVTX_EVENTS values (?, ?, ?, ?)", [("rtx_render", None, a, b) for a, b in ranges])
    connection.commit()
    connection.close()
    return path


def test_census_credits_self_time_once(tmp_path: Path) -> None:
    ms = 1_000_000
    regions = [(0, 10 * ms, "RTX Rendering"), (1 * ms, 4 * ms, "GBuffer RT"), (2 * ms, 3 * ms, "Copy Texture"), (5 * ms, 9 * ms, "nv.ngx.dlssd.Evaluate")]
    census = gputrace.census(_profile(tmp_path / "p.sqlite", regions, [(0, 10 * ms)]))
    assert census.class_gpu_ms["gbuffer_ray_traced"] == pytest.approx(2.0)
    assert census.class_gpu_ms["reconstruction"] == pytest.approx(4.0)
    assert sum(census.class_gpu_ms.values()) == pytest.approx(10.0)
    signature = gputrace.signature(census)
    assert signature["verdict"] == "traces" and signature["delivered_frames"] == 1


def test_verdict_is_unread_when_a_control_fails() -> None:
    signatures = {"pt_mdl": {"verdict": "traces"}, "storm_preview": {"verdict": "undetermined"}, "legacy": {"verdict": "traces"}}
    result = gputrace.controlled_verdicts(signatures, {"pt_mdl": "traces", "storm_preview": "rasterizes"})
    assert not result["controls_ok"] and result["lanes"]["legacy"]["verdict"] == "unread"
    signatures["storm_preview"]["verdict"] = "rasterizes"
    assert gputrace.controlled_verdicts(signatures, {"pt_mdl": "traces", "storm_preview": "rasterizes"})["lanes"]["legacy"]["verdict"] == "traces"
    with pytest.raises(KeyError):
        gputrace.controlled_verdicts(signatures, {"nvdiffrast_preview": "rasterizes"})


def test_srgb_round_trip_and_exposure_gain() -> None:
    values = np.linspace(0.0, 1.0, 101)
    assert np.allclose(lanefixtures.srgb_decode(lanefixtures.srgb_encode(values)), values, atol=1e-9)
    assert lanefixtures.rtx_exposure_gain(0.01, 100.0, 8.0, 1.0) == pytest.approx(0.01 / 64.0)


@pytest.fixture(scope="module")
def sensor() -> lanefixtures.Sensor:
    if not SENSOR_SPEC.is_file():
        pytest.skip(f"published sensor spec not on this host: {SENSOR_SPEC}")
    return lanefixtures.Sensor.from_spec(yaml.safe_load(SENSOR_SPEC.read_text(encoding="utf-8"))["camera"])


def _layout(sensor: lanefixtures.Sensor) -> dict:
    return lanefixtures.layout(sensor, [5.0, 25.0], sun_toward=np.array([0.3, -0.2, 0.93]), scene_centre=np.zeros(3), scene_radius=12.0, grid_fraction=0.8, target_px=120.0, backset_m=0.05, standoff_factor=2.0, lateral_spacing_factor=1.5, backdrop_margin=1.3, stage_up=np.array([0.0, 0.0, 1.0]))


def test_layout_projects_every_target_inside_the_frame(sensor: lanefixtures.Sensor) -> None:
    plan = _layout(sensor)
    right, up, forward = (np.array(plan[k]) for k in ("right", "up", "forward"))
    for group in plan["groups"]:
        eye = np.array(group["eye"])
        for target in group["targets"]:
            e = target["expected_px"]
            assert 0 < e["u_left"] < e["u_right"] < sensor.width and 0 < e["v_top"] < e["v_bottom"] < sensor.height
            assert e["u_right"] - e["u_left"] == pytest.approx(120.0)
            local = np.array(target["centre"]) - eye
            depth = float(np.dot(local, forward))
            assert depth == pytest.approx(group["range_m"])
            assert sensor.cx + sensor.fx * float(np.dot(local, right)) / depth == pytest.approx(e["u_centre"])
            assert sensor.cy - sensor.fy * float(np.dot(local, up)) / depth == pytest.approx(e["v_centre"])


def _area_sampled(sensor: lanefixtures.Sensor, group: dict, inside: float, outside: float) -> np.ndarray:
    """Exact per-pixel coverage of every target's square, the answer an ideal box-filtered camera returns."""
    image = np.full((sensor.height, sensor.width), outside)
    columns, rows = np.arange(sensor.width), np.arange(sensor.height)
    for target in group["targets"]:
        e = target["expected_px"]
        cover_u = np.clip(np.minimum(columns + 1, e["u_right"]) - np.maximum(columns, e["u_left"]), 0, 1)
        cover_v = np.clip(np.minimum(rows + 1, e["v_bottom"]) - np.maximum(rows, e["v_top"]), 0, 1)
        coverage = np.outer(cover_v, cover_u)
        image = image * (1 - coverage) + inside * coverage
    return image


def test_measure_recovers_area_sampled_edges_and_distances(sensor: lanefixtures.Sensor) -> None:
    group = _layout(sensor)["groups"][1]
    luma = _area_sampled(sensor, group, inside=0.6, outside=0.1)
    u = (np.arange(sensor.width) + 0.5 - sensor.cx) / sensor.fx
    v = (np.arange(sensor.height) + 0.5 - sensor.cy) / sensor.fy
    ray = np.sqrt(1 + u[None, :] ** 2 + v[:, None] ** 2)
    target_mask = _area_sampled(sensor, group, inside=1.0, outside=0.0) >= 0.5
    distance = np.where(target_mask, group["range_m"], group["range_m"] + group["backset_m"]) * ray
    rows = lanefixtures.measure(luma, distance, group, sensor, window_px=12, expected_linear={"target": 0.6, "backdrop": 0.1})
    assert len(rows) == 9
    for row in rows:
        assert row["missing_edges"] == 0
        assert row["worst_edge_error_px"] < 1e-9
        assert abs(row["distance_error_m"]) < 1e-9 and abs(row["backdrop_distance_error_m"]) < 1e-9
        assert row["target_radiometric_ratio"] == pytest.approx(1.0)


def test_measure_exposes_point_sampling(sensor: lanefixtures.Sensor) -> None:
    group = _layout(sensor)["groups"][0]
    coverage = _area_sampled(sensor, group, inside=1.0, outside=0.0)
    point = np.where(coverage >= 0.5, 0.6, 0.1)
    distance = np.full(point.shape, group["range_m"])
    rows = lanefixtures.measure(point, distance, group, sensor, window_px=12, expected_linear={"target": 0.6, "backdrop": 0.1})
    worst = max(row["worst_edge_error_px"] for row in rows)
    assert 0.4 < worst <= 0.5 + 1e-9


def test_measure_is_unbiased_under_two_valued_noise(sensor: lanefixtures.Sensor) -> None:
    group = _layout(sensor)["groups"][0]
    coverage = _area_sampled(sensor, group, inside=1.0, outside=0.0)
    point = np.where(coverage >= 0.5, 0.6, 0.1)
    distance = np.full(point.shape, group["range_m"])
    # each pixel keeps its level or half of it, the two-valued noise a single-sample lane without reconstruction writes
    noisy = point * np.where(np.random.default_rng(50).random(point.shape) < 0.3, 0.5, 1.0)
    expected = {"target": 0.6, "backdrop": 0.1}
    clean = lanefixtures.measure(point, distance, group, sensor, window_px=12, expected_linear=expected)
    measured = lanefixtures.measure(noisy, distance, group, sensor, window_px=12, expected_linear=expected)
    shift = [m["span_u_error_px"] - c["span_u_error_px"] for m, c in zip(measured, clean, strict=True)]
    assert abs(float(np.mean(shift))) < 0.1


def test_layout_spreads_sub_pixel_phases(sensor: lanefixtures.Sensor) -> None:
    for phased, expected in ((True, 9), (False, None)):
        targets = lanefixtures.layout(sensor, [5.0], sun_toward=np.array([0.3, -0.2, 0.93]), scene_centre=np.zeros(3), scene_radius=12.0, grid_fraction=0.8, target_px=120.0, backset_m=0.05, standoff_factor=2.0, lateral_spacing_factor=1.5, backdrop_margin=1.3, stage_up=np.array([0.0, 0.0, 1.0]), phased=phased)["groups"][0]["targets"]
        u_phase = {round(t["expected_px"]["u_left"] % 1.0, 6) % 1.0 for t in targets}
        v_phase = {round(t["expected_px"]["v_top"] % 1.0, 6) % 1.0 for t in targets}
        if expected:
            assert len(u_phase) == expected and len(v_phase) == expected
        else:
            assert len(u_phase) < 9 and all(t["subpixel_phase"] is None for t in targets)


def test_sRGB_decoding_a_linear_frame_biases_its_edges(sensor: lanefixtures.Sensor) -> None:
    group = _layout(sensor)["groups"][0]
    linear = _area_sampled(sensor, group, inside=0.6, outside=0.05)
    distance = np.full(linear.shape, group["range_m"])
    exact = lanefixtures.measure(linear, distance, group, sensor, window_px=12, expected_linear={"target": 0.6, "backdrop": 0.05})
    decoded = lanefixtures.measure(lanefixtures.srgb_decode(linear), distance, group, sensor, window_px=12, expected_linear={"target": 0.6, "backdrop": 0.05})
    assert max(row["worst_edge_error_px"] for row in exact) < 1e-9
    partial = [row for row, target in zip(decoded, group["targets"], strict=True) if target["subpixel_phase"][0] > 0]
    assert len(partial) == 8 and all(row["span_u_error_px"] < -0.05 for row in partial)


def test_albedos_hit_linear_levels_and_display_is_linear() -> None:
    gain, irradiance = 0.005 / 64.0, 132100.0
    albedo = lanefixtures.albedos(0.2, 0.02, gain=gain, irradiance=irradiance)
    assert albedo["target"] * irradiance / math.pi * gain == pytest.approx(0.2)
    assert albedo["backdrop"] * irradiance / math.pi * gain == pytest.approx(0.02)
    frame = lanemetrics.display_from_linear(np.full((2, 2, 3), 0.5 / gain), gain)
    assert frame.dtype == np.uint8 and int(frame[0, 0, 0]) == 128 and int(frame[0, 0, 3]) == 255
    assert lanemetrics.luma_linear(frame)[0, 0] == pytest.approx(128 / 255.0)


def test_display_frame_follows_the_reference_encoding() -> None:
    radiance = np.array([[[0.0, 0.002, 0.18], [0.5, 1.0, 3.0]]])
    linear = lanemetrics.display_from_linear(radiance, 1.0, "linear")[..., :3]
    srgb = lanemetrics.display_from_linear(radiance, 1.0, "srgb")[..., :3]
    assert linear.tolist() == np.clip(np.rint(radiance * 255.0), 0, 255).astype(np.uint8).tolist()
    assert srgb.tolist() == np.rint(lanefixtures.srgb_encode(np.clip(radiance, 0.0, 1.0)) * 255.0).astype(np.uint8).tolist()
    with pytest.raises(ValueError):
        lanemetrics.display_from_linear(radiance, 1.0, "gamma")


def test_compare_is_zero_on_identical_frames() -> None:
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(50)
    frame = np.dstack([rng.integers(0, 256, (48, 64, 3)), np.full((48, 64), 255)]).astype(np.uint8)
    distance = rng.uniform(5.0, 30.0, (48, 64))
    classes = np.zeros((48, 64), dtype=np.uint32)
    classes[10:30, 10:40] = 1
    result = lanemetrics.compare(frame, frame, xp=np, gaussian=gaussian_filter, tile=16, reference_distance=distance, lane_distance=distance, reference_classes=classes, class_names={0: "BACKGROUND", 1: "mirror"}, lane_classes=classes, lane_class_names={0: "BACKGROUND", 1: "mirror"})
    assert result["mapd_levels"] == 0.0 and result["worst_tile_mad_levels"] == 0.0
    assert result["depth_abs_median_m"] == 0.0 and result["label_agreement"] == 1.0
    assert math.isclose(result["ssim"], 1.0)


def test_preview_wrapper_selects_the_variant_on_the_release(tmp_path: Path) -> None:
    if not RELEASE.is_file():
        pytest.skip(f"release not on this host: {RELEASE}")
    from pxr import Usd

    from dtlib import materialvariant

    record = materialvariant.author_wrapper(RELEASE, tmp_path / "preview.usda", selection="preview")
    stage = Usd.Stage.Open(str(tmp_path / "preview.usda"))
    selected = {path: stage.GetPrimAtPath(path).GetVariantSets().GetVariantSet(materialvariant.VARIANT_SET).GetVariantSelection() for path in record["prims"]}
    assert selected and set(selected.values()) == {"preview"}
    kept = materialvariant.connected_normal_inputs(stage)
    dropped = materialvariant.author_wrapper(RELEASE, tmp_path / "preview_dropped.usda", selection="preview", drop_normal_inputs=True)
    assert kept and dropped["normal_inputs"]["count"] == len(kept)
    assert materialvariant.connected_normal_inputs(Usd.Stage.Open(str(tmp_path / "preview_dropped.usda"))) == []


RELEASE_V2 = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda")


def test_detail_wrapper_wires_every_declared_map_on_jwst_v2(tmp_path: Path) -> None:
    if not RELEASE_V2.is_file():
        pytest.skip(f"release not on this host: {RELEASE_V2}")
    from pxr import Usd

    from dtlib import materialvariant

    declared = materialvariant.detail_normal_maps(Usd.Stage.Open(str(RELEASE_V2)))
    record = materialvariant.author_wrapper(RELEASE_V2, tmp_path / "detail.usda", selection="preview", detail_normals=True)
    held = dict(materialvariant.connected_normal_inputs(Usd.Stage.Open(str(tmp_path / "detail.usda"))))
    assert declared and record["normal_inputs"]["detail_count"] == len(declared)
    assert set(record["normal_inputs"]["detail_textures"]) == {d["texture"] for d in declared}
    assert all(held.get(shader) in record["normal_inputs"]["detail_textures"] for shader in record["normal_inputs"]["detail_shaders"])
    assert all(Path(t).is_file() for t in record["normal_inputs"]["detail_textures"])
    with pytest.raises(materialvariant.VariantError):
        materialvariant.author_wrapper(RELEASE_V2, tmp_path / "both.usda", selection="preview", drop_normal_inputs=True, detail_normals=True)


def test_storm_scan_skips_shader_implementation_assets() -> None:
    from pxr import Sdf, Usd, UsdShade

    from dtlib import stormstage

    stage = Usd.Stage.CreateInMemory()
    mdl = UsdShade.Shader.Define(stage, "/Looks/M/Mdl")
    mdl.GetPrim().CreateAttribute("info:mdl:sourceAsset", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("gltf/pbr.mdl"))
    texture = UsdShade.Shader.Define(stage, "/Looks/M/Tex")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("dome.exr"))
    found = stormstage.unreadable_textures(stage)
    assert [f["attribute"] for f in found] == ["inputs:file"]


def test_detail_lanes_resolve_as_preview_diagnostics() -> None:
    catalogue = lanes.load_catalogue(CATALOGUE)
    detail = {lane_id: lane for lane_id, lane in catalogue.items() if lane.preview_normal_inputs == "detail"}
    assert set(detail) == {"pt_preview_detail", "storm_preview_detail", "nvdiffrast_preview_detail"}
    assert all(lane.material_model == "preview" and lane.role == "diagnostic" for lane in detail.values())
    with pytest.raises(lanes.LaneError):
        lanes.Lane(id="x", backend="nvdiffrast", description="x", material_model="preview", preview_normal_inputs="bump")


def test_preview_wrapper_is_reauthored_when_its_release_changes(tmp_path: Path) -> None:
    roman = Path("/data/shared/assets/digital_twin/roman_inspect_scene/versions/v4/roman_inspect_scene_v4.usda")
    if not (RELEASE_V2.is_file() and roman.is_file()):
        pytest.skip("releases not on this host")
    from dtlib import raster

    lane = lanes.load_catalogue(CATALOGUE)["nvdiffrast_preview_normals"]
    first_path, first = raster.stage_for(lane, RELEASE_V2, tmp_path)
    again_path, again = raster.stage_for(lane, RELEASE_V2, tmp_path)
    assert again_path == first_path and again == first
    second_path, second = raster.stage_for(lane, roman, tmp_path)
    assert second_path == first_path and second["release"] == str(roman) and second["release_sha256"] != first["release_sha256"]
