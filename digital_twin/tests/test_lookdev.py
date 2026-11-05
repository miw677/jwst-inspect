"""Look-dev colour, visibility, blank-frame, depth-fight and plate geometry functions."""

from __future__ import annotations

import json

import numpy as np
import pytest
import readable  # missing and untraversable paths both read as not mounted
from pxr import Usd, UsdGeom

from dtlib import lookdev
from programs import semantics

LIMITS = lookdev.ColourLimits(dark=0.01, clip=0.98, min_pixels=4, chroma_min=0.08, chroma_abs_min=0.055, hue_tolerance_deg=25.0, saturation_tolerance=0.15, white_reflectance=0.85, saturation_relative_tolerance=0.25)


def write_render(root, view, rgb, semantic, semantic_table, instance=None, instance_table=None):
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"{view}__rgb.npy", rgb)
    np.save(root / f"{view}__semantic_segmentation.npy", semantic.astype(np.uint32))
    labels = {"annotators": {"semantic_segmentation": {"idToLabels": semantic_table}}}
    if instance is not None:
        np.save(root / f"{view}__instance_segmentation.npy", instance.astype(np.uint32))
        labels["annotators"]["instance_segmentation"] = {"idToLabels": instance_table}
    (root / f"{view}.labels.json").write_text(json.dumps(labels))
    (root / f"{view}.sidecar.json").write_text(json.dumps({"exposure": {"exposure_time_s": 1.0}}))


def test_gold_reads_as_a_yellow_orange_hue():
    hue, saturation = lookdev.hue_saturation(np.array([1.0, 0.8, 0.03]))
    assert 45.0 < hue < 50.0
    assert saturation > 0.95


def test_a_pink_render_of_a_neutral_surface_is_inconsistent():
    verdict, reason = lookdev.colour_verdict(np.array([0.30, 0.20, 0.27]), np.array([0.50, 0.50, 0.51]), limits=LIMITS)
    assert verdict == "inconsistent"
    assert "neutral" in reason


def test_matching_violet_hues_are_consistent():
    verdict, _ = lookdev.colour_verdict(np.array([0.30, 0.22, 0.28]), np.array([0.26, 0.19, 0.23]), limits=LIMITS)
    assert verdict == "consistent"


def test_a_dark_surface_under_tinted_light_counts_as_neutral():
    # saturation 0.24 but under 0.05 absolute chroma on the reflectance scale, as a black tube lit by room light reads
    assert not lookdev.chromatic(np.array([0.13, 0.17, 0.14]), lookdev.hue_saturation(np.array([0.13, 0.17, 0.14]))[1], limits=LIMITS)


def test_gold_saturation_inflated_by_the_camera_is_still_consistent():
    # a photographed gold face near saturation 0.99 against a render at 0.78: same hue, inside a quarter of the photograph's saturation
    verdict, _ = lookdev.colour_verdict(np.array([0.030, 0.021, 0.0066]), np.array([0.99, 0.77, 0.005]), limits=LIMITS)
    assert verdict == "consistent"


def test_an_over_saturated_pink_against_a_mild_violet_is_inconsistent():
    # the render at saturation 0.47 where the silicon-coated film photographs at 0.28
    verdict, reason = lookdev.colour_verdict(np.array([0.040, 0.0212, 0.040]), np.array([0.309, 0.223, 0.273]), limits=LIMITS)
    assert verdict == "inconsistent"
    assert "saturation" in reason


def test_a_dark_specular_render_keeps_its_hue():
    # a gold face reflecting black space reads dark, yet the plate has divided the light out, so its hue still counts
    assert lookdev.render_chromatic(lookdev.hue_saturation(np.array([0.030, 0.021, 0.0066]))[1], limits=LIMITS)


def test_a_hue_outside_tolerance_is_inconsistent():
    verdict, reason = lookdev.colour_verdict(np.array([0.9, 0.7, 0.05]), np.array([0.05, 0.3, 0.9]), limits=LIMITS)
    assert verdict == "inconsistent"
    assert "hue" in reason


def test_optical_visibility_fails_when_the_body_wins(tmp_path):
    semantic = np.zeros((10, 10))
    semantic[:, :9] = 2
    semantic[:, 9] = 1
    write_render(tmp_path, "face", np.zeros((10, 10, 3), dtype=np.uint8), semantic, {"0": {"class": "BACKGROUND"}, "1": {"class": "mirror"}, "2": {"class": "body"}})
    rows = lookdev.optical_visibility(tmp_path, [{"view": "face", "class": "mirror", "rivals": ["body"], "min_share": 0.9, "dominant": True}])
    assert rows[0]["share"] == pytest.approx(0.1)
    assert rows[0]["dominant_class"] == "body"
    assert not rows[0]["passed"]


def test_optical_visibility_passes_when_the_face_wins(tmp_path):
    semantic = np.ones((10, 10))
    semantic[0, 0] = 2
    write_render(tmp_path, "face", np.zeros((10, 10, 3), dtype=np.uint8), semantic, {"1": {"class": "mirror"}, "2": {"class": "body"}})
    rows = lookdev.optical_visibility(tmp_path, [{"view": "face", "class": "mirror", "rivals": ["body"], "min_share": 0.9, "dominant": True}])
    assert rows[0]["passed"]


def test_speckle_is_islands_and_a_silhouette_is_not(tmp_path):
    rng = np.random.default_rng(50)
    speckle = np.where(rng.random((40, 40)) < 0.5, 3, 4)
    clean = np.full((40, 40), 3)
    clean[:, 38:] = 4
    table = {"3": "/World/Face", "4": "/World/Body"}
    for view, instance in (("speckle", speckle), ("clean", clean)):
        write_render(tmp_path, view, np.zeros((40, 40, 3), dtype=np.uint8), np.ones((40, 40)), {"1": {"class": "mirror"}}, instance, table)
    fought = lookdev.zfight(tmp_path, "speckle", [("/World/Face", "/World/Body")], island_px=16, min_pixels=10)[0]
    separated = lookdev.zfight(tmp_path, "clean", [("/World/Face", "/World/Body")], island_px=16, min_pixels=10)[0]
    # an even random speckle percolates into a few large components, and still leaves several times the limit in islands
    assert fought["island_fraction"] > 0.3
    assert separated["island_fraction"] == 0.0


def test_a_frame_with_nothing_labelled_is_blank(tmp_path):
    write_render(tmp_path, "empty", np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((8, 8)), {"0": {"class": "BACKGROUND"}, "1": {"class": "mirror"}})
    rows = lookdev.blank_frames(tmp_path, ["empty"], min_subject_fraction=0.02, min_p99_luma=0.02)
    assert not rows[0]["passed"]


def test_plate_balancing_divides_out_the_sunlight_colour(tmp_path):
    sun = np.array([1.128, 0.964, 0.975])
    plate_linear = 0.18 * sun * 0.5
    grey_linear = 0.40 * sun * 0.5
    rgb = np.zeros((10, 20, 3))
    rgb[:, :10] = plate_linear
    rgb[:, 10:] = grey_linear
    display = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
    semantic = np.ones((10, 20))
    semantic[:, 10:] = 2
    write_render(tmp_path, "v", (display * 255).round().astype(np.uint8), semantic, {"1": {"class": "lookdev_plate"}, "2": {"class": "membrane"}})
    plate = lookdev.plate_colour(tmp_path, "v", label="lookdev_plate", limits=LIMITS)
    rows = lookdev.class_colour_table(tmp_path, ["v"], plate_rgb=np.asarray(plate["rgb"]), plate_reflectance=0.18, limits=LIMITS, skip=("lookdev_plate",))
    assert len(rows) == 1
    assert rows[0]["saturation"] < 0.02
    assert rows[0]["reflectance"] == pytest.approx(0.40, abs=0.01)


def test_a_plate_taken_at_its_own_exposure_still_balances(tmp_path):
    def encode(linear):
        return (np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055) * 255).round().astype(np.uint8)
    # the plate at half the target's exposure reads half as bright; per second of exposure they agree
    write_render(tmp_path, "plate", encode(np.full((10, 10, 3), 0.18 * 0.9 / 2)), np.ones((10, 10)), {"1": {"class": "lookdev_plate"}})
    (tmp_path / "plate.sidecar.json").write_text(json.dumps({"exposure": {"exposure_time_s": 0.5}}))
    write_render(tmp_path, "subject", encode(np.full((10, 10, 3), 0.30 * 0.9)), np.ones((10, 10)), {"1": {"class": "membrane"}})
    plate = lookdev.plate_colour(tmp_path, "plate", label="lookdev_plate", limits=LIMITS)
    rows = lookdev.class_colour_table(tmp_path, ["subject"], plate_rgb=np.asarray(plate["rgb"]), plate_reflectance=0.18, limits=LIMITS)
    assert rows[0]["reflectance"] == pytest.approx(0.30, abs=0.02)


def test_the_plate_sits_outside_the_target_shadow_and_faces_the_sun(tmp_path):
    sun = lookdev.sun_direction({"sun_azimuth_deg": 30.0, "sun_elevation_deg": 20.0})
    centre = np.array([1.0, 2.0, 3.0])
    position = lookdev.plate_position(sun, centre=centre, envelope_radius_m=10.0, standoff_m=30.0, size_m=2.0)
    offset = position - centre
    lateral = offset - np.dot(offset, sun) * sun
    assert np.linalg.norm(lateral) >= 12.0 - 1e-9
    assert np.dot(offset, sun) == pytest.approx(30.0)
    path = lookdev.author_plate(tmp_path / "plate.usda", sun=sun, position=position, size_m=2.0, reflectance=0.18, label="lookdev_plate")
    stage = Usd.Stage.Open(str(path))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/LookdevPlate"))
    points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
    order = list(mesh.GetFaceVertexIndicesAttr().Get())
    normal = np.cross(points[order[1]] - points[order[0]], points[order[2]] - points[order[0]])
    assert np.dot(normal, sun) > 0
    assert semantics.read_label(mesh.GetPrim()) == "lookdev_plate"


def test_a_closeup_camera_sits_outside_its_class_bounds():
    bounds = {"bus": (np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0]))}
    view = lookdev.closeup_views(bounds, [{"name": "c", "class": "bus", "azimuth_deg": 0.0, "elevation_deg": 0.0, "distance_factor": 1.5, "focal_length_mm": 35.0}], aperture_mm=20.955)[0]
    assert view["position"][0] > 1.0
    assert view["look_at"] == [0.0, 0.0, 0.0]


def test_a_crop_outside_the_image_is_refused(tmp_path):
    from PIL import Image
    Image.new("RGB", (64, 64), (128, 128, 128)).save(tmp_path / "p.png")
    with pytest.raises(ValueError, match="unit square"):
        lookdev.photo_colour(tmp_path / "p.png", [0.5, 0.5, 1.2, 0.9], white_box=None, max_edge_px=64, limits=LIMITS)


def test_a_dim_photograph_matching_in_hue_and_saturation_is_consistent():
    # near-black cells with a warm cast: the photograph is too dim to count as chromatic, the plate-balanced render is not
    verdict, reason = lookdev.colour_verdict(np.array([0.020, 0.011, 0.006]), np.array([0.011, 0.0058, 0.0033]), limits=LIMITS)
    assert verdict == "consistent"
    assert "dim" in reason


def test_a_dim_photograph_with_another_hue_stays_inconsistent():
    verdict, _ = lookdev.colour_verdict(np.array([0.006, 0.011, 0.020]), np.array([0.011, 0.0058, 0.0033]), limits=LIMITS)
    assert verdict == "inconsistent"


def test_a_closeup_offset_moves_camera_and_aim():
    bounds = {"mirror": (np.array([-0.2, -1.0, -1.0]), np.array([0.0, 1.0, 1.0]))}
    spec = {"name": "c", "class": "mirror", "azimuth_deg": 180.0, "elevation_deg": 0.0, "distance_factor": 1.0, "focal_length_mm": 35.0, "position_offset_m": [0.0, 0.0, 1.5], "look_offset_m": [0.0, 0.0, 0.8]}
    view = lookdev.closeup_views(bounds, [spec], aperture_mm=20.955)[0]
    assert view["position"][2] == pytest.approx(1.5)
    assert view["look_at"] == pytest.approx([-0.1, 0.0, 0.8])


def test_face_subsets_carry_their_own_family(tmp_path):
    from pxr import UsdShade, Vt
    path = tmp_path / "s.usda"
    stage = Usd.Stage.CreateNew(str(path))
    mesh = UsdGeom.Mesh.Define(stage, "/World/Panel")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    cells = UsdShade.Material.Define(stage, "/World/Looks/solar_cells")
    frame = UsdShade.Material.Define(stage, "/World/Looks/amber_kapton")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(frame)
    subset = UsdGeom.Subset.Define(stage, "/World/Panel/cells")
    subset.CreateElementTypeAttr(UsdGeom.Tokens.face)
    subset.CreateFamilyNameAttr("materialBind")
    subset.CreateIndicesAttr(Vt.IntArray([0]))
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(cells)
    stage.Save()
    families = lookdev.prim_families(path)
    assert families["/World/Panel"] == "amber_kapton"
    assert families["/World/Panel/cells"] == "solar_cells"


V1_1_RENDERS = __import__("pathlib").Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v1_1/validation_renders/mirror_specular")
V1_3_ATTEMPT_RENDERS = __import__("pathlib").Path("/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__20260927T202157Z__apmc5__985e79/attempt/outputs/runs/20260927T205947Z_validation_renders_v1_full/renders")
MIRROR_RULES = [{"view": view, "class": "primary_mirror_segment", "rivals": ["mirror_backplane_support"], "min_share": 0.9} for view in ("mirror_face_on", "mirror_oblique", "mirror_closeup")]


@readable.needs_records
@pytest.mark.parametrize("renders", [V1_1_RENDERS, V1_3_ATTEMPT_RENDERS], ids=["v1_1", "v1_3_attempt_985e79"])
def test_the_hidden_mirror_releases_are_rejected(renders):
    if not renders.is_dir():
        pytest.skip(f"fixture renders absent: {renders}")
    rows = lookdev.optical_visibility(renders, MIRROR_RULES)
    assert not any(row["passed"] for row in rows)
    assert max(row["share"] for row in rows) < 0.05


def write_review(tmp_path, *, green=True, failed=(), layers=("primary_mirror_segments.usda", "scene_compose_v1.usda")):
    review = tmp_path / "review"
    (review / "interface").mkdir(parents=True)
    paths = []
    for name in layers:
        path = review / "interface" / name
        path.write_text(f"#usda 1.0\n# {name}\n")
        paths.append(str(path))
    summary = {"run_id": "RUN_A", "green": green, "candidate_layers": paths, "acceptance": [{"id": f"LD-0{i}", "passed": f"LD-0{i}" not in failed} for i in range(1, 9)], "optical_visibility": [{"share": 0.98}, {"share": 0.77}]}
    (review / "run_summary.json").write_text(json.dumps(summary))
    gate = tmp_path / "gate_interface"
    gate.mkdir()
    for name in layers:
        (gate / name).write_text(f"#usda 1.0\n# {name}\n")
    return review / "run_summary.json", gate


def test_an_approved_green_review_of_the_same_layers_stands(tmp_path):
    summary, gate = write_review(tmp_path)
    standing = lookdev.review_standing(summary, gate, generated={"scene_compose_v1.usda"}, approved_run="RUN_A")
    assert standing["stands"] and standing["optical_min_share"] == pytest.approx(0.77)
    assert [row["layer"] for row in standing["layers"]] == ["primary_mirror_segments.usda"]


def test_a_review_without_approval_or_of_other_layers_or_red_does_not_stand(tmp_path):
    summary, gate = write_review(tmp_path, failed=("LD-04",))
    assert not lookdev.review_standing(summary, gate, generated=set(), approved_run="RUN_A")["stands"]
    summary, gate = write_review(tmp_path / "b")
    assert not lookdev.review_standing(summary, gate, generated=set(), approved_run="")["stands"]
    (gate / "primary_mirror_segments.usda").write_text("#usda 1.0\n# changed\n")
    assert not lookdev.review_standing(summary, gate, generated=set(), approved_run="RUN_A")["layers_matched"]


TEAM_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("target", ["jwst"])
def test_black_families_sit_at_their_photographed_floor(target):
    import yaml
    look = yaml.safe_load((TEAM_ROOT / "config" / "targets" / target / "lookdev.yaml").read_text(encoding="utf-8"))
    families = yaml.safe_load((TEAM_ROOT / "config" / "targets" / target / "appearance_spec.yaml").read_text(encoding="utf-8"))["families"]
    photos = __import__("pathlib").Path(look["photos_dir"])
    if not photos.is_dir():
        pytest.skip(f"reference photographs absent: {photos}")
    limits = lookdev.ColourLimits(**{**LIMITS.__dict__, "min_pixels": 200})
    assert look["floors"], f"{target} declares no black floors"
    for floor in look["floors"]:
        measured = lookdev.photo_floor(photos / floor["photo"], floor["boxes"], white_box=floor["white_box"], percentile=10.0, max_edge_px=4096, limits=limits)
        declared = float(families[floor["family"]]["reflectance"]["value"])
        assert measured["median"] > measured["floor"]
        assert 1 / 1.5 <= declared / measured["floor"] <= 1.5, f"{floor['family']} declares {declared} against a photographed floor of {measured['floor']:.4f}"


def test_the_floor_takes_the_dark_pixels_a_colour_median_drops(tmp_path):
    from PIL import Image
    image = np.full((40, 40, 3), 235, dtype=np.uint8)
    image[:, 20:] = 0
    image[:10, 20:] = 60
    Image.fromarray(image).save(tmp_path / "p.png")
    measured = lookdev.photo_floor(tmp_path / "p.png", [[0.5, 0.0, 1.0, 1.0]], white_box=[0.0, 0.0, 0.5, 1.0], percentile=10.0, max_edge_px=64, limits=LIMITS)
    assert measured["floor"] == 0.0
    assert measured["pixels"] == 800


def test_the_cleanroom_layer_is_one_white_dome(tmp_path):
    from pxr import UsdLux
    path = lookdev.author_cleanroom(tmp_path / "cleanroom.usda", radiance=1000.0)
    stage = Usd.Stage.Open(str(path))
    dome = UsdLux.DomeLight(stage.GetPrimAtPath("/World/LookdevCleanroom"))
    assert dome.GetIntensityAttr().Get() == 1000.0
    assert tuple(dome.GetColorAttr().Get()) == (1.0, 1.0, 1.0)
    assert dome.GetEnableColorTemperatureAttr().Get() is False
    assert not dome.GetTextureFileAttr().HasAuthoredValue()


def test_scene_lights_finds_the_sun_and_sky_to_switch_off(tmp_path):
    from pxr import UsdLux
    stage = Usd.Stage.CreateNew(str(tmp_path / "env.usda"))
    UsdLux.DistantLight.Define(stage, "/World/Environment/Sun")
    UsdLux.DomeLight.Define(stage, "/World/Environment/StarDome")
    UsdGeom.Xform.Define(stage, "/World/Environment/Frame")
    assert sorted(lookdev.scene_lights(stage, "/World/Environment")) == ["/World/Environment/StarDome", "/World/Environment/Sun"]
    with pytest.raises(ValueError, match="no prim"):
        lookdev.scene_lights(stage, "/World/Missing")


def test_the_grey_card_target_is_its_display_value():
    from dtlib import glare
    assert abs(float(glare.srgb_to_linear(np.array(lookdev.srgb_encode(0.18)))) - 0.18) < 1e-9
    assert abs(lookdev.srgb_encode(0.18) - 0.4614) < 1e-3


def test_a_plate_that_meters_takes_no_fixed_exposure():
    view = lookdev.plate_view("plate_cleanroom", position=np.zeros(3), sun=np.array([0.0, 0.0, 1.0]), distance_m=3.0, focal_length_mm=50.0, aperture_mm=20.955, exposure_time_s=None)
    assert "exposure_time_s" not in view
    assert view["up"] == [1.0, 0.0, 0.0]


def test_pixels_per_metre_follow_the_camera_and_the_masked_depth(tmp_path):
    # a 50 mm lens over a 20 mm aperture on a 1000 px frame is 2500 px of focal length; at 5 m one metre spans 500 px
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "v.sidecar.json").write_text(json.dumps({"focal_length_mm": 50.0, "horizontal_aperture_mm": 20.0, "width": 1000, "exposure": {"exposure_time_s": 1.0}}))
    depth = np.full((4, 4), 5.0)
    depth[0, 0] = np.inf
    np.save(tmp_path / "v__distance_to_camera.npy", depth)
    mask = np.ones((4, 4), dtype=bool)
    assert lookdev.px_per_metre(tmp_path, "v", mask) == pytest.approx(500.0)
    assert np.isnan(lookdev.px_per_metre(tmp_path, "w", mask))


def test_a_photographed_feature_is_scaled_to_the_size_the_check_reads(tmp_path):
    from PIL import Image
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (4000, 2000)).save(path)
    assert lookdev.photo_feature_px(path, 80.0, max_edge_px=1000) == pytest.approx(20.0)
    assert lookdev.photo_feature_px(path, 80.0, max_edge_px=8000) == pytest.approx(80.0)


def test_a_single_component_closeup_carries_its_declared_class_floor():
    bounds = {"panel": (np.array([-1.0, -0.1, -1.0]), np.array([1.0, 0.1, 1.0]))}
    specs = [{"name": "cells", "class": "panel", "azimuth_deg": 90, "elevation_deg": 0, "distance_factor": 0.7, "focal_length_mm": 50, "require_semantic_classes": 1},
             {"name": "wide", "class": "panel", "azimuth_deg": 90, "elevation_deg": 10, "distance_factor": 1.0, "focal_length_mm": 24}]
    views = {v["name"]: v for v in lookdev.closeup_views(bounds, specs, aperture_mm=20.955)}
    assert views["cells"]["require_semantic_classes"] == 1
    assert "require_semantic_classes" not in views["wide"]
