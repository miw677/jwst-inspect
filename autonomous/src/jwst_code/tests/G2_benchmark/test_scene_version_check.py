"""Scene-version check (G2_benchmark.raster.scene_version_check, G2_benchmark.eval.scene_version_score): Group 1's
recorded changes applied to a capture's scene by unique path suffix, with every mismatch refused, and the paired
per-frame difference with its bootstrap interval."""
import csv
import json

import numpy as np
import pytest

from G2_benchmark.eval.scene_version_score import paired_difference


def scene_version_module():
    pytest.importorskip("pxr")
    return pytest.importorskip("G2_benchmark.raster.scene_version_check")


MOUNT = "/World/envs/env_0"
MATERIALS = "/Looks/MeasuredMaterials"
BLANKET = "/ThermalBlanket/Blanket_555/Geom/James_Webb_Space_Telescope_silver_mli"


def capture_stage(bound_to="silver_mli"):
    """A capture's scene in miniature: Group 1's prims mounted under the capture's own root."""
    from pxr import Sdf, Usd, UsdShade

    stage = Usd.Stage.CreateInMemory()
    for name in ("silver_mli", "black_kapton_mli"):
        UsdShade.Material.Define(stage, MOUNT + MATERIALS + "/" + name)
    shader = UsdShade.Shader.Define(stage, MOUNT + MATERIALS + "/si_coated_kapton_membrane/MdlSurface")
    shader.CreateInput("geometry_normal_image", Sdf.ValueTypeNames.Asset)
    blanket = stage.DefinePrim(MOUNT + BLANKET, "Mesh")
    blanket.CreateRelationship("material:binding").SetTargets([MOUNT + MATERIALS + "/" + bound_to])
    return stage


def derivations(folder):
    """v3 and v4 DERIVATION.json records in the publications' own format."""
    (folder / "v3").mkdir()
    (folder / "v4").mkdir()
    (folder / "v3" / "DERIVATION.json").write_text(json.dumps({"tagged_inputs": [{
        "path": "/World" + MATERIALS + "/si_coated_kapton_membrane{materialModel=mdl}MdlSurface"
                ".inputs:geometry_normal_image", "input": "geometry_normal_image"}]}))
    (folder / "v4" / "DERIVATION.json").write_text(json.dumps({"corrections": [{
        "prim": "/World" + BLANKET, "from": "/World" + MATERIALS + "/silver_mli",
        "to": "/World" + MATERIALS + "/black_kapton_mli"}]}))
    return folder


def test_a_published_path_must_match_exactly_one_prim_of_the_capture():
    check = scene_version_module()
    paths = [MOUNT + "/Bus/Panel_001", MOUNT + "/Bus/Panel_011", MOUNT + "/Sunshield/Layer_000"]
    assert check.unique_suffix(paths, "/World/Sunshield/Layer_000") == MOUNT + "/Sunshield/Layer_000"
    with pytest.raises(ValueError):
        check.unique_suffix(paths, "/World/Bus/Panel_002")          # none
    with pytest.raises(ValueError):
        check.unique_suffix(paths + [MOUNT + "/Spare/Bus/Panel_001"], "/World/Bus/Panel_001")   # two


def test_v4_tags_the_normal_map_raw_and_rebinds_the_blanket(tmp_path):
    check = scene_version_module()
    stage = capture_stage()
    applied = check.apply_v4(stage, derivations(tmp_path))
    shader = stage.GetPrimAtPath(MOUNT + MATERIALS + "/si_coated_kapton_membrane/MdlSurface")
    assert shader.GetAttribute("inputs:geometry_normal_image").GetColorSpace() == "raw"
    targets = stage.GetPrimAtPath(MOUNT + BLANKET).GetRelationship("material:binding").GetTargets()
    assert [str(t) for t in targets] == [MOUNT + MATERIALS + "/black_kapton_mli"]
    assert [a["kind"] for a in applied] == ["tag raw", "rebind"]


def test_a_blanket_bound_to_another_material_is_refused(tmp_path):
    check = scene_version_module()
    stage = capture_stage(bound_to="black_kapton_mli")              # not what v4 says it changes from
    with pytest.raises(ValueError):
        check.apply_v4(stage, derivations(tmp_path))


def test_the_paired_difference_skips_undefined_frames_and_brackets_its_mean():
    rng = np.random.default_rng(50)
    b = rng.uniform(0.3, 0.6, 40)
    a = b + 0.02 + rng.normal(0, 0.01, 40)
    a[3] = np.nan                                                    # a frame without the part
    draws = rng.integers(0, 40, size=(2000, 40))
    result = paired_difference(a, b, draws)
    assert result["frames"] == 39
    assert result["mean"] == pytest.approx(np.nanmean(a - b))
    assert result["ci95"][0] < result["mean"] < result["ci95"][1] and result["ci95"][0] > 0
    assert paired_difference(a, b, draws) == result                  # the same draws, the same interval


def test_the_frames_are_one_splits_rt_frames_of_the_capture_every_kth(tmp_path):
    check = scene_version_module()
    rows = [{"split": split, "renderer": renderer, "capture_run_id": capture, "frame_id": frame}
            for capture in ("capture_a", "capture_b") for split, frames in (("val", (5, 1, 3, 9)), ("test", (2, 4)))
            for frame in frames for renderer in ("rt", "pt", "raster")]
    with (tmp_path / "rows.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert check.val_frames(tmp_path, "capture_a", 1) == [1, 3, 5, 9]          # val, every frame, in order
    assert check.val_frames(tmp_path, "capture_a", 2) == [1, 5]
    assert check.val_frames(tmp_path, "capture_b", 1, "test") == [2, 4]
    assert check.val_frames(tmp_path, "capture_c", 1) == []
