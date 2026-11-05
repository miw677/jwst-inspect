"""Side-by-side v2: any number of subjects placed left to right in Z-up metres, framed, labelled and digested, relocatable with relative references."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

from programs import side_by_side


def _box_stage(path: Path, *, size: tuple[float, float, float], up: str, metres_per_unit: float) -> Path:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, up)
    UsdGeom.SetStageMetersPerUnit(stage, metres_per_unit)
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/Root/Body")
    cube.CreateSizeAttr(1.0)
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    stage.GetRootLayer().Save()
    return path


def test_three_subjects_in_order_and_z_up_metres(tmp_path: Path) -> None:
    a = _box_stage(tmp_path / "a.usda", size=(2.0, 4.0, 3.0), up="Z", metres_per_unit=1.0)
    b = _box_stage(tmp_path / "b.usda", size=(200.0, 600.0, 400.0), up="Y", metres_per_unit=0.01)
    c = _box_stage(tmp_path / "c.usda", size=(2.0, 2.0, 2.0), up="Z", metres_per_unit=1.0)
    out = tmp_path / "set" / "compare.usda"
    code = side_by_side.main(["--subject", f"Nasa:NASA original={a}", "--subject", f"First:v0.2={b}", "--subject", f"Current:v0.3={c}", "--out", str(out), "--gap-m", "5", "--relative"])
    assert code == 0
    record = json.loads(out.with_suffix(".sidecar.json").read_text())
    assert record["schema"] == "side-by-side-stage-v2"
    assert record["anonymous_layers"] == [], "the stage's own session layer is not a composition dependency"
    subjects = {s["scope"]: s for s in record["subjects"]}
    assert [s["scope"] for s in record["subjects"]] == ["Nasa", "First", "Current"]
    assert subjects["First"]["extent_m"] == pytest.approx([2.0, 4.0, 6.0]), "a Y-up centimetre stage measures in Z-up metres"
    assert subjects["Nasa"]["y_offset_m"] < subjects["First"]["y_offset_m"] < subjects["Current"]["y_offset_m"]
    stage = Usd.Stage.Open(str(out))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    boxes = {name: cache.ComputeWorldBound(stage.GetPrimAtPath(f"/World/{name}")).ComputeAlignedRange() for name in subjects}
    assert boxes["First"].GetMin()[1] - boxes["Nasa"].GetMax()[1] == pytest.approx(5.0, abs=1e-6)
    assert boxes["First"].GetSize()[2] == pytest.approx(6.0, abs=1e-6) and boxes["First"].GetMin()[2] == pytest.approx(0.0, abs=1e-6)
    assert stage.GetPrimAtPath("/World/First").GetDisplayName() == "v0.2"
    assert all(stage.GetPrimAtPath(f"/World/Cameras/{n}") for n in (*subjects, "Overview"))
    assert not Path(subjects["Nasa"]["reference"]).is_absolute()


def test_two_subject_form_still_works(tmp_path: Path) -> None:
    a = _box_stage(tmp_path / "a.usda", size=(1.0, 1.0, 1.0), up="Z", metres_per_unit=1.0)
    b = _box_stage(tmp_path / "b.usda", size=(1.0, 1.0, 1.0), up="Z", metres_per_unit=1.0)
    out = tmp_path / "pair.usda"
    assert side_by_side.main(["--left", str(a), "--right", str(b), "--out", str(out)]) == 0
    assert [s["scope"] for s in json.loads(out.with_suffix(".sidecar.json").read_text())["subjects"]] == ["NasaDelivered", "RebuiltFromRaw"]


def test_closure_digest_changes_with_a_sublayer(tmp_path: Path) -> None:
    a = _box_stage(tmp_path / "a.usda", size=(1.0, 1.0, 1.0), up="Z", metres_per_unit=1.0)
    before = side_by_side.measure(a)["closure_sha256"]
    extra = Usd.Stage.CreateNew(str(tmp_path / "extra.usda"))
    extra.GetRootLayer().Save()
    layer = Sdf.Layer.FindOrOpen(str(a))
    layer.subLayerPaths.append(str(tmp_path / "extra.usda"))
    layer.Save()
    assert side_by_side.measure(a)["closure_sha256"] != before


def test_frame_turns_one_subject_into_the_others_frame(tmp_path: Path) -> None:
    delivered = _box_stage(tmp_path / "delivered.usda", size=(12.0, 7.0, 4.0), up="Z", metres_per_unit=1.0)
    rebuilt = _box_stage(tmp_path / "rebuilt.usda", size=(12.0, 4.0, 7.0), up="Z", metres_per_unit=1.0)
    assert side_by_side.measure(delivered, (-90.0, 0.0, 0.0))["extent_m"] == pytest.approx([12.0, 4.0, 7.0])
    out = tmp_path / "framed.usda"
    code = side_by_side.main(["--subject", f"Nasa={delivered}", "--subject", f"First={rebuilt}", "--frame", "Nasa=-90,0,0", "--out", str(out)])
    assert code == 0
    subjects = {s["scope"]: s for s in json.loads(out.with_suffix(".sidecar.json").read_text())["subjects"]}
    assert subjects["Nasa"]["frame_xyz_deg"] == [-90.0, 0.0, 0.0] and subjects["First"]["frame_xyz_deg"] == [0.0, 0.0, 0.0]
    stage = Usd.Stage.Open(str(out))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    composed = cache.ComputeWorldBound(stage.GetPrimAtPath("/World/Nasa")).ComputeAlignedRange().GetSize()
    assert list(composed) == pytest.approx([12.0, 4.0, 7.0], abs=1e-5), "the authored op turns the subject as the measurement does"
    assert UsdGeom.Xformable(stage.GetPrimAtPath("/World/First/Centered/Converted")).GetXformOpOrderAttr().Get() == ["xformOp:scale", "xformOp:rotateXYZ"]


def test_frame_must_name_a_subject(tmp_path: Path) -> None:
    a = _box_stage(tmp_path / "a.usda", size=(1.0, 1.0, 1.0), up="Z", metres_per_unit=1.0)
    with pytest.raises(SystemExit):
        side_by_side.main(["--subject", f"A={a}", "--subject", f"B={a}", "--frame", "C=0,0,90", "--out", str(tmp_path / "x.usda")])
