"""A capture session holds every argument but the stage, outputs and views fixed, serves requests in order, and refuses a wrapper a sublayer swap cannot reproduce."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pxr import Sdf, Usd, UsdGeom

from programs import capture_suite


def _args(generation: str, **overrides: str) -> list[str]:
    base = {"--stage": f"/runs/a/stages/stage_{generation}.usda", "--out-dir": f"/runs/a/renders/{generation}", "--views": f"/runs/a/renders/{generation}/views.json", "--width": "64", "--height": "48", "--total-spp": "16", "--report": f"/runs/a/renders/{generation}/capture_report.json", "--contract": f"/runs/a/renders/{generation}/kit_contract.json"}
    base.update(overrides)
    return [token for pair in base.items() for token in pair]


def test_generations_differing_only_in_stage_outputs_and_views_share_a_signature() -> None:
    parser = capture_suite.build_parser()
    first = capture_suite.request_signature(parser.parse_args(_args("g00")), b"contract")
    second = capture_suite.request_signature(parser.parse_args(_args("g01")), b"contract")
    assert first == second


def test_a_changed_sample_count_or_contract_changes_the_signature() -> None:
    parser = capture_suite.build_parser()
    first = capture_suite.request_signature(parser.parse_args(_args("g00")), b"contract")
    assert capture_suite.request_signature(parser.parse_args(_args("g01", **{"--total-spp": "32"})), b"contract") != first
    assert capture_suite.request_signature(parser.parse_args(_args("g01")), b"other contract") != first


def test_requests_are_served_lowest_first_and_answered_ones_are_skipped(tmp_path: Path) -> None:
    for seq in (3, 1, 2):
        (tmp_path / f"request_{seq:06d}.json").write_text(json.dumps({"seq": seq}), encoding="utf-8")
    (tmp_path / "response_000001.json").write_text("{}", encoding="utf-8")
    assert capture_suite._next_request(tmp_path, set()) == (2, tmp_path / "request_000002.json")
    assert capture_suite._next_request(tmp_path, {2}) == (3, tmp_path / "request_000003.json")


def test_an_idle_session_closes_after_its_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capture_suite, "SESSION_IDLE_S", 0.0)
    assert capture_suite._next_request(tmp_path, set()) is None


def _session(tmp_path: Path) -> dict:
    scene = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(scene))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.GetRootLayer().Save()
    first = Sdf.Layer.CreateNew(str(tmp_path / "stage_g00.usda"))
    first.subLayerPaths = [str(scene)]
    first.defaultPrim = "World"
    first.pseudoRoot.SetInfo("upAxis", "Z")
    first.Save()
    session: dict = {}
    capture_suite.open_session_stage(session, Usd.Stage.Open(first), tmp_path / "stage_g00.usda")
    return session


def test_a_wrapper_that_authors_prims_is_refused(tmp_path: Path) -> None:
    session = _session(tmp_path)
    layer = Sdf.Layer.CreateNew(str(tmp_path / "stage_g01.usda"))
    layer.subLayerPaths = [str(tmp_path / "scene.usda")]
    layer.defaultPrim = "World"
    layer.pseudoRoot.SetInfo("upAxis", "Z")
    Sdf.CreatePrimInLayer(layer, "/World/Extra")
    layer.Save()
    with pytest.raises(RuntimeError, match="sublayer-only"):
        capture_suite.swap_session_stage(None, session, tmp_path / "stage_g01.usda", 0)


def test_a_wrapper_with_other_layer_metadata_is_refused(tmp_path: Path) -> None:
    session = _session(tmp_path)
    layer = Sdf.Layer.CreateNew(str(tmp_path / "stage_g01.usda"))
    layer.subLayerPaths = [str(tmp_path / "scene.usda")]
    layer.defaultPrim = "World"
    layer.pseudoRoot.SetInfo("upAxis", "Y")
    layer.Save()
    with pytest.raises(RuntimeError, match="layer metadata"):
        capture_suite.swap_session_stage(None, session, tmp_path / "stage_g01.usda", 0)
