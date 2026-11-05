"""The gallery and side-by-side tools read pinned published stages from a spec and frame whole-target views."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gallery = load("render_gallery")
side_by_side = load("render_side_by_side")
GALLERY_SPECS = sorted((ROOT / "config/presentation").glob("twin_render_gallery_v*.json"))
SBS_SPECS = sorted((ROOT / "config/presentation").glob("side_by_side_renders_v*.json"))


@pytest.mark.parametrize("path", GALLERY_SPECS, ids=lambda p: p.name)
def test_every_shipped_gallery_spec_names_pinned_existing_stages(path):
    spec = gallery.load_spec(path)
    assert spec["subjects"]


@pytest.mark.parametrize("path", SBS_SPECS, ids=lambda p: p.name)
def test_every_shipped_side_by_side_spec_names_pinned_existing_stages(path):
    assert side_by_side.load_spec(path)["stages"]


def write_spec(tmp_path: Path, stage: str, kind: str = "axes") -> Path:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"schema": "dt-twin-render-gallery-spec-v1", "fill_intensity": 1.0, "subjects": {"s": {"stage": stage, "kind": kind, "target": "jwst"}}}), encoding="utf-8")
    return path


def test_a_legacy_alias_stage_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not a pinned"):
        gallery.load_spec(write_spec(tmp_path, "/data/shared/assets/jwst_inspect_scene_v1_1/jwst_inspect_scene_v1_1.usda"))


def test_a_missing_stage_and_an_unknown_kind_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        gallery.load_spec(write_spec(tmp_path, "/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v0_0/missing.usda"))
    with pytest.raises(SystemExit, match="kind"):
        gallery.load_spec(write_spec(tmp_path, str(GALLERY_SPECS[0]), kind="orbit"))


def test_axis_views_sit_outside_the_extent_and_look_at_the_centre():
    centre, extent = [1.0, -2.0, 3.0], [28.36, 14.77, 12.03]
    views = gallery.axis_views(centre, extent)
    assert [v["name"] for v in views] == [name for name, _, _ in gallery.AXIS_VIEWS]
    for view in views:
        assert view["look_at"] == centre
        offset = [p - c for p, c in zip(view["position"], centre, strict=True)]
        axis = max(range(3), key=lambda i: abs(offset[i]))
        assert abs(offset[axis]) > extent[axis] / 2


def test_pair_views_are_two_whole_fit_cameras_outside_the_pair():
    centre, extent = [0.0, 0.0, 0.0], [28.36, 39.55, 12.25]
    views = gallery.pair_views(centre, extent)
    assert [v["name"] for v in views] == ["pair_wide", "pair_hero"]
    assert all(v["position"][0] > extent[0] / 2 for v in views)
