"""The JWST evaluation mode: published JWST v3 read in place under Group 1's evaluation lighting, nothing else changed."""
import json
from pathlib import Path

import pytest

from interface.group1 import group1_survey, scene_composition, viewpoint_table
from interface.group1.asset_baseline import published_scene_assets
from interface.group1.group1_adapter import GROUP1_SCENE_FILES, GROUP1_SCENE_MODES
from interface.runtime_assets import published_asset_path, published_assets_metadata, runtime_assets_metadata

# Group 1's record of the flight-reachable lighting per target (G1-04 evaluation lighting notice).
EVALUATION_LIGHTING = Path("/data/groups/digital_twin/data/calibration/evaluation_lighting_jwst.json")
LIGHTING_LAYER = "layers/lighting_presets_v1.usda"


def _layer(mode):
    pytest.importorskip("pxr.Sdf")
    from pxr import Sdf

    return Sdf.Layer.FindOrOpen(str(GROUP1_SCENE_FILES[mode]))


def _published_name():
    names = published_scene_assets(GROUP1_SCENE_FILES["jwst_eval"])
    assert len(names) == 1, names
    return names[0]


def test_mode_is_registered_with_its_published_version_and_jwst_labels():
    name = _published_name()
    assert "jwst_eval" in GROUP1_SCENE_MODES and "jwst_eval" in viewpoint_table.TABLE_MODES
    assert published_scene_assets(GROUP1_SCENE_FILES["jwst"]) == ()
    assert group1_survey.jwst_eval_asset() == str(published_asset_path(name)) and not hasattr(group1_survey, "JWST_EVAL_ASSET")
    if not Path(group1_survey.REGION_REGISTRY).is_file():
        pytest.skip(f"runtime snapshot registry {group1_survey.REGION_REGISTRY} is not on this host")
    jwst = group1_survey._read_region_contract("jwst")
    evaluation = group1_survey._read_region_contract("jwst_eval")
    assert evaluation[0] == jwst[0] and evaluation[1]["target"] == jwst[1]["target"] == "jwst"
    assert {key: value for key, value in evaluation[1].items() if key != "asset"} == {
        key: value for key, value in jwst[1].items() if key != "asset"}
    assert evaluation[1]["asset"] == str(published_asset_path(name)) != jwst[1]["asset"]


def test_wrapper_keeps_the_jwst_inspector_and_camera_and_adds_no_light():
    evaluation, jwst = _layer("jwst_eval"), _layer("jwst")
    from pxr import Sdf

    world = evaluation.GetPrimAtPath("/World")
    assert [str(item.assetPath) for item in world.referenceList.prependedItems] == [f"locked:{_published_name()}"]
    assert list(world.nameChildren.keys()) == ["Inspector", "Environment", "OverviewCamera"]
    for path in ("/World/Inspector", "/World/OverviewCamera"):
        ours, theirs = evaluation.GetPrimAtPath(path), jwst.GetPrimAtPath(path)
        assert ours.specifier == theirs.specifier and ours.typeName == theirs.typeName
        assert list(ours.referenceList.prependedItems) == list(theirs.referenceList.prependedItems)
        assert {prop.name: prop.default for prop in ours.properties} == {prop.name: prop.default for prop in theirs.properties}
    environment = evaluation.GetPrimAtPath("/World/Environment")
    assert environment.specifier == Sdf.SpecifierOver and not environment.nameChildren and not environment.properties
    assert list(dict(environment.variantSelections)) == ["lighting"]
    assert evaluation.pseudoRoot.GetInfo("metersPerUnit") == 1.0 and evaluation.pseudoRoot.GetInfo("upAxis") == "Z"


def test_wrapper_selects_group1_flight_reachable_preset():
    wrapper = _layer("jwst_eval")
    selected = dict(wrapper.GetPrimAtPath("/World/Environment").variantSelections)["lighting"]
    from pxr import Sdf

    if not EVALUATION_LIGHTING.is_file():
        pytest.skip(f"Group 1 evaluation lighting record {EVALUATION_LIGHTING} is not on this host")
    record = json.loads(EVALUATION_LIGHTING.read_text(encoding="utf-8"))
    assert record["target"] == "jwst" and record["flight_reachable"] == [selected]
    assert record["presets"][selected]["regime"] == "flight_attitude"
    version = published_asset_path(_published_name()).parent
    if not (version / LIGHTING_LAYER).is_file():
        pytest.skip(f"pinned version {version} is not on this host")
    layer = Sdf.Layer.FindOrOpen(str(version / LIGHTING_LAYER))
    assert selected in layer.GetPrimAtPath("/World/Environment").variantSets["lighting"].variants


def test_committed_tables_describe_the_same_planner_views_under_the_current_pins():
    jwst = viewpoint_table.read_viewpoint_table("jwst")
    evaluation = viewpoint_table.read_viewpoint_table("jwst_eval")
    assert evaluation["table_sha256"] == jwst["table_sha256"] and evaluation["fingerprints"] == jwst["fingerprints"]
    provenance = evaluation["provenance"]
    names = tuple(provenance["published_assets"]["entries"])
    assert names == (_published_name(),)
    assert provenance["published_assets"]["entries"] == published_assets_metadata(names)["entries"]
    assert provenance["runtime_assets"]["manifest_sha256"] == runtime_assets_metadata()["manifest_sha256"]
    assert "published_assets" not in jwst["provenance"]
    assert viewpoint_table.viewpoint_table_identity("jwst_eval") == {"scene_mode": "jwst_eval", "sha256": jwst["table_sha256"]}


def test_real_composition_changes_lighting_and_materials_only():
    """Compose both modes through load_scene on the pinned assets; a host without them skips by name."""
    pytest.importorskip("pxr.Usd")
    version = published_asset_path(_published_name()).parent
    if not version.is_dir() or not Path(runtime_assets_metadata()["root"]).is_dir():
        pytest.skip(f"pinned version {version} or the runtime snapshot is not on this host")
    evaluation = scene_composition.describe_scene("jwst_eval")
    jwst = scene_composition.describe_scene("jwst")
    comparison = scene_composition.compare_reports(evaluation, jwst)
    assert all(comparison[section]["equal"] for section in ("zones", "geometry", "inspector")), comparison
    assert evaluation["composition_errors"] == [] and jwst["composition_errors"] == []
    lighting = evaluation["lighting"]
    wrapper = _layer("jwst_eval")
    selected = dict(wrapper.GetPrimAtPath("/World/Environment").variantSelections)["lighting"]
    assert lighting["variant_selection"] == lighting["preset_name"] == selected
    assert lighting["inspection_fills"] == [] and lighting["lights_outside_environment"] == []
    assert sorted(lighting["environment_lights"]) == ["Environment/StarDome", "Environment/Sun"]
    assert jwst["lighting"]["inspection_fills"] and jwst["lighting"]["variant_selection"] != selected
    assert set(jwst["materials"]["raw_inputs"]) < set(evaluation["materials"]["raw_inputs"])
    assert list(evaluation["provenance"]["published_assets"]["entries"]) == [_published_name()]
    assert jwst["provenance"]["published_assets"] is None


def test_compare_reports_flattens_sections():
    first = {"zones": {"a": 1, "b": {"c": [1, 2]}}, "lighting": {"lights": {}}}
    second = {"zones": {"a": 1, "b": {"c": [1, 3]}}, "lighting": {"lights": {"Sun": {"inputs:intensity": 2.0}}}}
    result = scene_composition.compare_reports(first, second)
    assert result["zones"] == {"equal": False, "differing": ["b.c"]}
    assert result["lighting"] == {"equal": False, "differing": ["lights", "lights.Sun.inputs:intensity"]}
    assert result["geometry"] == {"equal": True, "differing": []}


def test_plain_turns_pxr_values_into_json():
    pytest.importorskip("pxr.Gf")
    from pxr import Gf, Sdf, Vt

    assert scene_composition._plain(Gf.Quatf(1, 0, 0, 0)) == [1.0, 0.0, 0.0, 0.0]
    assert scene_composition._plain(Gf.Vec3d(1, 2, 3)) == [1.0, 2.0, 3.0]
    assert scene_composition._plain(Vt.TokenArray(["a", "b"])) == ["a", "b"]
    assert scene_composition._plain(Sdf.AssetPath("./x.png")) == "./x.png"
    assert scene_composition._plain(None) is None and scene_composition._plain(2.5) == 2.5
