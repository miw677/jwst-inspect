"""The re-gate instrument against the published packages it was built for, and its own arithmetic."""

from __future__ import annotations

import getpass
from pathlib import Path

import numpy as np
import pytest
import readable  # missing and untraversable paths both read as not mounted

from dtlib import regate

ASSETS = Path("/data/shared/assets/digital_twin")
V1_1 = ASSETS / "jwst_inspect_scene/versions/v1_1"
V1_1_ROOT = V1_1 / "jwst_inspect_scene_v1_1.usda"
ROMAN_V0_1_ROOT = ASSETS / "roman_inspect_scene/versions/v0_1/roman_inspect_scene_v0_1.usda"
ROMAN_V0_2 = ASSETS / "roman_inspect_scene/versions/v0_2"
EXECUTION = "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/"
RELOCATIONS = (("/data/groups/digital_twin/", EXECUTION),)
WEEK_05_STAGE = Path(EXECUTION) / "runs/20260905T141912Z_week_05_full/usd/scene_lighting_mirror_specular.usda"

needs_assets = pytest.mark.skipif(not readable.is_file(V1_1_ROOT), reason="published v1.1 package not mounted")


@needs_assets
def test_the_walk_reproduces_the_v1_1_root_and_needs_no_relocation() -> None:
    graph = regate.walk(V1_1_ROOT, RELOCATIONS)
    assert graph.complete
    assert len(graph.layers) == 14
    assert graph.remaps == []


@readable.needs_records
@needs_assets
def test_what_rendered_v1_1_lacks_only_the_bus_surface_and_shares_every_other_layer_byte_for_byte() -> None:
    root, stage = regate.walk(V1_1_ROOT, RELOCATIONS), regate.walk(WEEK_05_STAGE, RELOCATIONS)
    assert stage.complete and len(stage.remaps) == 12
    verdict = regate.compare_graphs(root, stage)
    assert verdict["root_only"] == ["bus_surface_v1.usda"]
    assert verdict["shared_bytes_differ"] == []


@needs_assets
def test_a_partial_graph_is_refused_rather_than_compared() -> None:
    root = regate.walk(V1_1_ROOT, RELOCATIONS)
    dangling = regate.walk(WEEK_05_STAGE)
    assert not dangling.complete
    with pytest.raises(ValueError, match="partial graphs"):
        regate.compare_graphs(root, dangling)


@needs_assets
def test_roman_v0_1_composes_geometry_another_account_holds_privately() -> None:
    graph = regate.walk(ROMAN_V0_1_ROOT, RELOCATIONS)
    if graph.complete:
        # the one account that built the layers can read them; its graph composes them beside the shared copies of the same name
        user = getpass.getuser()
        private = [Path(item["also"]) for item in graph.collisions if not item["also"].startswith("/data/shared/")]
        assert private and all(path.owner() == user for path in private)
    else:
        assert {item["reason"] for item in graph.unresolved} == {"private"}


@needs_assets
def test_the_swapped_layers_author_nothing_their_order_could_decide() -> None:
    overlap = regate.order_overlap(V1_1 / "layers/topology_repairs.usdc", V1_1 / "layers/scene_compose_v1.usda")
    assert overlap["properties_both_differ"] == 0
    assert overlap["prim_metadata_conflicts"] == 0


@needs_assets
def test_provenance_tells_the_post_fix_control_from_a_pre_fix_frame() -> None:
    pre = next((V1_1 / "validation_renders/mirror_specular").glob("*.sidecar.json"))
    post = next(ROMAN_V0_2.rglob("*.sidecar.json"))
    assert regate.frame_provenance(pre, V1_1_ROOT) == "upstream_stage"
    assert regate.frame_provenance(post, ROMAN_V0_2 / "roman_inspect_scene_v0_2.usda") == "package_root"


def test_class_mad_measures_each_class_on_its_own_pixels_and_skips_small_ones() -> None:
    reference = np.zeros((4, 4, 3), dtype=np.float32)
    candidate = reference.copy()
    candidate[:2] = 0.5
    semantic = np.zeros((4, 4), dtype=np.int64)
    semantic[:2] = 7
    semantic[3, 3] = 9
    out = regate.class_mad(np, candidate, reference, semantic, {0: "background", 7: "spacecraft_bus", 9: "tiny"}, min_pixels=2)
    assert out["spacecraft_bus"] == (pytest.approx(0.5), 8)
    assert out["background"] == (pytest.approx(0.0), 7)
    assert "tiny" not in out


@readable.needs_records
@needs_assets
def test_a_relocated_copy_of_the_glue_composes_completely_and_leaves_its_source_alone(tmp_path: Path) -> None:
    before = regate.sha256_file(WEEK_05_STAGE)
    stage = regate.walk(WEEK_05_STAGE, RELOCATIONS)
    rewrites = {item["asset"]: item["to"] for item in stage.remaps if item["from"] == WEEK_05_STAGE.name}
    applied = regate.relocate_layer(WEEK_05_STAGE, tmp_path / WEEK_05_STAGE.name, rewrites)
    assert len(applied) == len(rewrites) == 2
    assert regate.sha256_file(WEEK_05_STAGE) == before


@readable.needs_records
@needs_assets
def test_the_relocated_upstream_graph_composes_as_written_and_matches_the_original(tmp_path: Path) -> None:
    copy, applied = regate.relocate_graph(WEEK_05_STAGE, RELOCATIONS, tmp_path)
    relocated = regate.walk(copy)
    assert relocated.complete and relocated.remaps == []
    assert len(applied) == 12
    original = regate.walk(WEEK_05_STAGE, RELOCATIONS)
    # the copies differ only in where their arcs point, so every non-copied layer is the very same file
    assert set(relocated.layers) == set(original.layers)
    assert all(relocated.layers[n] == original.layers[n] for n in original.layers if n not in {WEEK_05_STAGE.name, "scene_v1_1_release_candidate.usda"})


@readable.needs_records
@needs_assets
def test_strength_order_finds_the_one_swapped_pair_between_v1_1_and_what_rendered_it() -> None:
    root = regate.strength_order(V1_1_ROOT, RELOCATIONS)
    stage = regate.strength_order(WEEK_05_STAGE, RELOCATIONS)
    assert regate.swapped_pairs(root, stage) == [("scene_compose_v1.usda", "topology_repairs.usdc")]


@needs_assets
def test_two_week_05_runs_compose_the_same_content_and_the_root_does_not() -> None:
    other = Path(EXECUTION) / "runs/20260905T011953Z_week_05_full/usd/scene_lighting_mirror_specular.usda"
    a, b = regate.walk(WEEK_05_STAGE, RELOCATIONS), regate.walk(other, RELOCATIONS)
    assert regate.content_signature(a) == regate.content_signature(b)
    assert regate.content_signature(a) != regate.content_signature(regate.walk(V1_1_ROOT, RELOCATIONS))


@readable.needs_records
@needs_assets
def test_a_stage_named_where_it_sat_when_it_rendered_is_resolved_like_any_arc() -> None:
    named = Path("/data/groups/digital_twin/runs/20260905T141912Z_week_05_full/usd/scene_lighting_mirror_specular.usda")
    assert not named.exists()
    graph = regate.walk(named, RELOCATIONS)
    assert graph.complete
    assert graph.start == WEEK_05_STAGE
    assert graph.remaps[0]["from"] == "<start>"


@readable.needs_records
@needs_assets
def test_relocating_from_the_path_a_sidecar_names_gives_the_same_copy(tmp_path: Path) -> None:
    named = Path("/data/groups/digital_twin/runs/20260905T141912Z_week_05_full/usd/scene_lighting_mirror_specular.usda")
    copy, applied = regate.relocate_graph(named, RELOCATIONS, tmp_path)
    relocated = regate.walk(copy)
    assert relocated.complete and relocated.remaps == [] and len(applied) == 12
    assert regate.content_signature(relocated) == regate.content_signature(regate.walk(named, RELOCATIONS))


@readable.needs_records
@needs_assets
def test_strength_order_resolves_a_stage_named_where_it_sat() -> None:
    named = Path("/data/groups/digital_twin/runs/20260905T141912Z_week_05_full/usd/scene_lighting_mirror_specular.usda")
    assert regate.strength_order(named, RELOCATIONS) == regate.strength_order(WEEK_05_STAGE, RELOCATIONS)


@needs_assets
def test_byte_identical_roots_in_two_packages_can_compose_two_scenes() -> None:
    sibling = ASSETS / "jwst_inspect_scene/versions/v1_1.replaced_20260905T144202Z_week_06_full"
    copy = ASSETS / "jwst_inspect_scene/versions/v1_1.replaced_20260905T163749Z_week_06_full"
    assert regate.sha256_file(V1_1_ROOT) == regate.sha256_file(sibling / "jwst_inspect_scene_v1_1.usda")
    assert regate.composition_identity(V1_1) != regate.composition_identity(sibling)
    assert regate.composition_identity(V1_1) == regate.composition_identity(copy)


SEALED_V1_2 = Path("/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__20260924T031004Z__apmc5__959e27/attempt/outputs/publish/jwst_inspect_scene_v1_2")


@pytest.mark.skipif(not readable.is_dir(SEALED_V1_2), reason="sealed v1.2 not mounted")
def test_a_sealed_package_is_intact_through_its_seal_though_its_own_manifest_predates_the_rewrite() -> None:
    counts = regate.package_fixity(SEALED_V1_2)
    assert counts["mismatched"] == 0 and counts["missing"] == 0
    assert counts["rewritten_by_seal"] == 42
    assert regate.seal_of(SEALED_V1_2) is not None


@needs_assets
def test_a_published_package_is_checked_against_its_own_manifest() -> None:
    assert regate.seal_of(V1_1) is None
    counts = regate.package_fixity(V1_1)
    assert counts["mismatched"] == 0 and counts["rows"] == 441


@readable.needs_records
@needs_assets
def test_a_knocked_in_copy_composes_every_layer_the_root_does_in_the_roots_order(tmp_path: Path) -> None:
    copy, _ = regate.relocate_graph(WEEK_05_STAGE, RELOCATIONS, tmp_path / "relocated")
    before = {p.name: regate.sha256_file(p) for p in (tmp_path / "relocated").iterdir()}
    knocked, inserted = regate.knock_in(copy, V1_1_ROOT, ["bus_surface_v1.usda"], tmp_path / "knock_in")
    assert inserted == [{"layer": "bus_surface_v1.usda", "after": "mli_and_truss_v1.usda", "into": "scene_v1_1_release_candidate.usda", "source": str(V1_1 / "layers/bus_surface_v1.usda")}]
    graph = regate.walk(knocked)
    assert graph.complete and graph.remaps == []
    verdict = regate.compare_graphs(regate.walk(V1_1_ROOT, RELOCATIONS), graph)
    assert verdict["root_only"] == [] and verdict["shared_bytes_differ"] == []
    order = regate.strength_order(knocked)
    assert order.index("bus_surface_v1.usda") == order.index("mli_and_truss_v1.usda") + 1
    assert {p.name: regate.sha256_file(p) for p in (tmp_path / "relocated").iterdir()} == before


@readable.needs_records
@needs_assets
def test_a_knock_in_refuses_a_layer_whose_neighbour_the_stage_does_not_compose(tmp_path: Path) -> None:
    copy, _ = regate.relocate_graph(WEEK_05_STAGE, RELOCATIONS, tmp_path / "relocated")
    with pytest.raises(ValueError, match="is not in list|no layer under"):
        regate.knock_in(copy, V1_1_ROOT, ["absent_layer.usda"], tmp_path / "knock_in")


@pytest.mark.skipif(not readable.is_dir(SEALED_V1_2), reason="sealed v1.2 not mounted")
def test_a_sealed_packages_frames_name_a_packaged_root_of_the_same_composition_inside_its_attempt() -> None:
    import json
    side = next((SEALED_V1_2 / "validation_renders").rglob("*.sidecar.json"))
    named = regate.sealed_named_stage(json.loads(side.read_text())["stage"], SEALED_V1_2)
    assert named is not None and "/package/" in str(named)
    assert regate.composition_identity(named.parent) == regate.composition_identity(SEALED_V1_2)
    assert regate.sealed_named_stage("/somewhere/else/root.usda", SEALED_V1_2) is None


@needs_assets
def test_a_wrapper_opens_the_root_in_a_preset_and_composes_nothing_else(tmp_path: Path) -> None:
    from pxr import Usd

    before = regate.sha256_file(V1_1_ROOT)
    wrapper = regate.author_selection(V1_1_ROOT, "/World/Environment", "lighting", "sunshield_backlit", tmp_path / "root_sunshield_backlit.usda")
    graph, root = regate.walk(wrapper), regate.walk(V1_1_ROOT, RELOCATIONS)
    assert graph.complete and graph.remaps == []
    assert set(graph.layers) - set(root.layers) == {wrapper.name}
    verdict = regate.compare_graphs(root, graph)
    assert verdict["root_only"] == [] and verdict["shared_bytes_differ"] == []
    opened = Usd.Stage.Open(str(wrapper))
    assert opened.GetPrimAtPath("/World/Environment").GetVariantSets().GetVariantSelection("lighting") == "sunshield_backlit"
    shipped = Usd.Stage.Open(str(V1_1_ROOT))
    assert shipped.GetPrimAtPath("/World/Environment").GetVariantSets().GetVariantSelection("lighting") == "mirror_specular"
    assert opened.GetMetadata("upAxis") == "Z" and opened.GetDefaultPrim().GetName() == "World"
    assert regate.sha256_file(V1_1_ROOT) == before


def test_a_wrapper_refuses_a_property_path(tmp_path: Path) -> None:
    with pytest.raises((ValueError, FileNotFoundError)):
        regate.author_selection(V1_1_ROOT, "/World/Environment.lighting", "lighting", "x", tmp_path / "w.usda")
