"""Each frozen G1-03 label and zone contract version names its signers and re-reads, value for value, from the published release, the zone layer, the policy clearance and the published run of record it cites; the current version also holds its inspector to the bytes it was derived from."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted
import yaml

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = {1: ROOT / "interface" / "v2" / "label_zone_contract_v1.yaml", 2: ROOT / "interface" / "v2" / "label_zone_contract_v2.yaml"}
CURRENT = max(VERSIONS)
FROZEN_ON = {1: "2026-09-25", 2: "2026-10-26"}
LIVE = readable.is_dir("/data/shared/assets/jwst_inspect_scene_v1_1")


def load(version: int) -> dict:
    return yaml.safe_load(VERSIONS[version].read_text(encoding="utf-8"))


@pytest.fixture(scope="module", params=sorted(VERSIONS), ids=lambda version: f"v{version}")
def version(request: pytest.FixtureRequest) -> int:
    return request.param


@pytest.fixture(scope="module")
def contract(version: int) -> dict:
    return load(version)


@pytest.fixture(scope="module")
def bundle(contract: dict) -> Path:
    published = Path(contract["published"]["asset"])
    if not readable.is_dir(published):
        pytest.skip(f"the published contract bundle {published} is not mounted on this host")
    return published


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_the_contract_is_frozen_and_names_its_signers(version: int, contract: dict) -> None:
    assert contract["status"] == "frozen" and contract["frozen_on"] == FROZEN_ON[version] and contract["task_card"] == "G1-03"
    signers = contract["authority"]["sign_off"]
    assert {s["role"] for s in signers} == {"owner", "reviewer", "recipient"}
    assert all(s["name"] and s["status"] for s in signers)


def test_zones_nest_strictly_from_keep_out_to_approach(contract: dict) -> None:
    zones = contract["zones"]["entries"]
    order = ["keep_out_shell", "standoff_shell", "approach_corridor"]
    radii = [zones[name]["radius_m"] for name in order]
    assert radii == sorted(radii) and len(set(radii)) == 3
    for inner, outer in zip(order, order[1:], strict=False):
        assert zones[outer]["contains"] == [inner]
    assert all(z["role"] == "survey" for n, z in zones.items() if n.endswith("_survey_zone"))


def test_the_policy_clearance_is_the_value_its_source_declares(contract: dict) -> None:
    clearance = contract["clearance"]
    path, _, key = clearance["policy_source"].split(",", 1)[0].partition("#")
    node = json.loads((ROOT / path).read_text(encoding="utf-8"))
    for part in key.split("."):
        node = node[part]
    assert clearance["policy_clearance_m"] == node


def test_the_visibility_criteria_assume_nothing_they_do_not_name(contract: dict) -> None:
    visibility = contract["optical_visibility"]
    assert "not evaluated" in visibility["status"]
    assert "none is assumed" in visibility["criteria"]["incidence"] and "none is assumed" in visibility["criteria"]["occlusion"]


def test_every_package_path_the_contract_cites_exists(contract: dict) -> None:
    footprint = contract["optical_visibility"]["footprint"]
    cited = [contract["extends"], contract["evidence"]["protocol"], contract["evidence"]["proof_set"], contract["clearance"]["trajectory"]["tool"], footprint["table"], contract["clearance"]["policy_source"].split(",", 1)[0].partition("#")[0]]
    for relative in cited:
        assert (ROOT / relative).exists(), relative
    assert sha256(ROOT / footprint["table"]) == footprint["sha256"]


@pytest.mark.skipif(not LIVE, reason="published JWST release not mounted on this host")
def test_every_published_path_the_contract_cites_exists(contract: dict) -> None:
    for path in (contract["target"]["release"], contract["target"]["scene"], contract["taxonomy"]["source"], contract["clearance"]["inspector"]["scene"]):
        assert Path(path).exists(), path


def test_the_committed_contract_is_the_published_copy(version: int, bundle: Path) -> None:
    committed = VERSIONS[version]
    assert sha256(committed) == sha256(bundle / committed.name)
    # the contract cannot carry its own asset's manifest digest, so the publication record carries it and every file answers to it
    publication = json.loads((bundle / "PUBLICATION.json").read_text(encoding="utf-8"))
    assert sha256(bundle / "PUBLICATION_MANIFEST.csv") == publication["manifest_sha256"]
    with (bundle / "PUBLICATION_MANIFEST.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["path"]: row["sha256"] for row in rows}[committed.name] == sha256(committed)
    for row in rows:
        assert (bundle / row["path"]).stat().st_size == int(row["bytes"]), row["path"]
        assert sha256(bundle / row["path"]) == row["sha256"], row["path"]


def test_the_zone_surface_and_gate_numbers_are_the_run_of_record(contract: dict, bundle: Path) -> None:
    run = bundle / "run"
    with (run / "zones.csv").open(encoding="utf-8") as handle:
        rows = {row["name"]: row for row in csv.DictReader(handle)}
    for name, zone in contract["zones"]["entries"].items():
        assert float(rows[name]["radius_m"]) == zone["radius_m"], name
        assert ast.literal_eval(rows[name]["centre_m"]) == contract["zones"]["centre_m"], name
    regions = {region["name"]: region for region in json.loads((run / "surface_registry_v2.json").read_text(encoding="utf-8"))["regions"]}
    for name, region in contract["observable_surfaces"]["regions"].items():
        assert len(regions[name]["mesh_paths"]) == region["meshes"] and sorted(regions[name]["classes"]) == sorted(region["classes"]), name
    acceptance = json.loads((run / "acceptance.json").read_text(encoding="utf-8"))
    assert acceptance["green"] and f"{acceptance['passed_gates']} of {acceptance['gates']} PASS" == contract["evidence"]["run_of_record"]["gates"]


def test_the_clearance_scope_and_controls_are_the_run_of_record(contract: dict, bundle: Path) -> None:
    clearance, run = contract["clearance"], bundle / "run"
    with (run / "swept_clearance.csv").open(encoding="utf-8") as handle:
        first = next(csv.DictReader(handle))
    assert float(first["inspector_radius_m"]) == clearance["inspector"]["radius_about_body_origin_m"]
    manifest = json.loads((bundle / "trajectory" / "encounter_trajectory.manifest.json").read_text(encoding="utf-8"))
    assert manifest["trajectory"]["rows"] == clearance["trajectory"]["rows"]
    assert manifest["trajectory"]["sha256"].startswith(clearance["trajectory"]["sha256_prefix"])
    for check in ("target_frame", "solver_clearance"):
        assert manifest["checks"][check]["residual_m"] <= manifest["checks"][check]["tolerance_m"], check
    scope = json.loads((run / "path_scope.json").read_text(encoding="utf-8"))
    assert {key: scope[key] for key in clearance["scope"]["values"]} == clearance["scope"]["values"]
    with (run / "clearance_controls.csv").open(encoding="utf-8") as handle:
        controls = {row["control"]: row for row in csv.DictReader(handle)}
    for name, control in clearance["controls"]["entries"].items():
        assert int(controls[name]["segments_meeting_boxes"]) == control["segments_meeting_boxes"], name
        assert int(controls[name]["meshes_met"]) == control["meshes_met"], name
        assert float(controls[name]["closest_approach_from_centre_m"]) == control["closest_approach_from_centre_m"], name


@pytest.mark.skipif(not LIVE, reason="published JWST release not mounted on this host")
def test_the_taxonomy_and_scene_are_the_published_bytes(contract: dict) -> None:
    taxonomy = contract["taxonomy"]
    assert sha256(Path(taxonomy["source"])) == taxonomy["source_sha256"]
    assert sha256(Path(contract["target"]["scene"])) == contract["target"]["scene_sha256"]
    document = json.loads(Path(taxonomy["source"]).read_text(encoding="utf-8"))
    assert len(document["classes"]) == taxonomy["classes"]
    assert document["label_attribute"] == taxonomy["label_attribute"] and document["background_id"] == taxonomy["background_id"]


@pytest.mark.skipif(not LIVE, reason="published JWST release not mounted on this host")
def test_every_zone_ratio_is_the_published_envelope_ratio(contract: dict) -> None:
    usd = pytest.importorskip("pxr.Usd")
    stage = usd.Stage.Open(contract["target"]["scene"], load=usd.Stage.LoadNone)
    components = yaml.safe_load((ROOT / "config" / "targets" / "jwst" / "scene_components.yaml").read_text(encoding="utf-8"))["zones"]
    for name, zone in contract["zones"]["entries"].items():
        prim = stage.GetPrimAtPath(components[name]["path"])
        assert float(prim.GetAttribute("zone:envelopeRatio").Get()) == zone["envelope_ratio"], name


def test_a_new_version_keeps_what_it_does_not_re_derive_and_names_what_it_supersedes() -> None:
    previous, current = load(CURRENT - 1), load(CURRENT)
    for section in ("zones", "observable_surfaces"):
        assert current[section] == previous[section], section
    # paths may move from a legacy alias to the pinned version path; the bytes they name may not
    for section, moved in (("target", ("release", "scene")), ("taxonomy", ("source",))):
        assert {k: v for k, v in current[section].items() if k not in moved} == {k: v for k, v in previous[section].items() if k not in moved}, section
        for key in moved:
            if readable.is_dir(Path(previous[section][key]).parent):
                assert Path(current[section][key]).resolve() == Path(previous[section][key]).resolve(), (section, key)
    assert current["clearance"]["rule"] == previous["clearance"]["rule"] and current["clearance"]["policy_clearance_m"] == previous["clearance"]["policy_clearance_m"]
    assert current["supersedes"]["version"] == CURRENT - 1 and current["supersedes"]["sha256"] == sha256(VERSIONS[CURRENT - 1])


def test_the_current_inspector_is_the_bytes_the_contract_was_derived_from() -> None:
    inspector = load(CURRENT)["clearance"]["inspector"]
    scene = Path(inspector["scene"])
    if not readable.is_file(scene):
        pytest.skip(f"{scene} is not readable here")
    assert sha256(scene) == inspector["scene_sha256"]
    # a version republished or edited in place changes its manifest, so the pin fails here instead of moving the clearance
    version = scene.parent
    publication = json.loads((version / "PUBLICATION.json").read_text(encoding="utf-8"))
    assert publication["manifest_sha256"] == inspector["version_manifest_sha256"] == sha256(version / "PUBLICATION_MANIFEST.csv")
    with (version / "PUBLICATION_MANIFEST.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            assert sha256(version / row["path"]) == row["sha256"], row["path"]
