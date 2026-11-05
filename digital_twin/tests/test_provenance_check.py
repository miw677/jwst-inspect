"""The provenance check judges published packages and rejects absent provenance, an unresolvable source, a manifest that does not list each shipped file once, a licence that is undisclosed or names none, a composition that leaves the package and an undeclared path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from dtlib import gatefixtures, gaterows
from programs import provenance_check

TEAM = Path(__file__).resolve().parents[1]
ASSETS = Path("/data/shared/assets/digital_twin")
# the current release of each target, and an earlier release of each that predates the declared-roots rule
CURRENT = {"jwst": ASSETS / "jwst_inspect_scene/versions/v2", "roman": ASSETS / "roman_inspect_scene/versions/v4"}
EARLIER = {"jwst": ASSETS / "jwst_inspect_scene/versions/v1_1", "roman": ASSETS / "roman_inspect_scene/versions/v0_2"}
PACKAGE = CURRENT["jwst"]
MANIFEST = PACKAGE / "asset_manifest.csv"

pytestmark = pytest.mark.skipif(not all(path.is_dir() for path in (*CURRENT.values(), *EARLIER.values())), reason="published releases not mounted")


def failed(**replaced) -> list[str]:
    """The rows the current JWST release fails with any of its inputs replaced."""
    return gaterows.failed(provenance_check.check_package(PACKAGE, **replaced)["rows"])


def declared(target: str = "jwst") -> dict:
    """The release provenance the target's current manifest was built from."""
    return yaml.safe_load((TEAM / f"config/targets/{target}/release_provenance.yaml").read_text(encoding="utf-8"))


def failed_against_provenance(provenance: dict, **replaced) -> list[str]:
    """The rows the current JWST release fails when judged against a release provenance, with any input replaced."""
    return gaterows.failed(provenance_check.check_package(PACKAGE, provenance=provenance, **replaced)["rows"])


def row_named(result: dict, name: str) -> dict:
    return next(line for line in result["rows"] if line["check"] == f"provenance.{name}")


@pytest.mark.parametrize("target", sorted(CURRENT))
@pytest.mark.parametrize("against", ["package_alone", "release_provenance"])
def test_a_current_release_passes_every_row(target: str, against: str) -> None:
    result = provenance_check.check_package(CURRENT[target], provenance=declared(target) if against == "release_provenance" else None)
    assert all({"check", "expected", "measured", "threshold", "status"} <= set(row) for row in result["rows"])
    assert result["passed"] and [row["status"] for row in result["rows"]] == ["PASS"] * 6


@pytest.mark.parametrize("target", sorted(EARLIER))
def test_an_earlier_release_that_names_working_paths_fails_paths_are_declared_and_nothing_else(target: str) -> None:
    assert gaterows.failed(provenance_check.check_package(EARLIER[target])["rows"]) == ["provenance.paths_are_declared"]


@pytest.mark.parametrize("column", provenance_check.PROVENANCE_COLUMNS)
def test_a_manifest_row_without_a_provenance_statement_fails_its_row_and_nothing_else(tmp_path: Path, column: str) -> None:
    broken, _ = gatefixtures.manifest_without(MANIFEST, tmp_path / MANIFEST.name, column=column)
    assert failed(manifest=broken) == ["provenance.manifest_states_provenance"]


def test_a_source_naming_an_upstream_that_is_not_in_the_raw_corpus_fails_sources_resolve(tmp_path: Path) -> None:
    broken, _ = gatefixtures.manifest_with(MANIFEST, tmp_path / MANIFEST.name, column="source", value="derived by run 20260101T000000Z_nothing from not_a_raw_source")
    assert failed(manifest=broken) == ["provenance.sources_resolve"]


def test_a_source_that_names_no_run_fails_sources_resolve(tmp_path: Path) -> None:
    broken, _ = gatefixtures.manifest_with(MANIFEST, tmp_path / MANIFEST.name, column="source", value="copied from a colleague")
    assert failed(manifest=broken) == ["provenance.sources_resolve"]


def test_an_absent_manifest_fails_and_blocks_the_rows_that_read_it(tmp_path: Path) -> None:
    result = provenance_check.check_package(PACKAGE, manifest=tmp_path / "absent.csv")
    statuses = {row["check"].split(".", 1)[1]: row["status"] for row in result["rows"]}
    assert statuses["manifest_states_provenance"] == "FAIL" and not result["passed"]
    assert statuses["sources_resolve"] == statuses["manifest_lists_each_file_once"] == statuses["licences_are_disposed"] == "BLOCKED"


def test_a_file_listed_twice_fails_the_listing_and_nothing_else(tmp_path: Path) -> None:
    broken = gatefixtures.manifest_edited(MANIFEST, tmp_path / MANIFEST.name, lambda rows: [*rows, rows[0]])
    assert failed(manifest=broken) == ["provenance.manifest_lists_each_file_once"]


def test_a_listed_file_that_is_not_shipped_fails_the_listing_and_nothing_else(tmp_path: Path) -> None:
    broken = gatefixtures.manifest_edited(MANIFEST, tmp_path / MANIFEST.name, lambda rows: [*rows, {**rows[0], "path": "layers/not_shipped_v1.usda"}])
    assert failed(manifest=broken) == ["provenance.manifest_lists_each_file_once"]


def test_a_shipped_file_the_manifest_leaves_out_fails_the_listing_and_nothing_else(tmp_path: Path) -> None:
    broken = gatefixtures.manifest_edited(MANIFEST, tmp_path / MANIFEST.name, lambda rows: rows[1:])
    result = provenance_check.check_package(PACKAGE, manifest=broken)
    assert gaterows.failed(result["rows"]) == ["provenance.manifest_lists_each_file_once"]
    assert any("shipped and not listed" in line for line in row_named(result, "manifest_lists_each_file_once")["detail"])


@pytest.mark.parametrize("path", ["../outside_v1.json", "/data/shared/raw/jwst_geometry/model.usdc"])
def test_a_listed_path_that_leaves_the_package_fails_the_listing(tmp_path: Path, path: str) -> None:
    broken = gatefixtures.manifest_edited(MANIFEST, tmp_path / MANIFEST.name, lambda rows: [*rows, {**rows[0], "path": path}])
    result = provenance_check.check_package(PACKAGE, manifest=broken)
    assert gaterows.failed(result["rows"]) == ["provenance.manifest_lists_each_file_once"]
    assert any("leaves the package" in line for line in row_named(result, "manifest_lists_each_file_once")["detail"])


@pytest.mark.parametrize("licence", ["unknown", "TBD", "derived work, upstream jwst_geometry: NASA media usage / US Gov public domain; env_lighting: unknown"])
def test_a_licence_that_names_no_licence_fails_the_licence_row_and_nothing_else(tmp_path: Path, licence: str) -> None:
    broken, _ = gatefixtures.manifest_with(MANIFEST, tmp_path / MANIFEST.name, column="license", value=licence)
    assert failed(manifest=broken) == ["provenance.licences_are_disposed"]


def test_an_upstream_under_review_shipped_as_public_domain_fails_against_the_release_provenance(tmp_path: Path) -> None:
    silent = "derived work, upstream jwst_geometry: NASA media usage / US Gov public domain; env_lighting: NASA media usage / US Gov public domain"
    broken, _ = gatefixtures.manifest_with(MANIFEST, tmp_path / MANIFEST.name, column="license", value=silent)
    assert failed(manifest=broken) == []
    assert failed_against_provenance(declared(), manifest=broken) == ["provenance.licences_are_disposed"]


def test_a_pending_upstream_the_release_provenance_does_not_list_as_owed_fails_the_licence_row() -> None:
    provenance = {**declared(), "license_review_owed_for": []}
    assert failed_against_provenance(provenance) == ["provenance.licences_are_disposed"]


def test_a_derived_file_whose_role_has_no_provenance_rule_fails_the_licence_row() -> None:
    provenance = declared()
    provenance = {**provenance, "roles": {role: rule for role, rule in provenance["roles"].items() if role != "layers"}}
    assert failed_against_provenance(provenance) == ["provenance.licences_are_disposed"]


def test_pending_licences_fail_once_the_release_clearance_refuses_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance_check, "ALLOW_PENDING_LICENCE", False)
    result = provenance_check.check_package(PACKAGE, provenance=declared())
    assert gaterows.failed(result["rows"]) == ["provenance.licences_are_disposed"]
    assert "env_lighting" in row_named(result, "licences_are_disposed")["detail"][0]


def test_the_licence_row_names_the_upstream_still_under_review() -> None:
    for provenance in (None, declared()):
        measured = row_named(provenance_check.check_package(PACKAGE, provenance=provenance), "licences_are_disposed")["measured"]
        assert "for env_lighting" in measured


def test_a_root_that_composes_from_outside_the_package_fails_composition_and_nothing_else(tmp_path: Path) -> None:
    root = next(PACKAGE.glob("*.usda"))
    layer = gatefixtures.wrapper(root, tmp_path / "outside" / root.name)
    layer.Save()
    assert failed(root=Path(layer.realPath)) == ["provenance.composition_stays_inside"]


@pytest.mark.parametrize("named", ["/data/scratch/someone/run/out.json", "/home/someone/clone/config.yaml", "/data/groups/digital_twin/runs/20260101T000000Z/package"])
def test_a_shipped_file_naming_a_path_outside_the_declared_roots_fails_paths_are_declared(tmp_path: Path, named: str) -> None:
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"written_to": named}), encoding="utf-8")
    assert failed(extra_text=(receipt,)) == ["provenance.paths_are_declared"]


def test_a_shipped_file_naming_only_declared_roots_and_prim_paths_passes(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"input": "/data/shared/raw/jwst_geometry/model.usdc", "record": "/data/groups/digital_twin/records/runs/x", "prim": "/World/Looks/Gold", "setting": "/rtx/post/tonemap/op"}), encoding="utf-8")
    assert failed(extra_text=(receipt,)) == []


def test_a_wildcard_root_matches_one_component_only() -> None:
    roots = ("/data/groups/*/records", "/data/shared/raw")
    assert provenance_check.declared("/data/groups/benchmark/records/a/b", roots)
    assert provenance_check.declared("/data/shared/raw", roots)
    assert not provenance_check.declared("/data/groups/benchmark/runs/records", roots)
    assert not provenance_check.declared("/data/shared/rawer/x", roots)
    assert not provenance_check.declared("/data/shared", roots)
