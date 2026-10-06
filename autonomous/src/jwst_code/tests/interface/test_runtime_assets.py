"""Pinned copies survive upstream changes while missing/tampered/escaped dependencies fail closed."""
import hashlib
import json

import pytest

from interface import runtime_assets


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    source = tmp_path / "upstream" / "mesh.usda"
    source.parent.mkdir()
    source.write_bytes(b"frozen mesh")
    snapshot = tmp_path / "snapshot"
    copied = snapshot / "group1" / "mesh.usda"
    copied.parent.mkdir(parents=True)
    copied.write_bytes(source.read_bytes())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = {"schema": runtime_assets.SCHEMA, "snapshot": "fixture", "root": str(snapshot),
                "group1_baseline_sha256": "a" * 64, "entries": {"jwst": "group1/mesh.usda"},
                "files": [{"path": "group1/mesh.usda", "sha256": digest, "component": "group1",
                           "source": source.as_posix(), "source_sha256": digest}]}
    path = tmp_path / "runtime_assets.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(runtime_assets, "LOCK_PATH", path)
    return manifest, path, source, copied


def test_upstream_deletion_does_not_break_copy_but_copy_tampering_is_rejected(inventory):
    manifest, _, source, copied = inventory
    expected = {source.as_posix(): manifest["files"][0]["source_sha256"]}
    source.unlink()
    assert runtime_assets.runtime_asset_path("jwst") == copied
    runtime_assets.verify_runtime_assets("group1", expected_sources=expected)
    copied.write_bytes(b"unreviewed replacement")
    with pytest.raises(RuntimeError, match="changed"):
        runtime_assets.verify_runtime_assets("group1")
    copied.unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        runtime_assets.verify_runtime_assets("group1")


def test_unlisted_entry_and_incomplete_source_closure_are_rejected(inventory):
    manifest, path, source, _ = inventory
    with pytest.raises(ValueError, match="source baseline"):
        runtime_assets.verify_runtime_assets("group1", expected_sources={source.as_posix(): "b" * 64})
    with pytest.raises(ValueError, match="source baseline"):
        runtime_assets.verify_runtime_assets("group1", expected_sources={})
    manifest["entries"]["jwst"] = "unreviewed.usda"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="no pinned file"):
        runtime_assets.runtime_asset_path("jwst")


@pytest.mark.parametrize("relative", ["../outside.usda", "/outside.usda", "C:/outside.usda",
                                       "folder\\outside.usda", "folder/../outside.usda", "./mesh.usda"])
def test_inventory_rejects_escaping_or_ambiguous_paths(inventory, relative):
    manifest, path, _, _ = inventory
    manifest["files"][0]["path"] = relative
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="escapes"):
        runtime_assets.verify_runtime_assets("group1")


def test_identical_bytes_through_an_escaping_symlink_are_still_rejected(inventory):
    _, _, source, copied = inventory
    copied.unlink()
    try:
        copied.symlink_to(source)
    except OSError:
        pytest.skip("File symlink creation is unavailable on this test host")
    with pytest.raises(ValueError, match="symlink escapes"):
        runtime_assets.runtime_asset_path("jwst")
    with pytest.raises(ValueError, match="symlink escapes"):
        runtime_assets.verify_runtime_assets("group1")


def test_provenance_resolves_only_listed_snapshot_files(inventory):
    manifest, _, source, copied = inventory
    assert runtime_assets.runtime_asset_record(copied) == manifest["files"][0]
    assert runtime_assets.runtime_asset_record("group1/mesh.usda") == manifest["files"][0]
    with pytest.raises(ValueError, match="escapes"):
        runtime_assets.runtime_asset_record(source)
    with pytest.raises(ValueError, match="not in"):
        runtime_assets.runtime_asset_record("group1/unlisted.usda")
    with pytest.raises(ValueError, match="missing component"):
        runtime_assets.verify_runtime_assets("group2")


def test_factory_aliases_are_explicit_and_directory_inventory_is_supported(inventory):
    manifest, path, _, copied = inventory
    manifest["entries"]["group2_factory"] = "group1"
    path.write_text(json.dumps(manifest))
    for alias in runtime_assets.GROUP2_FACTORY_ALIASES:
        assert runtime_assets.canonical_group2_factory_root(alias) == copied.parent.as_posix()
    for custom in ("", "/tmp/my_factory", "/data/groups/benchmark/another_release"):
        assert runtime_assets.canonical_group2_factory_root(custom) == custom


def test_group1_relocation_keeps_training_identity_and_checks_baseline_association(inventory, monkeypatch):
    from interface.group1 import asset_baseline
    from autonomous.behavior_cloning.bc_model import contract_hash, mission_contract
    from autonomous.environment.definitions import FreeFlyerConfig

    manifest, path, source, copied = inventory
    previous = asset_baseline.baseline_metadata()
    old_contract = mission_contract(FreeFlyerConfig(asset_baseline=previous))
    # The content contract retains its original root/hash; runtime storage has moved separately.
    assert asset_baseline.asset_path("jwst") == copied
    assert runtime_assets.runtime_assets_metadata()["root"] != previous["root"]
    relocated_contract = mission_contract(FreeFlyerConfig(asset_baseline=asset_baseline.baseline_metadata()))
    assert contract_hash(relocated_contract) == contract_hash(old_contract)
    monkeypatch.setattr(asset_baseline, "LOCK", {"root": str(source.parent), "files": [
        {"path": source.name, "sha256": manifest["files"][0]["source_sha256"], "external": False}]})
    monkeypatch.setattr(asset_baseline, "LOCK_SHA256", "a" * 64)
    asset_baseline.verify_assets()
    assert asset_baseline.asset_path("jwst") == copied
    manifest["group1_baseline_sha256"] = "b" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="pinned Group 1"):
        asset_baseline.verify_assets()
