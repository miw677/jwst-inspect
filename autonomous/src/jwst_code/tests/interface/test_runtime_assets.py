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


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _publish(version, files, inputs, *, candidate=False):
    """Write a version folder with its publication manifest and record; return both digests."""
    version.mkdir(parents=True)
    for relative, data in files.items():
        (version / relative).parent.mkdir(parents=True, exist_ok=True)
        (version / relative).write_bytes(data)
    rows = "".join(f"{relative},{len(data)},{_sha(data)}\n" for relative, data in sorted(files.items()))
    manifest = ("path,bytes,sha256\n" + rows).encode()
    (version / runtime_assets.PUBLICATION_MANIFEST).write_bytes(manifest)
    group, deliverable = version.parts[-4], version.parts[-3]
    record = json.dumps({"group": group, "deliverable": deliverable, "version": version.name, "candidate": candidate,
                         "manifest_sha256": _sha(manifest),
                         "reproduce": {"inputs": [{"path": str(path), "sha256": _sha(path.read_bytes())} for path in inputs]}}).encode()
    (version / runtime_assets.PUBLICATION_RECORD).write_bytes(record)
    return _sha(manifest), _sha(record)


@pytest.fixture
def published(inventory, tmp_path, monkeypatch):
    """A version folder under a fixture assets root, its current pointer, a candidate and one raw input."""
    root = tmp_path.resolve()
    assets, raw = root / "assets", root / "raw"
    raw.mkdir()
    geometry = raw / "geometry.usdc"
    geometry.write_bytes(b"raw geometry")
    files = {"scene_v9.usda": b"#usda 1.0\n", "layers/a.usda": b"#usda 1.0\n(\n)\n", "layers/textures/n.png": b"png",
             "validation_renders/view.png": b"render"}
    deliverable = assets / "digital_twin" / "scene"
    manifest_sha, record_sha = _publish(deliverable / "versions" / "v9", files, [geometry])
    (deliverable / "current").symlink_to("versions/v9")
    _publish(deliverable / "candidates" / "v10", files, [geometry], candidate=True)
    pins = {"schema": runtime_assets.PUBLISHED_SCHEMA, "assets_root": assets.as_posix(),
            "input_roots": [assets.as_posix(), raw.as_posix()],
            "entries": {"scene_v9": {"version": (deliverable / "versions" / "v9").as_posix(), "root": "scene_v9.usda",
                                     "closure": ["scene_v9.usda", "layers/"], "manifest_sha256": manifest_sha,
                                     "publication_sha256": record_sha}}}
    path = tmp_path / "published_assets.json"
    path.write_text(json.dumps(pins))
    monkeypatch.setattr(runtime_assets, "PUBLISHED_PATH", path)
    return pins, path, deliverable, geometry


def _repin(path, pins, **entry):
    pins["entries"]["scene_v9"].update(entry)
    path.write_text(json.dumps(pins))


def test_published_version_resolves_in_place_and_verifies_its_closure_and_inputs(published, capsys):
    pins, _, deliverable, _ = published
    version = deliverable / "versions" / "v9"
    assert runtime_assets.published_asset_names() == ("scene_v9",)
    assert runtime_assets.published_asset_path("scene_v9") == version / "scene_v9.usda"
    result = runtime_assets.verify_published_asset("scene_v9")
    # the root and every layers/ row are hashed; validation renders lie outside the declared closure
    assert result["closure_files"] == 3 and result["inputs"] == 1 and result["manifest_sha256"] == pins["entries"]["scene_v9"]["manifest_sha256"]
    assert "verify_published_asset name=scene_v9" in capsys.readouterr().out
    (version / "validation_renders" / "view.png").write_bytes(b"other render")
    runtime_assets.verify_published_asset("scene_v9")
    metadata = runtime_assets.published_assets_metadata()
    assert metadata["entries"]["scene_v9"] == {"path": (version / "scene_v9.usda").as_posix(), "version": version.as_posix(),
                                               "manifest_sha256": pins["entries"]["scene_v9"]["manifest_sha256"],
                                               "publication_sha256": pins["entries"]["scene_v9"]["publication_sha256"]}
    assert metadata["pins_sha256"] == _sha(runtime_assets.PUBLISHED_PATH.read_bytes())
    with pytest.raises(ValueError, match="Unknown pinned published asset"):
        runtime_assets.published_asset_path("scene_v8")


def test_published_pins_refuse_current_candidates_and_non_version_paths(published):
    pins, path, deliverable, _ = published
    for wrong in (deliverable / "current", deliverable / "candidates" / "v10", deliverable, deliverable / "versions" / "v9" / "layers"):
        _repin(path, pins, version=wrong.as_posix())
        with pytest.raises(ValueError, match="versions/<id>"):
            runtime_assets.published_asset_path("scene_v9")
    _repin(path, pins, version=(deliverable / "versions" / "v9").as_posix() + "/")
    with pytest.raises(ValueError, match="absolute normalized"):
        runtime_assets.published_asset_path("scene_v9")


def test_published_version_must_be_its_own_real_path(published):
    pins, path, deliverable, _ = published
    (deliverable / "versions" / "v8").symlink_to("v9")
    _repin(path, pins, version=(deliverable / "versions" / "v8").as_posix())
    with pytest.raises(ValueError, match="own version path"):
        runtime_assets.verify_published_asset("scene_v9")


def test_published_manifest_record_closure_and_input_changes_are_refused(published):
    pins, path, deliverable, geometry = published
    version = deliverable / "versions" / "v9"
    entry = dict(pins["entries"]["scene_v9"])
    _repin(path, pins, manifest_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="PUBLICATION_MANIFEST.csv sha256 detected"):
        runtime_assets.verify_published_asset("scene_v9")
    _repin(path, pins, manifest_sha256=entry["manifest_sha256"], publication_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="PUBLICATION.json sha256 detected"):
        runtime_assets.verify_published_asset("scene_v9")
    _repin(path, pins, publication_sha256=entry["publication_sha256"])
    layer = version / "layers" / "a.usda"
    original = layer.read_bytes()
    layer.write_bytes(original + b"# edited\n")
    with pytest.raises(RuntimeError, match="changed"):
        runtime_assets.verify_published_asset("scene_v9")
    layer.unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        runtime_assets.verify_published_asset("scene_v9")
    layer.write_bytes(original)
    runtime_assets.verify_published_asset("scene_v9")
    geometry.write_bytes(b"other geometry")
    with pytest.raises(RuntimeError, match="input .* sha256 detected"):
        runtime_assets.verify_published_asset("scene_v9")


def test_published_record_must_name_this_version_and_inputs_stay_under_allowed_roots(published, tmp_path):
    pins, path, deliverable, geometry = published
    version = deliverable / "versions" / "v9"
    record = json.loads((version / runtime_assets.PUBLICATION_RECORD).read_bytes())
    for change in ({"candidate": True}, {"version": "v8"}, {"deliverable": "other"}):
        data = json.dumps({**record, **change}).encode()
        (version / runtime_assets.PUBLICATION_RECORD).write_bytes(data)
        _repin(path, pins, publication_sha256=_sha(data))
        with pytest.raises(ValueError, match="records"):
            runtime_assets.verify_published_asset("scene_v9")
    outside = tmp_path.resolve() / "elsewhere.bin"
    outside.write_bytes(b"x")
    data = json.dumps({**record, "reproduce": {"inputs": [{"path": str(outside), "sha256": _sha(b"x")}]}}).encode()
    (version / runtime_assets.PUBLICATION_RECORD).write_bytes(data)
    _repin(path, pins, publication_sha256=_sha(data))
    with pytest.raises(ValueError, match="outside the allowed input roots"):
        runtime_assets.verify_published_asset("scene_v9")


def test_published_names_cannot_shadow_snapshot_entries(published):
    pins, path, _, _ = published
    pins["entries"]["jwst"] = pins["entries"].pop("scene_v9")
    path.write_text(json.dumps(pins))
    with pytest.raises(ValueError, match="already a runtime snapshot entry"):
        runtime_assets.published_asset_names()


def test_snapshot_inventory_is_unchanged_by_published_pins():
    """The jwst_eval pin lives beside the inventory, so every snapshot-mode manifest keeps its digest."""
    pins = json.loads(runtime_assets.PUBLISHED_PATH.read_text())
    inventory = json.loads(runtime_assets.LOCK_PATH.read_text())
    assert not set(pins["entries"]) & set(inventory["entries"])
    assert all(not str(value).startswith(pins["assets_root"]) for value in inventory["entries"].values())
    assert runtime_assets.runtime_assets_metadata()["manifest_sha256"] == _sha(runtime_assets.LOCK_PATH.read_bytes())


def test_committed_published_pins_match_the_workstation_versions():
    """Hash the real pinned versions; a laptop without them skips by name."""
    for name in runtime_assets.published_asset_names():
        version = runtime_assets.published_asset_path(name).parent
        if not version.is_dir():
            pytest.skip(f"published version {version} is not on this host")
        result = runtime_assets.verify_published_asset(name)
        assert result["closure_files"] > 0 and result["inputs"] > 0
