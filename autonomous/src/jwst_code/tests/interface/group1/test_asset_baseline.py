"""Asset pins fail closed and BC cannot silently change the physical/visual baseline."""
import hashlib

import pytest

from interface.group1.asset_baseline import verify_assets


def test_modified_or_missing_runtime_dependency_is_rejected(tmp_path):
    file = tmp_path / "mesh.usda"
    file.write_bytes(b"frozen mesh")
    lock = {"root": str(tmp_path), "baseline": "test", "files": [
        {"path": file.name, "external": False, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()},
    ]}
    verify_assets(lock)
    file.write_bytes(b"changed mesh")
    with pytest.raises(RuntimeError, match="changed"):
        verify_assets(lock)
    file.unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        verify_assets(lock)


def test_baseline_cannot_resolve_outside_its_directory(tmp_path):
    lock = {"root": str(tmp_path), "baseline": "test", "files": [
        {"path": "../unexpected.usda", "external": False, "sha256": "0"*64},
    ]}
    with pytest.raises(ValueError, match="escapes"):
        verify_assets(lock)


def test_solar_wrapper_recursively_binds_the_pinned_star_map(tmp_path, monkeypatch):
    pytest.importorskip("pxr.Sdf")
    from pxr import Sdf
    from interface.group1 import asset_baseline

    root = tmp_path / "solar_scene.usda"
    root.write_text('#usda 1.0\n(defaultPrim = "World")\n'
                    'def Xform "World" (prepend references = @locked:jwst@) {\n'
                    'def Xform "Inspector" (prepend references = @./inspector.usda@) {}\n'
                    'def Xform "Background" (prepend references = @./solar_system.usda@) {}\n}\n')
    (tmp_path / "inspector.usda").write_text(
        '#usda 1.0\n(defaultPrim = "Inspector")\n'
        'def Xform "Inspector" (prepend references = @locked:inspector@) {}\n')
    (tmp_path / "solar_system.usda").write_text(
        '#usda 1.0\n(defaultPrim = "Background")\n'
        'def DomeLight "Background" {\nasset inputs:texture:file = @locked:starmap@\n}\n')
    calls = []
    monkeypatch.setattr(asset_baseline, "verify_assets", lambda: calls.append("verified"))
    monkeypatch.setattr(asset_baseline, "asset_path", lambda name: tmp_path / "snapshot" / name)
    identifier, layers = asset_baseline.bind_scene_assets(root)
    assert calls == ["verified"] and len(layers) == 3
    bound = Sdf.Layer.Find(identifier).ExportToString()
    assert "@./solar_system.usda@" not in bound
    assert all("@locked:" not in layer.ExportToString() for layer in layers)
    assert any((tmp_path / "snapshot" / "starmap").as_posix() in layer.ExportToString() for layer in layers)
    assert "@./solar_system.usda@" in root.read_text()  # Authored wrappers remain unchanged on disk.


def test_published_reference_binds_in_place_only_after_verification(tmp_path, monkeypatch):
    """A wrapper's published @locked:NAME@ binds to the version path after the version verifies; snapshot wrappers never read the pins."""
    pytest.importorskip("pxr.Sdf")
    from pxr import Sdf
    from interface.group1 import asset_baseline

    root = tmp_path / "eval_scene.usda"
    root.write_text('#usda 1.0\n(defaultPrim = "World")\n'
                    'def Xform "World" (prepend references = @locked:jwst_v3@) {\n'
                    'def Xform "Inspector" (prepend references = @./inspector.usda@) {}\n}\n')
    (tmp_path / "inspector.usda").write_text(
        '#usda 1.0\n(defaultPrim = "Inspector")\n'
        'def Xform "Inspector" (prepend references = @locked:inspector@) {}\n')
    events = []
    monkeypatch.setattr(asset_baseline, "verify_assets", lambda: events.append("snapshot"))
    monkeypatch.setattr(asset_baseline, "asset_path", lambda name: tmp_path / "snapshot" / name)
    monkeypatch.setattr(asset_baseline, "published_asset_names", lambda: ("jwst_v3",))
    monkeypatch.setattr(asset_baseline, "verify_published_asset", lambda name: events.append(f"published:{name}"))
    monkeypatch.setattr(asset_baseline, "published_asset_path", lambda name: tmp_path / "versions" / "v3" / "root.usda")
    identifier, layers = asset_baseline.bind_scene_assets(root)
    assert events == ["snapshot", "published:jwst_v3"] and len(layers) == 2
    bound = Sdf.Layer.Find(identifier).ExportToString()
    assert (tmp_path / "versions" / "v3" / "root.usda").as_posix() in bound and "@locked:" not in bound
    assert asset_baseline.published_scene_assets(root) == ("jwst_v3",)
    assert asset_baseline.published_scene_assets(tmp_path / "inspector.usda") == ()
    assert asset_baseline.published_scene_assets(tmp_path / "absent.usda") == ()
    # a published name the pins do not hold stays an unknown locked reference
    monkeypatch.setattr(asset_baseline, "published_asset_names", lambda: ())
    with pytest.raises(ValueError, match="Unknown locked asset reference"):
        asset_baseline.bind_scene_assets(root)


def test_snapshot_wrappers_never_read_the_published_pins(tmp_path, monkeypatch):
    """jwst, roman and solar bind and name their published versions without the pin functions; test_isaac_scene_loader covers the pin document itself."""
    pytest.importorskip("pxr.Sdf")
    from interface.group1 import asset_baseline

    root = tmp_path / "jwst_scene.usda"
    root.write_text('#usda 1.0\n(defaultPrim = "World")\ndef Xform "World" (prepend references = @locked:jwst@) {}\n')
    monkeypatch.setattr(asset_baseline, "verify_assets", lambda: None)
    monkeypatch.setattr(asset_baseline, "asset_path", lambda name: tmp_path / "snapshot" / name)

    def refuse(*args):
        raise AssertionError("a snapshot wrapper read the published pins")

    for name in ("published_asset_names", "published_asset_path", "verify_published_asset"):
        monkeypatch.setattr(asset_baseline, name, refuse)
    identifier, layers = asset_baseline.bind_scene_assets(root)
    assert len(layers) == 1 and identifier
    assert asset_baseline.published_scene_assets(root) == ()
