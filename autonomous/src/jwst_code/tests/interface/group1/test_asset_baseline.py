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
