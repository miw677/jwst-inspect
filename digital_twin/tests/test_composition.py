"""A packaged release composes from itself: copied layers are rewritten to the shipped copies, and any dependency left outside the package is found."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("pxr")

from dtlib import composition  # noqa: E402


def _layer(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#usda 1.0\n" + body, encoding="utf-8")
    return path


def _build(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A build directory whose layer references derived geometry by absolute path, as the Roman v0.1 build did."""
    geometry = _layer(tmp_path / "scratch" / "geometry" / "demuxed.usda", 'def Mesh "Bus"\n{\n    point3f[] points = [(0, 0, 0)]\n}\n')
    source = _layer(tmp_path / "scratch" / "interface" / "subtrees.usda", f'def Xform "World"\n{{\n    def Xform "Bus" (\n        prepend references = @{geometry}@</Bus>\n    )\n    {{\n    }}\n}}\n')
    return geometry, source, tmp_path / "package"


def _package(tmp_path: Path, relocate: bool) -> Path:
    geometry, source, package = _build(tmp_path)
    layers = package / "layers"
    layers.mkdir(parents=True)
    copied = layers / source.name
    shutil.copy2(source, copied)
    shutil.copy2(geometry, layers / geometry.name)
    if relocate:
        assert composition.relocate_layer(copied, source.parent, {geometry: layers / geometry.name}) == [(str(geometry), f"./{geometry.name}")]
    return _layer(package / "release.usda", '(\n    defaultPrim = "World"\n    subLayers = [@./layers/subtrees.usda@]\n)\n')


def test_a_verbatim_copy_keeps_its_escape_and_the_check_finds_it(tmp_path: Path) -> None:
    root = _package(tmp_path, relocate=False)
    escapes = composition.package_escapes(root, (str(tmp_path / "package"),))
    assert escapes == [f"layer {tmp_path / 'scratch' / 'geometry' / 'demuxed.usda'}"]


def test_a_relocated_package_composes_from_itself_and_survives_a_move(tmp_path: Path) -> None:
    root = _package(tmp_path, relocate=True)
    assert composition.package_escapes(root, (str(tmp_path / "package"),)) == []
    shutil.rmtree(tmp_path / "scratch")
    moved = tmp_path / "elsewhere"
    shutil.copytree(tmp_path / "package", moved)
    assert composition.package_escapes(moved / "release.usda", (str(moved),)) == []


def test_a_reference_to_a_published_copy_reaches_the_shipped_file(tmp_path: Path) -> None:
    # the Roman v0.2 build: layers name geometry/demuxed while the gate ships the byte-identical interface/demuxed
    geometry, source, package = _build(tmp_path)
    published = tmp_path / "scratch" / "interface" / "demuxed.usda"
    shutil.copy2(geometry, published)
    layers = package / "layers"
    layers.mkdir(parents=True)
    copied = layers / source.name
    shutil.copy2(source, copied)
    shutil.copy2(published, layers / published.name)
    assert composition.relocate_layer(copied, source.parent, {published: layers / published.name}) == [(str(geometry), f"./{published.name}")]
    root = _layer(package / "release.usda", '(\n    defaultPrim = "World"\n    subLayers = [@./layers/subtrees.usda@]\n)\n')
    assert composition.package_escapes(root, (str(package),)) == []


def test_a_different_file_of_the_same_size_is_not_relocated(tmp_path: Path) -> None:
    geometry, source, package = _build(tmp_path)
    other = tmp_path / "scratch" / "interface" / "demuxed.usda"
    other.write_bytes(geometry.read_bytes().replace(b"Bus", b"Bux"))
    layers = package / "layers"
    layers.mkdir(parents=True)
    copied = layers / source.name
    shutil.copy2(source, copied)
    assert composition.relocate_layer(copied, source.parent, {other: layers / other.name}) == []


def test_an_unreadable_escape_is_still_found(tmp_path: Path) -> None:
    root = _package(tmp_path, relocate=False)
    shutil.rmtree(tmp_path / "scratch")
    assert composition.package_escapes(root, (str(tmp_path / "package"),)) == [f"unresolved {tmp_path / 'scratch' / 'geometry' / 'demuxed.usda'}"]


def test_only_a_search_path_renderer_module_is_native(tmp_path: Path) -> None:
    root = _layer(tmp_path / "package" / "release.usda", 'def Material "M"\n{\n    asset info:mdl:sourceAsset = @OmniPBR.mdl@\n}\ndef Material "N"\n{\n    asset info:mdl:sourceAsset = @/data/scratch/someone/OmniPBR.mdl@\n}\ndef Material "U"\n{\n    asset info:mdl:sourceAsset = @file:///data/scratch/nobody/OmniPBR.mdl@\n}\n')
    escapes = composition.package_escapes(root, (str(tmp_path / "package"),), frozenset({"OmniPBR.mdl"}))
    assert escapes[0] == "unresolved /data/scratch/someone/OmniPBR.mdl" and len(escapes) == 2
    assert escapes[1].startswith("unresolved file:") and escapes[1].endswith("/data/scratch/nobody/OmniPBR.mdl")
