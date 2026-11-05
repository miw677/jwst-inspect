"""The publication comparison classes a layer written in another USD encoding by its content, not as missing."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom

SPEC = importlib.util.spec_from_file_location("compare_gate_publication", Path(__file__).resolve().parents[1] / "tools" / "compare_gate_publication.py")
compare_gate_publication = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_gate_publication)


def _layer(path: Path, prim: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(stage, prim)
    stage.GetRootLayer().Save()


def _publish(folder: Path) -> None:
    rows = [{"path": p.relative_to(folder).as_posix(), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(folder.rglob("*")) if p.is_file()]
    with (folder / "PUBLICATION_MANIFEST.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "sha256"])
        writer.writeheader()
        writer.writerows(rows)


def test_other_encoding_with_same_content_is_paired(tmp_path: Path) -> None:
    published, rebuilt = tmp_path / "published", tmp_path / "rebuilt"
    _layer(published / "layers" / "subtrees.usda", "/World/Part")
    _publish(published)
    Sdf.Layer.FindOrOpen(str(published / "layers" / "subtrees.usda")).Export(str(rebuilt / "layers" / "subtrees.usdc"))
    rows, summary = compare_gate_publication.compare(published, rebuilt)
    assert [row["kind"] for row in rows] == ["usd_content_identical_other_encoding"]
    assert summary["other_encoding"] == {"layers/subtrees.usda": "layers/subtrees.usdc"}
    assert summary["extra_in_rebuild"] == []


def test_other_encoding_with_different_content_is_missing(tmp_path: Path) -> None:
    published, rebuilt = tmp_path / "published", tmp_path / "rebuilt"
    _layer(published / "layers" / "subtrees.usda", "/World/Part")
    _publish(published)
    _layer(rebuilt / "layers" / "subtrees.usdc", "/World/Other")
    rows, summary = compare_gate_publication.compare(published, rebuilt)
    assert [row["kind"] for row in rows] == ["missing_in_rebuild"]
    assert summary["extra_in_rebuild"] == ["layers/subtrees.usdc"]
