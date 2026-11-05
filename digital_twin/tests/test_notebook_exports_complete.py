"""Gate the executed-notebook proof sets under docs/notebooks: complete triplets, executed cells, true manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

DOCS_NOTEBOOKS = Path(__file__).resolve().parent.parent / "docs/notebooks"
EXTENSIONS = ("ipynb", "html", "pdf")


def proof_sets() -> list[Path]:
    if not DOCS_NOTEBOOKS.is_dir():
        return []
    return sorted(path for path in DOCS_NOTEBOOKS.iterdir() if path.is_dir())


@pytest.mark.parametrize("set_dir", proof_sets(), ids=lambda p: p.name)
def test_set_is_complete_and_executed(set_dir: Path) -> None:
    # every stage in the set ships ipynb, html and pdf together, and the ipynb is fully executed
    manifest_path = set_dir / "manifest.json"
    assert manifest_path.is_file(), f"{set_dir.name} has no manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("schema") == "dt-notebook-proof-set-v1"
    stages = {entry["stage"] for entry in manifest["files"]}
    assert stages, f"{set_dir.name} manifest lists no files"
    for stage in stages:
        for ext in EXTENSIONS:
            member = set_dir / f"{stage}.{ext}"
            assert member.is_file(), f"{set_dir.name}/{stage} is missing its {ext}; an export without its executed notebook is invalid"
        notebook = json.loads((set_dir / f"{stage}.ipynb").read_text(encoding="utf-8"))
        code = [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]
        unexecuted = [cell for cell in code if cell.get("execution_count") is None]
        assert code and not unexecuted, f"{set_dir.name}/{stage}.ipynb is not a fully executed notebook"
        assert any(cell.get("outputs") for cell in code), f"{set_dir.name}/{stage}.ipynb carries no outputs"


@pytest.mark.parametrize("set_dir", proof_sets(), ids=lambda p: p.name)
def test_manifest_digests_match(set_dir: Path) -> None:
    # the manifest describes the exact bytes a reader opens
    manifest = json.loads((set_dir / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        member = DOCS_NOTEBOOKS / entry["path"]
        assert member.is_file(), f"manifest names missing file {entry['path']}"
        digest = hashlib.sha256(member.read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"{entry['path']} drifted from its manifest sha256"
        assert member.stat().st_size == entry["bytes"], f"{entry['path']} byte count drifted"


def test_no_orphan_exports_beside_sources() -> None:
    # notebook sources stay clean: no html, pdf or executed ipynb payloads beside the .py under notebooks/
    notebooks_root = Path(__file__).resolve().parent.parent / "notebooks"
    orphans = [str(p) for ext in ("html", "pdf", "ipynb") for p in notebooks_root.rglob(f"*.{ext}")]
    assert not orphans, f"exports beside sources are invalid evidence; proof sets live under docs/notebooks: {orphans}"
