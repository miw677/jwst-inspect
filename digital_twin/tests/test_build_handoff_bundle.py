"""Handoff bundle builder: a carried file whose repository source changed is refused unless passed again or kept with a reason, bytecode is never carried, and a bundle that names a private folder is refused."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path("/data/shared/assets/digital_twin")
R8 = ASSETS / "group1_handoff/versions/20260925_r8"
PROTOCOL = "digital_twin/research/studies/materials_radiometry/protocols/material_ranges_v1.md"
README = "digital_twin/docs/handoffs/group1_handoff_20260925_r9.md"
pytestmark = pytest.mark.skipif(not (R8 / "provenance.json").is_file(), reason="the published handoff bundles are not readable here")


def builder():
    spec = importlib.util.spec_from_file_location("build_handoff_bundle", ROOT / "tools" / "build_handoff_bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def refused(module, path: Path) -> bool:
    """Whether the builder refuses a file: a private folder in any text file, a retired asset alias in a structured one."""
    if path.suffix not in module.TEXT_SUFFIXES:
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    return bool(module.PRIVATE.search(text) or (module.LEGACY and path.suffix in module.STRUCTURED_SUFFIXES and module.LEGACY.search(text)))


def private_drops(module, passed: set[str] = frozenset()) -> list[str]:
    """--drop arguments for every carried file of revision 8 the builder would refuse."""
    return [f"--drop={p.relative_to(R8).as_posix()}=names a private folder or a retired alias" for p in sorted(R8.rglob("*"))
            if p.is_file() and p.name not in module.SKIP_FROM_PREVIOUS and p.relative_to(R8).as_posix() not in passed and refused(module, p)]


def refresh_or_drop(module, stale: list[str], by_path: dict) -> tuple[list[str], set[str]]:
    """--repo for each stale file whose committed bytes the builder accepts, --drop for the rest; and the set refreshed."""
    commit = module.git("rev-parse", "HEAD")
    args, refreshed = [], set()
    for path in stale:
        blob = module.committed_bytes(by_path[path]["repo_path"], commit).decode("utf-8", errors="replace")
        suffix = Path(path).suffix
        if module.PRIVATE.search(blob) or (module.LEGACY and suffix in module.STRUCTURED_SUFFIXES and module.LEGACY.search(blob)):
            args.append(f"--drop={path}=its repository source names a retired alias")
        else:
            args.append(f"--repo={by_path[path]['repo_path']}={path}")
            refreshed.add(path)
    return args, refreshed


def legacy_companions(module, keep_out: set[str] = frozenset()) -> list[str]:
    """--retire-companion for every companion of revision 8 recorded at a retired flat path."""
    companions = json.loads((R8 / "provenance.json").read_text(encoding="utf-8")).get("companions", {})
    return [f"--retire-companion={name}" for name, row in sorted(companions.items()) if name not in keep_out and module.held(row.get("path", ""))]


def stale_sources(module) -> set[str]:
    commit = module.git("rev-parse", "HEAD")
    rows = json.loads((R8 / "provenance.json").read_text(encoding="utf-8"))["files"]
    return {row["path"] for row in rows if module.source_drift(row, commit) == "differs"}


def test_revision_8_carried_the_protocol_its_branch_had_already_changed() -> None:
    module = builder()
    assert "methods/material_ranges_v1.md" in stale_sources(module)
    assert module.is_bytecode("validators/__pycache__/material_ranges.cpython-311.pyc") and not module.is_bytecode("validators/material_ranges.py")


def test_carrying_a_changed_source_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "stage"
    with pytest.raises(SystemExit, match="methods/material_ranges_v1.md"):
        builder().main(["--previous", str(R8), "--out", str(out), "--asset", "refused", "--readme", README, "--status", "refusal check"])
    assert not out.exists()


def test_each_changed_source_is_passed_or_kept_and_bytecode_is_dropped(tmp_path: Path) -> None:
    module = builder()
    stale = sorted(stale_sources(module))
    by_path = {row["path"]: row for row in json.loads((R8 / "provenance.json").read_text(encoding="utf-8"))["files"]}
    refresh, refreshed = refresh_or_drop(module, [p for p in stale if p != "methods/material_ranges_v1.md"], by_path)
    out = tmp_path / "stage"
    drops = private_drops(module, {p for p in stale if p != "methods/material_ranges_v1.md"})
    args = ["--previous", str(R8), "--out", str(out), "--asset", "check", "--readme", README, "--status", "builder check", *refresh, *drops, *legacy_companions(module), "--keep", "methods/material_ranges_v1.md=kept to exercise the flag"]
    assert module.main(args) == 0
    record = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    rows = {row["path"]: row for row in record["files"]}
    assert rows["methods/material_ranges_v1.md"]["kept_although_source_changed"] == "kept to exercise the flag"
    assert (out / "methods/material_ranges_v1.md").read_bytes() == (R8 / "methods/material_ranges_v1.md").read_bytes()
    assert "validators/__pycache__/material_ranges.cpython-311.pyc" in [d["path"] for d in record["dropped_from_previous"]]
    carried = [row for row in record["files"] if "carried_from" in row]
    assert carried and all(row["carried_from"] == "group1_handoff_20260925_r8" for row in carried)
    assert not any(isinstance(v, str) and module.PRIVATE.search(v) for row in record["files"] for v in row.values())
    assert not module.private_findings(out)
    assert not any(module.is_bytecode(p.relative_to(out).as_posix()) for p in out.rglob("*") if p.is_file())
    with pytest.raises(SystemExit, match="--keep names files"):
        module.main([*args[:3], str(tmp_path / "again"), *args[4:], "--keep", "README_r7.md=not stale"])
    with pytest.raises(SystemExit, match="is not a companion"):
        module.main([*args[:3], str(tmp_path / "retired"), *args[4:], "--retire-companion", "no_such_asset"])


@pytest.mark.skipif(not (ASSETS / "label_zone_contract/versions/v1_r2" / "PUBLICATION.json").is_file(), reason="the contract bundle is not readable here")
def test_a_companion_is_replaced_from_its_own_publication_record(tmp_path: Path) -> None:
    module = builder()
    by_path = {row["path"]: row for row in json.loads((R8 / "provenance.json").read_text(encoding="utf-8"))["files"]}
    stale = sorted(stale_sources(module))
    refresh, _ = refresh_or_drop(module, stale, by_path)
    out = tmp_path / "stage"
    assert module.main(["--previous", str(R8), "--out", str(out), "--asset", "check", "--readme", README, "--status", "companion check", *refresh, *private_drops(module, set(stale)),
                        *legacy_companions(module, {"label_zone_contract_v1_r3"}), "--retire-companion", "label_zone_contract_v1_r3", "--companion", "label_zone_contract/versions/v1_r2"]) == 0
    companions = json.loads((out / "provenance.json").read_text(encoding="utf-8"))["companions"]
    publication = json.loads((ASSETS / "label_zone_contract/versions/v1_r2" / "PUBLICATION.json").read_text(encoding="utf-8"))
    assert "label_zone_contract_v1_r3" not in companions
    assert companions["label_zone_contract/versions/v1_r2"] == {"path": str(ASSETS / "label_zone_contract/versions/v1_r2"), "publication": publication["request_id"]}


def test_a_bundle_naming_a_private_folder_is_refused_and_a_drop_must_name_a_carried_file(tmp_path: Path) -> None:
    module = builder()
    stale = sorted(stale_sources(module))
    by_path = {row["path"]: row for row in json.loads((R8 / "provenance.json").read_text(encoding="utf-8"))["files"]}
    refresh, _ = refresh_or_drop(module, stale, by_path)
    drops = private_drops(module, set(stale))
    assert drops, "revision 8 carries files that name private folders"
    base = ["--previous", str(R8), "--asset", "check", "--readme", README, "--status", "private check", *refresh, *legacy_companions(module)]
    with pytest.raises(SystemExit, match="private folders"):
        module.main([*base, "--out", str(tmp_path / "private")])
    with pytest.raises(SystemExit, match="--drop names files"):
        module.main([*base, "--out", str(tmp_path / "unknown"), *drops, "--drop", "no/such/file.json=not carried"])
