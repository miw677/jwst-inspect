"""A sealed record never keeps a symlink into the private folder it came from: copied links are relinked inside the record or refuse the seal, and old records are repaired in place."""

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("seal_attempts", ROOT / "tools" / "seal_attempts.py")
seal_attempts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(seal_attempts)
from observatory.publication import symlink_findings  # noqa: E402


def attempt_with_texture_link(base: Path, name: str) -> Path:
    """An allocated attempt whose run folder links, by absolute path, to textures the attempt also holds."""
    attempt = base / name
    textures = attempt / "outputs/interface/textures"
    textures.mkdir(parents=True)
    (textures / "gold.png").write_bytes(b"texture bytes")
    run = attempt / "outputs/runs/r1/usd"
    run.mkdir(parents=True)
    os.symlink(str(textures), run / "textures")
    (attempt / "attempt.json").write_text(json.dumps({"experiment": "target_build_v1"}))
    return attempt


def seal(attempt: Path, records: Path, subtrees: list[str]) -> dict:
    args = argparse.Namespace(attempt=attempt, study="reuse_reproduction", subtree=subtrees, package_root=[], workers=2, records=records)
    return seal_attempts.seal_attempt(args)


def test_a_link_to_a_sealed_path_is_relinked_inside_the_record(tmp_path):
    attempt = attempt_with_texture_link(tmp_path / "executions", "target_build_v1__20260101T000000Z__someone__abc123")
    records = tmp_path / "records"
    result = seal(attempt, records, ["attempt.json", "outputs"])
    link = records / "reuse_reproduction" / attempt.name / "attempt/outputs/runs/r1/usd/textures"
    assert result["symlinks_relinked"] == 1
    assert not link.readlink().is_absolute()
    assert (link / "gold.png").read_bytes() == b"texture bytes"
    assert symlink_findings(records / "reuse_reproduction" / attempt.name) == []
    rows = {row["path"]: row for row in csv.DictReader((records / "reuse_reproduction" / attempt.name / "manifest.csv").open())}
    assert rows["attempt/outputs/runs/r1/usd/textures"]["target"] == str(link.readlink())


def test_a_link_to_a_path_the_seal_does_not_copy_refuses_and_leaves_no_record(tmp_path):
    attempt = attempt_with_texture_link(tmp_path / "executions", "target_build_v1__20260101T000000Z__someone__def456")
    records = tmp_path / "records"
    with pytest.raises(SystemExit, match="symlinks point at nothing"):
        seal(attempt, records, ["attempt.json", "outputs/runs"])
    assert not (records / "reuse_reproduction" / attempt.name).exists()


def test_the_audit_names_private_and_escaping_links_and_spares_internal_and_shared_ones(tmp_path):
    account = "audit-account"
    root, shared = tmp_path / "root", tmp_path / "shared"
    (root / "data").mkdir(parents=True)
    shared.mkdir()
    os.symlink("data", root / "internal")
    os.symlink(str(shared), root / "shared_link")
    os.symlink(f"/data/scratch/{account}/digital_twin/executions/x", root / "private_link")
    os.symlink(str(tmp_path / "elsewhere"), root / "escaping_link")
    found = {row["path"]: row["kind"] for row in symlink_findings(root, accounts={account}, allowed_roots=[str(shared)])}
    assert found == {"private_link": "symlink", "escaping_link": "symlink"}


def test_an_attempt_reached_through_a_link_to_cold_storage_names_the_record_not_either_folder(tmp_path):
    name = "force_attitude_dynamics_v1__20260101T000000Z__someone__7a8b9c"
    cold = attempt_with_texture_link(tmp_path / "cold", name)
    executions = tmp_path / "executions"
    executions.mkdir()
    given = executions / name
    os.symlink(cold, given)
    report = cold / "outputs/runs/r1/report.json"
    report.write_text(json.dumps({"root": f"{given}/outputs/runs/r1", "texture": f"{given}/outputs/interface/textures/gold.png"}))
    os.symlink(f"{given}/outputs/interface/textures", cold / "outputs/runs/r1/via_alias")
    records = tmp_path / "records"
    result = seal(given, records, ["attempt.json", "outputs"])
    copy = records / "reuse_reproduction" / name / "attempt"
    text = (copy / "outputs/runs/r1/report.json").read_text()
    assert str(given) not in text and str(cold) not in text
    assert json.loads(text)["root"] == f"{copy}/outputs/runs/r1"
    assert result["symlinks_relinked"] == 2 and result["source_aliases"] == 1
    assert ((copy / "outputs/runs/r1/via_alias") / "gold.png").read_bytes() == b"texture bytes"


def test_repair_links_repoints_an_old_record_and_records_the_repair(tmp_path):
    name = "target_build_v1__20260101T000000Z__someone__0a1b2c"
    record = tmp_path / "records/reuse_reproduction" / name
    textures = record / "attempt/outputs/interface/textures"
    textures.mkdir(parents=True)
    (textures / "gold.png").write_bytes(b"texture bytes")
    usd = record / "attempt/outputs/runs/r1/usd"
    usd.mkdir(parents=True)
    private_source = f"/data/scratch/{'someone'}/digital_twin/executions/{name}"
    os.symlink(f"{private_source}/outputs/interface/textures", usd / "textures")
    rows = seal_attempts.manifest_rows(record, sorted(p for p in record.rglob("*") if p.is_file() or p.is_symlink()))
    manifest_sha = seal_attempts.write_manifest(record / "manifest.csv", rows)
    (record / "seal.json").write_text(json.dumps({"schema": "attempt_seal_v2", "attempt_id": name, "copy": "attempt", "manifest_sha256": manifest_sha}))
    result = seal_attempts.repair_links(argparse.Namespace(record=record))
    link = usd / "textures"
    assert str(link.readlink()) == os.path.relpath(textures, usd)
    assert (link / "gold.png").read_bytes() == b"texture bytes"
    assert result["repairs"][0]["links"][0]["from"].startswith(private_source)
    assert result["repairs"][0]["manifest_sha256_before"] == manifest_sha
    assert result["manifest_sha256"] != manifest_sha
    manifest = {row["path"]: row for row in csv.DictReader((record / "manifest.csv").open())}
    assert manifest["attempt/outputs/runs/r1/usd/textures"]["target"] == str(link.readlink())


def test_repair_links_changes_nothing_when_a_link_names_what_the_record_lacks(tmp_path):
    name = "target_build_v1__20260101T000000Z__someone__3d4e5f"
    record = tmp_path / "records/reuse_reproduction" / name
    (record / "attempt/outputs").mkdir(parents=True)
    os.symlink(f"/data/scratch/{'someone'}/digital_twin/executions/{name}/inputs", record / "attempt/outputs/inputs")
    (record / "manifest.csv").write_text("path,type,bytes,sha256,target,source_sha256\n")
    (record / "seal.json").write_text(json.dumps({"attempt_id": name, "copy": "attempt", "manifest_sha256": "x"}))
    with pytest.raises(SystemExit, match="nothing was changed"):
        seal_attempts.repair_links(argparse.Namespace(record=record))
    assert (record / "attempt/outputs/inputs").readlink().is_absolute()
