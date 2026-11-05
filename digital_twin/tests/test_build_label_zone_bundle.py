"""Label and zone contract bundle builder: a revision carries the previous run of record and trajectory byte for byte beside the committed contract, and refuses a contract that names another asset."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted
import yaml

from dtlib import assetpaths

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "interface" / "v2" / "label_zone_contract_v1.yaml"
DOC = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
PUBLISHED = Path(DOC["published"]["asset"])
ASSETS = PUBLISHED.parent


def builder():
    spec = importlib.util.spec_from_file_location("build_label_zone_bundle", ROOT / "tools" / "build_label_zone_bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


PREVIOUS_R3 = assetpaths.resolve(ASSETS / "label_zone_contract_v1_r3")


@pytest.mark.skipif(not (PREVIOUS_R3 / "provenance.json").is_file(), reason="the published contract bundles are not readable here")
def test_a_contract_that_names_another_asset_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    out = tmp_path / "stage"
    with pytest.raises(SystemExit, match="does not name"):
        builder().main(["--previous", str(PREVIOUS_R3), "--out", str(out), "--asset", "label_zone_contract_v1_elsewhere",
                        "--readme", "digital_twin/docs/handoffs/label_zone_contract_v1_r4.md", "--run-code-commit", "19dcaf5", "--status", "refusal check"])
    assert not out.exists()


@pytest.mark.skipif(not (PUBLISHED / "provenance.json").is_file(), reason="the published contract bundle is not readable here")
def test_the_published_revision_carries_the_previous_run_of_record_byte_for_byte() -> None:
    record = json.loads((PUBLISHED / "provenance.json").read_text(encoding="utf-8"))
    previous = assetpaths.resolve(ASSETS / record["supersedes"])
    rows = {row["path"]: row for row in record["files"]}
    on_disk = {p.relative_to(PUBLISHED).as_posix() for p in PUBLISHED.rglob("*") if p.is_file()} - {"provenance.json", "PUBLICATION.json", "PUBLICATION_MANIFEST.csv"}
    assert set(rows) == on_disk
    for rel, row in rows.items():
        assert digest(PUBLISHED / rel) == row["sha256"], rel
        if rel.startswith(("run/", "trajectory/")):
            assert digest(previous / rel) == row["sha256"], rel
    assert record["contract_sha256"] == digest(CONTRACT) == rows["label_zone_contract_v1.yaml"]["sha256"]
    assert record["run_code_commit"].startswith(DOC["evidence"]["run_of_record"]["code_commit"])
    assert DOC["revision"] == len(DOC["supersedes"]["revisions"]) + 1
    assert DOC["supersedes"]["revisions"][-1]["sha256"] == json.loads((previous / "provenance.json").read_text(encoding="utf-8"))["contract_sha256"]


VERSION_2 = yaml.safe_load((ROOT / "interface" / "v2" / "label_zone_contract_v2.yaml").read_text(encoding="utf-8"))
RECORD_2 = Path(VERSION_2["evidence"]["record"])
PREVIOUS_R4 = Path(VERSION_2["supersedes"]["asset"])


@pytest.mark.skipif(not (readable.is_dir(RECORD_2) and readable.is_file(PREVIOUS_R4 / "provenance.json")), reason="the sealed version 2 run of record or the r4 bundle is not readable here")
def test_a_new_version_takes_its_run_and_trajectory_from_its_sealed_record(tmp_path: Path) -> None:
    files: list[dict] = []
    run, relocated = builder().from_run_record(RECORD_2, VERSION_2, PREVIOUS_R4, tmp_path, files)
    assert run["gates"] == VERSION_2["evidence"]["run_of_record"]["gates"] and run["record"] == str(RECORD_2)
    assert {row["path"] for row in files if row["path"].startswith("run/")} == {p.relative_to(PREVIOUS_R4).as_posix() for p in (PREVIOUS_R4 / "run").rglob("*") if p.is_file()}
    assert [row["path"] for row in relocated] == ["run/scene_zones_v2_candidate.usda"]
    candidate = (tmp_path / "run" / "scene_zones_v2_candidate.usda").read_text(encoding="utf-8")
    assert "@./zones_v2.usda@" in candidate and str(RECORD_2) not in candidate
    for row in files:
        source = RECORD_2 / row["source"]
        if row["path"] != "run/scene_zones_v2_candidate.usda":
            assert digest(tmp_path / row["path"]) == digest(source) == row["sha256"], row["path"]
    manifest = json.loads((tmp_path / "trajectory" / "encounter_trajectory.manifest.json").read_text(encoding="utf-8"))
    assert manifest["trajectory"]["rows"] == VERSION_2["clearance"]["trajectory"]["rows"] and manifest["trajectory"]["sha256"].startswith(VERSION_2["clearance"]["trajectory"]["sha256_prefix"])


@pytest.mark.skipif(not readable.is_file(VERSION_2["clearance"]["inspector"]["scene"]), reason="the published inspector is not readable here")
def test_a_new_version_reproduces_from_pinned_inputs_and_its_sealed_record() -> None:
    record = {"record": str(RECORD_2), "job": str(VERSION_2["evidence"]["run_of_record"]["job"])}
    document = builder().reproduce(VERSION_2, "0" * 40, record)
    assert document["schema"] == "jwst-asset-reproduce-v1" and document["run_record"] == str(RECORD_2) and document["commit"] == "0" * 40
    assert all(item["path"].startswith("/data/shared/assets/") and item["path"].endswith("/PUBLICATION.json") and "/versions/" in item["path"] for item in document["inputs"])
    assert VERSION_2["clearance"]["inspector"]["scene"] in document["entry_point"] and VERSION_2["clearance"]["trajectory"]["interval_records"] in document["entry_point"]
