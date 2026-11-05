"""The member reproduction check reads the real shared tree: a reproducible version passes, and a version that reaches into private scratch fails."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reproduce_shared_asset", ROOT / "tools" / "reproduce_shared_asset.py")
tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tool
spec.loader.exec_module(tool)

SETTINGS = tool.knobs()
GROUP = SETTINGS["assets_root"] / SETTINGS["group"]
CLONE = ROOT.parent
needs_assets = pytest.mark.skipif(not (GROUP / "rasterized_arm" / "current").exists(), reason=f"shared assets {GROUP} are not readable here")


@readable.needs_records
@needs_assets
def test_a_version_with_a_complete_record_is_reproducible():
    row = tool.check_version(tool.current_versions(SETTINGS, ["rasterized_arm"])[0], CLONE, SETTINGS)
    assert row["verdict"] == "REPRODUCIBLE" and row["manifest_ok"] == row["files"]


@needs_assets
def test_renderer_native_modules_do_not_count_as_unresolved():
    stages, prims, unresolved = tool.check_usd(tool.current_versions(SETTINGS, ["jwst_inspect_scene"])[0], SETTINGS["native_modules"])
    assert stages == 1 and prims > 0 and unresolved == []


# roman_side_by_side v1 sublayers a scratch geometry file; a published version never changes, so the failure stays testable after v3 replaced it
PRIVATE_REFERENCE_VERSION = GROUP / "roman_side_by_side" / "versions" / "v1"


@pytest.mark.skipif(not PRIVATE_REFERENCE_VERSION.is_dir(), reason=f"{PRIVATE_REFERENCE_VERSION} is not readable here")
def test_a_reference_into_private_scratch_fails():
    row = tool.check_version(PRIVATE_REFERENCE_VERSION, CLONE, SETTINGS)
    assert row["verdict"] == "FAILS" and "/data/scratch/" in row["usd_unresolved"]


# inspector_microsat v3's REPRODUCE.json cites the attempt/ folder of its sealed record rather than the seal root
INSPECTOR_V3 = GROUP / "inspector_microsat" / "versions" / "v3"


@readable.needs_records
@pytest.mark.skipif(not INSPECTOR_V3.is_dir(), reason=f"{INSPECTOR_V3} is not readable here")
def test_a_record_cited_by_a_folder_its_seal_covers_is_that_sealed_record():
    record = json.loads((INSPECTOR_V3 / "REPRODUCE.json").read_text(encoding="utf-8"))["run_record"]
    assert not (Path(record) / "seal.json").exists() and (Path(record).parent / "seal.json").is_file()
    assert tool.run_record_state(record, SETTINGS["records_root"]) == "sealed_subfolder_readable"
    assert tool.run_record_state(str(SETTINGS["records_root"]), SETTINGS["records_root"]) == "unreadable"
    assert tool.check_version(INSPECTOR_V3, CLONE, SETTINGS)["verdict"] == "REPRODUCIBLE"


@pytest.mark.skipif(readable.is_dir(readable.RECORDS / "runs"), reason="this account reads the group records; the case needs an account that cannot, such as the CI principal")
def test_a_record_this_account_cannot_reach_reads_as_unreadable_rather_than_failing_the_check():
    record = json.loads((GROUP / "frame_reference" / "versions" / "v1" / "REPRODUCE.json").read_text(encoding="utf-8"))["run_record"]
    assert record.startswith(str(readable.RECORDS)) and tool.run_record_state(record, SETTINGS["records_root"]) == "unreadable"


# frame_reference v1 pins inspector v2's frame graph, changed in place on October 2 (D-apmc5-288), and the append-only raw manifest
FRAME_REFERENCE_V1 = GROUP / "frame_reference" / "versions" / "v1"


@readable.needs_records
@readable.needs(FRAME_REFERENCE_V1, "/data/shared/raw/manifest.csv")
def test_each_pinned_input_whose_digest_changed_is_named():
    row = tool.check_version(FRAME_REFERENCE_V1, CLONE, SETTINGS)
    changed = row["inputs_bad"].split(";")
    assert row["inputs_ok"] == f"{6 - len(changed)}/6" and row["verdict"] == "LOADS"
    assert "/data/shared/raw/manifest.csv" in changed and str(GROUP / "inspector_microsat" / "versions" / "v2" / "frame_graph.json") in changed
