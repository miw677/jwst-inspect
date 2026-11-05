"""Task G1-19: JWST Scene V2 Reconstruction Receiving and Verification Test.

Verifies that published jwst_inspect_scene v2 agrees with its declared raw NASA inputs,
REPRODUCE.json contract, sealed comparison records, calibration root digest, and all 5
mission contract named checks. Headless and CPU-only.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from dtlib import gaterows
from programs import (
    fault_truth_check,
    mission_frames_check,
    provenance_check,
    target_adapter_check,
    telemetry_schema_check,
)

import readable  # missing and untraversable paths both read as not mounted

TEAM = Path(__file__).resolve().parents[1]
ASSETS = Path("/data/shared/assets/digital_twin")
JWST_V2 = ASSETS / "jwst_inspect_scene/versions/v2"
SNAPSHOTS = Path("/data/groups/digital_twin/records/runs/reuse_reproduction/snapshots_20261011")
G1_19_RECORD_V1 = SNAPSHOTS / "gate09_jwst_v2_text_overlay_g1_19_tool/directory/comparison.json"
G1_19_RECORD_V2 = SNAPSHOTS / "g1_19_comparison_controls_v2/directory/v2_vs_b9880e_staged/comparison.json"
REPRODUCE_JSON = JWST_V2 / "REPRODUCE.json"
MANIFEST_CSV = JWST_V2 / "asset_manifest.csv"
FRAME_GRAPH = ASSETS / "frame_reference/versions/v1/interface/frame_graph.json"
ANOMALY_SCENE = ASSETS / "jwst_anomaly_scenes/versions/v2/single/crater_c3_seg01"
CALIBRATION_JSON = TEAM / "data/calibration/mission_frames_jwst.json"
SEALED_NAMED_CHECKS = Path(
    "/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__20261011T024340Z__apmc5__b9880e"
    "/attempt/outputs/runs/20261011T092321Z_release_gate_v1_full/reports/named_checks.json"
)

pytestmark = pytest.mark.skipif(
    not (readable.is_dir(JWST_V2) and readable.is_file(G1_19_RECORD_V2) and readable.is_file(CALIBRATION_JSON)),
    reason="published jwst_inspect_scene v2, G1-19 comparison record, or calibration not mounted",
)


def sha256_of(path: Path) -> str:
    """Compute sha256 digest of file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def test_jwst_v2_reproduce_contract_and_inputs() -> None:
    """Verify REPRODUCE.json schema, canonical publication commit, and raw input digests."""
    assert REPRODUCE_JSON.is_file(), "REPRODUCE.json missing from jwst_inspect_scene v2"
    data = json.loads(REPRODUCE_JSON.read_text(encoding="utf-8"))

    assert data["schema"] == "jwst-asset-reproduce-v1"
    assert data["commit"] == "1472c82fe9672b007c1f4391043ecd63ba6e76af"
    assert "sbatch/run_pipeline.sbatch" in data["entry_point"]
    assert "DT_RELEASE_NAME=jwst_inspect_scene_v2" in data["entry_point"]

    # Verify every raw input declared in REPRODUCE.json exists and matches its declared sha256
    assert len(data["inputs"]) >= 4
    for item in data["inputs"]:
        input_path = Path(item["path"])
        assert input_path.is_file(), f"Declared raw input file missing: {input_path}"
        assert sha256_of(input_path) == item["sha256"], f"Input hash mismatch: {input_path}"


def test_jwst_v2_rebuilt_package_comparison_records() -> None:
    """Verify sealed G1-19 comparison records (controls-v2 and positional tool)."""
    assert G1_19_RECORD_V2.is_file(), f"Controlled comparison record missing: {G1_19_RECORD_V2}"
    record_v2 = json.loads(G1_19_RECORD_V2.read_text(encoding="utf-8"))

    assert record_v2["schema"] == "dt-replay-comparison-v2"
    assert record_v2["reproduced"] is True
    assert record_v2["missing"] == []
    assert record_v2["deterministic_differing"] == []
    assert "physics:massBudgetPath" in record_v2["provenance_keys"]
    assert "physics:sourceScene" in record_v2["provenance_keys"]

    # Exactly 1 provenance differing file: layers/physics_v1.usda differing on commit and attempt path
    assert len(record_v2["provenance_differing"]) == 1
    assert record_v2["provenance_differing"][0]["path"] == "layers/physics_v1.usda"
    assert record_v2["provenance_differing"][0]["lines_differing"] == 2
    assert "1472c82f" in record_v2["provenance_differing"][0]["first_published"]

    # Extra files in rebuild are close-capture reports
    assert len(record_v2["extra_in_rebuild"]) == 3
    assert all("capture_report.close.json" in p for p in record_v2["extra_in_rebuild"])

    # Positional comparison record without controls reports reproduced=False because physics_v1.usda diffs
    assert G1_19_RECORD_V1.is_file(), f"Positional comparison record missing: {G1_19_RECORD_V1}"
    record_v1 = json.loads(G1_19_RECORD_V1.read_text(encoding="utf-8"))
    assert record_v1["schema"] == "dt-replay-comparison-v1"
    assert record_v1["reproduced"] is False
    counts = record_v1["counts"]["deterministic"]
    assert counts["identical"] == 15
    assert counts["differs"] == 1
    assert counts["missing"] == 0


def test_jwst_v2_manifest_file_count_and_root_digest() -> None:
    """Verify manifest row count matches comparison record and root stage matches calibration pin."""
    assert MANIFEST_CSV.is_file(), "asset_manifest.csv missing from v2"
    assert G1_19_RECORD_V1.is_file(), "comparison record missing"
    record_v1 = json.loads(G1_19_RECORD_V1.read_text(encoding="utf-8"))

    with MANIFEST_CSV.open(encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    # Row count derived from sealed record
    assert len(reader) == record_v1["files"]

    root_stage = JWST_V2 / "jwst_inspect_scene_v2.usda"
    assert root_stage.is_file(), "jwst_inspect_scene_v2.usda missing"

    # Root stage sha256 derived from official calibration file
    calib = json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))
    expected_root_sha = calib["scene_package_sha256"]
    assert sha256_of(root_stage) == expected_root_sha


def test_jwst_v2_all_five_named_checks() -> None:
    """Verify all 5 named checks (target adapter, telemetry, provenance, frames, fault truth)."""
    contract_path = JWST_V2 / "scene_contract_v1.yaml"
    assert contract_path.is_file(), "scene_contract_v1.yaml missing from v2"

    # 1. Target adapter check (9 rows)
    adapter_result = target_adapter_check.check_target("jwst", root=TEAM, contract=contract_path)
    assert adapter_result["passed"] is True, f"Target adapter check failed: {adapter_result}"
    assert len(adapter_result["rows"]) == 9

    # 2. Telemetry schema check (6 rows)
    telemetry_result = telemetry_schema_check.check_schema(root=TEAM)
    assert telemetry_result["passed"] is True, f"Telemetry schema check failed: {telemetry_result}"
    assert len(telemetry_result["rows"]) == 6

    # 3. Provenance check (6 rows, with the G1-28 listing and licence rows)
    prov_result = provenance_check.check_package(JWST_V2)
    assert prov_result["passed"] is True, f"Provenance check failed: {prov_result}"
    assert len(prov_result["rows"]) == 6

    # 4. Mission frames check (6 rows)
    assert FRAME_GRAPH.is_file(), f"Frame graph missing: {FRAME_GRAPH}"
    mf_result = mission_frames_check.check_release(
        "jwst",
        root=TEAM,
        release_root=JWST_V2 / "jwst_inspect_scene_v2.usda",
        frame_graph=FRAME_GRAPH,
    )
    assert gaterows.passed(mf_result["rows"]) is True, f"Mission frames check failed: {mf_result}"
    assert len(mf_result["rows"]) == 6

    # 5. Fault truth check (live verification re-checks single scene crater_c3_seg01; sealed release-gate record carries full 113 evaluated rows across scenes)
    assert ANOMALY_SCENE.is_dir(), f"Anomaly scene missing: {ANOMALY_SCENE}"
    ft_result = fault_truth_check.check_scene(ANOMALY_SCENE)
    assert ft_result["passed"] is True, f"Fault truth check failed on crater_c3_seg01: {ft_result}"

    # Verify sealed release gate named_checks report confirms all 5 checks passed across all 113+ rows
    assert SEALED_NAMED_CHECKS.is_file(), f"Sealed named checks missing: {SEALED_NAMED_CHECKS}"
    gate_named_checks = json.loads(SEALED_NAMED_CHECKS.read_text(encoding="utf-8"))
    assert gate_named_checks["green"] is True
    assert gate_named_checks["checks_passing"] == 5
    row_counts = {c["check"]: c["rows_total"] for c in gate_named_checks["checks"]}
    assert row_counts["target_adapter"] == 9
    assert row_counts["telemetry_schema"] == 6
    assert row_counts["fault_truth"] == 113
    assert row_counts["mission_frames"] == 6
    assert row_counts["provenance"] == 4
