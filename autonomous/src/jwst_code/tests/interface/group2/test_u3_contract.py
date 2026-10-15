"""U3 adapter contract: API pin, report schema and integration receipt."""

from autonomous.evaluation.recorder import EPISODE_CSV_COLUMNS
from interface.group2 import group2_adapter
from interface.group2 import u3_contract as u3
from interface.group2.group2_reader import Group2ContractError
from pathlib import Path
import csv
import json
import math
import pytest


# A recorded gate flight row (JWST v2, seed 62, baseline 29caacd), with the columns episodes.csv carries.
SAMPLE_ROW = dict(zip(EPISODE_CSV_COLUMNS, (
    "1,62,8000,800.000011920929,completed,timeout,False,whole,True,1896.5768682919443,0.0,False,0,8000,0,0,0,0,idle,,"
    "0.9921875,0.9921875,0.998046875,0.28710937500000006,0,615.4000091701746,53,27.12675666809082,"
    "0.05291108550254645,0.9938449859619141,0.7396636605262756,1.0,0.5242487192153931,0.054649174213409424,"
    "379.18321158518705,3098.707647975534,52.03887917991233,0,0,0,0,0,0,False,0,0,0,0,False,nan,0,0,0,0,0,0,0,0,0,"
    "True,False"
).split(",")))


def _episodes_csv(tmp_path: Path, row: dict = SAMPLE_ROW) -> Path:
    path = tmp_path / "episodes.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EPISODE_CSV_COLUMNS)
        writer.writeheader()
        writer.writerow(row)
    return path


# --- Compatibility: the adapter API may only change with a version bump ----------------------------------
def test_adapter_api_matches_pin_for_current_version():
    """Fails when the adapter surface changes without a new ADAPTER_API_VERSION and pin (see U3_ADAPTER_CONTRACT.md)."""
    assert u3.api_drift() == []


def test_pin_hash_matches_its_surface():
    pin = u3.read_api_pins()[u3.ADAPTER_API_VERSION]
    assert pin["sha256"] == u3.adapter_api_sha256(pin["surface"])


def test_signature_change_is_detected(monkeypatch):
    def changed(prediction, *, coverage_fraction, abort_requested, cfg, extra=None):
        return None
    monkeypatch.setattr(group2_adapter, "prediction_to_policy_observation", changed)
    drift = u3.api_drift()
    assert len(drift) == 1 and "prediction_to_policy_observation" in drift[0]


def test_constant_change_is_detected(monkeypatch):
    monkeypatch.setattr(group2_adapter, "PERCEPTION_STATE_SCHEMA_VERSION", "group2-perception-state-v2")
    assert any("PERCEPTION_STATE_SCHEMA_VERSION" in line for line in u3.api_drift())


@pytest.mark.parametrize("field", [name for name, *_ in u3.PREDICTION_FIELDS])
def test_every_prediction_field_is_required(field):
    prediction = u3._prediction("realtime", 0)
    del prediction[field]
    with pytest.raises(Group2ContractError):
        group2_adapter.PerceptionStateEstimate.from_mapping(prediction)


# --- Report schema ---------------------------------------------------------------------------------------
def test_report_schema_file_matches_code():
    assert json.loads(u3.REPORT_SCHEMA_PATH.read_text(encoding="utf-8")) == u3.report_schema()


def test_report_episode_fields_exist_in_episodes_csv():
    assert {name for name, *_ in u3.REPORT_EPISODE_FIELDS} <= set(EPISODE_CSV_COLUMNS)


def test_build_report_types_and_nan():
    report = u3.build_report(SAMPLE_ROW, scene="jwst", policy="scripted", render_condition="none")
    assert u3.validate_report(report) == []
    assert report["seed"] == 62 and report["task_success"] is True and report["abort_injected"] is False
    assert math.isnan(report["abort_response_time_s"])
    assert list(report)[:7] == [name for name, *_ in u3.REPORT_HEADER_FIELDS]


@pytest.mark.parametrize("field,value", [("task_success", "yes"), ("seed", "6.2"), ("final_coverage", "nan")])
def test_build_report_rejects_bad_cells(field, value):
    with pytest.raises(ValueError, match=field):
        u3.build_report({**SAMPLE_ROW, field: value}, scene="jwst", policy="scripted", render_condition="none")


def test_build_report_rejects_missing_field():
    row = {k: v for k, v in SAMPLE_ROW.items() if k != "standoff_mae_m"}
    with pytest.raises(ValueError, match="standoff_mae_m"):
        u3.build_report(row, scene="jwst", policy="scripted", render_condition="none")


def test_validate_report_flags_problems():
    report = u3.build_report(SAMPLE_ROW, scene="jwst", policy="scripted", render_condition="none")
    assert u3.validate_report({**report, "final_coverage": 1.5}) == ["final_coverage is outside 0..1"]
    assert any("scene" in p for p in u3.validate_report({**report, "scene": ""}))
    reordered = dict(reversed(list(report.items())))
    assert "fields differ from the schema (names or order)" in u3.validate_report(reordered)


# --- Integration receipt ---------------------------------------------------------------------------------
def test_receipt_round_trip_passes_and_rechecks(tmp_path):
    episodes = _episodes_csv(tmp_path)
    receipt = u3.write_receipt(tmp_path / "out", episodes, episode_id=None, scene="jwst", policy="scripted",
                               render_condition="none")
    result = receipt["round_trip"]
    assert result["passed"], result["checks"]
    assert set(result["observations"]) == {"realtime", "pathtraced"}
    assert result["observations"]["realtime"] == result["observations"]["pathtraced"]
    assert json.loads((tmp_path / "out" / "report_schema.json").read_text()) == u3.report_schema()
    assert u3.check_receipt(tmp_path / "out" / "receipt.json") == []
    assert u3.main(["check", str(tmp_path / "out" / "receipt.json")]) == 0


def test_receipt_check_detects_changed_input(tmp_path):
    episodes = _episodes_csv(tmp_path)
    u3.write_receipt(tmp_path / "out", episodes, episode_id="1", scene="jwst", policy="scripted",
                     render_condition="none")
    _episodes_csv(tmp_path, {**SAMPLE_ROW, "final_coverage": "0.5"})
    problems = u3.check_receipt(tmp_path / "out" / "receipt.json")
    assert "episodes.csv changed since the receipt was written" in problems
    assert "report differs" in problems


def test_receipt_cli_exit_codes(tmp_path):
    episodes = _episodes_csv(tmp_path)
    args = ["receipt", "--episodes-csv", str(episodes), "--scene", "jwst", "--policy", "scripted",
            "--render-condition", "none", "--out", str(tmp_path / "ok")]
    assert u3.main(args) == 0
    _episodes_csv(tmp_path, {**SAMPLE_ROW, "final_coverage": "1.5"})
    args[-1] = str(tmp_path / "bad")
    assert u3.main(args) == 1
