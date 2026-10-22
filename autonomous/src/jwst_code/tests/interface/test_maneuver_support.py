"""A BC model's capability records give each command family a verification status; no status locks a command."""
import os

import pytest

from autonomous.behavior_cloning import p5_validate_flight
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface import cli_runtime, learning_results
from interface.learning_results import flight_maneuver_support, maneuver_support, model_checks, training_summary
from interface.learning_tasks import LearningTasks
from interface.run_config import defaults
from tests.autonomous.behavior_cloning.fixtures import EVERY_CAPABILITY, NOMINAL_CAPABILITIES, saved_bc_model


def model(directory, *, capabilities=NOMINAL_CAPABILITIES, qualified=None, checks=None):
    """A saved BC model with an older final qualification, each model check's comparison file and a run config."""
    receipts = {}
    for name, status in (checks or {}).items():
        receipt = directory.parent / f"{directory.name}_{name}_check.json"
        atomic_json(receipt, {"purpose": name, "flight_backend": "process", "qualified": status == "qualified",
                              "cases": [{"index": index} for index in range(70)]})
        receipts[name] = {"status": status, "comparison": str(receipt), "validated_at": 1.0}
    saved_bc_model(directory, capabilities, receipts,
                   report=None if qualified is None else {"training_final_qualified": qualified})
    atomic_json(directory / "bc_run_config.json", {**defaults(), "controller": "bc"})
    return directory


@pytest.fixture(autouse=True)
def fresh_cache():
    learning_results._maneuver_support.cache_clear()
    yield
    learning_results._maneuver_support.cache_clear()


P, F, N = "passed", "failed", "not_checked"


@pytest.mark.parametrize("capabilities,qualified,checks,families,source", [
    (NOMINAL_CAPABILITIES, None, None, (F, F, N, N), "capability_record"),
    ({**NOMINAL_CAPABILITIES, "hover": True}, None, None, (P, F, N, N), "capability_record"),
    (EVERY_CAPABILITY, None, None, (P, P, N, N), "capability_record"),
    (EVERY_CAPABILITY, None, {"region_static": "qualified"}, (P, P, P, N), "capability_record"),
    (EVERY_CAPABILITY, None, {"region_static": "qualified", "region_dynamic": "qualified"}, (P,) * 4,
     "capability_record"),
    (EVERY_CAPABILITY, None, {"region_static": "failed", "region_dynamic": "qualified"}, (P, P, F, F),
     "capability_record"),
    ({**EVERY_CAPABILITY, "viewpoint": False}, None, {"region_static": "qualified"}, (P, P, F, F),
     "capability_record"),
    (None, True, None, (N,) * 4, "legacy_qualification"),        # older models verified Total inspection only
    (None, False, None, (N,) * 4, "legacy_qualification"),
    (None, None, None, (N,) * 4, "missing"),
])
def test_capability_records_give_each_command_family_its_status(tmp_path, capabilities, qualified, checks, families,
                                                                source):
    support = maneuver_support(model(tmp_path / "model", capabilities=capabilities, qualified=qualified, checks=checks))
    names = ("hover", "abort_return", "region_launch", "region_switch")
    assert support["source"] == source and support["families"] == dict(zip(names, families))
    assert support["unsupported_commands"] == ["close_up"]                   # whatever the records say
    assert set(support["capabilities"]) == {"nominal", "hover", "abort_return", "viewpoint", "region_static",
                                            "region_dynamic"}
    assert set(support["capabilities"].values()) <= {P, F, N}
    assert (support["reason"] is None) == (source != "missing")


def test_capability_states_keep_failed_and_unchecked_apart(tmp_path):
    support = maneuver_support(model(tmp_path / "model", checks={"region_static": "failed"}))
    assert support["capabilities"] == {"nominal": P, "hover": F, "abort_return": F, "viewpoint": N,
                                       "region_static": F, "region_dynamic": N}
    assert support["reason"] is None
    legacy = maneuver_support(model(tmp_path / "legacy", capabilities=None, qualified=True))
    assert legacy["capabilities"]["nominal"] == P
    assert {value for name, value in legacy["capabilities"].items() if name != "nominal"} == {N}
    assert not hasattr(p5_validate_flight, "REGION_DYNAMIC_CHECK_ENV")      # no check-only command switch remains


def test_unreadable_records_show_a_reason_and_changes_are_read_again(tmp_path):
    saved = model(tmp_path / "model", capabilities=EVERY_CAPABILITY)
    assert maneuver_support(saved)["families"]["hover"] == P
    (saved / "training_report.json").write_text("{not json", encoding="utf-8")
    broken = maneuver_support(saved)
    assert broken["source"] == "missing" and "could not be read" in broken["reason"]
    assert broken["families"]["hover"] == N and broken["unsupported_commands"] == ["close_up"]
    atomic_json(saved / "training_report.json", {"capabilities": EVERY_CAPABILITY})
    assert maneuver_support(saved)["families"] == {"hover": P, "abort_return": P, "region_launch": N,
                                                   "region_switch": N}
    # A model check recorded after publication changes model_info.json, which keys the cache as well.
    atomic_json(saved / "model_info.json", {"validations": {"region_static": {"process": {"status": "qualified"}}}})
    stat = (saved / "model_info.json").stat()
    os.utime(saved / "model_info.json", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
    assert maneuver_support(saved)["families"]["region_launch"] == P
    assert training_summary(saved)["maneuver_support"] == maneuver_support(saved)


def test_only_bc_flights_show_a_verification_status(tmp_path):
    saved = model(tmp_path / "model")
    assert flight_maneuver_support({"controller": "scripted", "checkpoint": ""}) is None
    assert flight_maneuver_support({"controller": "ppo", "checkpoint": str(saved / "policy.pt")}) is None
    assert flight_maneuver_support({"controller": "bc", "checkpoint": str(saved / "policy.pt")})["source"] == \
        "capability_record"
    assert flight_maneuver_support({"controller": "bc", "checkpoint": str(saved)})["families"]["hover"] == F


def test_model_checks_present_recorded_receipts_with_bounded_rows(tmp_path):
    saved = model(tmp_path / "model", capabilities=EVERY_CAPABILITY, checks={"region_static": "qualified"})
    checks = model_checks(saved)
    assert set(checks) == {"region_static"}
    check = checks["region_static"]
    assert (check["status"], check["backend"]) == ("qualified", "process")
    assert check["receipt"]["purpose"] == "region_static" and len(check["receipt"]["cases"]) == 64
    assert training_summary(saved)["model_checks"] == checks
    assert model_checks(model(tmp_path / "plain")) == {}


def flying(manager, item, phase=MissionPhase.INSPECT):
    """Record the worker's own flight state for the flight's first child, as a running worker would."""
    core = InspectionEnvironment(FreeFlyerConfig())
    core.reset(seed=5)
    core._phase[:] = phase
    core.step_count[:] = 10
    latest = {**core.flight_state(), "control_mode": "automatic", "close_up_active": False,
              "propellant_reserve_active": False}
    latest.pop("available_commands")
    folder = manager.backend.output_folder(manager._run_directory(item["id"]), item["children"][0])
    atomic_json(folder / "status.json", {"state": "running", "latest": latest})
    return folder


def test_an_unverified_bc_flight_keeps_its_maneuvers_and_only_close_up_is_refused(manager, tmp_path, monkeypatch):
    item = LearningTasks(manager).playback(model(tmp_path / "model"))      # Hover and Abort / Return failed
    folder = flying(manager, item)
    status = manager.get(item["id"])["children"][0]["status"]
    assert {"hover", "abort"} <= set(status["available_flight_commands"])
    assert "close_up" not in status["available_flight_commands"]
    assert status["maneuver_support"]["families"] == {"hover": F, "abort_return": F, "region_launch": N,
                                                      "region_switch": N}
    manager.control(item["id"], "hover")
    assert read_json(folder / "control.json")["flight_request"]["command"] == "hover"
    with pytest.raises(ValueError, match="not available for this flight: a timed close-up is never part of BC"):
        manager.control(item["id"], "close_up")
    monkeypatch.setattr(cli_runtime, "FlightTasks", lambda root, layout="cli": manager)
    out = ["--run-id", item["id"], "--output", str(tmp_path / "out")]
    assert cli_runtime.execute_cli(["--command", "abort", *out]) == 0
    assert read_json(folder / "control.json")["flight_request"]["command"] == "abort"
    with pytest.raises(ValueError, match="not available for this flight: a timed close-up"):
        cli_runtime.execute_cli(["--command", "close_up", *out])
    flying(manager, item, MissionPhase.HOVER)
    assert "continue_inspection" in manager.get(item["id"])["children"][0]["status"]["available_flight_commands"]
    manager.control(item["id"], "pause")                                   # lifecycle commands stay available


def test_a_verified_bc_flight_shows_its_status_and_keeps_the_same_commands(manager, tmp_path):
    item = LearningTasks(manager).playback(model(tmp_path / "model", capabilities=EVERY_CAPABILITY))
    flying(manager, item)
    status = manager.get(item["id"])["children"][0]["status"]
    assert {"hover", "abort"} <= set(status["available_flight_commands"])
    assert status["maneuver_support"]["families"]["hover"] == P
    manager.control(item["id"], "hover")
    with pytest.raises(ValueError, match="not available for this flight: a timed close-up is never part of BC"):
        manager.control(item["id"], "close_up")


def test_unreadable_model_records_show_a_reason_without_failing_the_run_list(manager, tmp_path, monkeypatch):
    item = LearningTasks(manager).playback(model(tmp_path / "model"))
    flying(manager, item)
    original = p5_validate_flight.read_json

    def denied(path, default=None):
        if str(tmp_path / "model") in str(path):
            raise PermissionError(13, "Permission denied", str(path))
        return original(path, default)

    monkeypatch.setattr(p5_validate_flight, "read_json", denied)     # the module that reads the capability records
    learning_results._maneuver_support.cache_clear()
    status = manager.get(item["id"])["children"][0]["status"]
    assert "could not be read" in status["maneuver_support"]["reason"]
    assert {"hover", "abort"} <= set(status["available_flight_commands"])
    assert manager.list()[0]["id"] == item["id"]
