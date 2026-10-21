"""A BC model receives each command family only when its capability records passed; one owner for every entry."""
import os

import pytest

from autonomous.behavior_cloning.p5_validate_flight import REGION_DYNAMIC_CHECK_ENV
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.evaluation.artifact_io import atomic_json, read_json
from interface import cli_runtime, learning_results
from interface.learning_results import (
    bc_region_commands_enabled, flight_maneuver_support, maneuver_support, model_checks, training_summary,
)
from interface.learning_tasks import LearningTasks
from interface.run_config import defaults
from tests.autonomous.behavior_cloning.fixtures import EVERY_CAPABILITY, NOMINAL_CAPABILITIES, saved_bc_model

REGION_COMMANDS = {"inspection_task", "region_history"}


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
def fresh_cache(monkeypatch):
    monkeypatch.delenv(REGION_DYNAMIC_CHECK_ENV, raising=False)
    learning_results._maneuver_support.cache_clear()
    yield
    learning_results._maneuver_support.cache_clear()


@pytest.mark.parametrize("capabilities,qualified,checks,families,source", [
    (NOMINAL_CAPABILITIES, None, None, (False, False, False, False), "capability_record"),
    ({**NOMINAL_CAPABILITIES, "hover": True}, None, None, (True, False, False, False), "capability_record"),
    (EVERY_CAPABILITY, None, None, (True, True, False, False), "capability_record"),
    (EVERY_CAPABILITY, None, {"region_static": "qualified"}, (True, True, True, False), "capability_record"),
    (EVERY_CAPABILITY, None, {"region_static": "qualified", "region_dynamic": "qualified"}, (True,) * 4,
     "capability_record"),
    (EVERY_CAPABILITY, None, {"region_static": "failed", "region_dynamic": "qualified"}, (True, True, False, False),
     "capability_record"),
    ({**EVERY_CAPABILITY, "viewpoint": False}, None, {"region_static": "qualified"}, (True, True, False, False),
     "capability_record"),
    (None, True, None, (False,) * 4, "legacy_qualification"),        # older models fly Total inspection only
    (None, False, None, (False,) * 4, "legacy_qualification"),
    (None, None, None, (False,) * 4, "missing"),
])
def test_capability_records_open_each_command_family(tmp_path, capabilities, qualified, checks, families, source):
    support = maneuver_support(model(tmp_path / "model", capabilities=capabilities, qualified=qualified, checks=checks))
    names = ("hover", "abort_return", "region_launch", "region_switch")
    assert support["source"] == source and support["families"] == dict(zip(names, families))
    expected = {"close_up"}                                                  # never part of BC training
    for name, commands in (("hover", {"hover"}), ("abort_return", {"abort", "return_to_inspect"}),
                           ("region_switch", REGION_COMMANDS)):
        if not support["families"][name]:
            expected |= commands
    assert support["unsupported_commands"] == sorted(expected)
    assert "continue_inspection" not in support["unsupported_commands"]
    assert set(support["capabilities"]) == {"nominal", "hover", "abort_return", "viewpoint", "region_static",
                                            "region_dynamic"}
    assert set(support["capabilities"].values()) <= {"passed", "failed", "not_checked"}
    assert (support["reason"] is None) == all(families)


def test_capability_states_keep_failed_and_unchecked_apart(tmp_path):
    support = maneuver_support(model(tmp_path / "model", checks={"region_static": "failed"}))
    assert support["capabilities"] == {"nominal": "passed", "hover": "failed", "abort_return": "failed",
                                       "viewpoint": "not_checked", "region_static": "failed",
                                       "region_dynamic": "not_checked"}
    assert "unavailable for this BC model" in support["reason"]
    assert "failed: Hover" in support["reason"] and "Viewpoint goals" in support["reason"].split("not checked:")[1]
    legacy = maneuver_support(model(tmp_path / "legacy", capabilities=None, qualified=True))
    assert legacy["capabilities"]["nominal"] == "passed"
    assert {value for name, value in legacy["capabilities"].items() if name != "nominal"} == {"not_checked"}


def test_unreadable_records_deny_with_a_reason_and_changes_are_read_again(tmp_path):
    saved = model(tmp_path / "model", capabilities=EVERY_CAPABILITY)
    assert maneuver_support(saved)["families"]["hover"] is True
    (saved / "training_report.json").write_text("{not json", encoding="utf-8")
    broken = maneuver_support(saved)
    assert broken["source"] == "missing" and "could not be read" in broken["reason"]
    assert broken["families"]["hover"] is False
    atomic_json(saved / "training_report.json", {"capabilities": EVERY_CAPABILITY})
    assert maneuver_support(saved)["families"] == {"hover": True, "abort_return": True, "region_launch": False,
                                                   "region_switch": False}
    # A model check recorded after publication changes model_info.json, which keys the cache as well.
    atomic_json(saved / "model_info.json", {"validations": {"region_static": {"process": {"status": "qualified"}}}})
    stat = (saved / "model_info.json").stat()
    os.utime(saved / "model_info.json", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
    assert maneuver_support(saved)["families"]["region_launch"] is True
    assert training_summary(saved)["maneuver_support"] == maneuver_support(saved)


def test_check_mode_opens_component_commands_only_for_the_named_model(tmp_path, monkeypatch):
    launch = model(tmp_path / "launch", capabilities=EVERY_CAPABILITY, checks={"region_static": "qualified"})
    other = model(tmp_path / "other", capabilities=EVERY_CAPABILITY, checks={"region_static": "qualified"})
    unchecked = model(tmp_path / "unchecked", capabilities=EVERY_CAPABILITY)
    assert REGION_COMMANDS <= set(maneuver_support(launch)["unsupported_commands"])
    monkeypatch.setenv(REGION_DYNAMIC_CHECK_ENV, str(launch))
    checked = maneuver_support(launch)
    assert checked["families"]["region_switch"] is True and checked["unsupported_commands"] == ["close_up"]
    assert checked["capabilities"]["region_dynamic"] == "not_checked"        # the check grants nothing it records
    assert REGION_COMMANDS <= set(maneuver_support(other)["unsupported_commands"])
    monkeypatch.setenv(REGION_DYNAMIC_CHECK_ENV, str(unchecked))
    assert maneuver_support(unchecked)["families"]["region_switch"] is False  # launch checks come first


def test_only_bc_flights_are_gated_and_region_commands_follow_the_launch_checks(tmp_path):
    saved = model(tmp_path / "model")
    assert flight_maneuver_support({"controller": "scripted", "checkpoint": ""}) is None
    assert flight_maneuver_support({"controller": "ppo", "checkpoint": str(saved / "policy.pt")}) is None
    assert flight_maneuver_support({"controller": "bc", "checkpoint": str(saved / "policy.pt")})["source"] == \
        "capability_record"
    assert flight_maneuver_support({"controller": "bc", "checkpoint": str(saved)})["families"]["hover"] is False
    capable = model(tmp_path / "capable", capabilities=EVERY_CAPABILITY, checks={"region_static": "qualified"})
    assert bc_region_commands_enabled(str(capable / "policy.pt")) is True
    assert bc_region_commands_enabled(str(saved / "policy.pt")) is False
    assert bc_region_commands_enabled("") is False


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


def test_nominal_bc_flight_hides_and_rejects_maneuvers_for_the_dashboard_and_the_cli(manager, tmp_path, monkeypatch):
    item = LearningTasks(manager).playback(model(tmp_path / "model"))
    folder = flying(manager, item)
    status = manager.get(item["id"])["children"][0]["status"]
    assert not {"hover", "abort", "close_up"} & set(status["available_flight_commands"])
    assert "unavailable for this BC model" in status["maneuver_support"]["reason"]
    for command in ("hover", "abort", "close_up"):
        with pytest.raises(ValueError, match="not available for this flight"):
            manager.control(item["id"], command)
    assert "flight_request" not in read_json(folder / "control.json", {})
    monkeypatch.setattr(cli_runtime, "FlightTasks", lambda root, layout="cli": manager)
    with pytest.raises(ValueError, match="not available for this flight"):
        cli_runtime.execute_cli(["--command", "abort", "--run-id", item["id"], "--output", str(tmp_path / "out")])
    flying(manager, item, MissionPhase.HOVER)          # Continue only returns to INSPECT, so it is never gated
    assert "continue_inspection" in manager.get(item["id"])["children"][0]["status"]["available_flight_commands"]
    manager.control(item["id"], "pause")                                   # lifecycle commands stay available


def test_maneuver_capable_bc_flight_keeps_its_commands(manager, tmp_path):
    item = LearningTasks(manager).playback(model(tmp_path / "model", capabilities=EVERY_CAPABILITY))
    flying(manager, item)
    status = manager.get(item["id"])["children"][0]["status"]
    assert {"hover", "abort"} <= set(status["available_flight_commands"])
    assert status["maneuver_support"]["families"]["hover"] is True
    manager.control(item["id"], "hover")
    with pytest.raises(ValueError, match="not available for this flight: a timed close-up is never part of BC"):
        manager.control(item["id"], "close_up")


def test_unreadable_model_records_deny_maneuvers_without_failing_the_run_list(manager, tmp_path, monkeypatch):
    from autonomous.behavior_cloning import p5_validate_flight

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
    assert manager.list()[0]["id"] == item["id"]
