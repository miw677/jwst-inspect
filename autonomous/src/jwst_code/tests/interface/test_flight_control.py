"""Durable operator commands, lifecycle arbitration and assistance evidence without native Isaac."""
import csv
import json
import time

import pytest

from autonomous.evaluation.metrics import recompute_episode_metrics
from autonomous.evaluation.artifact_io import atomic_json
from interface.flight_control import FlightControl
from tests.helpers import recorder, row


@pytest.fixture
def control(tmp_path):
    worker = FlightControl(tmp_path)
    worker.publish_operator({"enabled": True, "state": "running", "active": True, "session": "test",
                             "episode_id": 1, "max_speed_mps": .6, "max_turn_degps": 8}, force=True)
    try:
        yield worker
    finally:
        worker.close()


def test_multiple_writers_do_not_overwrite_requests_or_lifecycle(control, tmp_path):
    first = FlightControl.request(tmp_path, "manual_speed", speed_mps=.2)
    second = FlightControl.request(tmp_path, "lighting", lamp_brightness=2)
    FlightControl.request(tmp_path, "manual_input", move=[1, 0, 0], duration_s=.7)
    FlightControl.request(tmp_path, "stop")
    requests, held = control.operator_requests()
    assert [r["id"] for r in requests] == [first, second]
    assert held["session"] == "test" and held["episode_id"] == 1
    assert held["expires_at"] - held["at"] == pytest.approx(.7)
    assert control.command() == "stop"
    control._operator_poll = 0
    assert control.operator_requests()[0] == []
    with pytest.raises(ValueError, match="active"):
        FlightControl.request(tmp_path, "manual_input", move=[1, 0, 0])


@pytest.mark.parametrize("command,parameters", [
    ("manual_speed", {"speed_mps": .7}), ("lighting", {"fill_brightness": float("nan")}),
    ("manual_input", {"move": [2, 0, 0]}), ("manual_input", {"duration_s": 5}),
    ("manual", {"pose": [1, 2, 3]}),
])
def test_invalid_input_rejected_before_write(control, tmp_path, command, parameters):
    with pytest.raises(ValueError):
        FlightControl.request(tmp_path, command, **parameters)
    assert not (tmp_path / "manual_input.json").exists()
    assert not (tmp_path / "operator_requests").exists()


def test_photo_is_one_shot_and_does_not_take_over_or_change_lifecycle(control, tmp_path):
    control.publish_capture(force=True, state="running", available=True, episode_id=1)
    first = FlightControl.request(tmp_path, "take_photo")
    with pytest.raises(ValueError, match="already queued"):
        FlightControl.request(tmp_path, "take_photo")
    request = control.consume_photo_request(1)
    assert request["id"] == first and control.capture_status["busy"]
    assert control.command() == "resume"
    assert control.operator_requests()[0] == []
    control.finish_photo(record={"capture_id": "20261002_153045_27", "captured_at": "2026-10-02T15:30:45-04:00",
                                 "episode_id": 1, "control_step": 20, "sim_time_s": 2,
                                 "realtime_rgb": "a.png", "pathtraced_rgb": "b.png"})
    assert control.capture_status["last_photo"]["control_step"] == 20
    assert control.consume_photo_request(1) is None
    FlightControl.request(tmp_path, "take_photo")
    assert control.consume_photo_request(2) is None
    assert "episode" in control.capture_status["error"].lower() or "changed" in control.capture_status["error"]
    FlightControl.request(tmp_path, "pause")
    with pytest.raises(ValueError, match="running"):
        FlightControl.request(tmp_path, "take_photo")


def test_closed_or_stale_worker_refuses_operator_requests(control, tmp_path):
    control.close()
    with pytest.raises(ValueError, match="active"):
        FlightControl.request(tmp_path, "manual")
    state = {**control.operator_status, "state": "running", "published_at": time.time() - 20}
    atomic_json(tmp_path / "operator_status.json", state)
    with pytest.raises(ValueError, match="active"):
        FlightControl.request(tmp_path, "manual")


def test_pause_discards_queued_takeover_and_preserves_results(control, tmp_path):
    from contextlib import contextmanager
    records = recorder(tmp_path)
    records.begin_episode()
    records.append(row(1))
    FlightControl.request(tmp_path, "manual")
    FlightControl.request(tmp_path, "pause")

    @contextmanager
    def display():
        yield lambda: FlightControl.request(tmp_path, "resume")

    control.pause_context = display
    try:
        assert control.checkpoint(records)
        assert control.motion_reset
        control._operator_poll = 0
        assert control.operator_requests()[0] == []
        events = [json.loads(line) for line in (tmp_path / "operator_events.jsonl").read_text().splitlines()]
        assert len(events) == 1 and not events[0]["accepted"]
        assert records.rows == 1
    finally:
        records.end_episode(partial=True)
        records.finish(state="stopped")


def test_assisted_episode_stays_marked_after_automatic_resume(control, tmp_path):
    records = recorder(tmp_path)
    try:
        records.begin_episode()
        records.append(row(1, control_mode="automatic", manual_assisted=False))
        records.append(row(2, control_mode="manual", manual_assisted=True))
        records.append(row(3, control_mode="automatic", manual_assisted=False))
        records.end_episode()
        records.finish()
        gate = json.loads((tmp_path / "gate.json").read_text())
        assert gate["applicable"] is False and gate["gate_green"] is None
        rebuilt = recompute_episode_metrics(tmp_path / "telemetry.csv")[0]
        assert rebuilt["manual_assisted"] and rebuilt["manual_steps"] == 1
        assert rebuilt["task_success"] is None
        with (tmp_path / "telemetry.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows[-1]["manual_assisted"] == "True"
        assert rows[-1]["task_success"] == ""
    finally:
        if not records.closed:
            records.finish(state="failed")
