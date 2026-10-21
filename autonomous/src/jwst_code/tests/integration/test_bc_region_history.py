"""A BC flight records passive eight-region history without changing its inputs, actions or original records."""
from dataclasses import replace
from types import SimpleNamespace
import csv
import json

import torch

from autonomous.behavior_cloning.bc_model import BCNetwork
from autonomous.controllers.bc_controller import BCFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from autonomous.environment.flight_loop import run_inspection
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.segment_nbv_planner import REGION_SAMPLE_COLUMNS, SEGMENT_REGIONS
from autonomous.environment.surface_survey import SurveyGeometry
from autonomous.evaluation.recorder import EPISODE_CSV_GROUPS, TELEMETRY_CSV_GROUPS
from interface.flight_control import FlightControl
from tests.autonomous.controllers.test_bc_controller import checkpoint_payload
from tests.helpers import recorder
from tests.integration.test_u2_flight import CpuEngine


def facing_geometry():
    """Eight labelled families on the +x approach axis, seen by a camera looking along body -x (identity attitude)."""
    triangles = [[[0, i - 4, 0], [0, i - 3.5, 0], [0, i - 4, .5]] for i in range(8)]
    return SurveyGeometry.from_triangles(
        triangles, range(8), [True] * 8, camera_rotation=[[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        camera_offset_m=[0, 0, 0], tan_half_fov=[1, 1], focal_pixels=[5000, 5000], provenance={},
        samples_per_region=8, region_names=SEGMENT_REGIONS)


class HistoryEngine(CpuEngine):
    """The CPU double with the native bridge's BC choice: region geometry only for history, no regional commands."""

    def __init__(self, cfg):
        self.cfg, self.actions, self.inputs, self.observation_builds = cfg, [], [], 0
        geometry = facing_geometry() if cfg.region_history_enabled else None
        self.task = InspectionEnvironment(cfg, survey_geometry=geometry, regional_commands=False)


def original_columns(path, groups):
    """Every recorded column except the additive Component inspection group, as read from the CSV."""
    keep = [column for title, fields in groups if title != "Component inspection" for column in fields]
    with path.open(newline="") as stream:
        return [[row[column] for column in keep] for row in csv.DictReader(stream)]


def test_bc_history_adds_region_columns_and_leaves_the_flight_unchanged(tmp_path):
    torch.manual_seed(5)
    payload = checkpoint_payload(FreeFlyerConfig(), BCNetwork((16,)))
    flights = []
    for history in (False, True):
        # Start near the standoff with a short hold so both flights inspect within the episode.
        cfg = replace(FreeFlyerConfig(), episode_length_steps=60, sensor_noise_std=.001, approach_start_min_m=25.3,
                      approach_start_max_m=25.6, hold_min_steps=2, region_history_enabled=history)
        torch.manual_seed(41)
        root = tmp_path / ("history" if history else "baseline")
        records, control, engine = recorder(root, cfg), FlightControl(root), HistoryEngine(cfg)
        args = SimpleNamespace(episodes=2, seed=11, abort_every=0, abort_trigger_step=-1, backend="cpu_test")
        try:
            run_inspection(args, engine, BCFlightController(cfg, "fixture", checkpoint_payload=payload), records,
                           control=control)
        finally:
            control.close()
            if not records.closed:
                records.finish(state="failed")
        flights.append((engine, root))
        assert engine.task.segment_planner is None
    (baseline, base_root), (recorded, history_root) = flights
    for name, groups in (("telemetry.csv", TELEMETRY_CSV_GROUPS), ("episodes.csv", EPISODE_CSV_GROUPS)):
        assert original_columns(base_root / name, groups) == original_columns(history_root / name, groups)
    assert torch.equal(torch.cat(baseline.inputs), torch.cat(recorded.inputs))
    assert torch.equal(torch.cat(baseline.actions), torch.cat(recorded.actions))
    with (base_root / "telemetry.csv").open(newline="") as stream:
        assert all(row[column] == "" for row in csv.DictReader(stream) for column in REGION_SAMPLE_COLUMNS)
    with (history_root / "telemetry.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert all(row[column] != "" for row in rows for column in REGION_SAMPLE_COLUMNS)
    assert all(row["region_inspection_available"] == "True" and row["inspection_mode"] == "total_nbv" for row in rows)
    assert any(row["phase"] == "inspect" for row in rows), "the flights must inspect for history to measure anything"
    assert max(float(row["whole_sample_coverage"]) for row in rows) > 0


class RegionTaskEngine(HistoryEngine):
    """The CPU double for a BC flight given a live component task; it keeps the attitude inputs it delivered."""

    def __init__(self, cfg):
        self.cfg, self.actions, self.inputs, self.observation_builds = cfg, [], [], 0
        self.task = InspectionEnvironment(cfg, survey_geometry=facing_geometry(), regional_commands=True)
        self.attitude_inputs = []

    def get_controller_inputs(self, observation):
        inputs = super().get_controller_inputs(observation)
        self.attitude_inputs.append({key: inputs[key].clone() for key in (
            "region_mode", "target_attitude_valid", "target_attitude", "flight_phase")})
        return inputs


def test_bc_component_task_receives_regional_attitude_inputs_and_records_the_regional_gate(tmp_path):
    torch.manual_seed(5)
    cfg = replace(FreeFlyerConfig(), episode_length_steps=60, sensor_noise_std=.001, approach_start_min_m=25.3,
                  approach_start_max_m=25.6, hold_min_steps=2, region_history_enabled=True,
                  inspection_mode="segment_total_nbv", segment_regions=("mirror",))
    payload = checkpoint_payload(cfg, BCNetwork((16,)))
    torch.manual_seed(41)
    root = tmp_path / "region"
    records, control, engine = recorder(root, cfg), FlightControl(root), RegionTaskEngine(cfg)
    args = SimpleNamespace(episodes=1, seed=11, abort_every=0, abort_trigger_step=-1, backend="cpu_test")
    try:
        run_inspection(args, engine, BCFlightController(cfg, "fixture", checkpoint_payload=payload), records,
                       control=control)
    finally:
        control.close()
        if not records.closed:
            records.finish(state="failed")
    region = torch.cat([item["region_mode"] for item in engine.attitude_inputs])
    valid = torch.cat([item["target_attitude_valid"] for item in engine.attitude_inputs])
    phase = torch.cat([item["flight_phase"] for item in engine.attitude_inputs])
    target = torch.cat([item["target_attitude"] for item in engine.attitude_inputs])
    assert region.any() and valid.any(), "the flight must inspect under its component task"
    assert not (valid & ~region).any()
    assert not valid[(phase != MissionPhase.INSPECT) & (phase != MissionPhase.HOVER)].any()
    torch.testing.assert_close(target[valid].norm(dim=1), torch.ones(int(valid.sum())))
    torch.testing.assert_close(target[~valid], torch.tensor([[0., 0., 0., 1.]]).expand(int((~valid).sum()), -1))
    gate = json.loads((root / "gate.json").read_text(encoding="utf-8"))
    assert gate["sections"]["regional"]["applicable"] is True
    with (root / "telemetry.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert any(row["inspection_mode"] == "segment_total_nbv" for row in rows)
