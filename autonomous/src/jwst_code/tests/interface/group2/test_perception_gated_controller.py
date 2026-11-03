"""Tests corresponding to interface/group2/perception_gated_controller.py: the wrapper around the unchanged Scripted law."""

from types import SimpleNamespace
import json

import pytest

from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from interface.group2 import perception_gate_rule as rule
from interface.group2.perception_gated_controller import PerceptionGatedController

torch = pytest.importorskip("torch")


def _inputs(inspecting: bool) -> dict:
    """The ten controller inputs of the core environment at a standoff state, with the INSPECT flag as given."""
    cfg = FreeFlyerConfig()
    env = InspectionEnvironment(cfg)
    env.reset()
    supplied = TargetRelativeState(torch.tensor([[cfg.standoff_m + 0.3, 0.4, 0.2]]), torch.tensor([[0., 0., 0., 1.]]),
                                   torch.tensor([[0.01, -0.02, 0.0]]), torch.zeros(1, 3))
    inputs = env.get_controller_inputs(env.build_policy_observation(supplied), supplied)
    inputs["inspection_enabled"] = torch.tensor([inspecting])
    return inputs


def _gate(decision):
    """The decision in force and the step context, the two calls the wrapper makes of the gate."""
    current = None if decision is None else {"decision": decision, "evidence_step": 50, "image_sha256": "a" * 64}
    return SimpleNamespace(current=lambda: current, step_context=lambda: (1, 57))


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("decision", [rule.DWELL, rule.PROCEED, None])
def test_shadow_returns_the_inner_action_bit_for_bit(tmp_path, decision):
    inner = ScriptedFlightController()
    inputs = _inputs(True)
    wrapper = PerceptionGatedController(inner, _gate(decision), tmp_path / "policy_inputs.jsonl", enforce=False)
    action = wrapper.act(**inputs)
    assert torch.equal(action, ScriptedFlightController().act(**inputs))
    wrapper.close()
    row = _rows(tmp_path / "policy_inputs.jsonl")[0]
    assert row["override"] == [False] and row["inspection_enabled_out"] == [True] and row["enforce"] is False


def test_enforced_dwell_clears_only_inspecting_rows_and_leaves_the_caller_dict(tmp_path):
    inspecting, approaching = _inputs(True), _inputs(False)
    flag_before = inspecting["inspection_enabled"].clone()
    keys_before = sorted(inspecting)
    wrapper = PerceptionGatedController(ScriptedFlightController(), _gate(rule.DWELL), tmp_path / "p.jsonl", enforce=True)
    gated = wrapper.act(**inspecting)
    braking = ScriptedFlightController().act(**{**inspecting, "inspection_enabled": torch.tensor([False])})
    assert torch.equal(gated, braking)
    assert not torch.equal(gated, ScriptedFlightController().act(**inspecting))
    assert torch.equal(inspecting["inspection_enabled"], flag_before) and sorted(inspecting) == keys_before
    assert torch.equal(wrapper.act(**approaching), ScriptedFlightController().act(**approaching))
    for decision in (rule.PROCEED, rule.PROCEED_FORCED, None):
        unchanged = PerceptionGatedController(ScriptedFlightController(), _gate(decision), tmp_path / f"{decision}.jsonl",
                                              enforce=True)
        assert torch.equal(unchanged.act(**inspecting), ScriptedFlightController().act(**inspecting))
        unchanged.close()
    wrapper.close()
    first, second = _rows(tmp_path / "p.jsonl")
    assert first["override"] == [True] and first["inspection_enabled_in"] == [True]
    assert first["inspection_enabled_out"] == [False] and first["decision"] == rule.DWELL
    assert second["override"] == [False] and second["inspection_enabled_out"] == [False]
    assert first["episode_id"] == 1 and first["step"] == 57 and first["evidence_step"] == 50
    assert first["input_keys"] == sorted(inspecting) and set(first["provenance"].values()) == {"oracle"}
    assert first["action"] == gated.tolist()


def test_a_dwell_decided_outside_inspect_holds_until_the_next_capture_and_overrides_inspect_rows(tmp_path):
    # the decision in force carries no phase: a dwell decided at a hold capture changes nothing while the environment
    # does not inspect, then clears the flag of every INSPECT row before the next capture
    held = {"decision": rule.DWELL, "evidence_step": 350, "image_sha256": "b" * 64}
    steps = iter([(1, 351), (1, 356), (1, 357), (1, 399)])
    gate = SimpleNamespace(current=lambda: held, step_context=lambda: next(steps))
    wrapper = PerceptionGatedController(ScriptedFlightController(), gate, tmp_path / "p.jsonl", enforce=True)
    rows_in = [_inputs(False), _inputs(False), _inputs(True), _inputs(True)]
    actions = [wrapper.act(**inputs) for inputs in rows_in]
    wrapper.close()
    for inputs, action in zip(rows_in[:2], actions[:2]):
        assert torch.equal(action, ScriptedFlightController().act(**inputs))
    for inputs, action in zip(rows_in[2:], actions[2:]):
        assert torch.equal(action, ScriptedFlightController().act(**{**inputs, "inspection_enabled": torch.tensor([False])}))
    rows = _rows(tmp_path / "p.jsonl")
    assert [row["override"] for row in rows] == [[False], [False], [True], [True]]
    assert {row["evidence_step"] for row in rows} == {350} and [row["step"] for row in rows] == [351, 356, 357, 399]

def test_reset_policy_cfg_and_device_forward_to_the_inner_law(tmp_path):
    inner = ScriptedFlightController()
    wrapper = PerceptionGatedController(inner, _gate(None), tmp_path / "p.jsonl", enforce=True)
    assert wrapper.policy_cfg is inner.policy_cfg and hasattr(wrapper, "policy_cfg")
    wrapper.act(**_inputs(True))
    assert inner._camera_up is not None
    wrapper.reset()
    assert inner._camera_up is None
    inner.device = "cpu"
    assert wrapper.device == "cpu"
    assert getattr(wrapper, "last_inference", None) is None
    wrapper.close()
