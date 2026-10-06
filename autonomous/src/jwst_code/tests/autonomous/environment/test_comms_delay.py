"""Tests for D.3 comms delay in autonomous/environment/inspection_environment.py and its launcher settings."""

from autonomous.environment.definitions import FreeFlyerConfig
from autonomous.environment.definitions import MissionPhase
from autonomous.environment.definitions import TargetRelativeState
from autonomous.environment.inspection_environment import InspectionEnvironment
from dataclasses import asdict
from dataclasses import replace
from launchers.run_autonomous import build_parser
from tests.helpers import recorder
import json
import pytest
import torch


def state(x=35.0, count=1):
    return TargetRelativeState(torch.tensor([[x, 0.0, 0.0]]).repeat(count, 1),
                               torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(count, 1),
                               torch.zeros(count, 3), torch.zeros(count, 3))


def environment(**delays):
    env = InspectionEnvironment(replace(FreeFlyerConfig(), episode_length_steps=500, **delays))
    env.reset(seed=1)
    return env


def fresh(x):
    """The undelayed observation for a body at x metres: same builder, zero delay."""
    return environment().build_policy_observation(state(x))


def test_delays_default_to_zero_validate_and_reach_the_manifest(tmp_path):
    cfg = FreeFlyerConfig()
    assert cfg.observation_delay_steps == cfg.command_delay_steps == 0
    for name, bad in (("observation_delay_steps", -1), ("command_delay_steps", 1.5)):
        with pytest.raises(ValueError, match=name):
            replace(cfg, **{name: bad})
    saved = recorder(tmp_path, replace(FreeFlyerConfig(standoff_m=15, keepout_m=10),
                                       observation_delay_steps=4, command_delay_steps=7))
    saved.finish(state="stopped")
    mission = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["mission"]
    assert mission["observation_delay_steps"] == 4 and mission["command_delay_steps"] == 7
    assert {"observation_delay_steps", "command_delay_steps"} <= set(asdict(cfg))


def test_zero_observation_delay_keeps_the_existing_behaviour():
    env = environment()
    for x in (35.0, 34.0):
        torch.testing.assert_close(env.build_policy_observation(state(x)), fresh(x))
    assert env._observation_buffer is None


@pytest.mark.parametrize("delay", [1, 3])
def test_policy_acts_on_an_observation_exactly_delay_steps_stale(delay):
    env = environment(observation_delay_steps=delay)
    positions = [35.0 - 0.5 * k for k in range(9)]
    seen = [env.build_policy_observation(state(positions[0]))]  # observation after reset
    for k in range(1, len(positions)):
        env.step(state(positions[k]), torch.tensor([k]), step_id=k)
        observed = env.build_policy_observation(state(positions[k]))
        # The engine may ask twice in one step; history must not advance twice.
        torch.testing.assert_close(env.build_policy_observation(state(positions[k])), observed)
        seen.append(observed)
    for k, observed in enumerate(seen):
        torch.testing.assert_close(observed, fresh(positions[max(0, k - delay)]))


def test_reset_refills_history_instead_of_leaking_the_previous_episode():
    env = environment(observation_delay_steps=2)
    env.build_policy_observation(state(35.0))
    for k in range(1, 4):
        env.step(state(30.0), torch.tensor([k]), step_id=k)
        env.build_policy_observation(state(30.0))
    env.reset(seed=2)
    torch.testing.assert_close(env.build_policy_observation(state(38.0)), fresh(38.0))
    env.step(state(37.0), torch.tensor([1]), step_id=4)
    torch.testing.assert_close(env.build_policy_observation(state(37.0)), fresh(38.0))


def _boundary(env, supplied):
    return env.get_controller_inputs(env.build_policy_observation(supplied), supplied)


def _inspecting_step(env, supplied, step_id):
    """Evaluate one step, then hold the task in INSPECT so only command delivery can change the phase.

    The task's own standoff logic would otherwise move INSPECT to HOLD on this synthetic state.
    """
    env.step(supplied, torch.tensor([step_id]), step_id=step_id)
    env._phase[:] = MissionPhase.INSPECT


@pytest.mark.parametrize("delay", [0, 2, 5])
def test_ground_command_takes_effect_exactly_delay_steps_later(delay):
    env = environment(command_delay_steps=delay)
    supplied = state(25.0)
    _inspecting_step(env, supplied, 1)
    sent_after = env._last_evaluated_step_id
    result = env.request_flight_command("hover", supplied)
    assert result["accepted"] and result.get("queued", False) == (delay > 0)
    boundaries_until_hover = None
    for offset in range(0, delay + 2):
        if offset:
            _inspecting_step(env, supplied, sent_after + offset)
        _boundary(env, supplied)
        if int(env._phase[0]) == MissionPhase.HOVER:
            boundaries_until_hover = offset
            break
    assert boundaries_until_hover == delay
    if delay:
        assert env.delivered_commands[-1]["accepted"] and env.delivered_commands[-1]["command"] == "hover"


def test_command_that_no_longer_applies_on_arrival_is_dropped_with_a_reason():
    env = environment(command_delay_steps=2)
    supplied = state(25.0)
    _inspecting_step(env, supplied, 1)
    assert env.request_flight_command("hover", supplied)["queued"]
    env._phase[:] = MissionPhase.OUTER_ORBIT  # inspector left INSPECT before the uplink arrived
    for step_id in (2, 3):
        env.step(supplied, torch.tensor([step_id]), step_id=step_id)
        _boundary(env, supplied)
    delivered = env.delivered_commands[-1]
    assert not delivered["accepted"] and delivered["reason"] and int(env._phase[0]) != MissionPhase.HOVER


def test_overdue_command_is_still_delivered_when_a_caller_skips_the_boundary_call():
    env = environment(command_delay_steps=1)
    supplied = state(25.0)
    _inspecting_step(env, supplied, 1)
    env.request_flight_command("hover", supplied)
    _inspecting_step(env, supplied, 2)  # due after this step, but no get_controller_inputs call follows
    assert not env.delivered_commands
    env.step(supplied, torch.tensor([3]), step_id=3)  # fallback delivers before evaluating step 3
    assert env.delivered_commands[-1]["accepted"] and env.delivered_commands[-1]["delivered_step_id"] == 2


def test_full_reset_drops_queued_commands():
    env = environment(command_delay_steps=3)
    env._phase[:] = MissionPhase.INSPECT
    env.request_flight_command("hover", state(25.0))
    env.reset(seed=3)
    assert env._command_queue == []


def test_launcher_exposes_both_delays():
    args = build_parser().parse_args(["--observation-delay-steps", "3", "--command-delay-steps", "20"])
    assert (args.observation_delay_steps, args.command_delay_steps) == (3, 20)
    defaults = build_parser().parse_args([])
    assert defaults.observation_delay_steps == defaults.command_delay_steps == 0
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--command-delay-steps", "-1"])


def test_documented_delay_flags_match_the_launcher():
    from pathlib import Path
    import re

    text = (Path(__file__).resolve().parents[3] / "HOW_TO_USE.md").read_text(encoding="utf-8")
    paragraph = text[text.index("**Comms delay (D.3).**"):]
    paragraph = paragraph[:paragraph.index("\n\n")]
    documented = set(re.findall(r"(--[a-z][a-z-]+)", paragraph))
    assert documented == {"--observation-delay-steps", "--command-delay-steps"}
    options = build_parser()._option_string_actions
    assert documented <= set(options)
