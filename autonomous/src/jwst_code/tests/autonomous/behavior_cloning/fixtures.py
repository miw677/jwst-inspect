"""Small deterministic BC data and assessment builders; none represents native flight evidence."""
import torch

from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter
from autonomous.behavior_cloning.flight_evaluation import aggregate_assessments
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, ScriptedControllerConfig
from tests.helpers import row


def policy_inputs(position=35.0, phase=MissionPhase.INSPECT):
    """Build one explicit true-state/controller-context frame for deterministic CPU tests."""
    obs = torch.zeros((1, 18), dtype=torch.float32)
    obs[:, 0], obs[:, 6] = position / 50, 1.0
    return {"observation": obs, "navigation_goal": torch.tensor([[0., 1., 0.]]),
            "pointing_direction": torch.tensor([[-1., 0., 0.]]), "inspection_enabled": torch.tensor([True]),
            "flight_phase": torch.tensor([int(phase)]), "orbit_normal": torch.tensor([[0., 0., 1.]]),
            "hover_position_m": torch.tensor([[25., 0., 0.]])}


def fixture_dataset(directory, *, episodes=6, history_steps=2):
    """Write synthetic qualified shards for numerical IO/training checks, without claiming flight evidence."""
    mission = FreeFlyerConfig()
    parameters = ScriptedControllerConfig()
    writer = DemonstrationWriter(directory, mission, parameters, history_steps=history_steps,
                                 provenance={"test_fixture": True})
    teacher = ScriptedFlightController(mission, parameters)
    for episode in range(1, episodes + 1):
        writer.begin_episode(episode, 100 + episode)
        teacher.reset()
        for step in range(12):
            inputs = policy_inputs(25.0 + episode * .1 + step * .01)
            action = teacher.act(**inputs)
            writer.before_action(episode, 100 + episode, step, inputs, action)
            writer.after_step(step + 1)
        # Deliberate fixture qualification exercises IO/training; no simulated trajectory is claimed.
        writer.end_episode(completed=True, assessment={"feasible": True, "fixture_only": True})
    writer.close(status="completed")
    return mission


def good_row(step, **changes):
    """Build a synthetic safe assessment row and allow each test to declare its changed condition."""
    values = dict(unique_coverage_fraction=1.0, coverage_fraction=1.0, coverage_target=.95,
                  camera_pointing_error_deg=.5, standoff_error_m=.1, speed_mps=.05)
    values.update(changes)
    return row(step, **values)


def measured_times(scenarios, *, scale=1.0, reward=0.0, qualified=True):
    """Explicit timing receipt fixture; no simulated or physical flight is claimed."""
    episodes = [{"scenario": scenario["name"], "seed": scenario["seed"], "objective": reward,
                 "constraints": {"safety": 0.0 if qualified else 1.0, "complete": -1.0, "coverage": -.05},
                 "feasible": qualified,
                 "timings": {"coverage_seconds": 500 * scale, "hover_seconds": 50 * scale,
                             "abort_return_seconds": 200 * scale},
                 "summary": {"standoff_mae_m": .1, "p95_pointing_error_deg": .5,
                             "translation_effort_ns": 1.0, "attitude_effort_nms": .1,
                             "unique_coverage_fraction": 1.0}}
                for scenario in scenarios]
    return {**aggregate_assessments(episodes), "episodes": episodes}
