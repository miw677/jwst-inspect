"""Small deterministic BC data, assessment and saved-artifact builders; none represents native flight evidence."""
import math

import numpy as np
import torch

from autonomous.behavior_cloning.bc_model import FeatureEncoder
from autonomous.behavior_cloning.expert_relabel import quaternion_product
from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter
from autonomous.behavior_cloning.flight_evaluation import aggregate_assessments
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, ScriptedControllerConfig
from autonomous.evaluation.artifact_io import atomic_json
from tests.helpers import row

# Stage 5 capability records of a saved BC model. True passed; False failed; None was not checked because the
# family was never flown. False and None both deny the commands a capability opens.
NOMINAL_CAPABILITIES = {"nominal": True, "hover": False, "abort_return": False, "viewpoint": None}
EVERY_CAPABILITY = {"nominal": True, "hover": True, "abort_return": True, "viewpoint": True}


def policy_inputs(position=35.0, phase=MissionPhase.INSPECT, *, region_mode=None, target_attitude=None):
    """Build one explicit true-state/controller-context frame for deterministic CPU tests.

    Without region_mode or target_attitude the three viewpoint keys stay absent (a Total row); with either, all
    three are given: region_mode, target_attitude_valid (a target was given) and the target (identity otherwise).
    """
    obs = torch.zeros((1, 18), dtype=torch.float32)
    obs[:, 0], obs[:, 6] = position / 50, 1.0
    inputs = {"observation": obs, "navigation_goal": torch.tensor([[0., 1., 0.]]),
              "pointing_direction": torch.tensor([[-1., 0., 0.]]), "inspection_enabled": torch.tensor([True]),
              "flight_phase": torch.tensor([int(phase)]), "orbit_normal": torch.tensor([[0., 0., 1.]]),
              "hover_position_m": torch.tensor([[25., 0., 0.]])}
    if region_mode is not None or target_attitude is not None:
        inputs.update(region_mode=torch.tensor([bool(region_mode)]),
                      target_attitude_valid=torch.tensor([target_attitude is not None]),
                      target_attitude=torch.tensor([target_attitude if target_attitude is not None
                                                    else (0., 0., 0., 1.)], dtype=torch.float32))
    return inputs


def tensor_body_mission():
    """A JWST-like anisotropic mission (published Inspector body and scene radii) without Group 1 imports."""
    return FreeFlyerConfig(mass_kg=162.098477, inertia_kgm2=70.69, max_thrust_n=5.95, max_torque_nm=7.15,
                           inertia_tensor_body_kgm2=((70.69, 0.0, 0.0), (0.0, 47.78, 0.0), (0.0, 0.0, 28.39)),
                           camera_up_axis_body="z", keepout_m=19.69, standoff_m=27.40, max_range_m=41.09,
                           velocity_limit_mps=0.67, angular_velocity_limit_radps=0.166)


def cruise_teacher_config():
    """Teacher gains in the ranges stage 1 searches, with the sightline feedforward on."""
    return ScriptedControllerConfig(approach_speed_mps=0.5, orbit_speed_mps=0.5, abort_speed_mps=0.5,
                                    radial_gain_per_s=0.37, velocity_gain_per_s=0.55, attitude_gain_per_s2=1.25,
                                    angular_velocity_gain_per_s=1.9, pointing_rate_feedforward=1.0)


def cruise_states(mission, policy, count, *, seed=0, tilt_deg=0.25, position_jitter_m=0.03,
                  velocity_jitter_mps=0.005):
    """Random unsaturated inspection states near the standoff orbit: stored inputs dict and teacher commands."""
    generator = torch.Generator().manual_seed(seed)
    radial = torch.randn(count, 3, generator=generator)
    radial = radial / radial.norm(dim=1, keepdim=True)
    position = radial * (mission.standoff_m + (torch.rand(count, 1, generator=generator) * 2 - 1) * position_jitter_m)
    forward = -radial
    cross = torch.linalg.cross(torch.tensor([[-1.0, 0.0, 0.0]]).expand(count, -1), forward, dim=1)
    base = torch.cat((cross, 1 + (-forward[:, 0:1])), dim=1)
    base = base / base.norm(dim=1, keepdim=True)
    axis = torch.randn(count, 3, generator=generator)
    axis = axis / axis.norm(dim=1, keepdim=True)
    angle = torch.rand(count, 1, generator=generator) * math.radians(tilt_deg)
    tilt = torch.cat((axis * torch.sin(angle / 2), torch.cos(angle / 2)), dim=1)
    quaternion = quaternion_product(tilt, base)
    quaternion = quaternion * torch.where(quaternion[:, 3:4] < 0, -1.0, 1.0)
    goal = torch.randn(count, 3, generator=generator)
    goal = goal / goal.norm(dim=1, keepdim=True)
    velocity = (policy.orbit_speed_mps * FeatureEncoder._inspection_tangent(radial, goal)
                + torch.randn(count, 3, generator=generator) * velocity_jitter_mps)
    angular = torch.randn(count, 3, generator=generator) * 0.01 * mission.angular_velocity_limit_radps
    observation = torch.zeros(count, 18)
    observation[:, 0:3] = position / mission.max_range_m
    observation[:, 3:7] = quaternion
    observation[:, 7:10] = velocity / mission.velocity_limit_mps
    observation[:, 10:13] = angular / mission.angular_velocity_limit_radps
    observation[:, 13] = (position.norm(dim=1) - mission.standoff_m) / mission.standoff_m
    observation[:, 16] = position.norm(dim=1) / mission.max_range_m
    inputs = {"observation": observation, "navigation_goal": goal, "pointing_direction": forward,
              "inspection_enabled": torch.ones(count, dtype=torch.bool),
              "flight_phase": torch.full((count,), int(MissionPhase.INSPECT)),
              "orbit_normal": torch.tensor([[0.0, 0.0, 1.0]]).expand(count, -1),
              "hover_position_m": torch.zeros(count, 3)}
    teacher = ScriptedFlightController(mission, policy)
    teacher.reset()
    return inputs, teacher.act(**inputs)


def angle_deg(a, b):
    """Angle between row vectors via atan2: acos loses the near-zero angles the roll probes must leave at zero."""
    return torch.rad2deg(torch.atan2(torch.linalg.cross(a, b, dim=1).norm(dim=1), (a * b).sum(dim=1)))


def linear_fit(frame, actions):
    """Least-squares affine fit of actions on frame columns in float64: (coefficients, design matrix).

    The design matrix is the frame with a bias column appended, so ``design @ coefficients`` is the fitted command.
    """
    design = torch.cat((frame.double(), torch.ones((len(frame), 1), dtype=torch.float64)), dim=1)
    return torch.linalg.pinv(design, rtol=1e-10) @ actions.double(), design


def fixture_dataset(directory, *, episodes=6):
    """Write synthetic qualified shards for numerical IO/training checks, without claiming flight evidence."""
    mission = FreeFlyerConfig()
    parameters = ScriptedControllerConfig()
    writer = DemonstrationWriter(directory, mission, parameters, provenance={"test_fixture": True})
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


def cruise_dataset(directory, *, episodes=8, rows=60):
    """Qualified shards of unsaturated cruise states labelled by the cruise teacher, so expert relabelling keeps
    copies; no simulated trajectory is claimed."""
    mission, policy = tensor_body_mission(), cruise_teacher_config()
    writer = DemonstrationWriter(directory, mission, policy, provenance={"test_fixture": True})
    for episode in range(1, episodes + 1):
        inputs, actions = cruise_states(mission, policy, rows, seed=episode)
        writer.begin_episode(episode, 100 + episode)
        writer.append_encoded_block(inputs=writer.encoder.pack(inputs).numpy(), actions=actions.numpy(),
                                    phases=inputs["flight_phase"].numpy(), steps=np.arange(rows))
        writer.end_episode(completed=True, assessment={"feasible": True, "fixture_only": True})
    writer.close(status="completed")
    return mission


def good_row(step, **changes):
    """Build a synthetic safe assessment row and allow each test to declare its changed condition."""
    values = dict(unique_coverage_fraction=1.0, coverage_fraction=1.0, coverage_target=.95,
                  camera_pointing_error_deg=.5, standoff_error_m=.1, speed_mps=.05)
    values.update(changes)
    return row(step, **values)


def measured_times(scenarios, *, scale=1.0, reward=0.0, qualified=True, impulse_scale=None):
    """Explicit timing and impulse receipt fixture; impulses follow the time scale unless given separately.

    No simulated or physical flight is claimed.
    """
    impulse_scale = scale if impulse_scale is None else impulse_scale
    episodes = [{"scenario": scenario["name"], "seed": scenario["seed"], "objective": reward,
                 "constraints": {"safety": 0.0 if qualified else 1.0, "complete": -1.0, "coverage": -.05},
                 "feasible": qualified, "coverage_required": scenario.get("coverage_required", True),
                 "timings": {"coverage_seconds": 500 * scale, "hover_seconds": 50 * scale,
                             "abort_return_seconds": 200 * scale,
                             "viewpoint_seconds": 300 * scale if scenario["name"].startswith("viewpoint") else None},
                 "task_completion": {"seconds": 900 * scale, "translation_impulse_ns": 400 * impulse_scale,
                                     "attitude_impulse_nms": 2 * impulse_scale},
                 "peak_limit_fractions": {"speed": .7, "angular_rate": .3},
                 "summary": {"standoff_mae_m": .1, "p95_pointing_error_deg": .5,
                             "translation_effort_ns": 1.0, "attitude_effort_nms": .1,
                             "unique_coverage_fraction": 1.0}}
                for scenario in scenarios]
    return {**aggregate_assessments(episodes), "episodes": episodes}


def full_budget_cases(scenarios):
    """Teacher-search cases without their end-on-completion mark: search cases run only in GPU batches, while the
    process runner flies ordinary full-budget cases."""
    return [{key: value for key, value in case.items() if key != "end_on_completion"} for case in scenarios]


def exported_teacher(directory, settings, parameters=None, *, run_config=None, limits=None):
    """An exported Stage 1 teacher's result files, without running Stage 1; no flight is claimed.

    The run config and acceptance limits default to the settings' own ``base_config`` and ``limits``.
    Returns the directory.
    """
    for name, value in {"settings.json": settings, "result.json": {"teacher_exported": True},
                        "teacher_run_config.json": settings["base_config"] if run_config is None else run_config,
                        "teacher_experiment.json": {"parameters": parameters or {}},
                        "acceptance_limits.json": settings["limits"] if limits is None else limits}.items():
        atomic_json(directory / name, value)
    return directory


def saved_bc_model(directory, capabilities=EVERY_CAPABILITY, checks=(), *, report=None):
    """The records of a saved BC model that decide which commands it may receive; its weights are a placeholder.

    ``capabilities`` become the training report's Stage 5 records (None writes none, as for an older model) and
    ``report`` adds other training-report fields. ``checks`` lists the region checks the model passed, or maps
    each check to its receipt status or full process receipt. Returns the directory.
    """
    atomic_json(directory / "training_report.json",
                {**(report or {}), **({} if capabilities is None else {"capabilities": dict(capabilities)})})
    receipts = checks if isinstance(checks, dict) else dict.fromkeys(checks, "qualified")
    if receipts:
        atomic_json(directory / "model_info.json", {"validations": {
            name: {"process": receipt if isinstance(receipt, dict) else {"status": receipt}}
            for name, receipt in receipts.items()}})
    (directory / "policy.pt").write_bytes(b"placeholder: no test loads these weights")
    return directory
