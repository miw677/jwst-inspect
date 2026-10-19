"""Small deterministic BC data and assessment builders; none represents native flight evidence."""
import json
import math

import numpy as np
import torch

from autonomous.behavior_cloning.bc_model import FeatureEncoder
from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter
from autonomous.behavior_cloning.flight_evaluation import aggregate_assessments
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, ScriptedControllerConfig
from autonomous.evaluation.artifact_io import atomic_json
from tests.helpers import row


def policy_inputs(position=35.0, phase=MissionPhase.INSPECT):
    """Build one explicit true-state/controller-context frame for deterministic CPU tests."""
    obs = torch.zeros((1, 18), dtype=torch.float32)
    obs[:, 0], obs[:, 6] = position / 50, 1.0
    return {"observation": obs, "navigation_goal": torch.tensor([[0., 1., 0.]]),
            "pointing_direction": torch.tensor([[-1., 0., 0.]]), "inspection_enabled": torch.tensor([True]),
            "flight_phase": torch.tensor([int(phase)]), "orbit_normal": torch.tensor([[0., 0., 1.]]),
            "hover_position_m": torch.tensor([[25., 0., 0.]])}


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
    quaternion = _quaternion_product(tilt, base)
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


def _quaternion_product(a, b):
    ax, ay, az, aw = a.unbind(1)
    bx, by, bz, bw = b.unbind(1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz), dim=1)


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


def legacy_dataset(source, target, *, schema="jwst-bc-demonstrations-v2", history_steps=2):
    """Rewrite a current dataset in the earlier 44-value causal-window layout (policy inputs + 6 command columns)."""
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    target.mkdir()
    for key in ("input_schema", "input_size"):
        manifest.pop(key)
    manifest.update(schema=schema, feature_schema="jwst-bc-state-history-v1", frame_size=44,
                    history_steps=history_steps, history_action_source="command_sent_to_actuator")
    if schema == "jwst-bc-demonstrations-v1":
        manifest.pop("admission_policy")
    import hashlib
    for entry in manifest["episodes"]:
        with np.load(source / entry["file"]) as shard:
            frames = np.concatenate((shard["inputs"], np.zeros((len(shard["inputs"]), 6), np.float32)), axis=1)
            padded = np.pad(frames, ((history_steps - 1, 0), (0, 0)))
            windows = np.lib.stride_tricks.sliding_window_view(padded, history_steps, axis=0)
            features = windows.transpose(0, 2, 1).reshape(len(frames), history_steps * 44).astype(np.float32)
            np.savez_compressed(target / entry["file"], features=features, actions=shard["actions"],
                                phases=shard["phases"], steps=shard["steps"])
        entry["sha256"] = hashlib.sha256((target / entry["file"]).read_bytes()).hexdigest()
    atomic_json(target / "manifest.json", manifest, nonfinite="error", sort_keys=True)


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
                 "feasible": qualified,
                 "timings": {"coverage_seconds": 500 * scale, "hover_seconds": 50 * scale,
                             "abort_return_seconds": 200 * scale},
                 "task_completion": {"seconds": 900 * scale, "translation_impulse_ns": 400 * impulse_scale,
                                     "attitude_impulse_nms": 2 * impulse_scale},
                 "peak_limit_fractions": {"speed": .7, "angular_rate": .3},
                 "summary": {"standoff_mae_m": .1, "p95_pointing_error_deg": .5,
                             "translation_effort_ns": 1.0, "attitude_effort_nms": .1,
                             "unique_coverage_fraction": 1.0}}
                for scenario in scenarios]
    return {**aggregate_assessments(episodes), "episodes": episodes}
