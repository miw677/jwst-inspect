"""Batched BC inputs, recovery events and writer publication agree with scalar contracts on CPU fixtures."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autonomous.behavior_cloning.batch_hooks import BatchLearningHooks, BatchRecoveryPerturbation
from autonomous.behavior_cloning.bc_model import INPUT_SIZE
from autonomous.behavior_cloning.p2_collect_demonstrations import RecoveryPerturbation
from autonomous.behavior_cloning.p2_dataset import DemonstrationWriter, merge_demonstration_batches
from autonomous.controllers.guided_scripted_controller import GuidedScriptedFlightController
from autonomous.controllers.scripted_controller import ScriptedFlightController
from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase, ScriptedControllerConfig
from tests.autonomous.behavior_cloning.fixtures import policy_inputs, fixture_dataset


def test_batched_recovery_matches_scalar_rng_actions_and_interrupted_bursts():
    mission = FreeFlyerConfig()
    scenarios = [{"seed": seed, "recovery_perturbation": {"enabled": index != 2, "seed": seed}}
                 for index, seed in enumerate((31, 32, 33))]
    scalar = [RecoveryPerturbation(mission, case) for case in scenarios]
    batch = BatchRecoveryPerturbation([mission] * 3, scenarios, "cpu")
    labels = torch.tensor([[1., -.8, .6, .4, -.2, .1]]).expand(3, -1).clone()
    active = torch.ones(3, dtype=torch.bool)
    for step in range(1700):
        # Leave inspection in the middle of the first seed's burst, then return. Summaries must not fill it to 20.
        phases = [MissionPhase.HOVER if 530 <= step < 570 else MissionPhase.INSPECT,
                  MissionPhase.ABORT if 1100 <= step < 1130 else MissionPhase.INSPECT, MissionPhase.INSPECT]
        separate = [policy_inputs(25., phase) for phase in phases]
        inputs = {key: torch.cat([row[key] for row in separate]) for key in separate[0]}
        expected = torch.cat([recovery.apply(1, case["seed"], step, row, labels[index:index+1])
                              for index, (recovery, case, row) in enumerate(zip(scalar, scenarios, separate))])
        actual = batch.apply(inputs, labels, active, torch.full((3,), step))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        batch.after_step()
        for recovery in scalar:
            recovery.after_step()
    for index, recovery in enumerate(scalar):
        assert batch.summary(index) == recovery.summary()


def test_recovery_never_pushes_rows_dwelling_at_a_viewpoint_goal():
    """Scalar and batch bursts skip region rows within the arrival radius of their goal; other rows are unchanged."""
    mission = FreeFlyerConfig()
    scenarios = [{"seed": seed, "recovery_perturbation": {"enabled": True, "seed": seed}} for seed in (41, 42, 43)]
    scalar = [RecoveryPerturbation(mission, case) for case in scenarios]
    batch = BatchRecoveryPerturbation([mission] * 3, scenarios, "cpu")
    labels = torch.tensor([[1., -.8, .6, .4, -.2, .1]]).expand(3, -1).clone()
    active = torch.ones(3, dtype=torch.bool)
    pushed = {0: 0, 1: 0}
    for step in range(2000):
        dwelling = 500 <= step < 1500
        # Row 0 dwells at its goal (the goal direction is its own position) during the window; row 1 flies to a
        # goal elsewhere on the shell; row 2 is a Total row.
        separate = [policy_inputs(25., region_mode=True), policy_inputs(25., region_mode=True),
                    policy_inputs(25., region_mode=False)]
        if dwelling:
            separate[0]["navigation_goal"] = torch.tensor([[1., 0., 0.]])
        inputs = {key: torch.cat([row[key] for row in separate]) for key in separate[0]}
        expected = torch.cat([recovery.apply(1, case["seed"], step, row, labels[index:index+1])
                              for index, (recovery, case, row) in enumerate(zip(scalar, scenarios, separate))])
        actual = batch.apply(inputs, labels, active, torch.full((3,), step))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if dwelling:
            for row in pushed:
                pushed[row] += int(not torch.equal(actual[row], labels[row]))
        batch.after_step()
        for recovery in scalar:
            recovery.after_step()
    assert pushed[0] == 0 and pushed[1] > 0
    for index, recovery in enumerate(scalar):
        assert batch.summary(index) == recovery.summary()


@pytest.mark.parametrize("dagger", [False, True])
def test_batch_encoded_blocks_match_scalar_causal_samples_and_exclude_failed_step(tmp_path, dagger):
    mission, policy = FreeFlyerConfig(), ScriptedControllerConfig()
    scenarios = [{"seed": seed} for seed in (11, 12)]
    scalar, hooks = [], []
    for index, case in enumerate(scenarios):
        expected = DemonstrationWriter(tmp_path / f"scalar_{index}", mission, policy)
        actual = DemonstrationWriter(tmp_path / f"batch_{index}", mission, policy)
        expected.begin_episode(1, case["seed"])
        actual.begin_episode(1, case["seed"])
        scalar.append(expected)
        hooks.append(SimpleNamespace(demonstrations=actual,
            dagger_teacher=ScriptedFlightController(mission, policy) if dagger else None,
            plan={"scenarios": [case]}))
    labels = [ScriptedFlightController(mission, policy) for _ in scenarios]
    batch = BatchLearningHooks(hooks, [mission] * 2, [policy] * 2, "cpu")
    # DAgger labels come from the guided teacher, which equals Scripted on these Total rows.
    assert (type(batch.teacher) is GuidedScriptedFlightController) == dagger
    for step in range(9):
        rows = [policy_inputs(25 + index + step * .01, list(MissionPhase)[step % len(MissionPhase)])
                for index in range(2)]
        inputs = {key: torch.cat([row[key] for row in rows]) for key in rows[0]}
        if dagger:   # DAgger labels are memoryless: the teacher is reset before every query
            for controller in labels:
                controller.reset()
        teacher = torch.cat([controller.act(**row) for controller, row in zip(labels, rows)])
        action = torch.full((2, 6), .17) if dagger else teacher
        active = torch.tensor([step < 5, True])
        polar_cap = torch.tensor([step % 2 == 0, step == 3])
        batch.before_action(inputs, action, active, torch.tensor([min(step, 5), step]), polar_cap=polar_cap)
        for index in active.nonzero().flatten().tolist():
            scalar[index].before_action(1, scenarios[index]["seed"], step, rows[index], teacher[index:index+1],
                                        polar_cap=polar_cap[index])
        if step == 8:  # Inject a physical failure after pre-action capture: this pair must never be committed.
            break
        batch.after_physics()
        for index in active.nonzero().flatten().tolist():
            scalar[index].after_step(step + 1)
        if step % 3 == 0:
            batch.flush()
    batch.flush()
    for index, expected in enumerate(scalar):
        for writer in (expected, hooks[index].demonstrations):
            writer.close(status="failed")
        with np.load(expected.directory / "episode_00001.npz") as reference, \
                np.load(hooks[index].demonstrations.directory / "episode_00001.npz") as actual:
            for name in ("inputs", "actions", "phases", "steps", "polar_cap"):
                np.testing.assert_allclose(actual[name], reference[name], rtol=0, atol=1e-7)
            assert actual["polar_cap"].any()
        assert len(np.load(expected.directory / "episode_00001.npz")["steps"]) == (5 if index == 0 else 8)


def test_dataset_merge_resume_validates_both_source_and_published_shards(tmp_path):
    sources = [tmp_path / "one", tmp_path / "two"]
    for source in sources:
        fixture_dataset(source, episodes=1)
    output = tmp_path / "merged"
    merge_demonstration_batches(sources, output)
    before = (output / "manifest.json").read_bytes()
    merge_demonstration_batches(sources, output, resume=True)
    assert (output / "manifest.json").read_bytes() == before
    with pytest.raises(FileExistsError):
        merge_demonstration_batches(sources, output)
    (output / "episode_00001.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash changed"):
        merge_demonstration_batches(sources, output, resume=True)


def test_encoded_writer_rejects_duplicate_step_and_owns_block(tmp_path):
    writer = DemonstrationWriter(tmp_path / "writer", FreeFlyerConfig(), ScriptedControllerConfig())
    writer.begin_episode(1, 5)
    block = {"inputs": np.zeros((2, INPUT_SIZE)), "actions": np.zeros((2, 6)),
             "phases": np.array([0, 1]), "steps": np.array([0, 1]), "polar_cap": np.array([True, False])}
    writer.append_encoded_block(**block)
    block["inputs"][:] = 99
    with pytest.raises(ValueError, match="step sequence"):
        writer.append_encoded_block(**block)
    writer.close(status="failed")
    with np.load(writer.directory / "episode_00001.npz") as data:
        assert not data["inputs"].any() and data["polar_cap"].tolist() == [True, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA numerical encoder check requires a local CUDA device")
def test_native_encoder_checks_remain_on_cuda_and_match_regular_contract(monkeypatch):
    from autonomous.behavior_cloning.bc_model import FeatureEncoder
    mission = FreeFlyerConfig()
    ordinary, native = FeatureEncoder(mission), FeatureEncoder(mission, validate_on_device=True)
    original = torch._assert_async
    checks = []

    def checked(condition, message):
        checks.append(condition.device.type)
        return original(condition, message)

    monkeypatch.setattr(torch, "_assert_async", checked)
    for step in range(3):
        inputs = {name: value.cuda() for name, value in policy_inputs(25 + step).items()}
        torch.testing.assert_close(native.encode(inputs), ordinary.encode(inputs), rtol=0, atol=0)
    torch.cuda.synchronize()
    assert checks == ["cuda"] * 3
