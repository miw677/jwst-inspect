"""PPO viewpoint chooser: Scripted equivalence, the truth firewall, exact resume and the flight bundle."""
from dataclasses import asdict
import json
from pathlib import Path

import pytest
import torch

from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase
from autonomous.environment.inspection_environment import InspectionEnvironment
from autonomous.environment.nbv_planner import select_next_view
from autonomous.nbv_chooser.estimated_state import EstimatedStateConfig
from autonomous.nbv_chooser.features import FEATURE_VERSION, CandidateGeometry
from autonomous.nbv_chooser.planner import BUNDLE_SCHEMA, LearnedNBVPlanner, install_chooser, load_bundle
from autonomous.nbv_chooser.policy import ChooserPolicy
from autonomous.nbv_chooser.ppo import ChooserRun, TrainingConfig, rollout
from autonomous.nbv_chooser.surrogate import SurveySurrogate


def _geometry():
    return CandidateGeometry.from_mission(FreeFlyerConfig())


def _bundle(tmp_path, track="oracle", name="chooser.pt"):
    torch.manual_seed(3)
    policy = ChooserPolicy()
    bundle = {"schema": BUNDLE_SCHEMA, "feature_version": FEATURE_VERSION, "policy_config": policy.config,
              "model": policy.state_dict(), "track": track, "start": "random", "seed": 0,
              "estimated_state": asdict(EstimatedStateConfig()) if track == "estimated" else None,
              "iteration": 0, "transitions": 0, "demo_transitions": 0, "training_checkpoint": "test",
              "training_checkpoint_sha256": "0" * 64, "validation": None}
    path = tmp_path / name
    torch.save(bundle, path)
    return path


def test_scripted_choice_matches_the_runtime_planner():
    """The chooser's Scripted rule (cloning label and comparison arm) is select_next_view exactly."""
    geometry, gen = _geometry(), torch.Generator().manual_seed(0)
    direction = torch.nn.functional.normalize(torch.randn(64, 3, generator=gen), dim=1)
    covered = torch.rand(64, 256, generator=gen) < 0.6
    covered[0] = True                                           # the all-spent fallback
    expected, _ = select_next_view(current_direction=direction, covered=covered,
                                   candidate_directions=geometry.candidates, surface_normals=geometry.normals,
                                   half_angle_deg=40.0, travel_weight=0.05)
    assert torch.equal(geometry.greedy_choice(direction, covered), expected)


def test_surrogate_policy_only_picks_eligible_goals():
    geometry = _geometry()
    torch.manual_seed(1)
    decisions, episodes = rollout(SurveySurrogate(geometry, 4, seed=5), "policy", policy=ChooserPolicy(),
                                  generator=torch.Generator().manual_seed(2))
    assert decisions["mask"].gather(1, decisions["action"][:, None]).all()
    assert torch.all(episodes["final_coverage"] > 0)


def _task(track, tmp_path):
    task = InspectionEnvironment(FreeFlyerConfig(continuous_inspection=False), num_envs=1, device="cpu")
    planner, meta = install_chooser(task, _bundle(tmp_path, track), 0.5, decision_log=tmp_path / "log.jsonl")
    task.reset(seed=50)
    return task, planner, meta


def test_flight_planner_replaces_only_the_goal_choice(tmp_path):
    task, planner, meta = _task("oracle", tmp_path)
    assert isinstance(task.planner, LearnedNBVPlanner)
    assert meta["view_planner"] == "ppo_viewpoint_chooser" and meta["policy_consumes_images"] is False
    assert int(planner.goal_index[0]) >= 0                      # the reset-time choice came from the policy
    record = json.loads((tmp_path / "log.jsonl").read_text().splitlines()[0])
    assert record["seed"] == 50 and record["step"] == 0 and record["time_left_s"] > 0
    # Inherited triggers: an arrived goal is re-chosen, a mid-route goal with patches left is kept.
    radial = planner.goal_direction.clone()
    covered = torch.zeros(1, 256, dtype=torch.bool)
    phase = torch.tensor([int(MissionPhase.INSPECT)])
    planner.update_locked_goal(radial, covered, phase)
    assert bool(planner.goal_reached_event[0])


def test_estimated_track_never_reads_the_truth_coverage_map(tmp_path):
    """Truth firewall: with the estimate fixed, the choice ignores the supplied truth map entirely."""
    task, planner, _ = _task("estimated", tmp_path)
    env_ids = torch.tensor([0])
    radial = torch.tensor([[1.0, 0.0, 0.0]])
    choices = []
    for density in (0.0, 0.5, 1.0):
        planner.estimator.estimate[:] = torch.tensor([[20.0, 5.0, 3.0]])
        planner.belief[:] = False
        planner._needs_start[:] = False
        planner._inside_update = True                           # use the estimate as given
        truth = torch.rand(1, 256) < density
        planner.select_and_lock_goal(env_ids, planner.estimator.direction()[env_ids], truth)
        choices.append(int(planner.goal_index[0]))
    planner._inside_update = False
    assert len(set(choices)) == 1


def test_scenario_sampling_is_unchanged_by_the_chooser(tmp_path):
    """The chooser draws no global random numbers, so reset directions match the Scripted flight."""
    reference = InspectionEnvironment(FreeFlyerConfig(), num_envs=1, device="cpu")
    torch.manual_seed(50)
    expected = reference.reset(seed=50).position_m
    task = InspectionEnvironment(FreeFlyerConfig(), num_envs=1, device="cpu")
    install_chooser(task, _bundle(tmp_path, "estimated"), 0.5)
    torch.manual_seed(50)
    assert torch.equal(task.reset(seed=50).position_m, expected)


def test_bundle_feature_version_is_enforced(tmp_path):
    path = _bundle(tmp_path)
    bundle = torch.load(path, weights_only=False)
    bundle["feature_version"] = "other"
    torch.save(bundle, path)
    with pytest.raises(ValueError, match="features"):
        load_bundle(path)


def _tiny(seed=4):
    return TrainingConfig(seed=seed, iterations=4, num_envs=6, bc_episodes=6, bc_epochs=1, validation_interval=2,
                          validation_episodes=4, save_interval=2, minibatch=64, threads=1)


def test_killed_run_resumes_exactly(tmp_path):
    """A run stopped after a checkpoint and resumed matches the uninterrupted run update for update."""
    straight = ChooserRun(tmp_path / "a", _tiny())
    assert straight.train() == "completed"
    first = ChooserRun(tmp_path / "b", _tiny())
    first.train(stop_after=2)
    resumed = ChooserRun(tmp_path / "b")
    assert resumed.train() == "completed"
    rows = [[json.loads(x) for x in (tmp_path / r / "progress.jsonl").read_text().splitlines()] for r in "ab"]
    strip = lambda row: {k: v for k, v in row.items() if k != "wall_s"}
    assert [strip(r) for r in rows[0]] == [strip(r) for r in rows[1]]
    a, b = straight.policy.state_dict(), resumed.policy.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert json.loads((tmp_path / "b" / "events.jsonl").read_text())["event"] == "resumed"


def test_a_root_refuses_a_changed_configuration(tmp_path):
    ChooserRun(tmp_path / "r", _tiny())
    with pytest.raises(ValueError, match="different configuration"):
        ChooserRun(tmp_path / "r", _tiny(seed=5))


def test_evidence_on_a_frozen_run(tmp_path):
    """Curves, the safety pairing, the ledger and the clean-interpreter export check on a frozen tiny run."""
    import csv

    from autonomous.nbv_chooser import evidence
    from autonomous.nbv_chooser.freeze import freeze_run

    root = tmp_path / "root"
    assert ChooserRun(root, _tiny()).train() == "completed"
    freeze = tmp_path / "freeze"
    freeze_run(root, freeze)
    out = freeze / "evidence"
    out.mkdir()
    assert evidence.learning_curves(freeze, out) and list(out.glob("curves_*.png"))
    assert evidence.safety_interventions(freeze, tmp_path / "ref", out) == {}  # no gate flown yet
    columns = list(evidence.INTERVENTIONS + evidence.VIOLATIONS) + ["abort_injected"]
    for folder, recoveries in ((freeze / "gate" / "set" / "flights" / "jwst-054", 2), (tmp_path / "ref" / "jwst-054", 1)):
        folder.mkdir(parents=True)
        with open(folder / "episodes.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerow({**{c: 0 for c in columns}, "recovery_count": recoveries, "abort_count": 1,
                             "abort_injected": "True"})
    totals = evidence.safety_interventions(freeze, tmp_path / "ref", out)["set/jwst"]
    assert (totals["flights"], totals["paired"]) == (1, 1)
    assert (totals["chooser_recovery_count"], totals["scripted_recovery_count"]) == (2, 1)
    record = evidence.ledger(freeze, out)
    assert record["runs"][0]["ppo_decisions"] == record["totals"]["ppo_decisions"] > 0
    check = evidence.export_check(freeze, out, Path(evidence.__file__).resolve().parents[2])
    assert check["passed"] == check["bundles"] == 1, check
    assert check["results"][0]["summary_matches_recorded"]
