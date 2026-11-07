"""Viewpoint policy in the flight stack (CPU, no Isaac): the planner flies the evaluation episode's own choices, only
arrivals advance it, other goal requests re-lock the current viewpoint, and the spec and the shell are checked."""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from autonomous.environment.definitions import FreeFlyerConfig, MissionPhase  # noqa: E402
from autonomous.environment.flight_math import fibonacci_sphere  # noqa: E402
from autonomous.environment.inspection_environment import InspectionEnvironment  # noqa: E402
from autonomous.environment.nbv_planner import select_next_view  # noqa: E402
from autonomous.environment.task_rules import visible_patch_mask  # noqa: E402
from autonomous.viewpoint_policy import learn  # noqa: E402
from autonomous.viewpoint_policy.atlas import CLASSES, FEATURE_SIZE, Atlas, mask_features  # noqa: E402
from autonomous.viewpoint_policy.env import (  # noqa: E402
    CANDIDATE_SIZE, GLOBAL_SIZE, EpisodeSettings, ViewpointEpisodes)
from autonomous.viewpoint_policy.flight import SPEC_SCHEMA, PolicyPlanner, install_policy, read_spec  # noqa: E402
from autonomous.viewpoint_policy.policy import PolicyEnsemble, SetPolicy  # noqa: E402

SETTINGS = EpisodeSettings(candidates=24, travel_budget_m=150.0, view_cost_m=3.0)


def atlas_file(tmp_path, standoff_m=FreeFlyerConfig().standoff_m, directions=60, seed=3):
    """Eight family sectors on the sphere; each pose's features show its visible share per family (pt noisier)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(fibonacci_sphere(directions))
    centres = np.asarray(fibonacci_sphere(len(CLASSES)))
    points, regions = [], []
    for r, centre in enumerate(centres):
        cloud = centre + 0.35 * rng.normal(size=(24, 3))
        points.append(cloud / np.linalg.norm(cloud, axis=1, keepdims=True))
        regions += [r] * 24
    points, regions = np.concatenate(points), np.asarray(regions)
    visible = (d @ points.T) > math.cos(math.radians(70))
    features = {}
    for variant, scale in (("raster", 0.0), ("pt", 0.2)):
        values = np.zeros((directions, FEATURE_SIZE), dtype=np.float32)
        for k in range(directions):
            share = np.bincount(regions[visible[k]], minlength=len(CLASSES)) / max(1, visible[k].sum())
            values[k, 0::3] = np.clip(share * 0.5 + scale * rng.normal(size=len(CLASSES)), 0, 1)
        features[variant] = values
    path = tmp_path / "atlas.npz"
    Atlas(d, standoff_m, visible, regions, {"m": features}, {"kind": "synthetic"}).save(path)
    return path


def policy_file(tmp_path):
    torch.manual_seed(7)
    policy = SetPolicy(32)
    path = tmp_path / "ppo.pt"
    torch.save(policy.checkpoint(settings=asdict(SETTINGS)), path)
    return path


def spec_file(tmp_path, atlas, policy, **changes):
    spec = {"schema": SPEC_SCHEMA, "atlas": str(atlas), "model": "m", "variant": "pt", "policy": str(policy),
            "episode_seed": learn.EVAL_SEEDS, "dwell_s": 0.3, **changes}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def flight(tmp_path, view_reader=None, **changes):
    atlas, policy = atlas_file(tmp_path), policy_file(tmp_path)
    task = InspectionEnvironment(FreeFlyerConfig(), num_envs=1, device="cpu")
    log = tmp_path / "decisions.jsonl"
    planner, meta = install_policy(task, spec_file(tmp_path, atlas, policy, **changes), decision_log=log,
                                   view_reader=view_reader)
    task.reset(seed=50)
    return task, planner, meta, log, atlas, policy


def inspect(planner, radial, steps):
    covered = torch.zeros(1, planner.surface_normals.shape[0], dtype=torch.bool)
    phase = torch.tensor([int(MissionPhase.INSPECT)])
    for _ in range(steps):
        planner.update_locked_goal(radial, covered, phase)


def records(log):
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_the_flight_flies_the_evaluation_episode_choices(tmp_path):
    """Arriving at every goal in turn visits the poses learn.evaluate's episode visits, with its coverage."""
    task, planner, meta, log, atlas, policy = flight(tmp_path)
    assert isinstance(task.planner, PolicyPlanner) and meta["policy_consumes_images"] is True
    assert meta["viewpoint_variant"] == "pt" and meta["viewpoint_episode_seed"] == learn.EVAL_SEEDS
    flown = [int(planner.goal_index[0])]
    for _ in range(100):
        inspect(planner, planner.goal_direction.clone(), planner.dwell_steps)
        if planner.finished:
            break
        assert int(planner.goal_index[0]) == flown[-1] or int(planner.goal_index[0]) not in flown
        flown.append(int(planner.goal_index[0]))
    assert planner.finished
    episodes = ViewpointEpisodes(Atlas.load(atlas), "m",
                                 EpisodeSettings(**{**asdict(SETTINGS), "variants": ("pt",)}), "cpu")
    reference = learn.evaluate(episodes, SetPolicy.from_checkpoint(torch.load(policy, weights_only=False)), 1)[0]
    assert flown == [int(p) for p in reference["poses"].split()]
    lines = records(log)                                      # the start's record carries the first choice
    assert [line["event"] for line in lines] == ["start"] + ["decision"] * (len(flown) - 2) + ["end"]
    assert [line["next_atlas_pose"] for line in lines[:-1]] == flown[1:]
    assert lines[-1]["coverage"] == pytest.approx(reference["coverage"], abs=1e-6)
    assert lines[-1]["views"] == reference["views"]
    goal = planner.goal_direction.clone()
    inspect(planner, goal, 3 * planner.dwell_steps)          # after the end the goal stays at the last viewpoint
    assert torch.equal(planner.goal_direction, goal) and len(records(log)) == len(lines)


def test_after_the_end_the_team_nbv_choice_takes_the_goals(tmp_path):
    """after_end "nbv": once the episode ends, the parent NBVPlanner chooses every goal (the direction with the most
    uncovered patches, net of travel), re-chooses on arrival and serves other goal requests; the end records it."""
    task, planner, meta, log, _, _ = flight(tmp_path, after_end="nbv")
    assert meta["viewpoint_after_end"] == "nbv"
    for _ in range(100):
        inspect(planner, planner.goal_direction.clone(), planner.dwell_steps)
        if planner.finished:
            break
    assert planner.finished
    lines = records(log)
    assert lines[-1]["event"] == "end" and lines[-1]["after_end"] == "nbv"
    cfg, normals = planner.cfg, planner.surface_normals
    phase = torch.tensor([int(MissionPhase.INSPECT)])

    def nbv_choice(radial, covered):
        return select_next_view(current_direction=radial, covered=covered,
                                candidate_directions=planner.candidate_directions, surface_normals=normals,
                                half_angle_deg=cfg.coverage_half_angle_deg, travel_weight=cfg.nbv_travel_weight)

    last = planner.goal_direction.clone()
    covered = visible_patch_mask(last, normals, cfg.coverage_half_angle_deg)    # what the last viewpoint saw
    planner.update_locked_goal(last, covered, phase)          # at the last viewpoint: the NBV choice replaces it
    index, direction = nbv_choice(last, covered)
    assert int(planner.goal_index[0]) == int(index[0]) and torch.allclose(planner.goal_direction, direction)
    assert bool(torch.any(visible_patch_mask(planner.goal_direction, normals, cfg.coverage_half_angle_deg) & ~covered))
    first = planner.goal_direction.clone()
    covered = covered | visible_patch_mask(first, normals, cfg.coverage_half_angle_deg)
    planner.update_locked_goal(first, covered, phase)         # arrived there: the next NBV goal
    index, direction = nbv_choice(first, covered)
    assert torch.allclose(planner.goal_direction, direction) and not torch.allclose(direction, first)
    away = -first
    planner.select_and_lock_goal(torch.tensor([0]), away, covered)   # e.g. after an abort's return: NBV again
    index, direction = nbv_choice(away, covered)
    assert int(planner.goal_index[0]) == int(index[0]) and torch.allclose(planner.goal_direction, direction)
    assert len(records(log)) == len(lines)                    # nothing more is logged after the end


def test_after_end_is_checked(tmp_path):
    atlas, policy = atlas_file(tmp_path), policy_file(tmp_path)
    assert read_spec(spec_file(tmp_path, atlas, policy))["after_end"] == "hold"
    with pytest.raises(ValueError, match="after_end"):
        read_spec(spec_file(tmp_path, atlas, policy, after_end="park"))


def test_only_arrivals_advance_and_other_requests_relock_the_viewpoint(tmp_path):
    task, planner, _, log, _, _ = flight(tmp_path)
    start = planner.goal_direction.clone()
    covered = torch.zeros(1, planner.surface_normals.shape[0], dtype=torch.bool)
    hold = torch.tensor([int(MissionPhase.HOLD)])
    for _ in range(3 * planner.dwell_steps):                  # not inspecting: no arrival
        planner.update_locked_goal(start, covered, hold)
    away = torch.tensor([[0.0, 0.0, 1.0]]) if abs(float(start[0, 2])) < 0.9 else torch.tensor([[1.0, 0.0, 0.0]])
    inspect(planner, away, 3 * planner.dwell_steps)           # inspecting far from the goal: no arrival
    inspect(planner, start, planner.dwell_steps - 1)          # at the goal, one step short of the dwell
    assert not log.exists() and torch.equal(planner.goal_direction, start)
    inspect(planner, start, 1)                                # the dwell completes: the episode starts
    assert [line["event"] for line in records(log)] == ["start"]
    chosen = planner.goal_direction.clone()
    assert not torch.equal(chosen, start)
    planner.select_and_lock_goal(torch.tensor([0]), away, covered)   # e.g. after an abort's return
    assert torch.equal(planner.goal_direction, chosen) and planner.decisions == 1


def test_the_flown_arc_counts_from_the_start_pose(tmp_path):
    task, planner, _, log, _, _ = flight(tmp_path)
    start = planner.goal_direction.clone()
    other = torch.tensor([[0.0, 1.0, 0.0]]) if abs(float(start[0, 1])) < 0.9 else torch.tensor([[1.0, 0.0, 0.0]])
    inspect(planner, other, 1)
    inspect(planner, start, planner.dwell_steps)              # the approach leg is not the episode's travel
    assert planner.flown_m == pytest.approx(0.0)
    target = planner.goal_direction.clone()
    inspect(planner, target, planner.dwell_steps)             # the move, then dwell steps at rest
    a, b = start[0].double(), target[0].double()
    arc = math.atan2(float(torch.linalg.cross(a, b).norm()), float(a @ b)) * planner.standoff_m
    assert planner.flown_m == pytest.approx(arc, rel=1e-9)
    assert records(log)[-1]["flown_arc_m"] == pytest.approx(arc, abs=1e-3)
    resting = planner.flown_m                                 # held at the viewpoint reached: no distance
    inspect(planner, target * (1 + 3e-7), 500)
    assert planner.flown_m - resting < 1e-6


def test_capture_mode_decides_on_the_flights_own_image(tmp_path):
    """image_source capture: arrival raises a request and waits; the captured image's features replace the
    candidate's, and the choice is the policy's on those features."""
    checkpoint = tmp_path / "segmenter.pt"
    checkpoint.write_bytes(b"stand-in: the reader below replaces the segmenter")
    mask = np.zeros((20, 40), dtype=np.uint8)                 # every family in a column band on the left half
    mask[:, :20] = 1 + (np.arange(20) % len(CLASSES))[None, :]
    frames = []

    def reader(frame):
        frames.append(frame["frame_id"])
        return mask, {"image": frame["pathtraced_rgb"], "frame_id": frame["frame_id"]}

    task, planner, meta, log, atlas, policy = flight(tmp_path, reader, image_source="capture",
                                                     checkpoint=str(checkpoint))
    assert meta["viewpoint_image_source"] == "capture" and "pathtraced_rgb" in meta["images"]
    start = planner.goal_direction.clone()
    planner.take_view({"frame_id": 0, "pathtraced_rgb": "early.png"})   # no request yet: ignored
    inspect(planner, start, planner.dwell_steps)
    assert planner.capture_requested and not log.exists() and torch.equal(planner.goal_direction, start)
    inspect(planner, start, 3 * planner.dwell_steps)          # waiting for the capture: nothing advances
    assert planner.capture_requested and not log.exists() and frames == []
    expected = ViewpointEpisodes(Atlas.load(atlas), "m", EpisodeSettings(**{**asdict(SETTINGS), "variants": ("pt",)}),
                                 "cpu")
    expected.reset([learn.EVAL_SEEDS])
    live = torch.as_tensor(mask_features(mask))
    expected.cand_features[0, 0] = live
    choice = int(SetPolicy.from_checkpoint(torch.load(policy, weights_only=False)).act(*expected.observe())[0])
    planner.take_view({"frame_id": 7, "pathtraced_rgb": "pt.png"})
    assert frames == [7] and not planner.capture_requested
    assert torch.equal(planner.episodes.cand_features[0, 0], live)
    line = records(log)[0]
    assert line["event"] == "start" and line["view"]["frame_id"] == 7 and line["view"]["image"] == "pt.png"
    assert line["view"]["features"] == pytest.approx(live.tolist(), abs=1e-6)
    assert line["next_candidate"] == choice == planner.target


def test_the_spec_and_the_shell_are_checked(tmp_path):
    atlas, policy = atlas_file(tmp_path), policy_file(tmp_path)
    with pytest.raises(ValueError, match="spec"):
        read_spec(spec_file(tmp_path, atlas, policy, schema="other"))
    with pytest.raises(FileNotFoundError):
        read_spec(spec_file(tmp_path, tmp_path / "missing.npz", policy))
    with pytest.raises(ValueError, match="tolerance"):
        read_spec(spec_file(tmp_path, atlas, policy, tolerance_deg=0))
    with pytest.raises(ValueError, match="checkpoint"):
        read_spec(spec_file(tmp_path, atlas, policy, image_source="capture"))
    with pytest.raises(ValueError, match="captured image"):
        read_spec(spec_file(tmp_path, atlas, policy, image_source="capture", checkpoint=str(policy), variant="raster"))
    with pytest.raises(ValueError, match="image_source"):
        read_spec(spec_file(tmp_path, atlas, policy, image_source="live"))
    other_shell = atlas_file(tmp_path, standoff_m=FreeFlyerConfig().standoff_m + 2.4)
    task = InspectionEnvironment(FreeFlyerConfig(), num_envs=1, device="cpu")
    with pytest.raises(ValueError, match="rendered at"):
        install_policy(task, spec_file(tmp_path, other_shell, policy))


MISSION = EpisodeSettings(candidates=24, travel_budget_m=150.0, view_cost_m=3.0, mission_weight=0.5)


def mission_policy_file(tmp_path, settings=MISSION):
    torch.manual_seed(7)
    policy = SetPolicy(32, GLOBAL_SIZE + 1, CANDIDATE_SIZE + 1)
    path = tmp_path / "mission.pt"
    torch.save(policy.checkpoint(settings=asdict(settings)), path)
    return path


def test_a_mission_aware_policy_reads_the_flights_own_coverage(tmp_path):
    """At each decision the episode's mission coverage is the flight's own patches seen so far (not the arc model);
    the choice then adds the arc to the chosen viewpoint, and the log records the mission coverage."""
    atlas, policy = atlas_file(tmp_path), mission_policy_file(tmp_path)
    task = InspectionEnvironment(FreeFlyerConfig(), num_envs=1, device="cpu")
    log = tmp_path / "decisions.jsonl"
    planner, meta = install_policy(task, spec_file(tmp_path, atlas, policy), decision_log=log)
    task.reset(seed=50)
    assert meta["viewpoint_mission_weight"] == 0.5 and planner.episodes.mission_on
    covered = torch.zeros(1, planner.surface_normals.shape[0], dtype=torch.bool)
    covered[0, :40] = True                                    # what the flight has seen so far
    phase = torch.tensor([int(MissionPhase.INSPECT)])
    start = planner.goal_direction.clone()
    start_pose = int(planner.episodes.subset[0, 0])
    for _ in range(planner.dwell_steps):
        planner.update_locked_goal(start, covered, phase)
    chosen_pose = int(planner.episodes.subset[0, planner.target])
    arc = planner.episodes.mission_arc[start_pose, chosen_pose]
    assert torch.equal(planner.episodes.mission_covered[0], covered[0] | arc)
    line = records(log)[0]
    assert line["event"] == "start"
    assert line["mission_coverage"] == pytest.approx(float((covered[0] | arc).float().mean()), abs=1e-6)


def test_a_mission_aware_policy_for_another_mission_is_refused(tmp_path):
    other = EpisodeSettings(candidates=24, travel_budget_m=150.0, view_cost_m=3.0, mission_weight=0.5,
                            mission_patches=64)
    atlas, policy = atlas_file(tmp_path), mission_policy_file(tmp_path, other)
    task = InspectionEnvironment(FreeFlyerConfig(), num_envs=1, device="cpu")
    with pytest.raises(ValueError, match="mission coverage"):
        install_policy(task, spec_file(tmp_path, atlas, policy))


def ledger_policy_file(tmp_path):
    """The same weights as policy_file, trained (as its settings say) on Christian's ledgers."""
    torch.manual_seed(7)
    policy = SetPolicy(32)
    path = tmp_path / "ledger.pt"
    torch.save(policy.checkpoint(settings=asdict(replace(SETTINGS, reward="christian"))), path)
    return path


def test_a_policy_trained_on_christians_ledgers_flies_without_them(tmp_path):
    """The reward is a training signal: a flight reads images and state only, so a ledger-trained policy flies with
    the default reward and no inspection evidence, and chooses as the same weights trained on the 8-part coverage."""
    atlas = atlas_file(tmp_path)
    planners = []
    for name, policy in (("ledger", ledger_policy_file(tmp_path)), ("parts", policy_file(tmp_path))):
        task = InspectionEnvironment(FreeFlyerConfig(), num_envs=1, device="cpu")
        planner, _ = install_policy(task, spec_file(tmp_path, atlas, policy), decision_log=tmp_path / f"{name}.jsonl")
        task.reset(seed=50)
        inspect(planner, planner.goal_direction.clone(), planner.dwell_steps)
        planners.append(planner)
    ledger, parts = planners
    assert ledger.episodes.settings.reward == "parts" and not ledger.episodes.ledger_reward
    assert ledger.target == parts.target
    assert records(tmp_path / "ledger.jsonl")[0]["atlas_pose"] == records(tmp_path / "parts.jsonl")[0]["atlas_pose"]


def seed_policy_file(tmp_path, seed, settings=SETTINGS, sizes=()):
    """A policy as policy_file makes it, from another seed: a seed ensemble's member."""
    torch.manual_seed(seed)
    policy = SetPolicy(32, *sizes)
    path = tmp_path / f"ppo_s{seed}.pt"
    torch.save(policy.checkpoint(settings=asdict(settings)), path)
    return path


def ensemble_spec(tmp_path, atlas, policies):
    """spec_file's spec with a list of policies (a seed ensemble)."""
    path = spec_file(tmp_path, atlas, policies[0] if policies else "none")
    spec = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**spec, "policy": [str(policy) for policy in policies]}), encoding="utf-8")
    return path


def fly_episode(planner):
    """Arrive at every goal in turn until the episode ends; the atlas poses flown."""
    flown = [int(planner.goal_index[0])]
    for _ in range(100):
        inspect(planner, planner.goal_direction.clone(), planner.dwell_steps)
        if planner.finished:
            break
        flown.append(int(planner.goal_index[0]))
    assert planner.finished
    return flown


def test_a_seed_ensemble_flies_the_choices_of_its_mean_probabilities(tmp_path):
    """policy as a list: the flight chooses as learn.evaluate does with several --policy files (PolicyEnsemble, the
    argmax of the members' mean probabilities), which here differs from every member alone; the record lists them."""
    atlas = atlas_file(tmp_path)
    paths = [seed_policy_file(tmp_path, seed) for seed in (7, 8, 9)]
    task = InspectionEnvironment(FreeFlyerConfig(), num_envs=1, device="cpu")
    log = tmp_path / "decisions.jsonl"
    planner, meta = install_policy(task, ensemble_spec(tmp_path, atlas, paths), decision_log=log)
    task.reset(seed=50)
    flown = fly_episode(planner)
    episodes = ViewpointEpisodes(Atlas.load(atlas), "m",
                                 EpisodeSettings(**{**asdict(SETTINGS), "variants": ("pt",)}), "cpu")
    members = [SetPolicy.from_checkpoint(torch.load(path, weights_only=False)).eval() for path in paths]
    reference = learn.evaluate(episodes, PolicyEnsemble(members), 1)[0]
    assert flown == [int(p) for p in reference["poses"].split()]
    alone = [learn.evaluate(episodes, member, 1)[0]["poses"] for member in members]
    assert all(poses != reference["poses"] for poses in alone)    # the mean chose, not one member
    assert records(log)[-1]["coverage"] == pytest.approx(reference["coverage"], abs=1e-6)
    assert meta["viewpoint_policy"] == [str(p.resolve()) for p in paths]
    assert meta["viewpoint_policy_sha256"] == [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]


def test_a_seed_ensemble_is_checked(tmp_path):
    """Every member must exist, read the episodes' inputs and have trained on the same episodes; the training-only
    reward may differ, since a flight flies the default reward."""
    atlas, first = atlas_file(tmp_path), seed_policy_file(tmp_path, 7)
    with pytest.raises(ValueError, match="non-empty list"):
        read_spec(ensemble_spec(tmp_path, atlas, []))
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        read_spec(ensemble_spec(tmp_path, atlas, [first, tmp_path / "missing.pt"]))
    cases = {"other episodes": seed_policy_file(tmp_path, 8, replace(SETTINGS, travel_budget_m=120.0)),
             "inputs": seed_policy_file(tmp_path, 9, sizes=(GLOBAL_SIZE + 1, CANDIDATE_SIZE + 1))}
    for message, other in cases.items():
        task = InspectionEnvironment(FreeFlyerConfig(), num_envs=1, device="cpu")
        with pytest.raises(ValueError, match=message):
            install_policy(task, ensemble_spec(tmp_path, atlas, [first, other]))
    task = InspectionEnvironment(FreeFlyerConfig(), num_envs=1, device="cpu")
    planner, meta = install_policy(task, ensemble_spec(tmp_path, atlas, [first, ledger_policy_file(tmp_path)]))
    assert planner.episodes.settings.reward == "parts" and len(meta["viewpoint_policy"]) == 2


BIAS = 3.0                            # the members' logit bias on background, which an ensemble does not apply


def ensemble_manifest(tmp_path, resolution=(32, 24)):
    """Two g3-seg-checkpoint-v1 UNet checkpoints (random weights, an uneven logit bias, input W x H) and the ensemble
    manifest that lists them."""
    from G2_benchmark.models import checkpoints, infer
    from G2_benchmark.models.group2_nets import UNet
    from G2_benchmark.models.taxonomy import NUM_CLASSES
    from interface.group2.component_gt import FAMILY_IDS

    from autonomous.viewpoint_policy.segmenters import MANIFEST_SCHEMA

    members = []
    for k in range(2):
        torch.manual_seed(11 + k)
        state = UNet(NUM_CLASSES).state_dict()
        state["out.weight"] *= 20.0                           # sharp, pixel-dependent logits: a mixed mask
        state["out.bias"].zero_()
        path = tmp_path / f"member{k}.pt"
        checkpoints.atomic_torch_save(path, {
            "schema": checkpoints.CHECKPOINT_SCHEMA, "model": "unet_ft",
            "arch": {"class": "UNet", "kwargs": {"nc": NUM_CLASSES}}, "state_dict": state,
            "classes": dict(FAMILY_IDS), "input": infer.input_contract("native") | {"resolution": list(resolution)},
            "logit_bias": [BIAS] + [0.0] * (NUM_CLASSES - 1), "provenance": {"weights": "random (test)"}})
        members.append(path)
    manifest = tmp_path / "ensemble.json"
    manifest.write_text(json.dumps({"schema": MANIFEST_SCHEMA, "members": [str(m) for m in members], "flips": True}),
                        encoding="utf-8")
    return manifest, members


def test_capture_mode_reads_its_images_with_an_ensemble_manifest(tmp_path):
    """A checkpoint that is an ensemble manifest: the flight loads the members with the checkpoint loader, segments its
    own capture with their flip-averaged ensemble (mean softmax over members and flips, no logit bias) before the
    policy decides, and its metadata names every member with its hash."""
    import hashlib

    from PIL import Image

    from G2_benchmark.models.checkpoints import load_checkpoint
    from G2_benchmark.models.infer import eval_precision, to_tensor

    manifest, members = ensemble_manifest(tmp_path)
    rgb = np.random.default_rng(5).integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
    image = tmp_path / "pt.png"
    Image.fromarray(rgb).save(image)
    task, planner, meta, log, atlas, policy = flight(tmp_path, image_source="capture", checkpoint=str(manifest))
    assert meta["viewpoint_checkpoint"] == str(manifest.resolve())
    assert meta["viewpoint_checkpoint_members"] == [
        {"path": str(m.resolve()), "sha256": hashlib.sha256(m.read_bytes()).hexdigest()} for m in members]
    start = planner.goal_direction.clone()
    inspect(planner, start, planner.dwell_steps)
    assert planner.capture_requested and not log.exists()
    planner.take_view({"frame_id": 7, "pathtraced_rgb": str(image)})
    assert not planner.capture_requested

    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = [load_checkpoint(m)[0].to(device).eval() for m in members]
    with eval_precision():
        x = to_tensor(rgb, device)
        total = None
        for net in nets:
            for dims in ((), (3,), (2,), (2, 3)):
                p = torch.softmax(net(torch.flip(x, dims) if dims else x).float(), 1)
                p = torch.flip(p, dims) if dims else p
                total = p if total is None else total + p
        expected = (total / 8).argmax(1)[0].to(torch.uint8).cpu().numpy()
        biased = (torch.log(total / 8) + BIAS * (torch.arange(total.shape[1], device=device) == 0).view(1, -1, 1, 1))
    assert len(np.unique(expected)) > 2                      # a mixed mask, so the features test the segmentation
    assert (biased.argmax(1)[0].cpu().numpy() != expected).any()   # the members' bias would change it
    assert torch.equal(planner.episodes.cand_features[0, 0], torch.as_tensor(mask_features(expected)))
    line = records(log)[0]
    assert line["event"] == "start" and line["view"]["frame_id"] == 7 and line["view"]["image"] == str(image)
    assert line["view"]["features"] == pytest.approx(mask_features(expected).tolist(), abs=1e-6)


@pytest.mark.parametrize("chooser", [None, {"tour_horizon": 3}, {"distance_weight": 0.05}, {"near_ratio": 0.5}],
                         ids=["most_likely", "tour", "distance", "near"])
def test_a_mission_can_offer_more_candidates_another_budget_and_a_choice_by_distance(tmp_path, chooser):
    """The mission's task and choice replace the training's: the flight flies learn.evaluate's episode with the same
    candidates, budget and chooser."""
    changes = {"candidates": 40, "travel_budget_m": 120.0, **({"chooser": chooser} if chooser else {})}
    task, planner, meta, log, atlas, policy = flight(tmp_path, **changes)
    assert meta["viewpoint_candidates"] == 40 and meta["viewpoint_travel_budget_m"] == 120.0
    assert meta["viewpoint_chooser"] == chooser and planner.episodes.subset.shape[1] == 40
    flown = [int(planner.goal_index[0])]
    for _ in range(200):
        inspect(planner, planner.goal_direction.clone(), planner.dwell_steps)
        if planner.finished:
            break
        flown.append(int(planner.goal_index[0]))
    assert planner.finished
    settings = EpisodeSettings(**{**asdict(SETTINGS), "variants": ("pt",), "candidates": 40,
                                  "travel_budget_m": 120.0})
    reference = learn.evaluate(ViewpointEpisodes(Atlas.load(atlas), "m", settings, "cpu"),
                               SetPolicy.from_checkpoint(torch.load(policy, weights_only=False)), 1, **(chooser or {}))[0]
    assert flown == [int(p) for p in reference["poses"].split()]
    assert records(log)[-1]["views"] == reference["views"]
    for bad in ({"candidates": 1}, {"candidates": 2.5}, {"travel_budget_m": 0}, {"travel_budget_m": float("nan")},
                {"chooser": {"tour_horizon": 1}}, {"chooser": {"sideways": 1}}, {"chooser": {"near_ratio": 0.0}},
                {"chooser": {"near_ratio": 0.5, "tour_horizon": 3}}, {"chooser": {"distance_weight": True}}):
        with pytest.raises(ValueError):
            read_spec(spec_file(tmp_path, atlas, policy, **bad))
