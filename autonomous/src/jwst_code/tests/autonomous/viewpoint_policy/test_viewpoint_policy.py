"""Viewpoint policy on a synthetic atlas: the atlas format and features, reproducible episodes with a hidden target
attitude, observations that never carry the truth, the expert, and BC/PPO training and paired evaluation (CPU)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from autonomous.environment.flight_math import fibonacci_sphere  # noqa: E402
from autonomous.viewpoint_policy import learn  # noqa: E402
from autonomous.viewpoint_policy.atlas import CLASSES, FEATURE_SIZE, Atlas, mask_features  # noqa: E402
from autonomous.viewpoint_policy.env import (  # noqa: E402
    CANDIDATE_SIZE, FAMILIES, GLOBAL_SIZE, EpisodeSettings, ViewpointEpisodes, random_rotation)
from autonomous.viewpoint_policy.policy import SetPolicy  # noqa: E402


def synthetic_atlas(directions=60, samples_per_family=24, noise=0.0, seed=3) -> Atlas:
    """Families sit in eight sectors of the sphere; a pose sees the samples within 70 deg of it, and its image shows
    each family's share of what it sees (so images carry the attitude, as on the real atlas)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(fibonacci_sphere(directions))
    centres = np.asarray(fibonacci_sphere(len(CLASSES)))
    points, regions = [], []
    for r, centre in enumerate(centres):
        cloud = centre + 0.35 * rng.normal(size=(samples_per_family, 3))
        points.append(cloud / np.linalg.norm(cloud, axis=1, keepdims=True))
        regions += [r] * samples_per_family
    points, regions = np.concatenate(points), np.asarray(regions)
    visible = (d @ points.T) > math.cos(math.radians(70))
    features = {}
    for variant, scale in (("raster", 0.0), ("rt", noise), ("pt", 2 * noise)):
        values = np.zeros((directions, FEATURE_SIZE), dtype=np.float32)
        for k in range(directions):
            share = np.bincount(regions[visible[k]], minlength=len(CLASSES)) / max(1, visible[k].sum())
            values[k, 0::3] = np.clip(share * 0.5 + scale * rng.normal(size=len(CLASSES)), 0, 1)
        features[variant] = values
    return Atlas(d, 27.4, visible, regions, {"m": features}, {"kind": "synthetic"})


def settings(**changes) -> EpisodeSettings:
    return EpisodeSettings(**{"candidates": 24, "travel_budget_m": 150.0, "view_cost_m": 3.0, **changes})


# ========================================================================================================
# ATLAS AND FEATURES
# ========================================================================================================
def test_mask_features_are_class_fractions_and_centroids():
    mask = np.zeros((10, 20), dtype=np.uint8)
    mask[0:2, 0:4] = 1                                # mirror, top left: 8 of 200 pixels
    mask[5:10, 10:20] = 3                             # sunshield, bottom right
    mask[0, 19] = 9                                   # Inspector: ignored
    features = mask_features(mask)
    assert features.shape == (FEATURE_SIZE,) and features.dtype == np.float32
    assert features[0] == pytest.approx(8 / 200) and features[1] == pytest.approx(2 * 2 / 20 - 1)
    assert features[2] == pytest.approx(2 * 1 / 10 - 1)
    assert features[6] == pytest.approx(50 / 200) and features[7] > 0 and features[8] > 0
    assert features[3:6].tolist() == [0, 0, 0]       # structure absent
    with pytest.raises(ValueError):
        mask_features(np.zeros(5))


def test_atlas_round_trips_and_validates(tmp_path):
    atlas = synthetic_atlas()
    digest = atlas.save(tmp_path / "atlas.npz")
    again = Atlas.load(tmp_path / "atlas.npz")
    assert again.provenance["sha256"] == digest and again.provenance["kind"] == "synthetic"
    assert np.array_equal(again.visible, atlas.visible) and np.array_equal(again.features["m"]["pt"],
                                                                           atlas.features["m"]["pt"])
    assert np.allclose(again.camera_axes, atlas.camera_axes)
    with pytest.raises(ValueError, match="camera axes"):
        Atlas(atlas.directions, 27.4, atlas.visible, atlas.sample_region, camera_axes=atlas.camera_axes[:, ::-1] * 2)
    assert 0 < atlas.ceiling().min() and atlas.ceiling().max() <= 1
    with pytest.raises(ValueError, match="unit"):
        Atlas(atlas.directions * 2, 27.4, atlas.visible, atlas.sample_region)
    with pytest.raises(ValueError, match="Features m/x"):
        Atlas(atlas.directions, 27.4, atlas.visible, atlas.sample_region, {"m": {"x": np.zeros((3, 24))}})


# ========================================================================================================
# EPISODES
# ========================================================================================================
def run(env, seeds, chooser):
    env.reset(seeds)
    rewards = torch.zeros(env.n)
    while not bool(env.done.all()):
        reward, _ = env.step(chooser(env))
        rewards += reward
    return rewards


def first_allowed(env):
    return env.mask().float().argmax(1)


def test_episodes_repeat_per_seed_and_hide_the_attitude():
    atlas = synthetic_atlas()
    a, b = ViewpointEpisodes(atlas, "m", settings()), ViewpointEpisodes(atlas, "m", settings())
    a.reset([5, 6])
    b.reset([5, 6])
    assert torch.equal(a.subset, b.subset) and torch.equal(a.rotation, b.rotation)
    assert not torch.equal(a.subset[0], a.subset[1])
    # the policy sees rotated directions; angles between candidates (and so travel costs) are unchanged
    assert not torch.allclose(a.rotated, a.cand_directions)
    turned = torch.einsum("nki,nli->nkl", a.rotated, a.rotated)
    true = torch.einsum("nki,nli->nkl", a.cand_directions, a.cand_directions)
    assert torch.allclose(turned, true, atol=1e-5)
    flat = ViewpointEpisodes(atlas, "m", settings(rotate=False))
    flat.reset([5])
    assert torch.allclose(flat.rotated, flat.cand_directions)
    for seed in range(20):
        r = random_rotation(np.random.default_rng(seed))
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-9) and np.linalg.det(r) == pytest.approx(1.0)


def test_rewards_add_up_to_the_coverage_gain_and_the_budget_ends_the_episode():
    env = ViewpointEpisodes(synthetic_atlas(), "m", settings())
    env.reset([1, 2, 3])
    start = env.coverage().clone()
    budget = env.budget.clone()
    total = torch.zeros(3)
    while not bool(env.done.all()):
        before = env.coverage().clone()
        running = ~env.done
        action = first_allowed(env)
        cost = env.move_cost()[torch.arange(3), action]
        reward, done = env.step(action)
        total += reward
        assert torch.all(env.coverage() >= before - 1e-7)
        assert torch.allclose(env.budget[running], (budget - cost)[running], atol=1e-4)
        budget = env.budget.clone()
    assert torch.allclose(total, env.coverage() - start, atol=1e-5)
    assert not bool(env.mask().any())
    assert all(path[0] == 0 and len(set(path)) == len(path) for path in env.path)


def test_an_unreachable_or_visited_choice_is_refused():
    env = ViewpointEpisodes(synthetic_atlas(), "m", settings())
    env.reset([4])
    with pytest.raises(ValueError, match="visited or unreachable"):
        env.step(torch.tensor([0]))                    # the start pose is already visited


def test_observations_carry_images_and_state_but_never_the_truth():
    """Two atlases that differ only in their truth give identical observations along the same choices."""
    atlas = synthetic_atlas()
    rng = np.random.default_rng(9)
    hidden = Atlas(atlas.directions, atlas.standoff_m, rng.random(atlas.visible.shape) > 0.5, atlas.sample_region,
                   atlas.features)
    a, b = ViewpointEpisodes(atlas, "m", settings()), ViewpointEpisodes(hidden, "m", settings())
    a.reset([11, 12])
    b.reset([11, 12])
    for _ in range(4):
        for left, right in zip(a.observe(), b.observe(), strict=True):
            assert torch.equal(left, right)
        action = first_allowed(a)
        a.step(action)
        b.step(action)
    glob, cand, mask = a.observe()
    assert glob.shape == (2, GLOBAL_SIZE) and cand.shape == (2, 24, CANDIDATE_SIZE) and mask.dtype == torch.bool
    # the start image's features are observed; the features of views not yet visited are not
    d = ViewpointEpisodes(atlas, "m", settings())
    d.reset([11, 12])
    brighter = Atlas(atlas.directions, atlas.standoff_m, atlas.visible, atlas.sample_region,
                     {"m": {"raster": atlas.features["m"]["raster"] + 0.01}})
    c = ViewpointEpisodes(brighter, "m", settings())
    c.reset([11, 12])
    assert not torch.equal(c.observe()[0], d.observe()[0])
    unseen = atlas.features["m"]["raster"].copy()
    started = np.zeros(atlas.size, dtype=bool)
    started[d.subset[:, 0].numpy()] = True
    unseen[~started] += 0.3
    e = ViewpointEpisodes(Atlas(atlas.directions, atlas.standoff_m, atlas.visible, atlas.sample_region,
                                {"m": {"raster": unseen}}), "m", settings())
    e.reset([11, 12])
    for left, right in zip(e.observe(), d.observe(), strict=True):
        assert torch.equal(left, right)


def test_a_blind_episode_observes_no_image_and_the_same_state():
    atlas = synthetic_atlas()
    seeing, blind = (ViewpointEpisodes(atlas, "m", settings(blind=flag)) for flag in (False, True))
    seeing.reset([3])
    blind.reset([3])
    assert torch.equal(blind.cand_features, torch.zeros_like(blind.cand_features))
    assert torch.equal(seeing.subset, blind.subset) and torch.equal(seeing.mask(), blind.mask())
    assert not torch.equal(seeing.observe()[0], blind.observe()[0])
    assert torch.all(blind.observe()[1][..., -FAMILIES:] == 0)          # no image, no direction evidence


def test_a_feature_floor_reads_small_families_as_absent_in_every_image():
    """A family covering less than the floor of an image reads as absent (fraction and centroid 0) in every variant;
    larger ones keep their values, and floor 0 keeps the atlas features exactly as built."""
    base = synthetic_atlas(noise=0.2)
    variants = ("raster", "pt")
    features = {}
    for variant in variants:
        values = base.features["m"][variant].copy()
        values[:, 1::3] = np.where(values[:, 0::3] > 0, 0.5, 0.0)       # a centroid wherever a family shows
        values[:, 2::3] = np.where(values[:, 0::3] > 0, -0.25, 0.0)
        features[variant] = values
    atlas = Atlas(base.directions, base.standoff_m, base.visible, base.sample_region, {"m": features})
    floor = 0.05
    plain, floored = (ViewpointEpisodes(atlas, "m", settings(variants=variants, feature_floor=f)) for f in (0.0, floor))
    for v, variant in enumerate(variants):
        built = torch.as_tensor(features[variant]).reshape(atlas.size, FAMILIES, 3)
        assert torch.equal(plain.features[v].reshape(atlas.size, FAMILIES, 3), built)
        small = built[..., 0] < floor
        assert bool((small & (built[..., 0] > 0)).any()) and bool((~small).any())   # some shown families drop
        kept = floored.features[v].reshape(atlas.size, FAMILIES, 3)
        assert torch.all(kept[small] == 0) and torch.equal(kept[~small], built[~small])
    seeds = list(range(16))
    plain.reset(seeds)
    floored.reset(seeds)
    assert torch.equal(plain.subset, floored.subset) and torch.equal(plain.rotation, floored.rotation)
    assert not torch.equal(plain.observe()[0], floored.observe()[0])    # the start images read differently
    for bad in (-0.01, 1.0, float("nan")):
        with pytest.raises(ValueError):
            settings(feature_floor=bad)


def test_the_feature_floor_reaches_the_episodes_from_the_command_line(tmp_path, capsys):
    path = tmp_path / "atlas.npz"
    synthetic_atlas(noise=0.2).save(path)
    common = ["expert", "--atlas", str(path), "--model", "m", "--episodes", "4", "--candidates", "24",
              "--budget-m", "150", "--device", "cpu", "--out", str(tmp_path / "expert.csv")]
    assert learn.main([*common, "--feature-floor", "0.05"]) == 0
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert record["settings"]["feature_floor"] == 0.05 and record["episodes"] == 4
    assert learn.main(common) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["settings"]["feature_floor"] == 0.0
    with pytest.raises(ValueError):
        learn.main([*common, "--feature-floor", "-0.1"])


def test_the_image_direction_evidence_points_where_a_family_appears():
    """Every view shows the mirror at the right of its image: candidates to the right of the start view (along its
    camera right) get positive mirror evidence, candidates to its left negative, and no other family any."""
    atlas = synthetic_atlas()
    features = np.zeros_like(atlas.features["m"]["raster"])
    features[:, 0], features[:, 1] = 0.2, 0.8
    shown = Atlas(atlas.directions, atlas.standoff_m, atlas.visible, atlas.sample_region, {"m": {"raster": features}})
    for rotate in (False, True):                         # the evidence is the same in any observed frame
        env = ViewpointEpisodes(shown, "m", settings(rotate=rotate))
        env.reset([2])
        evidence = env.observe()[1][0, :, -FAMILIES:]
        right = torch.as_tensor(shown.camera_axes[int(env.subset[0, 0]), 0], dtype=torch.float32)
        side = (env.cand_directions[0] - env.cand_directions[0, 0]) @ right
        near = env.weight[0, :, 0] > 0.05
        assert (evidence[near & (side > 0.05), 0] > 0).all() and (evidence[near & (side < -0.05), 0] < 0).all()
        assert bool((near & (side.abs() > 0.05)).any()) and torch.all(evidence[:, 1:] == 0)
        if rotate:
            assert torch.allclose(evidence, unrotated, atol=1e-6)
        unrotated = evidence


def test_the_expert_beats_a_fixed_order_and_variants_change_only_the_images():
    atlas = synthetic_atlas(noise=0.2)
    seeds = list(range(40))
    env = ViewpointEpisodes(atlas, "m", settings())
    expert = run(env, seeds, lambda e: e.expert_actions())
    fixed = run(env, seeds, first_allowed)
    assert float(expert.mean()) > float(fixed.mean())
    env.reset(seeds)                                   # the expert's gain of its choice is the reward that follows
    arange = torch.arange(env.n)
    while not bool(env.done.all()):
        running = ~env.done
        action = env.expert_actions()
        gain = env.candidate_gain()[arange, action]
        reward, _ = env.step(action)
        assert torch.allclose(reward[running], gain[running], atol=1e-5)
    raster = ViewpointEpisodes(atlas, "m", settings(variants=("raster",)))
    traced = ViewpointEpisodes(atlas, "m", settings(variants=("pt",)))
    raster.reset(seeds)
    traced.reset(seeds)
    assert torch.equal(raster.subset, traced.subset) and torch.equal(raster.rotation, traced.rotation)
    assert not torch.equal(raster.cand_features, traced.cand_features)


# ========================================================================================================
# POLICY, BC, PPO AND EVALUATION
# ========================================================================================================
def test_policy_masks_choices_and_round_trips():
    env = ViewpointEpisodes(synthetic_atlas(), "m", settings())
    env.reset([1, 2])
    policy = SetPolicy(32)
    glob, cand, mask = env.observe()
    logits, value = policy(glob, cand, mask)
    assert torch.isinf(logits[~mask]).all() and value.shape == (2,)
    assert mask[torch.arange(2), policy.act(glob, cand, mask)].all()
    again = SetPolicy.from_checkpoint(policy.checkpoint(note="x"))
    assert torch.equal(again(glob, cand, mask)[0], logits)
    with pytest.raises(ValueError):
        SetPolicy.from_checkpoint({"schema": "other"})


def test_bc_learns_the_expert_and_ppo_and_evaluation_run():
    atlas = synthetic_atlas(noise=0.1)
    env = ViewpointEpisodes(atlas, "m", settings())
    policy, history = learn.train_bc(env, iterations=2, episodes=96, epochs=10, batch=128, hidden=48, seed=0,
                                     log=lambda line: None)
    # well above chance (about 1 in 20 reachable candidates), and better than flying the candidates in a fixed order
    assert history[-1]["train_agreement"] > 0.12 and history[0]["beta"] == 1.0 and history[-1]["beta"] == 0.25
    seeds = learn.EVAL_SEEDS + np.arange(64)
    bc = np.mean([r["coverage"] for r in learn.evaluate(env, policy, 64)])
    run(env, seeds, first_allowed)
    fixed = float(env.coverage().mean())
    assert bc > fixed
    tuned, ppo_history = learn.train_ppo(env, policy, seed=0, log=lambda line: None, updates=2, episodes=32,
                                         critic_warmup=1, batch=256)
    assert len(ppo_history) == 3 and ppo_history[0]["critic_warmup"] and not ppo_history[-1]["critic_warmup"]
    paired_rt = learn.evaluate(ViewpointEpisodes(atlas, "m", settings(variants=("rt",))), tuned, 16)
    traced = ViewpointEpisodes(atlas, "m", settings(variants=("pt",)))
    paired_pt = learn.evaluate(traced, tuned, 16)
    assert [r["seed"] for r in paired_rt] == [r["seed"] for r in paired_pt]
    assert all(r["seed"] >= learn.EVAL_SEEDS for r in paired_pt)
    # the recorded poses are the atlas poses flown, start first; flying them again gives the recorded coverage
    for n, row in enumerate(paired_pt):
        poses = [int(p) for p in row["poses"].split()]
        assert len(poses) == row["views"] and poses[0] == int(traced.subset[n, 0])
        seen = atlas.visible[poses].any(0)
        coverage = np.mean([seen[atlas.sample_region == r].mean() for r in range(len(CLASSES))])
        assert coverage == pytest.approx(row["coverage"], abs=1e-6)
