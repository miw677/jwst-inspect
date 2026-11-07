"""Viewpoint policy on a synthetic atlas: the atlas format and features, reproducible episodes with a hidden target
attitude, observations that never carry the truth, the expert, and BC/PPO training and paired evaluation (CPU)."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from autonomous.environment.flight_math import fibonacci_sphere  # noqa: E402
from autonomous.viewpoint_policy import learn  # noqa: E402
from autonomous.viewpoint_policy.atlas import CLASSES, FEATURE_SIZE, Atlas, mask_features  # noqa: E402
from autonomous.viewpoint_policy.env import (  # noqa: E402
    CANDIDATE_SIZE, FAMILIES, GLOBAL_SIZE, EpisodeSettings, FeatureNoise, ViewpointEpisodes, random_rotation)
from autonomous.viewpoint_policy.inspection import InspectionEvidence  # noqa: E402
from autonomous.viewpoint_policy.policy import PolicyEnsemble, SetPolicy  # noqa: E402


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


def test_an_episode_can_start_at_a_given_pose_and_keeps_its_other_draws():
    """reset(seeds, first): each episode starts at the given pose (taken at once, so its coverage counts) with the same
    candidates and attitude as without it; a pose outside the episode's candidates is refused."""
    atlas = synthetic_atlas()
    env = ViewpointEpisodes(atlas, "m", settings())
    env.reset([3, 4])
    subset, rotation = env.subset.clone(), env.rotation.clone()
    targets = [int(subset[0, 5]), int(subset[1, 9])]
    env.reset([3, 4], first=targets)
    assert [int(env.subset[n, 0]) for n in range(2)] == targets and torch.equal(env.rotation, rotation)
    assert all(sorted(env.subset[n].tolist()) == sorted(subset[n].tolist()) for n in range(2))
    for n, pose in enumerate(targets):
        seen = atlas.visible[pose]
        expected = np.mean([seen[atlas.sample_region == r].mean() for r in range(len(CLASSES))])
        assert float(env.coverage()[n]) == pytest.approx(expected, abs=1e-6)
    outside = next(p for p in range(atlas.size) if p not in subset[0].tolist())
    with pytest.raises(ValueError, match="not among"):
        env.reset([3], first=[outside])
    with pytest.raises(ValueError, match="one pose per seed"):
        env.reset([3, 4], first=[targets[0]])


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


def one_family(value, family=0):
    return tuple(value if f == family else 0.0 for f in range(FAMILIES))


def test_feature_noise_drops_adds_and_jitters_families_and_repeats_per_episode():
    """Training noise at its configured rates, drawn from each episode's seed on its own stream: the same
    candidates, attitude and variants as without it; zero noise changes nothing; the same seeds repeat it."""
    atlas = synthetic_atlas(noise=0.2)
    seeds = list(range(16))
    plain = ViewpointEpisodes(atlas, "m", settings(variants=("raster", "pt")))
    plain.reset(seeds)
    zero = ViewpointEpisodes(atlas, "m", settings(variants=("raster", "pt"), noise=FeatureNoise()))
    zero.reset(seeds)
    assert torch.equal(zero.cand_features, plain.cand_features)

    noise = FeatureNoise(drop=one_family(1.0, 0), extra=one_family(1.0, 1), extra_fraction=(1e-4, 1e-3))
    noisy = ViewpointEpisodes(atlas, "m", settings(variants=("raster", "pt"), noise=noise))
    noisy.reset(seeds)
    assert torch.equal(noisy.subset, plain.subset) and torch.equal(noisy.rotation, plain.rotation)
    before = plain.cand_features.reshape(len(seeds), -1, FAMILIES, 3)
    after = noisy.cand_features.reshape(len(seeds), -1, FAMILIES, 3)
    assert bool((before[..., 0, 0] > 0).any()) and torch.all(after[..., 0, :] == 0)       # family 0 always dropped
    absent = before[..., 1, 0] == 0
    assert bool(absent.any()) and bool((~absent).any())
    false = after[..., 1, :][absent]                                                       # family 1 always added
    assert torch.all((false[:, 0] >= 1e-4 - 1e-9) & (false[:, 0] <= 1e-3 + 1e-9))
    assert torch.all(false[:, 1:].abs() <= 1.0)
    assert torch.equal(after[..., 1, :][~absent], before[..., 1, :][~absent])           # present: no jitter set
    assert torch.equal(after[..., 2:, :], before[..., 2:, :])                             # other families untouched
    noisy.reset(seeds)
    assert torch.equal(noisy.cand_features.reshape(after.shape), after)                  # the same episodes repeat

    centroids = {k: v.copy() for k, v in atlas.features["m"].items()}
    for values in centroids.values():
        values[:, 1::3] = np.where(values[:, 0::3] > 0, 0.9, 0.0)
    placed = Atlas(atlas.directions, atlas.standoff_m, atlas.visible, atlas.sample_region, {"m": centroids})
    jitter = FeatureNoise(centroid_sd=(0.3,) * FAMILIES, fraction_log_sd=(0.5,) * FAMILIES)
    still = ViewpointEpisodes(placed, "m", settings())
    moved = ViewpointEpisodes(placed, "m", settings(noise=jitter))
    still.reset(seeds)
    moved.reset(seeds)
    was, now = still.cand_features.reshape(-1, 3), moved.cand_features.reshape(-1, 3)
    present = was[:, 0] > 0
    assert torch.all(now[~present] == 0)                                                  # nothing appears
    assert torch.all((now[present, 0] > 0) & (now[present, 0] <= 1.0)) and torch.all(now[:, 1:].abs() <= 1.0)
    assert not torch.equal(now[present], was[present])

    # false parts smaller than the floor read as absent like any other: the floor applies after the noise
    floor = {"variants": ("raster", "pt"), "feature_floor": 0.01}
    reference = ViewpointEpisodes(atlas, "m", settings(**floor))
    floored = ViewpointEpisodes(atlas, "m", settings(noise=FeatureNoise(extra=one_family(1.0, 1)), **floor))
    reference.reset(seeds)
    floored.reset(seeds)
    assert torch.equal(floored.cand_features, reference.cand_features)


def test_feature_noise_configuration_is_checked():
    config = {"schema": "jwst-viewpoint-feature-noise-v1", "drop": {"mirror": 0.2}, "extra": {"antenna": 0.5},
              "centroid_sd": {"bus": 0.1}, "fraction_log_sd": {}, "extra_fraction": [1e-5, 1e-3]}
    noise = FeatureNoise.from_config(config)
    assert noise.drop == one_family(0.2, CLASSES.index("mirror")) and noise.extra[CLASSES.index("antenna")] == 0.5
    assert noise.centroid_sd[CLASSES.index("bus")] == 0.1 and noise.extra_fraction == (1e-5, 1e-3)
    with pytest.raises(ValueError, match="Unknown families"):
        FeatureNoise.from_config({"drop": {"mirrors": 0.1}})
    for bad in ({"drop": one_family(1.5)}, {"extra": (0.1,) * (FAMILIES - 1)}, {"centroid_sd": one_family(-0.1)},
                {"fraction_log_sd": one_family(float("nan"))}, {"extra_fraction": (1e-3, 1e-4)},
                {"extra_fraction": (0.0, 1e-3)}):
        with pytest.raises(ValueError):
            FeatureNoise(**bad)
    with pytest.raises(ValueError, match="FeatureNoise"):
        settings(noise={"drop": one_family(0.1)})


def test_feature_noise_reaches_training_from_the_command_line_and_never_evaluation(tmp_path, capsys):
    path = tmp_path / "atlas.npz"
    synthetic_atlas(noise=0.2).save(path)
    noise_file = tmp_path / "noise.json"
    noise_file.write_text(json.dumps({"drop": {"mirror": 0.5}, "extra": {"structure": 0.5}}), encoding="utf-8")
    common = ["--atlas", str(path), "--model", "m", "--candidates", "24", "--budget-m", "150", "--device", "cpu"]
    assert learn.main(["bc", *common, "--bc-iterations", "0", "--bc-episodes", "8", "--bc-epochs", "1",
                       "--feature-noise", str(noise_file), "--out", str(tmp_path / "run")]) == 0
    meta = json.loads((tmp_path / "run" / "bc.json").read_text(encoding="utf-8"))
    assert meta["settings"]["noise"]["drop"][CLASSES.index("mirror")] == 0.5
    assert len(meta["feature_noise"]["sha256"]) == 64
    capsys.readouterr()
    evaluate = ["evaluate", *common, "--policy", str(tmp_path / "run" / "bc.pt"), "--episodes", "6"]
    assert learn.main([*evaluate, "--feature-noise", str(noise_file), "--out", str(tmp_path / "a.csv")]) == 0
    with_noise = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert learn.main([*evaluate, "--out", str(tmp_path / "b.csv")]) == 0
    without = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert with_noise["settings"]["noise"] is None and "feature_noise" not in with_noise
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()
    assert with_noise["coverage"] == without["coverage"]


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


def test_chunks_play_the_same_episodes_a_few_at_a_time():
    """--chunk bounds memory: evaluation and the expert's episodes come back the same, and the expert's recorded
    steps match the whole batch's; BC and PPO train through chunks."""
    atlas = synthetic_atlas(noise=0.1)
    env = ViewpointEpisodes(atlas, "m", settings())
    torch.manual_seed(5)
    policy = SetPolicy(32).eval()
    whole, parts = learn.evaluate(env, policy, 20), learn.evaluate(env, policy, 20, chunk=7)
    assert [r["seed"] for r in parts] == [r["seed"] for r in whole]
    assert [r["poses"] for r in parts] == [r["poses"] for r in whole]
    assert [r["coverage"] for r in parts] == pytest.approx([r["coverage"] for r in whole], abs=1e-6)
    assert learn.evaluate(env, None, 20, expert=True, chunk=6) == learn.evaluate(env, None, 20, expert=True)
    seeds = np.arange(13)
    data, results = learn.rollout(env, seeds)
    chunked, chunked_results = learn.rollout(env, seeds, chunk=5)
    assert results == chunked_results
    # the same steps in another order: by chunk, then time, instead of by time; per episode they keep their order
    order, chunked_order = (torch.argsort(d["row"].cpu(), stable=True) for d in (data, chunked))
    for key in ("row", "expert", "action", "mask"):
        assert torch.equal(chunked[key][chunked_order], data[key].cpu()[order])
    bc, history = learn.train_bc(env, iterations=1, episodes=24, epochs=2, batch=64, hidden=32, seed=0,
                                 log=lambda line: None, chunk=10)
    assert len(history) == 2 and history[0]["samples"] > 0
    tuned, ppo_history = learn.train_ppo(env, bc, seed=0, log=lambda line: None, updates=1, episodes=24,
                                         critic_warmup=1, batch=128, chunk=10)
    assert len(ppo_history) == 2 and all(math.isfinite(h["value_loss"]) for h in ppo_history)


def test_a_truth_critic_values_the_rollout_from_the_truth_and_trains_ppo():
    """--critic truth (an asymmetric actor-critic): the rollout's values are TruthCritic's, from the observation plus
    the true reward coverage so far and each candidate's true new reward, which the steps keep; PPO trains through it
    to another policy than the shared value head gives from the same start and seed; any other critic is refused."""
    import copy

    from autonomous.viewpoint_policy.policy import TruthCritic

    atlas = synthetic_atlas(noise=0.1)
    env = ViewpointEpisodes(atlas, "m", settings())
    torch.manual_seed(5)
    start, critic = SetPolicy(32), TruthCritic(32)
    seeds = np.arange(12)
    batch = learn._ppo_rollout(env, start, seeds, 0.95, critic=critic)
    with torch.no_grad():
        again = critic(batch["glob"], batch["cand"], batch["mask"], batch["covered"], batch["gain"])
        _, own = start(batch["glob"], batch["cand"], batch["mask"])
    assert torch.allclose(batch["value"], again, atol=1e-6) and not torch.allclose(batch["value"], own, atol=1e-3)
    env.reset(seeds)                                          # the first steps keep the episodes' starting truth
    assert torch.allclose(batch["covered"][:len(seeds)], env.reward_coverage())
    assert torch.allclose(batch["gain"][:len(seeds)], env.candidate_gain())
    assert float(batch["gain"].max()) > 0
    sizes = {"updates": 2, "episodes": 32, "critic_warmup": 1, "batch": 256}
    shared, _ = learn.train_ppo(env, copy.deepcopy(start), seed=0, log=lambda line: None, **sizes)
    truth, history = learn.train_ppo(env, copy.deepcopy(start), seed=0, log=lambda line: None, critic="truth",
                                     **sizes)
    assert len(history) == 3 and history[0]["critic_warmup"] and all(math.isfinite(h["value_loss"]) for h in history)
    assert any(not torch.equal(a, b) for a, b in zip(shared.state_dict().values(), truth.state_dict().values()))
    with pytest.raises(ValueError, match="critic"):
        learn.train_ppo(env, copy.deepcopy(start), seed=0, log=lambda line: None, critic="oracle", **sizes)


def test_the_ppo_command_records_its_critic_and_keeps_the_policy_alone(tmp_path):
    """learn.py ppo --critic truth: the run records the critic in its sizes, and its checkpoint is the policy alone,
    which evaluates from images and state like any other."""
    atlas = synthetic_atlas(noise=0.1)
    path = tmp_path / "atlas.npz"
    atlas.save(path)
    torch.manual_seed(5)
    torch.save(SetPolicy(32).checkpoint(settings={}), tmp_path / "bc.pt")
    common = ["--atlas", str(path), "--model", "m", "--candidates", "24", "--budget-m", "150", "--device", "cpu"]
    assert learn.main(["ppo", *common, "--init", str(tmp_path / "bc.pt"), "--ppo-updates", "1", "--ppo-episodes", "8",
                       "--critic-warmup", "1", "--ppo-batch", "64", "--critic", "truth",
                       "--out", str(tmp_path / "run")]) == 0
    meta = json.loads((tmp_path / "run" / "ppo.json").read_text(encoding="utf-8"))
    assert meta["sizes"]["critic"] == "truth"
    blob = torch.load(tmp_path / "run" / "ppo.pt", weights_only=False)
    assert set(blob["state_dict"]) == set(SetPolicy(32).state_dict())
    policy = SetPolicy.from_checkpoint(blob).eval()
    assert len(learn.evaluate(ViewpointEpisodes(atlas, "m", settings(variants=("pt",))), policy, 4)) == 4


def test_a_seed_ensemble_averages_its_members_probabilities(tmp_path, capsys):
    atlas = synthetic_atlas(noise=0.1)
    env = ViewpointEpisodes(atlas, "m", settings())
    env.reset([1, 2, 3])
    glob, cand, mask = env.observe()
    torch.manual_seed(0)
    a, b = SetPolicy(32).eval(), SetPolicy(32).eval()
    assert torch.equal(PolicyEnsemble([a]).act(glob, cand, mask), a.act(glob, cand, mask))
    pair = PolicyEnsemble([a, b])
    expected = (torch.softmax(a(glob, cand, mask)[0], 1) + torch.softmax(b(glob, cand, mask)[0], 1)) / 2
    probabilities = pair.probabilities(glob, cand, mask)
    assert torch.allclose(probabilities, expected, atol=1e-6) and torch.all(probabilities[~mask] == 0)
    assert torch.allclose(probabilities.sum(1), torch.ones(3), atol=1e-5)
    assert mask[torch.arange(3), pair.act(glob, cand, mask)].all()
    with pytest.raises(ValueError):
        PolicyEnsemble([])
    path = tmp_path / "atlas.npz"
    atlas.save(path)
    for name, member in (("a.pt", a), ("b.pt", b)):
        torch.save(member.checkpoint(), tmp_path / name)
    common = ["evaluate", "--atlas", str(path), "--model", "m", "--candidates", "24", "--budget-m", "150",
              "--device", "cpu", "--episodes", "5"]
    assert learn.main([*common, "--policy", str(tmp_path / "a.pt"), str(tmp_path / "b.pt"),
                       "--out", str(tmp_path / "pair.csv")]) == 0
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert record["policy"] == [str(tmp_path / "a.pt"), str(tmp_path / "b.pt")] and record["episodes"] == 5
    assert learn.main([*common, "--policy", str(tmp_path / "a.pt"), "--out", str(tmp_path / "a.csv")]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["policy"] == str(tmp_path / "a.pt")


# ========================================================================================================
# THE MISSION'S OWN COVERAGE (mission_weight, mission_track)
# ========================================================================================================
def test_an_arc_covers_the_patches_near_its_path_and_only_those():
    from autonomous.viewpoint_policy.env import arc_coverage
    a, b, c = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    mid = (a + b) / np.linalg.norm(a + b)
    patches = np.stack([mid, c, -a, a, (mid + 0.2 * c) / np.linalg.norm(mid + 0.2 * c)])
    arcs = arc_coverage(np.stack([a, b]), patches, 20.0)
    assert arcs[0, 1].tolist() == [True, False, False, True, True]   # the middle, its end, near the middle
    assert np.array_equal(arcs[0, 1], arcs[1, 0])                   # either way along the arc
    assert arcs[0, 0].tolist() == [False, False, False, True, False]   # staying put: what the pose itself sees
    directions = np.asarray(fibonacci_sphere(40))
    normals = np.asarray(fibonacci_sphere(64))
    arcs = arc_coverage(directions, normals, 30.0)
    near = (directions @ normals.T) >= math.cos(math.radians(30.0)) - 1e-12
    assert np.array_equal(np.diagonal(arcs, axis1=0, axis2=1).T, near)    # a == b
    assert np.all(arcs >= near[:, None, :]) and np.all(arcs >= near[None, :, :])   # both ends are on the arc


def test_mission_off_leaves_observations_rewards_and_the_expert_unchanged():
    atlas = synthetic_atlas(noise=0.1)
    plain = ViewpointEpisodes(atlas, "m", settings())
    tracked = ViewpointEpisodes(atlas, "m", settings(mission_track=True))
    assert (plain.global_size, plain.candidate_size) == (GLOBAL_SIZE, CANDIDATE_SIZE)
    assert (tracked.global_size, tracked.candidate_size) == (GLOBAL_SIZE, CANDIDATE_SIZE)
    plain.reset([4, 5])
    tracked.reset([4, 5])
    while not bool(plain.done.all()):
        for x, y in zip(plain.observe(), tracked.observe()):
            assert torch.equal(x, y)
        assert torch.equal(plain.expert_actions(), tracked.expert_actions())
        action = plain.expert_actions()
        r1, _ = plain.step(action)
        r2, _ = tracked.step(action)
        assert torch.equal(r1, r2)
    assert "mission_coverage" not in learn.episode_results(plain)[0]
    assert 0.0 < learn.episode_results(tracked)[0]["mission_coverage"] <= 1.0


def test_mission_on_rewards_its_coverage_and_shows_each_candidates_gain():
    atlas = synthetic_atlas(noise=0.1)
    weight = 0.5
    env = ViewpointEpisodes(atlas, "m", settings(mission_weight=weight, mission_patches=64))
    assert (env.global_size, env.candidate_size) == (GLOBAL_SIZE + 1, CANDIDATE_SIZE + 1)
    env.reset([7, 8, 9])
    start = env.mission_coverage().clone()
    assert torch.all(start > 0)                                        # the start pose's own patches
    total, surface = torch.zeros(3), env.coverage().clone()
    while not bool(env.done.all()):
        glob, cand, mask = env.observe()
        assert glob.shape[1] == env.global_size and cand.shape[2] == env.candidate_size
        assert torch.allclose(glob[:, -1], env.mission_coverage())
        gain = env.mission_gain()
        assert torch.allclose(cand[:, :, -1], gain)
        action = env.expert_actions()
        running = ~env.done
        before = env.mission_coverage().clone()
        expected = gain[torch.arange(3), action]
        reward, _ = env.step(action)
        total += reward
        assert torch.allclose((env.mission_coverage() - before)[running], expected[running], atol=1e-6)
    assert torch.allclose(total, env.coverage() - surface + weight * (env.mission_coverage() - start), atol=1e-5)


def test_the_mission_aware_expert_scores_both_gains_per_metre():
    atlas = synthetic_atlas(noise=0.1)
    env = ViewpointEpisodes(atlas, "m", settings(mission_weight=2.0, mission_patches=64))
    env.reset([11, 12])
    score = (env.candidate_gain() + 2.0 * env.mission_gain()) / env.move_cost().clamp_min(1e-6)
    score = torch.where(env.mask(), score, torch.full_like(score, -1.0))
    assert torch.equal(env.expert_actions(), score.argmax(1))


def test_mission_aware_policies_train_evaluate_and_refuse_other_inputs(tmp_path, capsys):
    path = tmp_path / "atlas.npz"
    synthetic_atlas(noise=0.1).save(path)
    common = ["--atlas", str(path), "--model", "m", "--candidates", "24", "--budget-m", "150", "--device", "cpu"]
    mission = ["--mission-weight", "0.5", "--mission-patches", "64"]
    assert learn.main(["bc", *common, *mission, "--bc-iterations", "1", "--bc-episodes", "16", "--bc-epochs", "1",
                       "--out", str(tmp_path / "run")]) == 0
    capsys.readouterr()
    blob = torch.load(tmp_path / "run" / "bc.pt", weights_only=False)
    assert blob["candidate_size"] == CANDIDATE_SIZE + 1 and blob["provenance"]["settings"]["mission_weight"] == 0.5
    assert learn.main(["evaluate", *common, *mission, "--episodes", "4", "--policy", str(tmp_path / "run" / "bc.pt"),
                       "--out", str(tmp_path / "eval.csv")]) == 0
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert 0.0 < record["mission_coverage"] <= 1.0 and record["episodes"] == 4
    with pytest.raises(SystemExit):                                    # a mission-aware policy needs its inputs
        learn.main(["evaluate", *common, "--episodes", "4", "--policy", str(tmp_path / "run" / "bc.pt"),
                    "--out", str(tmp_path / "eval2.csv")])
    with pytest.raises(ValueError):
        learn.main(["expert", *common, "--mission-weight", "-1", "--episodes", "4", "--out", str(tmp_path / "e.csv")])


# ========================================================================================================
# STRAY-PIXEL CLEANUP BEFORE THE FEATURES (clean_mask, mask_features min_patch_px)
# ========================================================================================================
def test_clean_mask_removes_small_islands_and_keeps_everything_larger():
    from autonomous.viewpoint_policy.atlas import clean_mask
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[10:50, 10:70] = 3                            # sunshield, 2,400 pixels
    mask[20:23, 30:33] = 7                            # a 9-pixel speck of sensor inside it
    mask[2:4, 2:4] = 1                                # a 4-pixel speck of mirror on empty space
    mask[55, 5:75] = 2                                # a thin 70-pixel strut of structure
    cleaned = clean_mask(mask, 50)
    assert np.all(cleaned[20:23, 30:33] == 3) and np.all(cleaned[2:4, 2:4] == 0)
    assert np.all(cleaned[55, 5:75] == 2)             # long thin parts are patches of 70: kept
    assert np.array_equal(cleaned[10:50, 10:70] == 3, np.ones((40, 60), dtype=bool))
    assert np.array_equal(clean_mask(mask, 0), mask) and cleaned.dtype == mask.dtype
    assert np.array_equal(clean_mask(mask, 5)[20:23, 30:33], mask[20:23, 30:33])   # 9 >= 5: kept


def test_mask_features_after_cleanup_lose_the_specks_only():
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[10:50, 10:70] = 3
    mask[20:23, 30:33] = 7
    plain, cleaned = mask_features(mask), mask_features(mask, min_patch_px=50)
    assert plain[3 * 6] > 0 and cleaned[3 * 6:3 * 7].tolist() == [0.0, 0.0, 0.0]     # the sensor speck is gone
    assert cleaned[3 * 2] == pytest.approx(2400 / mask.size)                          # the sunshield regains it
    assert np.array_equal(mask_features(mask, 0), plain)


# ========================================================================================================
# CHRISTIAN'S INSPECTION LEDGERS (inspection.py): reported per episode, never used
# ========================================================================================================
def synthetic_evidence(atlas, seed=5, variants=("raster", "rt", "pt")) -> InspectionEvidence:
    """Four components over seven families (the eighth outside them), most samples external, geometric masks within
    the atlas's visibility and accepted masks within those."""
    rng = np.random.default_rng(seed)
    region = np.asarray(atlas.sample_region)
    component = np.array([0, 0, 1, 1, 2, 2, 3, -1])[region]
    external = rng.random(len(region)) < 0.9
    geometric = atlas.visible & (external & (component >= 0))[None] & (rng.random(atlas.visible.shape) < 0.8)
    accepted = {v: geometric & (rng.random(geometric.shape) < p) for v, p in zip(variants, (0.5, 0.4, 0.3))}
    names = ("a", "b", "c", "d")
    targets = {name: {"geometric_fraction": 0.5, "accepted_fraction": 0.2} for name in names}
    return InspectionEvidence(np.asarray(atlas.directions), region, component, names,
                              rng.uniform(0.5, 2.0, len(region)), external, geometric, accepted, targets,
                              {"kind": "synthetic"})


def test_inspection_ledgers_are_the_area_union_over_the_views_taken():
    atlas = synthetic_atlas(noise=0.1)
    evidence = synthetic_evidence(atlas)
    names = ("rt", "pt")
    env = ViewpointEpisodes(atlas, "m", settings(variants=names), inspection=evidence)
    run(env, [3, 4, 5], lambda e: e.expert_actions())
    geometric, accepted = (x.numpy() for x in env.inspection_coverage())
    weights = evidence.weights()
    assert np.allclose(weights.sum(0), 1.0) and not weights[evidence.component < 0].any()
    subset, variant = env.subset.numpy(), env.variant.numpy()
    rows = learn.episode_results(env)
    for n in range(env.n):
        seen_g = np.zeros(atlas.visible.shape[1], dtype=bool)
        seen_a = seen_g.copy()
        for k in env.path[n]:                        # every view taken, read in its own variant
            seen_g |= evidence.geometric[subset[n, k]]
            seen_a |= evidence.accepted[names[variant[n, k]]][subset[n, k]]
        assert np.allclose(geometric[n], seen_g @ weights) and np.allclose(accepted[n], seen_a @ weights)
        assert np.all(accepted[n] <= geometric[n] + 1e-12)
        met = sum((seen_g @ weights)[c] >= 0.5 and (seen_a @ weights)[c] >= 0.2 for c in range(4))
        assert rows[n]["geometric_coverage"] == pytest.approx((seen_g @ weights).mean())
        assert rows[n]["accepted_d"] == pytest.approx((seen_a @ weights)[3])
        assert rows[n]["targets_met"] == met and rows[n]["all_targets_met"] == int(met == 4)


def test_inspection_ledgers_change_no_episode():
    atlas = synthetic_atlas(noise=0.1)
    plain = ViewpointEpisodes(atlas, "m", settings(variants=("rt",)))
    scored = ViewpointEpisodes(atlas, "m", settings(variants=("rt",)), inspection=synthetic_evidence(atlas))
    plain.reset([1, 2])
    scored.reset([1, 2])
    while not bool(plain.done.all()):
        for x, y in zip(plain.observe(), scored.observe()):
            assert torch.equal(x, y)
        action = plain.expert_actions()
        assert torch.equal(action, scored.expert_actions())
        r1, _ = plain.step(action)
        r2, _ = scored.step(action)
        assert torch.equal(r1, r2)
    for x, y in zip(learn.episode_results(plain), learn.episode_results(scored)):
        assert {key: value for key, value in y.items() if key in x} == x
        assert "geometric_coverage" in y and "geometric_coverage" not in x


def test_accepted_coverage_reads_each_view_in_its_own_variant():
    atlas = synthetic_atlas(noise=0.1)
    evidence = synthetic_evidence(atlas)
    evidence.accepted["rt"] = evidence.geometric.copy()          # every geometric sample accepted in real time
    evidence.accepted["pt"] = np.zeros_like(evidence.geometric)  # none under path tracing
    rt = ViewpointEpisodes(atlas, "m", settings(variants=("rt",)), inspection=evidence)
    pt = ViewpointEpisodes(atlas, "m", settings(variants=("pt",)), inspection=evidence)
    run(rt, [6, 7], first_allowed)
    run(pt, [6, 7], first_allowed)                               # the same views: first_allowed reads no image
    (g_rt, a_rt), (g_pt, a_pt) = rt.inspection_coverage(), pt.inspection_coverage()
    assert torch.allclose(g_rt, g_pt) and torch.allclose(a_rt, g_rt) and not bool(a_pt.any())


def test_inspection_reaches_evaluation_and_never_training(tmp_path, capsys):
    path, evidence_path = tmp_path / "atlas.npz", tmp_path / "evidence.npz"
    atlas = synthetic_atlas(noise=0.1)
    atlas.save(path)
    synthetic_evidence(atlas).save(evidence_path)
    common = ["--atlas", str(path), "--model", "m", "--candidates", "24", "--budget-m", "150", "--device", "cpu"]
    assert learn.main(["expert", *common, "--variants", "pt", "--episodes", "4", "--inspection", str(evidence_path),
                       "--out", str(tmp_path / "e.csv")]) == 0
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert 0.0 < record["geometric_coverage"] <= 1.0 and 0.0 <= record["accepted_coverage"] <= record["geometric_coverage"]
    assert record["inspection"]["sha256"] == hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    header = (tmp_path / "e.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"geometric_a", "accepted_d", "targets_met", "all_targets_met"} <= set(header)
    with pytest.raises(SystemExit):
        learn.main(["bc", *common, "--inspection", str(evidence_path), "--bc-iterations", "1", "--out",
                    str(tmp_path / "run")])


def test_inspection_evidence_is_checked_against_the_atlas_and_itself(tmp_path):
    atlas = synthetic_atlas(noise=0.1)
    evidence = synthetic_evidence(atlas)
    evidence.save(tmp_path / "evidence.npz")
    again = InspectionEvidence.load(tmp_path / "evidence.npz")
    assert np.array_equal(again.geometric, evidence.geometric) and np.array_equal(again.accepted["pt"],
                                                                                 evidence.accepted["pt"])
    assert again.components == evidence.components and again.targets == evidence.targets
    assert again.provenance["kind"] == "synthetic" and len(again.provenance["sha256"]) == 64
    with pytest.raises(ValueError):                              # built for another atlas
        ViewpointEpisodes(synthetic_atlas(directions=48, noise=0.1), "m", settings(), inspection=evidence)
    partial = synthetic_evidence(atlas, variants=("raster", "rt"))
    with pytest.raises(ValueError):                              # no accepted masks of a variant the episodes read
        ViewpointEpisodes(atlas, "m", settings(variants=("pt",)), inspection=partial)
    fields = (evidence.directions, evidence.sample_region, evidence.component, evidence.components, evidence.area_m2,
              evidence.external)
    with pytest.raises(ValueError):                              # accepted outside geometric
        InspectionEvidence(*fields, evidence.geometric, {"pt": evidence.geometric | atlas.visible}, evidence.targets)
    outside = evidence.geometric.copy()
    outside[:, np.flatnonzero(evidence.component < 0)[0]] = True
    with pytest.raises(ValueError):                              # a sample outside the components never counts
        InspectionEvidence(*fields, outside, {}, evidence.targets)


# ========================================================================================================
# CHRISTIAN'S LEDGERS AS THE REWARD (reward="geometric" or "christian")
# ========================================================================================================
def test_ledger_rewards_add_up_to_the_ledger_gain_and_the_expert_follows_them():
    atlas = synthetic_atlas(noise=0.1)
    evidence = synthetic_evidence(atlas)
    share = evidence.weights().sum(1) / len(evidence.components)
    for reward in ("geometric", "christian"):
        env = ViewpointEpisodes(atlas, "m", settings(reward=reward, variants=("rt",)), inspection=evidence,
                                report=False)
        env.reset([3, 4])
        start, total = env.reward_coverage().clone(), torch.zeros(2)
        while not bool(env.done.all()):
            gain, cost = env.candidate_gain(), env.move_cost()
            score = torch.where(env.mask(), gain / cost.clamp_min(1e-6), torch.full_like(gain, -1.0))
            action = env.expert_actions()
            useful = score.max(1).values > 0                     # the most new ledger per metre
            assert torch.equal(action[useful], score.argmax(1)[useful])
            running, before = ~env.done, env.reward_coverage().clone()
            expected = gain[torch.arange(2), action]
            reward_now, _ = env.step(action)
            assert torch.allclose(reward_now[running], (env.reward_coverage() - before)[running], atol=1e-6)
            assert torch.allclose(reward_now[running], expected[running], atol=1e-5)
            total += reward_now
        assert torch.allclose(total, env.reward_coverage() - start, atol=1e-5)
        subset = env.subset.numpy()
        for n in range(2):                                       # the raster masks, whichever image was read
            seen_g = np.zeros(atlas.visible.shape[1], dtype=bool)
            seen_a = seen_g.copy()
            for k in env.path[n]:
                seen_g |= evidence.geometric[subset[n, k]]
                seen_a |= evidence.accepted["raster"][subset[n, k]]
            value = seen_g @ share if reward == "geometric" else 0.5 * (seen_g @ share + seen_a @ share)
            assert env.reward_coverage()[n].item() == pytest.approx(value, abs=1e-6)


def test_the_parts_reward_is_the_default_and_unchanged_by_the_evidence():
    atlas = synthetic_atlas(noise=0.1)
    plain = ViewpointEpisodes(atlas, "m", settings())
    with_evidence = ViewpointEpisodes(atlas, "m", settings(), inspection=synthetic_evidence(atlas), report=False)
    assert EpisodeSettings().reward == "parts" and not with_evidence.ledger_reward and with_evidence.inspection is None
    assert torch.equal(run(plain, [8, 9], lambda e: e.expert_actions()),
                       run(with_evidence, [8, 9], lambda e: e.expert_actions()))
    with pytest.raises(ValueError):
        EpisodeSettings(reward="area")
    with pytest.raises(ValueError):                              # a ledger reward needs the evidence
        ViewpointEpisodes(atlas, "m", settings(reward="geometric"))
    with pytest.raises(ValueError):                              # and the accepted masks it counts
        ViewpointEpisodes(atlas, "m", settings(reward="christian", reward_accepted_variant="dr0"),
                          inspection=synthetic_evidence(atlas))


def test_ledger_rewards_train_from_the_command_line(tmp_path, capsys):
    path, evidence_path = tmp_path / "atlas.npz", tmp_path / "evidence.npz"
    atlas = synthetic_atlas(noise=0.1)
    atlas.save(path)
    synthetic_evidence(atlas).save(evidence_path)
    common = ["--atlas", str(path), "--model", "m", "--candidates", "24", "--budget-m", "150", "--device", "cpu"]
    assert learn.main(["bc", *common, "--reward", "christian", "--inspection", str(evidence_path), "--bc-iterations",
                       "1", "--bc-episodes", "16", "--bc-epochs", "1", "--out", str(tmp_path / "run")]) == 0
    capsys.readouterr()
    blob = torch.load(tmp_path / "run" / "bc.pt", weights_only=False)
    assert blob["provenance"]["settings"]["reward"] == "christian"
    assert learn.main(["evaluate", *common, "--variants", "pt", "--episodes", "4", "--policy",
                       str(tmp_path / "run" / "bc.pt"), "--inspection", str(evidence_path),
                       "--out", str(tmp_path / "e.csv")]) == 0
    assert 0.0 < json.loads(capsys.readouterr().out.strip().splitlines()[-1])["geometric_coverage"] <= 1.0
    with pytest.raises(SystemExit):                              # no ledger without the evidence
        learn.main(["bc", *common, "--reward", "geometric", "--bc-iterations", "1", "--out", str(tmp_path / "r2")])


# ========================================================================================================
# PATH EFFICIENCY: EARLY-WEIGHTED REWARD, TWO-VIEW EXPERT, NEAREST LIKELY CHOICE, SCORES PART-WAY
# ========================================================================================================
def trace(env, seeds, chooser):
    """Fly episodes with chooser; per step the rewards, and per episode the (travel, coverage) after every view."""
    env.reset(seeds)
    points = [[(0.0, float(env.coverage()[n]))] for n in range(env.n)]
    rewards = []
    while not bool(env.done.all()):
        running = ~env.done
        reward, _ = env.step(chooser(env))
        rewards.append(reward)
        for n in torch.nonzero(running).flatten().tolist():
            points[n].append((float(env.travel[n]), float(env.coverage()[n])))
    return torch.stack(rewards), points


def test_early_weight_values_each_view_by_the_budget_left_and_at_one_returns_the_area_under_coverage():
    atlas, seeds = synthetic_atlas(), [1, 2, 3, 4]
    plain = ViewpointEpisodes(atlas, "m", settings())
    plain_rewards, points = trace(plain, seeds, first_allowed)
    budget = settings().travel_budget_m
    for weight in (0.5, 1.0):
        env = ViewpointEpisodes(atlas, "m", settings(early_weight=weight))
        rewards, again = trace(env, seeds, first_allowed)
        assert again == points                                   # the same episodes: only what a view is worth
        for n in range(len(seeds)):
            for t, (travel, _) in enumerate(points[n][1:]):
                factor = (1 - weight) + weight * (budget - travel) / budget
                assert float(rewards[t, n]) == pytest.approx(float(plain_rewards[t, n]) * factor, abs=1e-6)
    # weight 1: the return is the area under the coverage-against-travel curve over the budget, less the start's
    for n in range(len(seeds)):
        steps = points[n] + [(budget, points[n][-1][1])]
        area = sum(c * (steps[i + 1][0] - d) for i, (d, c) in enumerate(steps[:-1]))
        assert float(rewards[:, n].sum()) == pytest.approx(area / budget - points[n][0][1], abs=1e-5)


def test_the_early_weighted_expert_follows_the_weighted_reward_and_values_are_checked():
    env = ViewpointEpisodes(synthetic_atlas(noise=0.2), "m", settings(early_weight=0.7))
    env.reset(list(range(12)))
    arange = torch.arange(env.n)
    while not bool(env.done.all()):                          # the expert's weighted gain of its choice is the reward
        running = ~env.done
        action = env.expert_actions()
        cost = env.move_cost()[arange, action]
        expected = env.candidate_gain()[arange, action] * env.early_factor(env.budget - cost)
        reward, _ = env.step(action)
        assert torch.allclose(reward[running], expected[running], atol=1e-6)
    for bad in ({"early_weight": -0.1}, {"early_weight": 1.5}, {"early_weight": float("nan")},
                {"expert_lookahead": 3}, {"expert_lookahead": 2, "mission_weight": 0.5}):
        with pytest.raises(ValueError):
            settings(**bad)


def best_two_view_first(env, n):
    """Brute force on copies of the episode (env holds one): of the greedy expert's best LOOKAHEAD_CANDIDATES first
    views, the one whose best reachable second view gives the most reward over both moves' metres."""
    import copy

    from autonomous.viewpoint_policy.env import LOOKAHEAD_CANDIDATES

    gain = env.candidate_gain()[0]
    cost = env.move_cost()[0]
    if env.settings.early_weight > 0:
        gain = gain * env.early_factor(env.budget[0] - cost)
    score = torch.where(env.mask()[0], gain / cost, torch.full_like(gain, -1.0))
    best, best_value = None, -float("inf")
    for first in score.topk(LOOKAHEAD_CANDIDATES).indices.tolist():
        if score[first] <= -1.0:
            continue
        after_first = copy.deepcopy(env)
        reward_1, _ = after_first.step(torch.tensor([first]))
        values = []
        for second in torch.nonzero(after_first.mask()[0]).flatten().tolist():
            after_second = copy.deepcopy(after_first)
            reward_2, _ = after_second.step(torch.tensor([second]))
            values.append(float(reward_1[0] + reward_2[0]) / float(cost[first] + after_first.move_cost()[0, second]))
        value = max(values) if values else float(reward_1[0]) / float(cost[first])
        if value > best_value + 1e-9:
            best, best_value = first, value
    return best


@pytest.mark.parametrize("early_weight", [0.0, 0.5])
def test_the_two_view_expert_picks_the_first_view_of_the_best_two_view_sequence(early_weight):
    atlas = synthetic_atlas(noise=0.2)
    picks, greedy_differs = 0, 0
    for seed in range(6):
        env = ViewpointEpisodes(atlas, "m", settings(expert_lookahead=2, early_weight=early_weight))
        greedy = ViewpointEpisodes(atlas, "m", settings(early_weight=early_weight))
        env.reset([seed])
        greedy.reset([seed])
        for _ in range(3):                                    # a few decisions into each episode
            if bool(env.done.all()):
                break
            choice = int(env.expert_actions()[0])
            assert choice == best_two_view_first(env, 0)
            greedy_differs += int(choice != int(greedy.expert_actions()[0]))
            env.step(torch.tensor([choice]))
            greedy.step(torch.tensor([choice]))
            picks += 1
    assert picks >= 12 and greedy_differs >= 1               # it is not the greedy expert under another name


def test_the_nearest_likely_choice_and_the_scores_part_way_through_the_budget():
    atlas = synthetic_atlas(noise=0.1)
    env = ViewpointEpisodes(atlas, "m", settings())
    env.reset([5, 6])
    glob, cand, mask = env.observe()
    probabilities = torch.zeros(mask.shape)
    allowed = [torch.nonzero(mask[n]).flatten() for n in range(2)]
    for n in range(2):                                         # the farthest allowed is the most likely
        order = allowed[n][torch.argsort(env.move_cost()[n, allowed[n]], descending=True)]
        probabilities[n, order[0]], probabilities[n, order[1]], probabilities[n, order[2]] = 0.5, 0.3, 0.2
    near = learn.near_choice(env, probabilities, mask, 0.5)   # 0.3 >= 0.25 qualifies, 0.2 does not
    for n in range(2):
        order = allowed[n][torch.argsort(env.move_cost()[n, allowed[n]], descending=True)]
        assert int(near[n]) == int(order[1])
        assert int(learn.near_choice(env, probabilities, mask, 1.0)[n]) == int(order[0])
        assert int(learn.near_choice(env, probabilities, mask, 0.3)[n]) == int(order[2])
    # The scores at each share of the budget: the coverage after the last view within it, from the same episodes.
    rows = learn.evaluate(env, None, 8, expert=True)
    _, points = trace(env, learn.EVAL_SEEDS + np.arange(8), lambda e: e.expert_actions())
    budget = settings().travel_budget_m
    for row, steps in zip(rows, points):
        for share in learn.EVAL_CHECKPOINTS:
            expected = [c for d, c in steps if d <= share * budget][-1]
            assert row[f"coverage_at_{round(100 * share)}"] == pytest.approx(expected, abs=1e-6)
        assert row["coverage_at_25"] <= row["coverage_at_85"] <= row["coverage"] + 1e-9
    policy = SetPolicy(16, env.global_size, env.candidate_size)
    plain = learn.evaluate(env, policy, 8)
    nearest = learn.evaluate(env, policy, 8, near_ratio=0.5)
    assert [r["seed"] for r in plain] == [r["seed"] for r in nearest]
    assert learn.evaluate(env, policy, 8, near_ratio=1.0) == plain       # ratio 1: the most likely, as without it
    assert nearest != plain                                              # a wider choice flies other paths
    with pytest.raises(ValueError):
        learn.evaluate(env, None, 4, expert=True, near_ratio=0.5)
    with pytest.raises(ValueError):
        learn.evaluate(env, policy, 4, near_ratio=1.5)


def test_path_options_reach_training_and_evaluation_from_the_command_line(tmp_path, capsys):
    atlas_path = tmp_path / "atlas.npz"
    synthetic_atlas(noise=0.1).save(atlas_path)
    task = ["--atlas", str(atlas_path), "--model", "m", "--candidates", "24", "--budget-m", "150", "--device", "cpu"]
    assert learn.main(["bc", *task, "--early-weight", "0.5", "--expert-lookahead", "2", "--bc-iterations", "1",
                       "--bc-episodes", "8", "--bc-epochs", "1", "--out", str(tmp_path / "run")]) == 0
    settings_used = json.loads((tmp_path / "run" / "bc.json").read_text(encoding="utf-8"))["settings"]
    assert settings_used["early_weight"] == 0.5 and settings_used["expert_lookahead"] == 2
    capsys.readouterr()
    assert learn.main(["evaluate", *task, "--policy", str(tmp_path / "run" / "bc.pt"), "--episodes", "4",
                       "--near-ratio", "0.5", "--out", str(tmp_path / "eval.csv")]) == 0
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert record["near_ratio"] == 0.5
    header = (tmp_path / "eval.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {f"coverage_at_{round(100 * s)}" for s in learn.EVAL_CHECKPOINTS} <= set(header)
    for bad in (["bc", *task, "--near-ratio", "0.5", "--out", str(tmp_path / "x")],
                ["evaluate", *task, "--policy", str(tmp_path / "run" / "bc.pt"), "--near-ratio", "2",
                 "--out", str(tmp_path / "y.csv")]):
        with pytest.raises(SystemExit):
            learn.main(bad)


def test_a_move_that_doubles_back_pays_for_its_turn_and_the_expert_weighs_it():
    atlas, seeds = synthetic_atlas(noise=0.2), [1, 2, 3]
    plain_rewards, points = trace(ViewpointEpisodes(atlas, "m", settings()), seeds, first_allowed)
    env = ViewpointEpisodes(atlas, "m", settings(backtrack_weight=0.02))
    rewards, again = trace(env, seeds, first_allowed)
    assert again == points                                     # the same flights: only the reward changes
    turned = 0
    for n in range(len(seeds)):                                # the turn at each pose, from the poses' unit vectors
        d = env.cand_directions[n].numpy().astype(np.float64)[env.path[n]]
        for t in range(len(d) - 1):
            expected = 0.0
            if t >= 1:
                a, b, c = d[t - 1], d[t], d[t + 1]
                arriving, leaving = (a @ b) * b - a, c - (b @ c) * b
                cosine = arriving @ leaving / (np.linalg.norm(arriving) * np.linalg.norm(leaving))
                expected = 0.02 * max(0.0, -cosine)
                turned += int(cosine < -0.5)
            assert float(plain_rewards[t, n] - rewards[t, n]) == pytest.approx(expected, abs=1e-5)
    assert turned >= 1                                         # some moves in these flights double back
    env.reset(list(range(12)))                                 # the expert's choice pays its gain less its turn
    arange = torch.arange(env.n)
    while not bool(env.done.all()):
        running = ~env.done
        action = env.expert_actions()
        expected = env.candidate_gain()[arange, action] - env.turn_cost()[arange, action]
        reward, _ = env.step(action)
        assert torch.allclose(reward[running], expected[running], atol=1e-6)
    for bad in ({"backtrack_weight": -0.1}, {"backtrack_weight": float("inf")},
                {"backtrack_weight": 0.01, "expert_lookahead": 2}):
        with pytest.raises(ValueError):
            settings(**bad)


def test_a_budget_range_draws_each_episodes_budget_and_keeps_every_other_draw():
    atlas, seeds = synthetic_atlas(), list(range(20))
    fixed = ViewpointEpisodes(atlas, "m", settings())
    ranged = ViewpointEpisodes(atlas, "m", settings(budget_range=(60.0, 240.0)))
    fixed.reset(seeds)
    ranged.reset(seeds)
    assert torch.equal(fixed.subset, ranged.subset) and torch.equal(fixed.rotation, ranged.rotation)
    assert torch.equal(fixed.cand_features, ranged.cand_features)
    budgets = ranged.start_budget.clone()
    assert bool(((budgets >= 60.0) & (budgets <= 240.0)).all()) and len(set(budgets.tolist())) == len(seeds)
    again = ViewpointEpisodes(atlas, "m", settings(budget_range=(60.0, 240.0)))
    again.reset(seeds)
    assert torch.equal(again.start_budget, budgets)
    glob, _, _ = ranged.observe()                              # the budget left, in the nominal budget's units
    assert torch.allclose(glob[:, 0], budgets / settings().travel_budget_m)
    run(ranged, seeds, first_allowed)                          # each episode flies its own budget out
    assert bool((ranged.travel <= budgets + 1e-3).all()) and not bool(ranged.mask().any())
    assert float(ranged.travel.max() - ranged.travel.min()) > 50.0
    for bad in ((0.0, 100.0), (200.0, 100.0), (100.0,), "100", (100.0, float("nan"))):
        with pytest.raises(ValueError):
            settings(budget_range=bad)


def test_distance_and_tour_choices_trade_probability_for_metres():
    import itertools

    env = ViewpointEpisodes(synthetic_atlas(noise=0.1), "m", settings())
    env.reset([5, 6, 7])
    glob, cand, mask = env.observe()
    probabilities = torch.softmax(torch.randn(mask.shape, generator=torch.Generator().manual_seed(1)), 1) * mask
    probabilities = probabilities / probabilities.sum(1, keepdim=True)
    cost = env.move_cost()
    for weight in (0.0, 0.05, 1.0):
        choice = learn.distance_choice(env, probabilities, mask, weight)
        for n in range(env.n):
            allowed = torch.nonzero(mask[n]).flatten().tolist()
            best = max(allowed, key=lambda k: math.log(float(probabilities[n, k])) - weight * float(cost[n, k]))
            assert int(choice[n]) == best
    for horizon in (1, 2, 3, 4):
        choice = learn.tour_choice(env, probabilities, mask, horizon)
        for n in range(env.n):
            allowed = torch.nonzero(mask[n]).flatten().tolist()
            top = sorted(allowed, key=lambda k: -float(probabilities[n, k]))[:horizon]

            def length(order):
                steps = zip(order, order[1:])
                return float(cost[n, order[0]]) + sum(
                    float(env.angle[n, a, b]) * env.atlas.standoff_m + env.settings.view_cost_m for a, b in steps)
            assert int(choice[n]) == min(itertools.permutations(top), key=length)[0]
    assert torch.equal(learn.tour_choice(env, probabilities, mask, 1), probabilities.argmax(1))
    policy = SetPolicy(16, env.global_size, env.candidate_size)
    plain = learn.evaluate(env, policy, 8)
    for options in ({"distance_weight": 0.05}, {"tour_horizon": 3}):
        rows = learn.evaluate(env, policy, 8, **options)
        assert [r["seed"] for r in rows] == [r["seed"] for r in plain] and rows != plain
    assert learn.evaluate(env, policy, 8, distance_weight=0.0, tour_horizon=1) == plain
    for bad in ({"distance_weight": 0.05, "tour_horizon": 2}, {"near_ratio": 0.5, "distance_weight": 0.05},
                {"distance_weight": -1.0}, {"tour_horizon": 0}):
        with pytest.raises(ValueError):
            learn.evaluate(env, policy, 4, **bad)
    with pytest.raises(ValueError):
        learn.evaluate(env, None, 4, expert=True, tour_horizon=2)


def test_the_second_set_of_path_options_reaches_the_command_line(tmp_path, capsys):
    atlas_path = tmp_path / "atlas.npz"
    synthetic_atlas(noise=0.1).save(atlas_path)
    task = ["--atlas", str(atlas_path), "--model", "m", "--candidates", "24", "--budget-m", "150", "--device", "cpu"]
    assert learn.main(["bc", *task, "--backtrack-weight", "0.01", "--budget-range", "100", "200", "--bc-iterations",
                       "1", "--bc-episodes", "8", "--bc-epochs", "1", "--out", str(tmp_path / "run")]) == 0
    used = json.loads((tmp_path / "run" / "bc.json").read_text(encoding="utf-8"))["settings"]
    assert used["backtrack_weight"] == 0.01 and list(used["budget_range"]) == [100.0, 200.0]
    for options in (["--distance-weight", "0.05"], ["--tour-horizon", "3"]):
        capsys.readouterr()
        assert learn.main(["evaluate", *task, "--policy", str(tmp_path / "run" / "bc.pt"), "--episodes", "4", *options,
                           "--out", str(tmp_path / "eval.csv")]) == 0
        record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert record["distance_weight"] == (0.05 if "--distance-weight" in options else 0.0)
        assert record["tour_horizon"] == (3 if "--tour-horizon" in options else 1)
    policy = str(tmp_path / "run" / "bc.pt")
    for bad in (["bc", *task, "--tour-horizon", "2", "--out", str(tmp_path / "x")],
                ["evaluate", *task, "--policy", policy, "--budget-range", "100", "200",
                 "--out", str(tmp_path / "y.csv")],
                ["evaluate", *task, "--policy", policy, "--near-ratio", "0.5", "--tour-horizon", "2",
                 "--out", str(tmp_path / "z.csv")]):
        with pytest.raises(SystemExit):
            learn.main(bad)
