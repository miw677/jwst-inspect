"""CPU tests of his task model (cnav_task) and its episodes for our policy trainers (cnav_env), on a small synthetic
atlas in his format. The cnav_env tests need the viewpoint policy package (autonomous.viewpoint_policy) on PYTHONPATH
and are skipped without it."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cnav_task as T  # noqa: E402


def synthetic_atlas(folder: Path, views=24, samples_per=40, seed=0) -> Path:
    rng = np.random.default_rng(seed)
    center = np.array([0.0, 0.0, 5.0])
    az = rng.uniform(0, 2 * np.pi, views)
    el = rng.uniform(-1.2, 1.2, views)
    positions = center + 18.9 * np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    groups = np.repeat(np.arange(4), samples_per)
    weights = rng.uniform(0.5, 1.5, len(groups))
    visibility = rng.random((views, len(groups))) < 0.15
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "atlas.npz", positions=positions, aims=np.tile(center, (views, 1)) + rng.normal(0, 1, (views, 3)),
             visibility=visibility, points=rng.normal(size=(len(groups), 3)), sample_groups=groups.astype(np.int32),
             sample_weights=weights, external=np.ones(len(groups), bool),
             denominators=np.array([weights[groups == g].sum() for g in range(4)]),
             center=center.astype(np.float32), radius=np.float64(18.9), home=positions[3])
    config = {"components": [{"id": f"c{g}", "target_fraction": 0.5} for g in range(4)],
              "flight": {"cruise_mps": 0.1, "max_acceleration_mps2": 0.01, "settle_time_approx_s": 12.0,
                         "capture_dwell_s": 4.0, "max_time_s": 3000.0, "max_decisions": 10}}
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def test_move_time_trapezoid_and_triangle():
    # cruise 0.1 m/s reached after 10 s and 0.5 m; 1 m of ramps in all
    assert np.isclose(T.move_time(10.0), 10.0 / 0.1 + 10.0)
    assert np.isclose(T.move_time(0.25), 2 * np.sqrt(0.25 / 0.01))
    assert np.isclose(T.move_time(1.0), 1.0 / 0.1 + 10.0)                       # the two profiles meet


def test_task_coverage_and_greedy(tmp_path):
    task = T.Task(synthetic_atlas(tmp_path / "a"))
    assert task.home == 3 and task.move_s.shape == (24, 24) and np.allclose(np.diag(task.move_s), 0)
    union = task.coverage(task.visible.any(0))
    assert np.all(union <= 1 + 1e-12) and np.all(union > 0)
    result = task.greedy(3000.0)
    assert result["route"][0] == task.home and len(set(result["route"])) == len(result["route"])
    assert result["views"] <= 10 and result["mission_s"] <= 3000.0 + 1e-6
    covered = task.visible[result["route"]].any(0)
    assert np.isclose(result["mean"], task.coverage(covered).mean())


def test_episodes_follow_his_time_rule(tmp_path):
    pytest.importorskip("autonomous.viewpoint_policy.env")
    import torch
    from cnav_env import CnavEpisodes, cnav_atlas, cnav_episode_results, cnav_settings
    task = T.Task(synthetic_atlas(tmp_path / "a"))
    features = {"m": {"raster": np.random.default_rng(1).random((24, 24)).astype(np.float32)}}
    env = CnavEpisodes(task, cnav_atlas(task, features), "m", cnav_settings(task), "cpu")
    env.reset(np.arange(8))
    while not bool(env.done.all()):
        mask = env.mask()
        cost = env.move_cost() + env.home_cost()
        assert bool((cost[mask] <= env.budget[:, None].expand_as(cost)[mask] + 1e-4).all())   # every admissible view
        assert bool((env.steps[mask.any(1)] < task.max_decisions).all())                     # can still return home
        before, running = env.coverage().clone(), ~env.done
        reward, _ = env.step(env.expert_actions())
        assert torch.allclose(reward[running], (env.coverage() - before)[running], atol=1e-6)
        assert bool((reward[~running] == 0).all())
    rows = cnav_episode_results(env)
    assert len(rows) == 8 and all(r["mission_s"] <= task.config["flight"]["max_time_s"] + 1e-3 for r in rows)
    weighted = [task.coverage(task.visible[[int(p) for p in r["poses"].split()]].any(0)).mean() for r in rows]
    assert np.allclose([r["coverage"] for r in rows], weighted, atol=1e-5)
