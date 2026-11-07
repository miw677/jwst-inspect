"""Our viewpoint policy as his loop's chooser (vp_producer), on the synthetic atlas in his format: the start at the
view nearest the inspector, the capture at each view reached, the policy's own choice from the views taken (their
features from the mission's images), the return when the episode admits nothing, and his ledger's argmax rule. Needs
the viewpoint policy package (autonomous.viewpoint_policy) on PYTHONPATH; skipped without it."""
from dataclasses import asdict
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("autonomous.viewpoint_policy.env")

import torch  # noqa: E402

import cnav_task as T  # noqa: E402
from autonomous.viewpoint_policy.atlas import FEATURE_SIZE, mask_features  # noqa: E402
from autonomous.viewpoint_policy.policy import SetPolicy  # noqa: E402
from cnav_env import CnavEpisodes, cnav_atlas, cnav_settings  # noqa: E402
from test_cnav_task_env import synthetic_atlas  # noqa: E402
from vp_producer import VPProducer, build_producer  # noqa: E402

RGB = np.zeros((16, 20, 3), np.uint8)


def blob_mask():
    mask = np.zeros((16, 20), dtype=np.uint8)
    mask[4:12, 5:15] = 2                                   # one family's blob: what every capture shows here
    return mask


def make(tmp_path, seed=5):
    task = T.Task(synthetic_atlas(tmp_path / "a"))
    features = {"m": {"raster": np.random.default_rng(1).random((24, FEATURE_SIZE)).astype(np.float32)}}
    episodes = CnavEpisodes(task, cnav_atlas(task, features), "m", cnav_settings(task), "cpu")
    torch.manual_seed(3)
    policy = SetPolicy(32).eval()
    state = {"last_view": None}
    producer = VPProducer(task, episodes, policy, lambda rgb: {"mask": blob_mask()}, seed=seed,
                          position=lambda: task.positions[7] + 0.1, last_view=lambda: state["last_view"])
    return task, episodes, policy, producer, state


def decide(producer, actions, tick):
    """One forward as his controller asks it: 194 (here views + 2) probabilities summing to 1, dispatched by argmax."""
    out = producer(b"his-observation", control_tick=tick, nav_identity={})
    p = np.frombuffer(out["probabilities_f32_LE"], dtype="<f4")
    assert len(p) == actions and abs(float(np.sum(p, dtype=np.float64)) - 1.0) < 1e-5 and bool((p >= 0).all())
    assert len(out["forward_receipt_sha256"]) == 64
    return int(np.argmax(p)), p


def test_the_chooser_starts_near_the_inspector_captures_each_view_and_reads_its_images(tmp_path):
    task, episodes, policy, producer, state = make(tmp_path)
    views = len(task.positions)
    action, p = decide(producer, views + 2, 100)
    assert action == 7 and p[7] == 1.0                      # the view nearest the inspector starts the episode
    assert int(episodes.subset[0, 0]) == 7
    state["last_view"] = 7
    assert decide(producer, views + 2, 110)[0] == views     # arrived: capture
    features = producer.take_view(7, RGB)
    assert np.allclose(features, mask_features(blob_mask()), atol=1e-6)
    assert torch.allclose(episodes.cand_features[0, 0], torch.as_tensor(mask_features(blob_mask())), atol=1e-6)
    flown = [7]
    for tick in range(200, 20000, 100):
        if bool(episodes.done[0]):
            assert decide(producer, views + 2, tick)[0] == views + 1      # nothing admitted: return home
            break
        glob, cand, allowed = episodes.observe()            # the policy's own choice from this state
        with torch.no_grad():
            logits, _ = policy(glob, cand, allowed)
        expected = np.zeros(views + 2)
        expected[episodes.subset[0].numpy()] = torch.softmax(logits, 1)[0].double().numpy()
        action, p = decide(producer, views + 2, tick)
        assert action == int(np.argmax(expected.astype("<f4"))) and action not in flown
        assert np.allclose(p, expected / expected.sum(), atol=1e-6)
        flown.append(action)
        state["last_view"] = action
        assert decide(producer, views + 2, tick + 50)[0] == views
        producer.take_view(action, RGB)
    else:
        pytest.fail("the episode never ended")
    path = episodes.subset[0, torch.as_tensor(episodes.path[0])].tolist()
    assert path == flown and len(producer.records) == producer.state["forwards"] == 2 * len(flown) + 1


def test_an_abandoned_view_is_not_captured_and_the_next_choice_is_another(tmp_path):
    task, episodes, policy, producer, state = make(tmp_path)
    views = len(task.positions)
    decide(producer, views + 2, 100)
    state["last_view"] = 7
    decide(producer, views + 2, 110)
    producer.take_view(7, RGB)
    first = decide(producer, views + 2, 200)[0]
    second = decide(producer, views + 2, 300)[0]            # asked again before arriving (his skip rule)
    assert first < views and second < views and second not in (first, 7)
    with pytest.raises(ValueError, match="dispatched"):
        producer.take_view(first, RGB)


def test_the_builder_reads_the_policys_settings_and_refuses_mixed_members(tmp_path):
    folder = synthetic_atlas(tmp_path / "a")
    task = T.Task(folder)
    features = tmp_path / "features.npz"
    np.savez(features, **{"features__m__raster": np.random.default_rng(1).random((24, FEATURE_SIZE)).astype(np.float32)})
    settings = cnav_settings(task)
    paths = []
    for seed, changed in ((1, {}), (2, {}), (3, {"kernel_deg": 35.0})):
        torch.manual_seed(seed)
        path = tmp_path / f"p{seed}.pt"
        torch.save(SetPolicy(32).checkpoint(settings={**asdict(settings), **changed}), path)
        paths.append(path)
    stub = lambda rgb: {"mask": blob_mask()}
    producer = build_producer(folder, features, "m", paths[:2], tmp_path / "unused.pt", seed=5, segmenter=stub,
                              position=lambda: task.positions[7], last_view=lambda: None)
    assert producer.episodes.settings.travel_budget_m == settings.travel_budget_m
    assert len(producer.policy.members) == 2
    with pytest.raises(ValueError, match="same episodes"):
        build_producer(folder, features, "m", [paths[0], paths[2]], tmp_path / "unused.pt", seed=5, segmenter=stub,
                       position=lambda: task.positions[7], last_view=lambda: None)
