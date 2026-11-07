"""loop_vp's two hooks into his loop, with a stand-in for oa.loop that makes his loop's calls in his order (the
producer from oa.oldstack.load_policy_producer, then per view: a decision, the arrival, the capture decision, the
actor's capture of the science image, the commit, the next decision): our producer chooses, every committed image
reaches it, and the decisions and views read are written beside his logs. Needs the viewpoint policy package."""
from dataclasses import asdict
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("autonomous.viewpoint_policy.env")

import torch  # noqa: E402

import cnav_task as T  # noqa: E402
import loop_vp  # noqa: E402
import vp_producer  # noqa: E402
from autonomous.viewpoint_policy.atlas import FEATURE_SIZE, mask_features  # noqa: E402
from autonomous.viewpoint_policy.policy import SetPolicy  # noqa: E402
from cnav_env import cnav_settings  # noqa: E402
from test_cnav_task_env import synthetic_atlas  # noqa: E402
from test_vp_producer import RGB, blob_mask  # noqa: E402


def his_loop(folder, calls):
    """A stand-in for oa.loop: his module layout and his call order, on the synthetic atlas."""
    S = types.SimpleNamespace(ATLAS_DIR=folder, load_policy_producer=lambda device: None)
    task = T.Task(folder)

    def build(args, plant, producer):
        actor = types.SimpleNamespace(capture=lambda rgb, *more: calls.append(("his capture", rgb.shape)))
        port = types.SimpleNamespace(last_view=-1)
        nav = types.SimpleNamespace(actor=port, _lease={"n": types.SimpleNamespace(position_J_m=task.positions[7])},
                                    commit_science=lambda request_id, *, success, evidence: {"failure": None})
        return nav, actor, None, None

    def main(argv):
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir()
        producer = S.load_policy_producer("cpu")
        nav, actor, _, _ = L.build(None, None, producer)
        for _ in range(3):
            out_ = producer(b"", control_tick=100 + len(calls), nav_identity={})
            view = int(np.argmax(np.frombuffer(out_["probabilities_f32_LE"], dtype="<f4")))
            calls.append(("go", view))
            nav.actor.last_view = view                      # his actor's arrival
            out_ = producer(b"", control_tick=101 + len(calls), nav_identity={})
            calls.append(("decision", int(np.argmax(np.frombuffer(out_["probabilities_f32_LE"], dtype="<f4")))))
            actor.capture(RGB, None, None, "acq", "sha", None)
            nav.commit_science(f"r{view}", success=True, evidence={})
        return 0

    L = types.SimpleNamespace(S=S, build=build, main=main)
    return L


def test_his_loop_flies_our_producer_and_hands_it_every_committed_image(tmp_path, monkeypatch):
    folder = synthetic_atlas(tmp_path / "a")
    task = T.Task(folder)
    features = tmp_path / "features.npz"
    np.savez(features, **{"features__m__raster": np.random.default_rng(1).random((24, FEATURE_SIZE)).astype(np.float32)})
    torch.manual_seed(3)
    policy = tmp_path / "ppo.pt"
    torch.save(SetPolicy(32).checkpoint(settings=asdict(cnav_settings(task))), policy)
    calls = []
    L = his_loop(folder, calls)
    monkeypatch.setitem(sys.modules, "oa", types.SimpleNamespace(loop=L))
    monkeypatch.setitem(sys.modules, "oa.loop", L)
    monkeypatch.setattr(vp_producer, "VIEWS", 24)          # the synthetic atlas's views stand for his 192
    built = vp_producer.build_producer

    def with_stub_segmenter(*args, **named):
        return built(*args, **named, segmenter=lambda rgb: {"mask": blob_mask()})
    monkeypatch.setattr(vp_producer, "build_producer", with_stub_segmenter)
    out = tmp_path / "run"
    assert loop_vp.main(["--vp-policy", str(policy), "--vp-features", str(features), "--vp-model", "m",
                         "--vp-segmenter", str(tmp_path / "unused.pt"), "--out", str(out), "--arm", "camera"]) == 0
    flown = [view for kind, view in calls if kind == "go"]
    assert flown[0] == 7 and len(set(flown)) == 3                          # the start nearest, then the policy's
    assert [view for kind, view in calls if kind == "decision"] == [24] * 3   # each arrival: the capture
    assert [kind for kind, _ in calls].count("his capture") == 3
    views = [json.loads(line) for line in (out / "vp_views.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [v["view"] for v in views] == flown
    assert all(np.allclose(v["features"], mask_features(blob_mask()), atol=1e-6) for v in views)
    decisions = [json.loads(line) for line in (out / "vp_decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(decisions) == 6 and decisions[0]["why"].startswith("start")
