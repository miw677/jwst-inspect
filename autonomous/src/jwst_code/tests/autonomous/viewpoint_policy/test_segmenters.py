"""The segmenter the atlas features and the flights read their images with (segmenters.py): one checkpoint, or a
flip-averaged ensemble listed in a manifest, computed as the ensembles are scored."""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from autonomous.viewpoint_policy.segmenters import FLIPS, MANIFEST_SCHEMA, FlipEnsemble, load_segmenter  # noqa: E402


def test_the_flip_ensemble_is_the_mean_probability_over_members_and_flips():
    torch.manual_seed(0)
    nets = [torch.nn.Conv2d(3, 5, 3, padding=1).eval() for _ in range(2)]
    x = torch.randn(1, 3, 12, 16)
    with torch.no_grad():
        probs = []
        for net in nets:
            for dims in FLIPS:
                p = torch.softmax(net(torch.flip(x, dims) if dims else x), 1)
                probs.append(torch.flip(p, dims) if dims else p)
        assert torch.allclose(FlipEnsemble(nets)(x), torch.log(torch.stack(probs).mean(0)), atol=1e-6)
        one = torch.nn.Conv2d(3, 5, 1).eval()                         # 1x1: commutes with every flip
        assert torch.allclose(FlipEnsemble([one])(x), torch.log_softmax(one(x), 1), atol=1e-5)
        plain = torch.log(torch.stack([torch.softmax(net(x), 1) for net in nets]).mean(0))
        assert torch.allclose(FlipEnsemble(nets, flips=False)(x), plain, atol=1e-6)


def manifest(tmp_path, members, schema=MANIFEST_SCHEMA):
    path = tmp_path / "ensemble.json"
    path.write_text(json.dumps({"schema": schema, "members": [str(m) for m in members], "flips": True}))
    return path


def test_an_ensemble_manifest_loads_its_members_as_one_segmenter(tmp_path):
    from G2_benchmark.models import infer
    from interface.group2.component_gt import FAMILY_IDS

    meta = {"classes": FAMILY_IDS, "input": infer.input_contract("native") | {"resolution": [16, 12]},
            "logit_bias": [0.0] * 10}
    torch.manual_seed(1)
    nets = {f"m{k}": torch.nn.Conv2d(3, 10, 3, padding=1).eval() for k in range(2)}
    members = [tmp_path / "m0.pt", tmp_path / "m1.pt"]
    segmenter = load_segmenter(manifest(tmp_path, members), "cpu", loader=lambda path: (nets[path.stem], meta))
    assert segmenter.logit_bias is None                               # the scorer applies none to an ensemble
    assert isinstance(segmenter.net, FlipEnsemble) and len(segmenter.net.nets) == 2
    rgb = np.random.default_rng(0).integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
    assert segmenter(rgb)["mask"].shape == (12, 16)
    other = {**meta, "input": {**meta["input"], "resolution": [32, 24]}}
    with pytest.raises(ValueError):                                   # members must agree on classes and input
        load_segmenter(manifest(tmp_path, members), "cpu",
                       loader=lambda path: (nets[path.stem], meta if path.stem == "m0" else other))
    with pytest.raises(ValueError):
        load_segmenter(manifest(tmp_path, members, schema="other"), "cpu", loader=lambda path: (nets[path.stem], meta))
