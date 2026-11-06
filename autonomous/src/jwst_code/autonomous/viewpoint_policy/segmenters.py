"""The segmenter the atlas features and the flights read their images with: one delivered checkpoint (G2_benchmark's
Segmenter), or a flip-averaged ensemble of several, listed in a JSON manifest.

An ensemble is computed exactly as the ensembles are scored (tools/score_variants.py, enstta): the mean over its
members of each member's softmax averaged over the image and its horizontal, vertical and both flips, each prediction
flipped back; the log of that mean is the logits, so the argmax is the class with the highest mean probability; no
logit bias (the scorer applies none to an ensemble). Members must agree on their classes and input.

Manifest: {"schema": "g3-segmenter-ensemble-v1", "members": ["/path/a.pt", ...], "flips": true}
"""
from __future__ import annotations

import json
from pathlib import Path

import torch


FLIPS = ((), (3,), (2,), (2, 3))
MANIFEST_SCHEMA = "g3-segmenter-ensemble-v1"


class FlipEnsemble(torch.nn.Module):
    """log of the mean softmax over its members and (with flips) the input's flips, each flipped back."""

    def __init__(self, nets, flips: bool = True):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)
        self.flips = FLIPS if flips else ((),)

    def forward(self, x):
        total, count = None, 0
        for net in self.nets:
            for dims in self.flips:
                probs = torch.softmax(net(torch.flip(x, dims) if dims else x).float(), dim=1)
                probs = torch.flip(probs, dims) if dims else probs
                total = probs if total is None else total + probs
                count += 1
        return torch.log(total / count)


def read_manifest(path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA or not manifest.get("members"):
        raise ValueError(f"{path}: not a {MANIFEST_SCHEMA} manifest with members")
    return manifest


def load_segmenter(path, device="cuda", loader=None):
    """A Segmenter for a checkpoint (.pt) or an ensemble manifest (.json). loader(path) -> (net, meta) defaults to
    G2_benchmark's load_checkpoint."""
    from G2_benchmark.models.infer import Segmenter

    path = Path(path)
    if path.suffix != ".json":
        return Segmenter.from_checkpoint(path, device)
    if loader is None:
        from G2_benchmark.models.checkpoints import load_checkpoint as loader
    manifest = read_manifest(path)
    loaded = [loader(Path(member)) for member in manifest["members"]]
    first = loaded[0][1]
    for member, (_, meta) in zip(manifest["members"], loaded):
        if meta["classes"] != first["classes"] or meta["input"] != first["input"]:
            raise ValueError(f"{member}: classes or input differ from the first member's")
    net = FlipEnsemble([net for net, _ in loaded], flips=bool(manifest.get("flips", True)))
    return Segmenter(net, {**first, "logit_bias": None}, device)
