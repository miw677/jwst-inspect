"""Extracted Group 2 networks, DeepLabV3+ initialisation and our checkpoint format.

Local (CPU, no checkpoints): the extracted classes equal the reference source's classes, run from the source text of
reference/perception_baseline.py without importing the trainer; their key/shape signatures equal the golden file;
DeepLabV3+ copies DeepLab's backbone and ASPP. Workstation only (skipped unless G2_MODEL_INPUTS=<G2>/inputs is set):
the six originals load strictly with the bytes and hashes the manifest and golden file record;
with G2_REFERENCE_TRAINER (the release's perception_baseline.py) the extracted classes equal the imported trainer's;
with G2_GOLDEN_LOGITS (a JSON written by `python -m G2_benchmark.models.checkpoints --logits`) the probe logits
of the six reproduce it.
"""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from G2_benchmark.models import checkpoints
from G2_benchmark.models.checkpoints import (
    CONTENDER_INIT, build_contender, init_deeplabv3plus, load_checkpoint, original_checkpoint, save_checkpoint,
    state_signature)
from G2_benchmark.models.deeplabv3plus import DeepLabV3Plus
from G2_benchmark.models.group2_nets import DeepLabR50, UNet
from G2_benchmark.models.infer import G2_SQUASH_SIZE, NATIVE_RESOLUTION
from tests.G2_benchmark.dataset_fixtures import FAMILY_IDS, write_originals


PACKAGE = Path(__file__).resolve().parents[2]
REFERENCE = PACKAGE / "G2_benchmark" / "reference" / "perception_baseline.py"
GOLDEN = json.loads((Path(__file__).parent / "data" / "group2_checkpoint_signature.json").read_text(encoding="utf-8"))
REFERENCE_LINES = {"conv": (846, 848), "UNet": (851, 868), "DeepLabR50": (871, 904)}


def _reference_classes():
    """conv/UNet/DeepLabR50 compiled from the reference source text (the trainer itself has import side effects)."""
    tree = ast.parse(REFERENCE.read_text(encoding="utf-8"))
    body = [node for node in tree.body if getattr(node, "name", None) in REFERENCE_LINES]
    assert {node.name: (node.lineno, node.end_lineno) for node in body} == REFERENCE_LINES
    namespace = {"torch": torch, "nn": nn, "hashlib": hashlib, "BACKBONE_WEIGHTS": "random_init",
                 "BACKBONE_SHA256": None, "RANDOM_INIT": ("random_init", "none", "random")}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(REFERENCE), "exec"), namespace)
    return namespace


def _same_outputs(ours, theirs, shape=(1, 3, 136, 160)):
    state = ours.state_dict()
    theirs.load_state_dict(state, strict=True)
    x = torch.rand(*shape, generator=torch.Generator().manual_seed(50))
    with torch.no_grad():
        return torch.equal(ours.eval()(x), theirs.eval()(x))


def test_reference_source_is_the_pinned_release_file():
    assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest().startswith("4b9bc533")


def test_extracted_classes_equal_the_reference_source_classes():
    reference = _reference_classes()
    torch.manual_seed(1)
    assert _same_outputs(UNet(10), reference["UNet"](10))
    torch.manual_seed(2)
    assert _same_outputs(DeepLabR50(10), reference["DeepLabR50"](10), shape=(1, 3, 64, 80))


def test_state_signature_matches_golden():
    assert state_signature(UNet(10).state_dict()) == GOLDEN["kinds"]["unet"]
    assert state_signature(DeepLabR50(10).state_dict()) == GOLDEN["kinds"]["deeplabv3_r50"]
    assert GOLDEN["tensors"] == {"unet": 106, "deeplabv3_r50": 359} and len(GOLDEN["checkpoints"]) == 6


def test_deeplabv3plus_init_copies_backbone_and_aspp():
    torch.manual_seed(3)
    state = DeepLabR50(10).state_dict()
    model, report = init_deeplabv3plus(state)
    assert report["loaded"] == 351 and len(report["unused"]) == 8
    assert all(key.startswith(("m.classifier.1.", "m.classifier.2.", "m.classifier.4.")) for key in report["unused"])
    assert report["fresh"] and all(key.startswith(("low_proj.", "decoder.", "classifier.")) for key in report["fresh"])
    mine = model.state_dict()
    for module, prefix in checkpoints.V3PLUS_FROM_DEEPLAB:
        for key, value in state.items():
            if key.startswith(prefix):
                assert torch.equal(mine[f"{module}.{key[len(prefix):]}"], value)
    with torch.no_grad():
        assert model.eval()(torch.rand(1, 3, 128, 160)).shape == (1, 10, 128, 160)
    assert not any(isinstance(m, nn.BatchNorm2d) for name, m in model.named_modules()
                   if name.startswith(("low_proj", "decoder")))


def test_unet_full_frame_shapes():
    with torch.no_grad():
        assert UNet(10).eval()(torch.rand(1, 3, 64, 80)).shape == (1, 10, 64, 80)
    assert all(size % 8 == 0 for size in (*NATIVE_RESOLUTION, *G2_SQUASH_SIZE, 1024))


def test_contenders_start_from_the_registered_originals_and_round_trip(tmp_path):
    write_originals(tmp_path, kinds=("unet",), seeds=(3,))
    model, provenance = build_contender("unet_ft", tmp_path)
    assert CONTENDER_INIT["unet_ft"] == ("unet", 3) and provenance["init_seed"] == 3
    reference = torch.load(provenance["init_checkpoint"], map_location="cpu", weights_only=True)
    assert all(torch.equal(model.state_dict()[key], value) for key, value in reference.items())
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, "unet_ft", model.state_dict(), classes=FAMILY_IDS, provenance=provenance,
                    logit_bias=[0.0, 0.25] + [0.0] * 8)
    loaded, meta = load_checkpoint(path)
    assert meta["input"] == {"layout": "RGB", "scale": "1/255", "mean": None, "std": None,
                             "resolution": [2464, 2056], "input_mode": "native"}
    assert meta["logit_bias"][1] == 0.25 and meta["arch"]["class"] == "UNet" and meta["classes"] == FAMILY_IDS
    assert all(torch.equal(loaded.state_dict()[key], value) for key, value in model.state_dict().items())


def test_original_checkpoint_refuses_changed_files(tmp_path):
    write_originals(tmp_path, kinds=("unet",), seeds=(1,))
    path, digest = original_checkpoint(tmp_path, "unet", 1)
    assert path.name == "unet_best.pt" and digest == hashlib.sha256(path.read_bytes()).hexdigest()
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(bytes(payload))
    with pytest.raises(ValueError, match="sha256"):
        original_checkpoint(tmp_path, "unet", 1)
    with pytest.raises(ValueError, match="2 entries|0 entries"):
        original_checkpoint(tmp_path, "unet", 2)


# ========================================================================================================
# WORKSTATION ONLY
# ========================================================================================================
INPUTS = os.environ.get("G2_MODEL_INPUTS")
TRAINER = os.environ.get("G2_REFERENCE_TRAINER")
GOLDEN_LOGITS = os.environ.get("G2_GOLDEN_LOGITS")
needs_inputs = pytest.mark.skipif(not INPUTS, reason="set G2_MODEL_INPUTS=<G2_model_output>/inputs")


@needs_inputs
def test_original_checkpoints_load_strict():
    g2_root = Path(INPUTS).parent
    for name, entry in GOLDEN["checkpoints"].items():
        path, digest = original_checkpoint(g2_root, entry["kind"], entry["seed"])
        assert (digest, path.stat().st_size) == (entry["sha256"], entry["bytes"]), name
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state_signature(state) == GOLDEN["kinds"][entry["kind"]], name
        checkpoints.build_original(entry["kind"]).load_state_dict(state, strict=True)


@needs_inputs
@pytest.mark.skipif(not TRAINER, reason="set G2_REFERENCE_TRAINER to the release perception_baseline.py")
def test_extracted_classes_equal_reference_trainer(tmp_path, monkeypatch):
    for key, value in {"MLFLOW_ENABLED": "0", "DEV_ONLY": "1", "DATASET_LAYOUT": "factory", "SPLITS": "",
                       "DATASET": "/nonexistent", "TAXONOMY": "group2", "IMG_W": "1920", "IMG_H": "1080",
                       "OUT": str(tmp_path)}.items():
        monkeypatch.setenv(key, value)
    if os.environ.get("G2_REFERENCE_CONTRACT"):
        monkeypatch.setenv("CONTRACT_PATH", os.environ["G2_REFERENCE_CONTRACT"])
    spec = importlib.util.spec_from_file_location("perception_baseline_reference", TRAINER)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    g2_root = Path(INPUTS).parent
    for kind, ours, theirs in (("unet", UNet(10), trainer.UNet(10)),
                               ("deeplabv3_r50", DeepLabR50(10), trainer.DeepLabR50(10, weights="random_init"))):
        path, _ = original_checkpoint(g2_root, kind, 1)
        ours.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        assert _same_outputs(ours, theirs), kind


@needs_inputs
@pytest.mark.skipif(not GOLDEN_LOGITS, reason="set G2_GOLDEN_LOGITS to a --logits JSON")
def test_golden_logits():
    golden = json.loads(Path(GOLDEN_LOGITS).read_text(encoding="utf-8"))["models"]
    g2_root = Path(INPUTS).parent
    for name, expected in golden.items():
        kind, seed = name.rsplit("_s", 1)
        path, digest = original_checkpoint(g2_root, kind, int(seed))
        assert digest == expected["sha256"]
        got = checkpoints.probe_logits(checkpoints.load_original(kind, path, digest))
        assert got["sum"] == pytest.approx(expected["sum"], rel=1e-5, abs=1e-3)
        assert got["abs_sum"] == pytest.approx(expected["abs_sum"], rel=1e-5)
        assert got["argmax_hist"] == expected["argmax_hist"]


def test_deeplabv3plus_is_built_from_deeplab_seed_one(tmp_path):
    write_originals(tmp_path, kinds=("deeplabv3_r50",), seeds=(1,))
    model, provenance = build_contender("deeplabv3plus", tmp_path)
    assert isinstance(model, DeepLabV3Plus) and provenance["init_kind"] == "deeplabv3_r50"
    assert provenance["init_report"]["loaded"] == 351
