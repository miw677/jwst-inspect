"""Checkpoints: Group 2's six original models, the contenders' start points, and our own checkpoint format.

Originals live at <G2>/inputs/models/<kind>/seed<k>/unet_best.pt (kind unet or deeplabv3_r50), listed with bytes and
sha256 in <G2>/inputs/manifests/original_models.json (group2-original-models-v1). The manifest's "path" still names
the retired group2_model tree, so the file is found by kind and seed and checked against the manifest's bytes and
hash. Each is a bare state dict loaded strictly into group2_nets.

Contender start points (fixed before any of our evaluation data is seen): unet_ft starts from UNet seed 3, the best
of Group 2's own validation; deeplab_ft and deeplabv3plus from DeepLab seed 1, Group 2's best and recommended seed,
so their comparison isolates the decoder. deeplabv3plus copies the DeepLab backbone and ASPP strictly and starts its
decoder fresh. Pretrained contenders (PRETRAINED_CONTENDERS: dinov2_s14, dinov2_b14) have no Group 2 original:
they start from a checkpoint of ours holding a published backbone and a fresh decoder (models.dinov2_seg writes it),
given to the trainer as --init-checkpoint.

Our format (g3-seg-checkpoint-v1, torch.save of plain containers, loadable with weights_only=True): schema, model,
arch {class, kwargs} (the model's own class, or UNetWidth for a run trained at another width), state_dict (the EMA
weights, fp32), classes, input (infer.input_contract), logit_bias (10 floats or None) and provenance. Usage on the
workstation (prints JSON):
    python -m G2_benchmark.models.checkpoints --signature <ckpt> ...     key -> shape per kind, sha256 and bytes
    python -m G2_benchmark.models.checkpoints --logits <G2 root>         logit sums of the six on a fixed input
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import uuid

import torch
import torch.nn as nn

from G2_benchmark.capture.source_index import file_sha256
from G2_benchmark.models import infer
from G2_benchmark.models.deeplabv3plus import DeepLabV3Plus
from G2_benchmark.models.dinov2_seg import DinoV2Seg
from G2_benchmark.models.group2_nets import DeepLabR50, UNet
from G2_benchmark.models.unet_width import UNetWidth
from G2_benchmark.models.taxonomy import NUM_CLASSES


CHECKPOINT_SCHEMA = "g3-seg-checkpoint-v1"
ORIGINAL_MANIFEST = "inputs/manifests/original_models.json"
ORIGINAL_SCHEMA = "group2-original-models-v1"
ORIGINAL_FILE = "unet_best.pt"
ORIGINAL_KINDS = ("unet", "deeplabv3_r50")
ORIGINAL_SEEDS = (1, 2, 3)
CONTENDER_INIT = {"unet_ft": ("unet", 3), "deeplab_ft": ("deeplabv3_r50", 1), "deeplabv3plus": ("deeplabv3_r50", 1)}
PRETRAINED_CONTENDERS = ("dinov2_s14", "dinov2_b14")       # no Group 2 original: a start of ours, --init-checkpoint
CONTENDERS = tuple(CONTENDER_INIT) + PRETRAINED_CONTENDERS
ARCHS = {"UNet": UNet, "DeepLabR50": DeepLabR50, "DeepLabV3Plus": DeepLabV3Plus, "UNetWidth": UNetWidth,
         "DinoV2Seg": DinoV2Seg}
KIND_ARCH = {"unet": "UNet", "deeplabv3_r50": "DeepLabR50"}
MODEL_ARCH = {"unet_ft": "UNet", "deeplab_ft": "DeepLabR50", "deeplabv3plus": "DeepLabV3Plus",
              "dinov2_s14": "DinoV2Seg", "dinov2_b14": "DinoV2Seg"}
# DeepLabV3Plus sub-module <- DeepLabR50 state-dict prefix; m.classifier.{1,2,4} (the old 3x3 head) stays unused.
V3PLUS_FROM_DEEPLAB = (("backbone", "m.backbone."), ("aspp", "m.classifier.0."))
# Fixed probe input for --logits: shape and generator seed (the project seed).
PROBE_SHAPE = (1, 3, 136, 160)
PROBE_SEED = 50
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


# ========================================================================================================
# GROUP 2 ORIGINALS: MANIFEST LOOKUP, BUILD AND STRICT LOAD
# ========================================================================================================
def original_checkpoint(g2_root, kind: str, seed: int) -> tuple[Path, str]:
    """Return (path, sha256) of one original after checking its bytes and hash against the manifest."""
    if kind not in ORIGINAL_KINDS:
        raise ValueError(f"Unknown original model kind {kind!r}; expected one of {ORIGINAL_KINDS}")
    g2_root = Path(g2_root)
    manifest = json.loads((g2_root / ORIGINAL_MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema") != ORIGINAL_SCHEMA:
        raise ValueError(f"{g2_root / ORIGINAL_MANIFEST}: expected schema {ORIGINAL_SCHEMA}")
    entries = [entry for entry in manifest["models"] if entry["model"] == kind and int(entry["seed"]) == int(seed)]
    if len(entries) != 1:
        raise ValueError(f"Original manifest lists {len(entries)} entries for {kind} seed {seed}")
    path = g2_root / "inputs" / "models" / kind / f"seed{int(seed)}" / ORIGINAL_FILE
    if not path.is_file() or path.stat().st_size != int(entries[0]["bytes"]):
        raise ValueError(f"{path}: missing or not the {entries[0]['bytes']} bytes the manifest records")
    digest = file_sha256(path)
    if digest != entries[0]["sha256"]:
        raise ValueError(f"{path}: sha256 {digest} differs from the manifest's {entries[0]['sha256']}")
    return path, digest


def build_original(kind: str, nc: int = NUM_CLASSES) -> nn.Module:
    """An untrained network of one original kind (unet or deeplabv3_r50)."""
    if kind not in KIND_ARCH:
        raise ValueError(f"Unknown original model kind {kind!r}")
    return ARCHS[KIND_ARCH[kind]](nc)


def load_original(kind: str, path, expected_sha256: str | None = None) -> nn.Module:
    """Load one original state dict strictly (weights_only, on the CPU); refuse a file with another hash."""
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise ValueError(f"{path}: sha256 differs from {expected_sha256}")
    net = build_original(kind)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return net


# ========================================================================================================
# CONTENDERS: DEEPLABV3+ INITIALISATION AND START POINTS
# ========================================================================================================
def init_deeplabv3plus(deeplab_state: dict, nc: int = NUM_CLASSES) -> tuple[DeepLabV3Plus, dict]:
    """Build DeepLabV3Plus with Group 2 DeepLab's backbone and ASPP copied strictly; the decoder stays fresh.

    Returns the model and {"loaded": tensor count, "unused": source keys not copied, "fresh": model keys not loaded}.
    """
    model = DeepLabV3Plus(nc)
    used = set()
    for module_name, prefix in V3PLUS_FROM_DEEPLAB:
        part = {key[len(prefix):]: value for key, value in deeplab_state.items() if key.startswith(prefix)}
        getattr(model, module_name).load_state_dict(part, strict=True)
        used.update(prefix + key for key in part)
    loaded_targets = {f"{module_name}.{key}" for module_name, prefix in V3PLUS_FROM_DEEPLAB
                      for key in getattr(model, module_name).state_dict()}
    return model, {"loaded": len(used), "unused": sorted(set(deeplab_state) - used),
                   "fresh": sorted(set(model.state_dict()) - loaded_targets)}


def build_contender(model_name: str, g2_root, init_seed: int | None = None) -> tuple[nn.Module, dict]:
    """Return a contender network at its start point and the init provenance.

    init_seed overrides the Group 2 seed of CONTENDER_INIT (second-seed runs). Fresh layers draw from torch's global
    generator, which the trainer seeds first.
    """
    if model_name in PRETRAINED_CONTENDERS:
        raise ValueError(f"{model_name} has no Group 2 original: start it from --init-checkpoint (python -m "
                         "G2_benchmark.models.dinov2_seg writes one)")
    if model_name not in CONTENDER_INIT:
        raise ValueError(f"Unknown contender {model_name!r}; expected one of {CONTENDERS}")
    kind, seed = CONTENDER_INIT[model_name]
    seed = seed if init_seed is None else int(init_seed)
    path, digest = original_checkpoint(g2_root, kind, seed)
    provenance = {"init_kind": kind, "init_seed": seed, "init_checkpoint": str(path), "init_sha256": digest}
    if model_name == "deeplabv3plus":
        state = torch.load(path, map_location="cpu", weights_only=True)
        model, report = init_deeplabv3plus(state)
        return model, {**provenance, "init_report": report}
    return load_original(kind, path), provenance


# ========================================================================================================
# OUR CHECKPOINT FORMAT
# ========================================================================================================
def save_checkpoint(path, model_name: str, state_dict: dict, *, classes: dict, provenance: dict,
                    logit_bias=None, arch: dict | None = None) -> None:
    """Atomically write one g3-seg-checkpoint-v1 file (fp32 tensors on the CPU). arch (class and kwargs) defaults to
    the model's own network; a run trained at another width passes UNetWidth's."""
    if model_name not in MODEL_ARCH:
        raise ValueError(f"Unknown contender {model_name!r}")
    arch = {"class": MODEL_ARCH[model_name], "kwargs": {"nc": NUM_CLASSES}} if arch is None else dict(arch)
    if arch.get("class") not in ARCHS or not isinstance(arch.get("kwargs"), dict):
        raise ValueError(f"Unknown network {arch!r}; expected a class of {sorted(ARCHS)} with its kwargs")
    if logit_bias is not None:
        logit_bias = [float(value) for value in logit_bias]
        if len(logit_bias) != NUM_CLASSES:
            raise ValueError(f"logit_bias must hold {NUM_CLASSES} values")
    state = {key: (value.detach().to("cpu", torch.float32) if value.is_floating_point() else value.detach().cpu())
             for key, value in state_dict.items()}
    blob = {"schema": CHECKPOINT_SCHEMA, "model": model_name,
            "arch": {"class": arch["class"], "kwargs": dict(arch["kwargs"])}, "state_dict": state,
            "classes": dict(classes), "input": infer.input_contract("native"), "logit_bias": logit_bias,
            "provenance": provenance}
    atomic_torch_save(path, blob)


def load_checkpoint(path) -> tuple[nn.Module, dict]:
    """Load one of our checkpoints strictly; return (model on the CPU, metadata without the state dict)."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("schema") != CHECKPOINT_SCHEMA or blob["arch"]["class"] not in ARCHS:
        raise ValueError(f"{path}: not a {CHECKPOINT_SCHEMA} checkpoint")
    model = ARCHS[blob["arch"]["class"]](**blob["arch"]["kwargs"])
    model.load_state_dict(blob["state_dict"], strict=True)
    return model, {key: value for key, value in blob.items() if key != "state_dict"}


def atomic_torch_save(path, blob) -> None:
    """torch.save through an exclusively named temporary in the same folder, then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(blob, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# ========================================================================================================
# PROVENANCE AND EQUIVALENCE CHECKS
# ========================================================================================================
def state_signature(state_dict: dict) -> dict[str, list[int]]:
    """Key -> shape of a state dict: what a strict load checks besides values."""
    return {key: list(value.shape) for key, value in state_dict.items()}


def code_hashes(*folders: str) -> dict[str, str]:
    """sha256 of every .py file in the named G2_benchmark sub-packages (POSIX path relative to G2_benchmark)."""
    return {path.relative_to(PACKAGE_ROOT).as_posix(): file_sha256(path)
            for folder in folders for path in sorted((PACKAGE_ROOT / folder).glob("*.py"))}


def probe_logits(net: nn.Module) -> dict:
    """Logit sum, absolute sum and argmax histogram of a network on the fixed probe input (eval, fp32, CPU)."""
    x = torch.rand(*PROBE_SHAPE, generator=torch.Generator().manual_seed(PROBE_SEED))
    with torch.no_grad():
        logits = net.eval()(x).double()
    hist = torch.bincount(logits.argmax(1).reshape(-1), minlength=logits.shape[1])
    return {"sum": float(logits.sum()), "abs_sum": float(logits.abs().sum()), "argmax_hist": hist.tolist()}


def main(argv=None) -> int:
    """Print checkpoint signatures (--signature) or the six originals' probe logits (--logits) as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--signature", type=Path, nargs="+", metavar="CKPT", help="original checkpoint files")
    mode.add_argument("--logits", type=Path, metavar="G2_ROOT", help="G2_model_output root holding inputs/")
    args = parser.parse_args(argv)
    if args.signature:
        files, kinds = {}, {}
        for path in args.signature:
            state = torch.load(path, map_location="cpu", weights_only=True)
            kind = "deeplabv3_r50" if any(key.startswith("m.backbone.") for key in state) else "unet"
            signature = state_signature(state)
            if kinds.setdefault(kind, signature) != signature:
                raise ValueError(f"{path}: {kind} checkpoints disagree on their keys or shapes")
            files[str(path)] = {
                "kind": kind, "sha256": file_sha256(path), "bytes": path.stat().st_size, "tensors": len(state),
                "matches_class": signature == state_signature(build_original(kind).state_dict())}
        print(json.dumps({"files": files, "kinds": kinds}, indent=1, sort_keys=True))
        return 0
    report = {}
    for kind in ORIGINAL_KINDS:
        for seed in ORIGINAL_SEEDS:
            path, digest = original_checkpoint(args.logits, kind, seed)
            report[f"{kind}_s{seed}"] = {"sha256": digest, **probe_logits(load_original(kind, path, digest))}
    print(json.dumps({"probe_shape": list(PROBE_SHAPE), "probe_seed": PROBE_SEED, "torch": str(torch.__version__),
                      "models": report}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
