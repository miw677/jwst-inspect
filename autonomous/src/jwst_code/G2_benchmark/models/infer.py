"""The one owner of model input preprocessing and prediction, shared by training, scoring and the delivered Segmenter.

Input contract: RGB uint8 (alpha dropped by the decoder), scaled by 1/255, no mean/std (Group 2's networks were
trained that way, the ImageNet backbone included). Two input modes:
  native     the full frame as captured (2464x2056); every contender trains on native-resolution crops and predicts
             on full frames;
  g2_squash  PIL resize to Group 2's 1920x1080 training size with Pillow's default bicubic filter, as Group 2's
             trainer (perception_baseline.py:687-690) and their flight evaluation (job 22900) feed our frames; used
             only for the untrained originals (a0_original).
Logits are always upsampled bilinearly (align_corners=False) to the label's own size, never the label to the logits,
and scoring runs at fp32 with TF32 tensor cores allowed and cuDNN benchmarking off (eval_precision). Group 2's
evaluate() keeps TF32 off, but on the workstation's Blackwell GPU the non-TF32 fp32 path of DeepLab's dilated
convolutions took 44 s per 2464x2056 frame against 0.26 s with TF32 (DeepLabV3+ 34 s vs 0.23 s, UNet 0.27 vs
0.14 s; measured 2026-10-23), so every model is scored with TF32; it changes only rare argmax near-ties.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F


INPUT_MODES = ("native", "g2_squash")
G2_SQUASH_SIZE = (1920, 1080)      # (W, H) Group 2's training input
NATIVE_RESOLUTION = (2464, 2056)   # (W, H) of the Scripted flight cameras


# ========================================================================================================
# PREPROCESSING
# ========================================================================================================
def input_contract(input_mode: str = "native") -> dict:
    """The input record a checkpoint carries: layout, scale, normalisation, resolution and mode."""
    if input_mode not in INPUT_MODES:
        raise ValueError(f"Unknown input mode {input_mode!r}; expected one of {INPUT_MODES}")
    size = NATIVE_RESOLUTION if input_mode == "native" else G2_SQUASH_SIZE
    return {"layout": "RGB", "scale": "1/255", "mean": None, "std": None, "resolution": list(size),
            "input_mode": input_mode}


def prepare(rgb: np.ndarray, input_mode: str) -> np.ndarray:
    """Return the uint8 HxWx3 model input of one decoded frame for an input mode (CPU)."""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected a uint8 HxWx3 RGB frame, got {rgb.dtype} {rgb.shape}")
    if input_mode == "native":
        return rgb
    if input_mode == "g2_squash":
        from PIL import Image

        if (rgb.shape[1], rgb.shape[0]) == G2_SQUASH_SIZE:
            return rgb
        # Pillow's default filter for RGB resize is bicubic; named here so a Pillow default change cannot move it.
        return np.array(Image.fromarray(rgb).resize(G2_SQUASH_SIZE, Image.Resampling.BICUBIC))
    raise ValueError(f"Unknown input mode {input_mode!r}; expected one of {INPUT_MODES}")


def to_tensor(u8, device) -> torch.Tensor:
    """uint8 HxWx3 (one frame) or Nx3xHxW (crops) -> float32 [N,3,H,W] on device, /255, channels_last."""
    if isinstance(u8, np.ndarray):
        u8 = torch.from_numpy(u8 if u8.flags.writeable else u8.copy())
    if u8.dtype != torch.uint8:
        raise ValueError(f"Model inputs travel as uint8, not {u8.dtype}")
    if u8.ndim == 3:
        u8 = u8.permute(2, 0, 1).unsqueeze(0)
    elif u8.ndim != 4 or u8.shape[1] != 3:
        raise ValueError(f"Expected HxWx3 or Nx3xHxW, got {tuple(u8.shape)}")
    return u8.to(device, non_blocking=True).float().div_(255.0).contiguous(memory_format=torch.channels_last)


def require_device(device) -> torch.device:
    """The torch device, refusing CUDA when no GPU slice is visible (a job submitted without --gres=shard:N)."""
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available here: submit the job with --gres=shard:N, or pass --device cpu")
    return device


# ========================================================================================================
# PREDICTION
# ========================================================================================================
def logits_at(net, x: torch.Tensor, out_hw, logit_bias=None) -> torch.Tensor:
    """fp32 logits of x at out_hw (bilinear upsampling when the network returns another size), plus a per-class bias."""
    logits = net(x).float()
    out_hw = tuple(int(value) for value in out_hw)
    if tuple(logits.shape[-2:]) != out_hw:
        logits = F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)
    if logit_bias is not None:
        bias = torch.as_tensor(np.asarray(logit_bias, dtype=np.float32), device=logits.device)
        logits = logits + bias.view(1, -1, 1, 1)
    return logits


def predict(net, x: torch.Tensor, out_hw, logit_bias=None) -> torch.Tensor:
    """uint8 [H, W] argmax family ids of one input at out_hw."""
    return logits_at(net, x, out_hw, logit_bias).argmax(1)[0].to(torch.uint8)


@contextmanager
def eval_precision(bf16: bool = False):
    """Scoring precision: no autograd, cuDNN benchmarking off, fp32 with TF32 allowed (or bf16 autocast to screen)."""
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    try:
        with torch.no_grad():
            if torch.cuda.is_available():
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    yield
            else:
                yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark = saved


# ========================================================================================================
# DELIVERY: ONE RGB FRAME IN, MASK, AREAS AND CONFIDENCES OUT
# ========================================================================================================
class Segmenter:
    """A delivered checkpoint as a callable: full-frame native input, fp32, the checkpoint's own logit bias."""

    def __init__(self, net, meta: dict, device="cuda"):
        from G2_benchmark.models.taxonomy import class_table

        self.device = torch.device(device)
        self.net = net.to(self.device).eval()
        self.meta = meta
        self.names = class_table(meta["classes"])["names"]
        self.resolution = tuple(meta["input"]["resolution"])
        self.logit_bias = meta.get("logit_bias")

    @classmethod
    def from_checkpoint(cls, path, device="cuda") -> "Segmenter":
        from G2_benchmark.models.checkpoints import load_checkpoint

        net, meta = load_checkpoint(path)
        return cls(net, meta, device)

    def __call__(self, rgb_u8) -> dict:
        """Return {"mask": uint8 HxW, "area_px": {name: pixels}, "confidence": {name: mean max-softmax or None}}."""
        rgb = prepare(rgb_u8, "native")
        if (rgb.shape[1], rgb.shape[0]) != self.resolution:
            raise ValueError(f"Segmenter input must be {self.resolution[0]}x{self.resolution[1]}, "
                             f"not {rgb.shape[1]}x{rgb.shape[0]}")
        with eval_precision():
            logits = logits_at(self.net, to_tensor(rgb, self.device), rgb.shape[:2], self.logit_bias)
            confidence, mask = torch.softmax(logits, 1).max(1)
            mask, confidence = mask[0].reshape(-1), confidence[0].reshape(-1).double()
            area = torch.bincount(mask, minlength=len(self.names)).cpu().numpy()
            total = torch.bincount(mask, weights=confidence, minlength=len(self.names)).cpu().numpy()
        return {"mask": mask.to(torch.uint8).reshape(rgb.shape[:2]).cpu().numpy(),
                "area_px": {name: int(area[i]) for i, name in enumerate(self.names)},
                "confidence": {name: (float(total[i] / area[i]) if area[i] else None)
                               for i, name in enumerate(self.names)}}
