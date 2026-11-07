"""DINOv2 (Oquab et al. 2024) as a segmentation backbone, with a light convolutional decoder for small parts.

The backbone is DINOv2's vision transformer written with the parameter names and shapes of the official checkpoints
(dinov2_vits14_pretrain.pth and dinov2_vitb14_pretrain.pth from dl.fbaipublicfiles.com/dinov2), so they load
strictly; its sizes are read from the weights (width from the patch projection, 64-wide heads as in every DINOv2,
depth from the blocks, the pretrained position grid from pos_embed). Position embeddings are resized to each input's
patch grid as the official interpolate_pos_encoding does (bicubic, scale factor (n + 0.1) / grid, no antialiasing).
Attention runs through torch's scaled_dot_product_attention, so a full 2464 x 2056 frame fits in memory.

Input: RGB on [0, 1], the checkpoints' input contract (models.infer); the network normalises with ImageNet's mean and
spread itself (DINOv2's training normalisation), pads to a multiple of 14 by repeating the edge and crops the logits
back to the input size.

Decoder: the patch tokens of four evenly spaced blocks (DinoV2Seg.blocks; 3, 6, 9 and 12 of 12), each through the
backbone's final norm (as DINOv2's get_intermediate_layers with norm), projected to decoder_channels and fused at
stride 14; upsampled to stride 4 and joined with a two-convolution stem of the image (stride 4, stem_channels) for
edges finer than a 14-pixel patch; GroupNorm throughout (the trainer's one-view micro-batches); logits at stride 4
upsampled to the input size. Channel 9 (Inspector) stays in the output, as in every contender.

A start for training (python -m G2_benchmark.models.dinov2_seg --weights W --dataset D --out START.pt [--seed N]):
our checkpoint format with the official backbone loaded strictly and the decoder drawn from the seed, provenance
init_kind "dinov2" with the weights' path and sha256 and no training split; the trainer begins from it with
--model dinov2_s14 (or dinov2_b14) --init-checkpoint START.pt.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = 14
HEAD_DIM = 64
LN_EPS = 1e-6
POS_OFFSET = 0.1                      # the official interpolate_offset
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INIT_KIND = "dinov2"


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), 1e-5))

    def forward(self, x):
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1, self.attn, self.ls1 = nn.LayerNorm(dim, eps=LN_EPS), Attention(dim, heads), LayerScale(dim)
        self.norm2, self.mlp, self.ls2 = nn.LayerNorm(dim, eps=LN_EPS), Mlp(dim), LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, PATCH, PATCH)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class DinoViT(nn.Module):
    """DINOv2's ViT (no register tokens), the official parameter names; dim/64 heads; a grid x grid position grid."""

    def __init__(self, dim: int = 384, depth: int = 12, grid: int = 37):
        super().__init__()
        self.grid = grid
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + grid * grid, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, dim))     # unused here; kept so the checkpoints load strictly
        self.blocks = nn.ModuleList(Block(dim, dim // HEAD_DIM) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=LN_EPS)

    def position(self, rows: int, cols: int) -> torch.Tensor:
        """pos_embed for a rows x cols patch grid, as DINOv2's interpolate_pos_encoding computes it."""
        if (rows, cols) == (self.grid, self.grid):
            return self.pos_embed
        pos = self.pos_embed.float()
        dim = pos.shape[-1]
        patches = pos[:, 1:].reshape(1, self.grid, self.grid, dim).permute(0, 3, 1, 2)
        patches = F.interpolate(patches, mode="bicubic", antialias=False,
                                scale_factor=((rows + POS_OFFSET) / self.grid, (cols + POS_OFFSET) / self.grid))
        if patches.shape[-2:] != (rows, cols):
            raise RuntimeError(f"position grid {tuple(patches.shape[-2:])} for {(rows, cols)} patches")
        return torch.cat([pos[:, :1], patches.permute(0, 2, 3, 1).reshape(1, rows * cols, dim)], 1).to(
            self.pos_embed.dtype)

    def tokens(self, x: torch.Tensor, blocks) -> list[torch.Tensor]:
        """The normed patch tokens after each block index in blocks, as (B, dim, rows, cols); x normalised, its sides
        multiples of 14."""
        rows, cols = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        t = self.patch_embed(x)
        t = torch.cat([self.cls_token.expand(t.shape[0], -1, -1), t], 1) + self.position(rows, cols)
        out = []
        for index, block in enumerate(self.blocks):
            t = block(t)
            if index in blocks:
                out.append(self.norm(t)[:, 1:].transpose(1, 2).reshape(t.shape[0], -1, rows, cols))
        return out


def _conv(cin: int, cout: int, k: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False),
                         nn.GroupNorm(min(32, cout // 4), cout), nn.ReLU(inplace=True))


class DinoV2Seg(nn.Module):
    """DinoViT + stride-14 fusion of four blocks + a stride-4 image stem; logits at the input size."""

    def __init__(self, nc: int = 10, dim: int = 384, depth: int = 12, grid: int = 37, blocks=None,
                 decoder_channels: int = 256, stem_channels: int = 64):
        super().__init__()
        self.blocks = (tuple(int(b) for b in blocks) if blocks is not None else
                       tuple(sorted({max(0, (i + 1) * depth // 4 - 1) for i in range(4)})))
        self.backbone = DinoViT(dim, depth, grid)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.project = nn.ModuleList(_conv(dim, decoder_channels, 1) for _ in self.blocks)
        self.fuse = _conv(decoder_channels * len(self.blocks), decoder_channels)
        self.stem = nn.Sequential(_conv(3, stem_channels // 2, stride=2), _conv(stem_channels // 2, stem_channels,
                                                                                stride=2))
        self.head = nn.Sequential(_conv(decoder_channels + stem_channels, decoder_channels),
                                  _conv(decoder_channels, decoder_channels), nn.Conv2d(decoder_channels, nc, 1))

    def forward(self, x):
        height, width = x.shape[-2:]
        x = (x - self.mean) / self.std
        x = F.pad(x, (0, -width % PATCH, 0, -height % PATCH), mode="replicate")
        coarse = self.fuse(torch.cat([proj(t) for proj, t in zip(self.project, self.backbone.tokens(x, self.blocks))],
                                     1))
        fine = self.stem(x)
        coarse = F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.head(torch.cat([coarse, fine], 1))
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits[..., :height, :width]


def backbone_sizes(state: dict) -> dict:
    """dim, depth and grid of an official DINOv2 state dict (no register tokens)."""
    if "register_tokens" in state:
        raise ValueError("DINOv2 checkpoints with register tokens are not supported")
    dim = int(state["patch_embed.proj.weight"].shape[0])
    depth = 1 + max(int(key.split(".")[1]) for key in state if key.startswith("blocks."))
    grid = math.isqrt(int(state["pos_embed"].shape[1]) - 1)
    if grid * grid + 1 != state["pos_embed"].shape[1] or dim % HEAD_DIM:
        raise ValueError(f"not a DINOv2 ViT state dict (dim {dim}, pos_embed {tuple(state['pos_embed'].shape)})")
    return {"dim": dim, "depth": depth, "grid": grid}


def start_model(weights, nc: int, seed: int) -> tuple[DinoV2Seg, dict]:
    """DinoV2Seg with the official backbone loaded strictly and the decoder drawn from the seed; its arch kwargs."""
    state = torch.load(weights, map_location="cpu", weights_only=True)
    kwargs = {"nc": nc, **backbone_sizes(state)}
    torch.manual_seed(seed)
    model = DinoV2Seg(**kwargs)
    model.backbone.load_state_dict(state, strict=True)
    return model, kwargs


def main(argv=None) -> int:
    from G2_benchmark.capture.source_index import file_sha256
    from G2_benchmark.dataset.tables import read_dataset
    from G2_benchmark.models import checkpoints

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True, help="an official DINOv2 ViT checkpoint (.pth)")
    parser.add_argument("--dataset", type=Path, required=True, help="the dataset whose classes the start scores")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="dinov2_s14", choices=checkpoints.PRETRAINED_CONTENDERS)
    parser.add_argument("--seed", type=int, default=50, help="the decoder's draw")
    args = parser.parse_args(argv)
    _, meta = read_dataset(args.dataset)
    model, kwargs = start_model(args.weights, checkpoints.NUM_CLASSES, args.seed)
    provenance = {"init_kind": INIT_KIND, "init_seed": args.seed, "init_checkpoint": str(args.weights.resolve()),
                  "init_sha256": file_sha256(args.weights), "train_fingerprint": None}
    checkpoints.save_checkpoint(args.out, args.model, model.state_dict(), classes=meta["classes"],
                                provenance=provenance, arch={"class": "DinoV2Seg", "kwargs": kwargs})
    print(f"{args.out}: {args.model} {kwargs}, backbone {args.weights.name}, decoder seed {args.seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
