"""The one trainer for the three contenders: native 1024^2 crops of RT, PT and Raster, CE + Dice, EMA, resumable.

Shared recipe: AdamW (0.9, 0.999), weight decay 1e-4 on conv/linear weights only, one warm-up epoch then cosine to 0,
20 epochs, one view (its <= 3 renderer crops) per micro-step and 2 views per optimizer step, EMA 0.999 with a
(1 + t) / (10 + t) warm-up, seed 50, BatchNorm frozen (eval mode, affine trainable). Learning rates per model
(RECIPES): unet_ft 3e-4; deeplab_ft backbone 1e-4, head 3e-4; deeplabv3plus backbone 1e-4, ASPP 3e-4, decoder 1e-3.
--lr-scale multiplies every part's peak rate (the warm-up and the cosine keep their shape, so the parts keep their
ratios); config.json records it when it is not 1, and a resume with another scale is refused. Forward in bf16 autocast on channels_last input, losses at fp32. A micro-step with a non-finite loss skips its
optimizer step (counted); 20 in a row abort. Data order and crops are bitwise reproducible (training.data). Weights
are reproducible bitwise on the CPU only: CUDA's bilinear-upsample and adaptive-pool backward have no deterministic
kernel, so on CUDA the trainer uses cuDNN benchmarking (fixed crop shapes) unless --deterministic asks for the slower
deterministic settings. On CUDA a job granted fewer GPU slices (SLURM_SHARDS_ON_NODE) than --min-slices (default the
recipe's) exits 64 at start instead of running out of memory.

Run folder (--out, normally <G2>/models/<model>/run_<SLURM_JOB_ID>, which a requeue keeps): config.json,
ckpt_last.pt (every epoch before its scoring, every --ckpt-minutes and on SIGTERM, always at an optimizer-step
boundary, with model, EMA, optimizer, RNG states, the epoch position and the partial epoch's sums, so a resume
continues bitwise), snapshots/epoch_NNN_ema.pt (EMA only, our checkpoint format; after every epoch, or with
--snapshot-epochs only after those and the last), epochs.csv, and probe.json with
--probe-steps (peak memory and throughput for jwst-gpu-plan; the run stops after those steps). A resume given
--cache-root or --g2-root reads its data there instead of the recorded locations (config.json lists the moves under
relocations), so a run can continue on another machine. Validation runs in
training only when the dataset's val split is final, as a screen (every 2nd view, bf16, scored_by
in_training_screen); training/select.py rescores at fp32 and fills the same columns when val arrives later. probe_*
columns score 48 fixed training views at full frame: they track fit and catch bugs, and are never used for selection.
A SIGTERM during the end-of-epoch scoring stops it between frames and exits 75 with the epoch already saved; a CUDA
out-of-memory error there skips that score and training goes on.

Domain randomization, all off by default: --train-renderers trains on the named renderers only (the probe and val
screens then score those renderers only, so a Raster-trained run never looks at RT or PT images while it trains);
--raster-variants takes randomized Raster runs (G2_benchmark.raster.randomize) and draws each view's Raster crop
from its nominal render and its variants; --aug sensor with an optional --sensor-config JSON randomizes the camera
per image (training.data.SENSOR_RANDOMIZATION); --aug strong adds the non-realistic appearance randomization (random
textures, background speckle, glare; training.data.STRONG_RANDOMIZATION, --appearance-config overrides it) before a
wider camera randomization (STRONG_SENSOR, --sensor-config overrides it). A --sensor-config may add the camera
effects of training.data.SENSOR_EXTRAS (motion blur, vignetting, stray light, blooming, banding, hot pixels, JPEG),
and --aug sensor takes a --part-config JSON (training.data.PART_RANDOMIZATION: per-part brightness, contrast and
shadow) and a ramp (--ramp-epochs, --ramp-start: every randomization grows from that strength to full strength). With
--train-renderers raster, --copy-paste-p pastes parts of another view's Raster crop, with their labels, into the crop.
--geometry-p turns and mirrors the whole view, its labels included, into one of the square crop's 8 orientations
before any photometric randomization (training.data.GEOMETRY_DEFAULTS; any --aug but geo_photo, which does its own).
--affine-p then shifts, scales and turns it by any angle (training.data.AFFINE_DEFAULTS), --background-p adds stars, hot
pixels and speckle to its background pixels (BACKGROUND_DEFAULTS) and --reflection-p paints reflections on the mirror
and the sunshield (REFLECTION_DEFAULTS), each before any photometric randomization; --affine-config,
--background-config and --reflection-config take JSON overrides of the other keys.
Distillation, off by default: --teacher takes EMA snapshots (ours, trained on this dataset's training split) that see
the student's own crops, and adds --kd-weight x T^2 x KL(teachers' mean softmax || student) at --kd-temperature T on
the pixels the cross-entropy sees (training.losses.distillation; loss_kd in epochs.csv). config.json records all of
them, the variant runs by their index digests and the teachers by their sha256. --teacher-flips, off by default,
averages each teacher's softmax over the crop and its horizontal, vertical and both flips, each prediction flipped
back, as the scored ensembles read their members (eval.ensembles.FLIPS); config.json records the flips in distill
(and in clean, for the clean-view teachers).
A smaller student, off by default: --width W (unet_ft only) trains models.unet_width.UNetWidth, Group 2's UNet layout
with W channels at its first level (Group 2's is 32), built fresh from --seed; config.json and every snapshot record
the width (arch UNetWidth), and a resume with another width is refused.
A start of our own, off by default: --init-checkpoint SNAPSHOT begins from that snapshot's network and weights
instead of Group 2's checkpoint (for example a trained model fine-tuned on a dataset of the same views on another
scene version); it must be this model, score these classes and be trained on this dataset's training split or its
parent's (split_family, which also admits such teachers), and snapshots keep its network.
A pretrained contender (checkpoints.PRETRAINED_CONTENDERS: dinov2_s14, dinov2_b14) has no Group 2 checkpoint and
always starts from --init-checkpoint: models.dinov2_seg writes that start (DINOv2's published backbone, a fresh
decoder), which has seen no image of any dataset (init_kind dinov2, no training split).
Clean views, off by default (to keep Raster accuracy under randomization): with --train-renderers raster, --clean-p p
keeps a view's Raster crop at its nominal rendering with probability p (no reflections, background stars, part or
camera randomization; training.data CLEAN_DEFAULTS, its own random stream, so the other views are unchanged), and
--clean-teacher distils those views from other snapshots, for example the no-DR model, instead of --teacher (the
--kd-weight and --kd-temperature apply to both); config.json records both under clean.
Appearance mixing, off by default (Raster-only training): --amp-mix-p moves each crop's amplitude spectrum toward
another training view's Raster crop, its phase kept (training.data AMP_MIX_DEFAULTS, --amp-mix-config), and
--randconv-p passes the crop through a random convolution blended with it (RANDCONV_DEFAULTS, --randconv-config),
after every other randomization and never on clean views; config.json records both.

Usage from the package root (sbatch/train_segmentation.sbatch runs it under srun):
    python -m G2_benchmark.training.train --model unet_ft --dataset <dataset> --out <run folder> --resume auto
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import platform
import signal
import statistics
import sys
import threading
import time

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel

from G2_benchmark.capture.source_index import file_sha256
from G2_benchmark.dataset.tables import RENDERERS, read_dataset, roots, write_csv, write_json
from G2_benchmark.dataset.variants import read_variants
from G2_benchmark.eval import summary as S
from G2_benchmark.eval.score import SCREEN_FRAME_STRIDE, ModelSpec, ScoringInterrupted, eval_rows, score_frames
from G2_benchmark.models import checkpoints, dinov2_seg, infer
from G2_benchmark.models.taxonomy import NUM_CLASSES, class_table
from G2_benchmark.models.unet_width import UNetWidth
from G2_benchmark.training import data as D
from G2_benchmark.training.losses import ce_dice, distillation, renderer_consistency, teacher_probabilities


RECIPES = {
    "unet_ft": {"lr": {"all": 3e-4}, "slices": 3},
    "deeplab_ft": {"lr": {"backbone": 1e-4, "head": 3e-4}, "slices": 4},
    "deeplabv3plus": {"lr": {"backbone": 1e-4, "aspp": 3e-4, "decoder": 1e-3}, "slices": 5},
    # DINOv2 (models.dinov2_seg): the pretrained transformer learns 15-30x slower than the fresh decoder, so fine-tuning
    # keeps its features; slices are a first guess until a run is measured.
    "dinov2_s14": {"lr": {"backbone": 2e-5, "decoder": 3e-4}, "slices": 4},
    "dinov2_b14": {"lr": {"backbone": 1e-5, "decoder": 3e-4}, "slices": 6},
}
SHARED = {"betas": (0.9, 0.999), "weight_decay": 1e-4, "warmup_epochs": 1, "epochs": 20, "views_per_step": 2,
          "ema_decay": 0.999, "seed": 50, "dice_weight": 1.0}
RUN_STATE_SCHEMA = "g3-seg-train-state-v1"
CONFIG_NAME, CKPT_LAST, EPOCHS_NAME, PROBE_NAME, SNAPSHOT_DIR = (
    "config.json", "ckpt_last.pt", "epochs.csv", "probe.json", "snapshots")
MAX_NONFINITE = 20
EXIT_INTERRUPTED = 75
EXIT_CONFIG = 64
# Crops must survive UNet's three 2x poolings and fit the shorter side of the 2464x2056 frames.
CROP_MULTIPLE = 8
MAX_CROP = min(infer.NATIVE_RESOLUTION)
# Config keys that must match for a resume to continue the same run.
RESUME_KEYS = ("model", "dataset_id", "train_fingerprint", "recipe", "shared", "seed", "init_seed", "width",
               "init_checkpoint", "epochs", "lr_scale",
               "bn", "consistency", "consistency_weight", "aug", "crop", "late_crop", "late_epochs", "train_renderers",
               "raster_variants", "sensor", "appearance", "parts", "ramp", "copy_paste", "distill", "geometry",
               "affine", "background", "reflection", "clean", "amp_mix", "randconv")
# Distillation weight and temperature when --teacher is given without them.
KD_DEFAULTS = {"weight": 1.0, "temperature": 1.0}


# ========================================================================================================
# ARGUMENTS, PARAMETER GROUPS, SCHEDULE, BATCHNORM AND EMA
# ========================================================================================================
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=checkpoints.CONTENDERS)
    parser.add_argument("--dataset", type=Path, required=True, help="dataset folder (rows.csv, dataset.json)")
    parser.add_argument("--out", type=Path, required=True, help="run folder")
    parser.add_argument("--cache-root", type=Path, help="RGB cache (default <G2 root>/datasets/cache)")
    parser.add_argument("--g2-root", type=Path, help="Group 2 root holding the originals (default the dataset's)")
    parser.add_argument("--resume", choices=("auto", "never"), default="auto")
    parser.add_argument("--epochs", type=int, default=SHARED["epochs"])
    parser.add_argument("--snapshot-epochs", type=int, nargs="+", metavar="EPOCH",
                        help="write the EMA snapshot only after these epochs and the last (--epochs), e.g. a "
                             "campaign's check epochs, instead of after every epoch (a DeepLab snapshot is 160 MB); "
                             "ckpt_last.pt, epochs.csv and scoring are unchanged")
    parser.add_argument("--lr-scale", type=float, default=1.0,
                        help="multiply every part's peak learning rate (RECIPES) by this factor; the warm-up and the "
                             "cosine to 0 at --epochs keep their shape (a shorter run at a higher rate)")
    parser.add_argument("--seed", type=int, default=SHARED["seed"])
    parser.add_argument("--init-seed", type=int, help="Group 2 seed to start from (default per model)")
    parser.add_argument("--width", type=int,
                        help="train a UNet of this first-level width (Group 2's is 32) built fresh from --seed instead "
                             "of Group 2's checkpoint (models.unet_width; unet_ft only): the smaller distilled student")
    parser.add_argument("--init-checkpoint", type=Path, metavar="SNAPSHOT",
                        help="start from one of our snapshots (its network, any width, and weights) instead of "
                             "Group 2's checkpoint, e.g. to fine-tune a trained model on another dataset of the same "
                             "views")
    parser.add_argument("--workers", type=int, default=8, help=f"loader workers (at least {D.MIN_WORKERS})")
    parser.add_argument("--eval-workers", type=int, default=4, help="loader workers for probe/val scoring")
    parser.add_argument("--bn", choices=("frozen", "train"), default="frozen", help="train: UNet only")
    parser.add_argument("--consistency", choices=("off", "js"), default="off")
    parser.add_argument("--consistency-weight", type=float, default=1.0)
    parser.add_argument("--aug", choices=D.AUGMENTATIONS, default="none")
    parser.add_argument("--crop", type=int, default=D.CROP)
    parser.add_argument("--late-crop", type=int, default=0, help="crop of the last --late-epochs (1 crop/micro-step)")
    parser.add_argument("--late-epochs", type=int, default=0)
    parser.add_argument("--val-every", type=int, default=1, help="epochs between in-training val scores (0: never)")
    parser.add_argument("--probe-every", type=int, default=1, help="epochs between probe scores (0: never)")
    parser.add_argument("--ckpt-minutes", type=float, default=15.0)
    parser.add_argument("--probe-steps", type=int, default=0, help="measure this many steps, write probe.json, stop")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--deterministic", action="store_true",
                        help="CUDA: deterministic cuDNN and algorithms, no benchmarking (slower; the CPU always is)")
    parser.add_argument("--min-slices", type=int, help="fewest GPU slices the job may hold (default: the recipe's)")
    parser.add_argument("--allow-uncached", action="store_true", help="train on images missing from the RGB cache")
    parser.add_argument("--train-renderers", nargs="+", choices=RENDERERS,
                        help="train on these renderers only (default every renderer of the dataset)")
    parser.add_argument("--raster-variants", type=Path, nargs="+", metavar="RUN",
                        help="randomized Raster runs (G2_benchmark.raster.randomize) to draw the Raster crops from")
    parser.add_argument("--sensor-config", type=Path,
                        help="JSON overriding the camera randomization (needs --aug sensor or strong)")
    parser.add_argument("--appearance-config", type=Path,
                        help="JSON overriding STRONG_RANDOMIZATION (needs --aug strong)")
    parser.add_argument("--part-config", type=Path,
                        help="JSON of per-part brightness, contrast and shadow ranges (needs --aug sensor)")
    parser.add_argument("--ramp-epochs", type=int, default=0,
                        help="grow every randomization from --ramp-start to full strength over these epochs (0: off)")
    parser.add_argument("--ramp-start", type=float, default=D.RAMP_DEFAULTS["start"])
    parser.add_argument("--copy-paste-p", type=float, default=0.0,
                        help="paste parts of another view's Raster crop with this probability (0: off)")
    parser.add_argument("--copy-paste-max-parts", type=int, default=D.COPY_PASTE_DEFAULTS["max_parts"])
    parser.add_argument("--geometry-p", type=float, default=0.0,
                        help="turn and mirror each view with this probability, before any randomization (0: off)")
    parser.add_argument("--affine-p", type=float, default=0.0,
                        help="shift, scale and turn each view with this probability, after flips and turns (0: off)")
    parser.add_argument("--affine-config", type=Path, help="JSON overriding training.data.AFFINE_DEFAULTS keys")
    parser.add_argument("--background-p", type=float, default=0.0,
                        help="add stars, hot pixels and speckle to the background with this probability (0: off)")
    parser.add_argument("--background-config", type=Path,
                        help="JSON overriding training.data.BACKGROUND_DEFAULTS keys")
    parser.add_argument("--reflection-p", type=float, default=0.0,
                        help="paint reflections on the mirror and the sunshield with this probability (0: off)")
    parser.add_argument("--reflection-config", type=Path,
                        help="JSON overriding training.data.REFLECTION_DEFAULTS keys")
    parser.add_argument("--amp-mix-p", type=float, default=0.0,
                        help="move the crop's amplitude spectrum toward another view's Raster crop with this "
                             "probability (Raster-only training; 0: off)")
    parser.add_argument("--amp-mix-config", type=Path, help="JSON overriding training.data.AMP_MIX_DEFAULTS keys")
    parser.add_argument("--randconv-p", type=float, default=0.0,
                        help="pass the crop through a random convolution with this probability (Raster-only; 0: off)")
    parser.add_argument("--randconv-config", type=Path, help="JSON overriding training.data.RANDCONV_DEFAULTS keys")
    parser.add_argument("--clean-p", type=float, default=0.0,
                        help="share of views whose Raster crop keeps its nominal rendering, no photometric "
                             "randomization (training.data CLEAN_DEFAULTS; Raster-only training; 0: off)")
    parser.add_argument("--clean-teacher", type=Path, nargs="+", metavar="SNAPSHOT",
                        help="distil the clean views from these snapshots (e.g. the no-DR model) instead of --teacher")
    parser.add_argument("--teacher", type=Path, nargs="+", metavar="SNAPSHOT",
                        help="EMA snapshots whose mean softmax on the student's crops the student is pulled toward")
    parser.add_argument("--kd-weight", type=float, help=f"distillation weight (default {KD_DEFAULTS['weight']})")
    parser.add_argument("--kd-temperature", type=float,
                        help=f"distillation temperature (default {KD_DEFAULTS['temperature']})")
    parser.add_argument("--teacher-flips", action="store_true",
                        help="average each teacher's softmax over the crop and its flips, as the scored ensembles do")
    args = parser.parse_args(argv)
    if args.teacher_flips and not (args.teacher or args.clean_teacher):
        parser.error("--teacher-flips needs --teacher or --clean-teacher")
    if (args.kd_weight is not None or args.kd_temperature is not None) and not (args.teacher or args.clean_teacher):
        parser.error("--kd-weight and --kd-temperature need --teacher or --clean-teacher")
    if not (math.isfinite(args.clean_p) and 0.0 <= args.clean_p <= 1.0):
        parser.error("--clean-p must be a probability")
    if args.clean_p and list(args.train_renderers or []) != ["raster"]:
        parser.error("--clean-p needs --train-renderers raster")
    if args.clean_p and args.aug == "geo_photo":
        parser.error("--aug geo_photo randomizes inside its flips and turns; it has no clean view")
    if args.clean_teacher and not args.clean_p:
        parser.error("--clean-teacher needs --clean-p")
    if args.teacher or args.clean_teacher:
        args.kd_weight = KD_DEFAULTS["weight"] if args.kd_weight is None else args.kd_weight
        args.kd_temperature = KD_DEFAULTS["temperature"] if args.kd_temperature is None else args.kd_temperature
        if not (math.isfinite(args.kd_weight) and args.kd_weight > 0):
            parser.error("--kd-weight must be a positive number")
        if not (math.isfinite(args.kd_temperature) and args.kd_temperature > 0):
            parser.error("--kd-temperature must be a positive number")
    if args.bn == "train" and args.model != "unet_ft":
        parser.error("--bn train is the UNet-only ablation")
    if args.width is not None and (args.model != "unet_ft" or args.width < 1):
        parser.error("--width is a positive UNet width (unet_ft only)")
    if args.snapshot_epochs is not None and min(args.snapshot_epochs) < 1:
        parser.error("--snapshot-epochs are epochs counted from 1")
    if not (math.isfinite(args.lr_scale) and args.lr_scale > 0):
        parser.error("--lr-scale must be a positive number")
    if args.width is not None and args.init_seed is not None:
        parser.error("--width builds the network fresh; --init-seed names a Group 2 start")
    if args.init_checkpoint is not None and (args.init_seed is not None or args.width is not None):
        parser.error("--init-checkpoint is the start; --init-seed and --width name other starts")
    if args.model in checkpoints.PRETRAINED_CONTENDERS and args.init_checkpoint is None:
        parser.error(f"{args.model} starts from --init-checkpoint (python -m G2_benchmark.models.dinov2_seg "
                     "writes one)")
    if args.sensor_config is not None and args.aug not in ("sensor", "strong"):
        parser.error("--sensor-config needs --aug sensor or strong")
    if args.appearance_config is not None and args.aug != "strong":
        parser.error("--appearance-config needs --aug strong")
    if args.part_config is not None and args.aug != "sensor":
        parser.error("--part-config needs --aug sensor")
    if args.ramp_epochs and args.aug != "sensor":
        parser.error("--ramp-epochs needs --aug sensor")
    if args.copy_paste_p and list(args.train_renderers or []) != ["raster"]:
        parser.error("--copy-paste-p needs --train-renderers raster")
    if args.geometry_p and args.aug == "geo_photo":
        parser.error("--aug geo_photo turns and flips the view itself; --geometry-p would do it twice")
    for name in ("affine", "background", "reflection", "amp_mix", "randconv"):
        if getattr(args, f"{name}_config") is not None and not getattr(args, f"{name}_p"):
            parser.error(f"--{name.replace('_', '-')}-config needs --{name.replace('_', '-')}-p")
    if (args.amp_mix_p or args.randconv_p) and list(args.train_renderers or []) != ["raster"]:
        parser.error("--amp-mix-p and --randconv-p need --train-renderers raster")
    if args.raster_variants and args.train_renderers and "raster" not in args.train_renderers:
        parser.error("--raster-variants needs raster among --train-renderers")
    if args.train_renderers and len(set(args.train_renderers)) != len(args.train_renderers):
        parser.error("--train-renderers names a renderer twice")
    if args.consistency != "off" and args.train_renderers and len(args.train_renderers) < 2:
        parser.error("the consistency term compares renderers; train on at least two")
    for flag, value in (("--crop", args.crop), ("--late-crop", args.late_crop or CROP_MULTIPLE)):
        if value % CROP_MULTIPLE or not CROP_MULTIPLE <= value <= MAX_CROP:
            parser.error(f"{flag} must be a multiple of {CROP_MULTIPLE} from {CROP_MULTIPLE} to {MAX_CROP}")
    if bool(args.late_crop) != bool(args.late_epochs) or not 0 <= args.late_epochs <= args.epochs:
        parser.error("--late-crop and --late-epochs go together, with late epochs <= epochs")
    if args.late_crop and args.consistency != "off":
        parser.error("late large-crop epochs forward one crop at a time; the consistency term needs all renderers")
    return args


def param_groups(model, model_name: str, recipe: dict, scale: float = 1.0) -> list[dict]:
    """AdamW groups per recipe part, split into decayed (conv/linear weights, ndim > 1) and undecayed parameters; each
    part's peak rate is the recipe's times scale (--lr-scale)."""
    groups = {}
    for name, parameter in model.named_parameters():
        part = _part(model_name, name)
        if part not in recipe["lr"]:
            raise ValueError(f"{model_name}: parameter {name} falls in part {part!r}, which has no learning rate")
        decay = parameter.ndim > 1
        peak = recipe["lr"][part] * scale
        group = groups.setdefault((part, decay), {"params": [], "name": f"{part}/{'decay' if decay else 'no_decay'}",
                                                  "lr": peak, "base_lr": peak,
                                                  "weight_decay": SHARED["weight_decay"] if decay else 0.0})
        group["params"].append(parameter)
    if missing := sorted(set(recipe["lr"]) - {part for part, _ in groups}):
        raise ValueError(f"{model_name}: recipe parts without parameters: {missing}")
    return [groups[key] for key in sorted(groups)]


def lr_scale(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warm-up over warmup_steps, then cosine from 1 to 0 at total_steps (0-based optimizer step)."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def freeze_batchnorm(model) -> None:
    """Every BatchNorm to eval mode (running statistics fixed); its affine parameters stay trainable."""
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def make_ema(model, decay: float = SHARED["ema_decay"]) -> AveragedModel:
    """fp32 EMA of parameters and buffers; decay min(decay, (1 + t) / (10 + t)) after t updates."""
    def update(averaged, current, num_averaged):
        t = float(num_averaged)
        rate = 1.0 - min(decay, (1.0 + t) / (10.0 + t))
        for old, new in zip(averaged, current):
            if old.is_floating_point():
                old.lerp_(new, rate)
            else:
                old.copy_(new)

    return AveragedModel(model, multi_avg_fn=update, use_buffers=True)


def set_determinism(deterministic: bool) -> None:
    """Deterministic cuDNN and algorithms (warn-only), or cuDNN benchmarking for the fixed crop shapes."""
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def relocate(config: dict, paths: dict, *, epoch: int, step: int) -> list[dict]:
    """Point a resumed run's recorded data locations (cache_root, g2_root) at the given ones, for a run continued on
    another machine. Cache entries are named by their image's sha256 and the originals are checked against their
    manifest, so only where the same bytes are read changes; each move is appended to config['relocations']."""
    moves = []
    for key, value in paths.items():
        if value is not None and str(value) != config.get(key):
            moves.append({"key": key, "from": config.get(key), "to": str(value), "epoch": int(epoch), "step": int(step)})
            config[key] = str(value)
    if moves:
        config.setdefault("relocations", []).extend(moves)
    return moves


def require_slices(min_slices: int, environ=os.environ) -> None:
    """Exit EXIT_CONFIG when the job holds fewer GPU slices (SLURM_SHARDS_ON_NODE) than min_slices.

    A job above 2 slices that waits too long for review is released trimmed to 2; the VRAM cap then makes the
    DeepLab recipes run out of memory at the first step, so the trainer says why at start instead.
    """
    granted = str(environ.get("SLURM_SHARDS_ON_NODE", "") or "").strip()
    if granted.isdigit() and int(granted) < min_slices:
        print(f"[g3-seg train] the job holds {granted} GPU slice(s), the recipe needs {min_slices}; resubmit with "
              f"--gres=shard:{min_slices}, or pass --min-slices after a probe shows fewer suffice", file=sys.stderr,
              flush=True)
        raise SystemExit(EXIT_CONFIG)


def _option(args, name: str, loader):
    """The checked configuration of optional randomization name (affine, background, reflection): its JSON
    overrides with --<name>-p as p, or None when that p is 0."""
    p = getattr(args, f"{name}_p", 0.0)
    if not p:
        return None
    path = getattr(args, f"{name}_config", None)
    given = json.loads(path.read_text(encoding="utf-8")) if path is not None else {}
    return loader({**given, "p": p})


def split_family(meta: dict) -> set:
    """The training splits whose models may teach or start a run on this dataset: its own, and its parent's when it
    re-renders the parent's views and labels on another scene version (dataset.json derived_from)."""
    parent = (meta.get("derived_from") or {}).get("train_fingerprint")
    return {meta["train_fingerprint"], *([parent] if parent else [])}


def load_start(path, meta: dict, model_name: str) -> dict:
    """config.json's record of an --init-checkpoint: one of our snapshots of this model, scoring this dataset's
    classes, trained on a split of split_family (so it has seen no val or test image of this dataset), or a pretrained
    contender's start (models.dinov2_seg: no training split, it has seen no image of any dataset)."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("schema") != checkpoints.CHECKPOINT_SCHEMA or blob.get("model") != model_name:
        raise ValueError(f"{path}: not a {checkpoints.CHECKPOINT_SCHEMA} checkpoint of {model_name}")
    if blob.get("classes") != meta["classes"]:
        raise ValueError(f"{path}: the start scores other classes")
    provenance = blob.get("provenance") or {}
    fingerprint = provenance.get("train_fingerprint")
    pretrained = (model_name in checkpoints.PRETRAINED_CONTENDERS and fingerprint is None
                  and provenance.get("init_kind") == dinov2_seg.INIT_KIND)
    if not pretrained and fingerprint not in split_family(meta):
        raise ValueError(f"{path}: start trained on another split ({fingerprint}, this dataset's is "
                         f"{meta['train_fingerprint']})")
    return {"path": str(Path(path).resolve()), "sha256": file_sha256(path), "arch": blob["arch"],
            "train_fingerprint": fingerprint}


def load_teachers(paths, meta: dict, device: torch.device, weight: float, temperature: float
                  ) -> tuple[dict, list]:
    """The distillation teachers on the device (eval mode, no gradients) and config.json's record of them.

    Each must be one of our snapshots trained on this dataset's training split (its provenance fingerprint) with the
    same classes, so no teacher has seen a val or test image; anything else is refused.
    """
    record, nets = [], []
    for path in paths:
        net, blob = checkpoints.load_checkpoint(path)
        provenance = blob.get("provenance") or {}
        if provenance.get("train_fingerprint") not in split_family(meta):
            raise ValueError(f"{path}: teacher trained on another split ({provenance.get('train_fingerprint')}, "
                             f"this dataset's is {meta['train_fingerprint']})")
        if blob.get("classes") != meta["classes"]:
            raise ValueError(f"{path}: teacher scores other classes")
        nets.append(net.to(device).to(memory_format=torch.channels_last).eval().requires_grad_(False))
        record.append({"path": str(path), "sha256": file_sha256(path), "run_dir": provenance.get("run_dir"),
                       "epoch": provenance.get("epoch")})
    return {"teachers": record, "weight": weight, "temperature": temperature}, nets


# ========================================================================================================
# ONE RUN: STATE, MICRO-STEPS, OPTIMIZER STEPS AND EPOCHS
# ========================================================================================================
class Run:
    """Everything one training run mutates, in one place (saved whole by save_last)."""

    def __init__(self, args, config: dict, table: dict, device: torch.device):
        self.args, self.config, self.table, self.device = args, config, table, device
        torch.manual_seed(args.seed)
        if config.get("init_checkpoint"):                # one of our snapshots, network and weights
            self.model = checkpoints.load_checkpoint(config["init_checkpoint"]["path"])[0]
            start = config["init_checkpoint"]
            self.init = {"init_kind": "snapshot", "init_seed": None, "init_checkpoint": start["path"],
                         "init_sha256": start["sha256"]}
        elif getattr(args, "width", None):               # fresh, from the seed above (no Group 2 checkpoint fits)
            self.model = UNetWidth(NUM_CLASSES, args.width)
            self.init = {"init_kind": "fresh", "init_seed": None, "init_checkpoint": None, "init_sha256": None,
                         "width": int(args.width)}
        else:
            self.model, self.init = checkpoints.build_contender(args.model, config["g2_root"], args.init_seed)
        self.model = self.model.to(device).to(memory_format=torch.channels_last)
        self.optimizer = torch.optim.AdamW(param_groups(self.model, args.model, RECIPES[args.model],
                                                        getattr(args, "lr_scale", 1.0)), betas=SHARED["betas"])
        self.ema = make_ema(self.model)
        self.teachers: list = []                         # distillation teachers (eval mode, no gradients)
        self.clean_teachers: list = []                   # the clean views' teachers, when given
        self.step, self.skipped, self.nonfinite_run = 0, 0, 0
        self.schedule = (1, 1)                           # (warm-up steps, total steps), set once the data is known
        self.epoch_rows: list[dict] = []
        self.acc = _new_acc()

    def late(self, epoch: int) -> bool:
        return bool(self.args.late_epochs) and epoch >= self.args.epochs - self.args.late_epochs


def run_epoch(run: Run, loader, sampler: D.EpochSampler, epoch: int, start_view: int, stop_event: threading.Event,
              on_step=None) -> str:
    """Train one epoch from start_view; return 'done', 'stopped' (state saved at a step boundary) or 'probe'."""
    args, model = run.args, run.model
    sampler.set_epoch(epoch, start_view)
    model.train()
    if args.bn == "frozen":
        freeze_batchnorm(model)
    if start_view == 0:
        run.acc = _new_acc()
    views_done, window_views, window_bad = start_view, 0, False
    last_save = time.perf_counter()
    started = waited = time.perf_counter()
    for item in loader:
        run.acc["stall_s"] += time.perf_counter() - waited
        parts = _micro_step(run, item, epoch)
        window_bad |= parts is None
        if parts is not None:
            for key, value in parts.items():
                run.acc[key] += value
            run.acc["views"] += 1
        run.acc["crops"] += int(item["images"].shape[0])
        views_done += 1
        window_views += 1
        if window_views == SHARED["views_per_step"] or views_done == sampler.n_views:
            _optimizer_step(run, window_bad)
            window_views, window_bad = 0, False
            run.acc["wall_s"] += time.perf_counter() - started
            started = time.perf_counter()
            if on_step is not None:
                on_step(run)
            if args.probe_steps and run.step >= args.probe_steps:
                return "probe"
            if stop_event.is_set():
                save_last(args.out, run, epoch, views_done)
                return "stopped"
            if time.perf_counter() - last_save >= args.ckpt_minutes * 60:
                save_last(args.out, run, epoch, views_done)
                last_save = time.perf_counter()
        waited = time.perf_counter()
    return "done"


def save_last(run_dir, run: Run, epoch: int, view_offset: int) -> None:
    """ckpt_last.pt at an optimizer-step boundary: position, model, EMA, optimizer, RNG, config and epoch sums."""
    checkpoints.atomic_torch_save(Path(run_dir) / CKPT_LAST, {
        "schema": RUN_STATE_SCHEMA, "epoch": int(epoch), "view_offset": int(view_offset), "step": run.step,
        "model": run.model.state_dict(), "ema": run.ema.state_dict(), "optimizer": run.optimizer.state_dict(),
        "rng": {"torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if run.device.type == "cuda" else []},
        "config": run.config, "epoch_rows": run.epoch_rows, "acc": dict(run.acc), "skipped": run.skipped,
        "nonfinite_run": run.nonfinite_run})


def load_last(run_dir) -> dict | None:
    path = Path(run_dir) / CKPT_LAST
    if not path.is_file():
        return None
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("schema") != RUN_STATE_SCHEMA:
        raise ValueError(f"{path}: not a {RUN_STATE_SCHEMA} training state")
    return blob


def write_epochs(run_dir, rows: list[dict], fields) -> None:
    write_csv(Path(run_dir) / EPOCHS_NAME, rows, fields)


def install_sigterm() -> threading.Event:
    """SIGTERM sets an event the epoch loop checks at each optimizer step (Slurm gives --signal=TERM@180 seconds)."""
    event = threading.Event()

    def handler(signum, frame):
        print(f"[g3-seg train] signal {signum}: saving at the next optimizer step", flush=True)
        event.set()

    signal.signal(signal.SIGTERM, handler)
    return event


def train(args, *, stop_event: threading.Event | None = None, on_step=None) -> int:
    """Run (or resume) one training run; return 0 when complete, EXIT_INTERRUPTED after a SIGTERM save."""
    stop_event = stop_event or threading.Event()
    device = infer.require_device(args.device)
    if device.type == "cuda":
        require_slices(args.min_slices or RECIPES[args.model]["slices"])
    set_determinism(args.deterministic or device.type != "cuda")
    rows, meta = read_dataset(args.dataset)
    table = class_table(meta["classes"])
    variants, variant_summary = read_variants(args.raster_variants) if args.raster_variants else (None, None)
    sensor = appearance = None
    if args.aug in ("sensor", "strong"):
        given = json.loads(args.sensor_config.read_text(encoding="utf-8")) if args.sensor_config is not None else {}
        sensor = D.load_sensor({**(D.STRONG_SENSOR if args.aug == "strong" else {}), **given})
    if args.aug == "strong":
        appearance = D.load_appearance(json.loads(args.appearance_config.read_text(encoding="utf-8"))
                                       if args.appearance_config is not None else None)
    part_config = getattr(args, "part_config", None)
    parts = D.load_parts(json.loads(part_config.read_text(encoding="utf-8"))) if part_config is not None else None
    ramp = (D.load_ramp({"epochs": args.ramp_epochs, "start": args.ramp_start})
            if getattr(args, "ramp_epochs", 0) else None)
    copy_paste = (D.load_copy_paste({"p": args.copy_paste_p, "max_parts": args.copy_paste_max_parts})
                  if getattr(args, "copy_paste_p", 0.0) else None)
    geometry = D.load_geometry({"p": args.geometry_p}) if getattr(args, "geometry_p", 0.0) else None
    affine, background, reflection, amp_mix, randconv = (
        _option(args, name, loader) for name, loader in
        (("affine", D.load_affine), ("background", D.load_background), ("reflection", D.load_reflection),
         ("amp_mix", D.load_amp_mix), ("randconv", D.load_randconv)))
    start = load_start(args.init_checkpoint, meta, args.model) if getattr(args, "init_checkpoint", None) else None
    # Loaded before Run, whose torch.manual_seed then gives the student the same start as without teachers.
    distill, teachers = (load_teachers(args.teacher, meta, device, args.kd_weight, args.kd_temperature)
                         if getattr(args, "teacher", None) else (None, []))
    clean_distill, clean_teachers = (
        load_teachers(args.clean_teacher, meta, device, args.kd_weight, args.kd_temperature)
        if getattr(args, "clean_teacher", None) else (None, []))
    if getattr(args, "teacher_flips", False):           # the teachers as the scored ensembles read them
        from G2_benchmark.eval.ensembles import FLIPS

        for record in (distill, clean_distill):
            if record is not None:
                record["flips"] = [list(dims) for dims in FLIPS]
    clean = None
    if getattr(args, "clean_p", 0.0):
        clean = {**D.load_clean({"p": args.clean_p}), "teachers": None, "weight": None, "temperature": None}
        if clean_distill is not None:
            clean.update(clean_distill)
    config = _config(args, meta, variant_summary, sensor, appearance, parts, ramp, copy_paste, distill, geometry,
                     affine, background, reflection, clean, start, amp_mix=amp_mix, randconv=randconv)
    previous = load_last(args.out) if args.resume == "auto" else None
    if args.resume == "never" and args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"--resume never but the run folder is not empty: {args.out}")
    if previous is not None:
        changed = [key for key in RESUME_KEYS if previous["config"].get(key) != config.get(key)]
        if changed:
            raise ValueError(f"{args.out}: cannot resume, the run was started with other {changed}")
        config = previous["config"]
        moves = relocate(config, {"cache_root": args.cache_root, "g2_root": getattr(args, "g2_root", None)},
                         epoch=previous["epoch"], step=previous["step"])
        if moves:
            write_json(args.out / CONFIG_NAME, config)
            print(f"[g3-seg train] {args.out} reads its data from {[(m['key'], m['to']) for m in moves]}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    run = Run(args, config, table, device)
    run.teachers, run.clean_teachers = teachers, clean_teachers
    start_epoch, start_view = 0, 0
    if previous is not None:
        run.model.load_state_dict(previous["model"])
        run.ema.load_state_dict(previous["ema"])
        run.optimizer.load_state_dict(previous["optimizer"])
        torch.set_rng_state(previous["rng"]["torch"])
        if device.type == "cuda" and previous["rng"]["cuda"]:
            torch.cuda.set_rng_state_all(previous["rng"]["cuda"])
        run.step, run.skipped, run.nonfinite_run = previous["step"], previous["skipped"], previous["nonfinite_run"]
        run.epoch_rows, run.acc = list(previous["epoch_rows"]), {**_new_acc(), **previous["acc"]}
        start_epoch, start_view = previous["epoch"], previous["view_offset"]
        print(f"[g3-seg train] resumed {args.out} at epoch {start_epoch} view {start_view} step {run.step}", flush=True)
    else:
        write_json(args.out / CONFIG_NAME, config)
    if start_epoch >= args.epochs:
        print(f"[g3-seg train] {args.out} already finished {args.epochs} epochs", flush=True)
        return 0

    dataset = D.ViewDataset(args.dataset, split="train", cache_root=config["cache_root"], crop=args.crop,
                            seed=args.seed, late_crop=args.late_crop,
                            late_start=args.epochs - args.late_epochs if args.late_epochs else None, aug=args.aug,
                            allow_uncached=args.allow_uncached, train_renderers=args.train_renderers,
                            raster_variants=variants, sensor=sensor, appearance=appearance, parts=parts, ramp=ramp,
                            copy_paste=copy_paste, geometry=geometry, affine=affine, background=background,
                            reflection=reflection, clean=None if clean is None else {"p": clean["p"]},
                            amp_mix=amp_mix, randconv=randconv)
    sampler = D.EpochSampler(len(dataset), args.seed)
    steps_per_epoch = math.ceil(len(dataset) / SHARED["views_per_step"])
    run.schedule = (steps_per_epoch * SHARED["warmup_epochs"], steps_per_epoch * args.epochs)
    loader = D.make_loader(dataset, sampler, args.workers)
    scored = set(dataset.train_renderers)
    probe_views = set(meta["probe_views"])
    probe_rows = [row for row in rows if row["split"] == "train" and row["physical_view_id"] in probe_views
                  and row["renderer"] in scored]
    val_final = meta["splits"].get("val", {}).get("status") == "final"
    val_rows = ([row for row in eval_rows(rows, "val", SCREEN_FRAME_STRIDE) if row["renderer"] in scored]
                if val_final else [])
    fields = epoch_fields(table, [name for name in meta["renderers"] if name in scored])
    step_times = []
    for epoch in range(start_epoch, args.epochs):
        state = run_epoch(run, loader, sampler, epoch, start_view, stop_event,
                          on_step=_timed(on_step, step_times) if args.probe_steps else on_step)
        start_view = 0
        if state == "probe":
            write_json(args.out / PROBE_NAME, _probe_report(run, step_times))
            return 0
        if state == "stopped":
            print(f"[g3-seg train] stopped in epoch {epoch}; resume with the same --out", flush=True)
            return EXIT_INTERRUPTED
        row = _epoch_row(run, epoch)
        row["snapshot"] = ""
        if args.snapshot_epochs is None or epoch + 1 in args.snapshot_epochs or epoch + 1 == args.epochs:
            snapshot = Path(SNAPSHOT_DIR) / f"epoch_{epoch + 1:03d}_ema.pt"
            checkpoints.save_checkpoint(args.out / snapshot, args.model, run.ema.module.state_dict(),
                                        classes=meta["classes"], provenance=_provenance(run, epoch + 1),
                                        arch=_arch(run.config))
            row["snapshot"] = snapshot.as_posix()
        run.epoch_rows.append(row)
        write_epochs(args.out, run.epoch_rows, fields)
        save_last(args.out, run, epoch + 1, 0)           # the epoch is safe before its (optional) scoring
        if _score_epoch(run, row, epoch, probe_rows, val_rows, meta, table, stop_event):
            write_epochs(args.out, run.epoch_rows, fields)
            save_last(args.out, run, epoch + 1, 0)
        print(f"[g3-seg train] epoch {epoch + 1}/{args.epochs} loss={row['loss']} crops/s={row['crops_per_s']} "
              f"stall={row['loader_stall_frac']} probe_macro={row.get('probe_macro_8x3')}", flush=True)
        if stop_event.is_set() and epoch + 1 < args.epochs:
            print(f"[g3-seg train] stopped after epoch {epoch + 1}; resume with the same --out", flush=True)
            return EXIT_INTERRUPTED
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    return train(args, stop_event=install_sigterm())


# ========================================================================================================
# EPOCH ROWS AND SCORE COLUMNS (shared with training/select.py)
# ========================================================================================================
def epoch_fields(table: dict, renderers) -> list[str]:
    renderers = [name for name in RENDERERS if name in renderers]
    probe = [*(f"probe_mIoU_8class_{r}" for r in renderers), "probe_macro_8x3"]
    val = [*(f"val_mIoU_8class_{r}" for r in renderers), *(f"val_mIoU_core_{r}" for r in renderers),
           "val_macro_8x3", *(f"val_IoU_{name}_{r}" for name in table["scored_names"] for r in renderers)]
    return ["epoch", "step", "wall_s", "lr_max", "loss", "loss_ce", "loss_dice", "loss_consistency", "loss_kd",
            "skipped_steps", "crops", "crops_per_s", "loader_stall_frac", "peak_reserved_mib", "snapshot", *probe,
            "val_set", "val_status", "scored_by", *val]


def score_columns(prefix: str, scores: dict, *, per_class: bool = True) -> dict:
    """epochs.csv columns from eval.summary.renderer_scores: 8-class (and core) mIoU per renderer and the macro."""
    columns = {f"{prefix}_macro_8x3": scores["macro_8xR"]}
    for renderer, values in scores["by_renderer"].items():
        columns[f"{prefix}_mIoU_8class_{renderer}"] = values["mIoU_8class"]
        if per_class:
            columns[f"{prefix}_mIoU_core_{renderer}"] = values["mIoU_core"]
            columns.update({f"{prefix}_IoU_{name}_{renderer}": value for name, value in values["iou"].items()})
    return columns


def frame_scores(results: list[dict], rows: list[dict], table: dict) -> dict:
    """renderer_scores over the own-scope results of score_frames (duplicates excluded by the caller's rows)."""
    by_renderer = {}
    for result in results:
        if result["scope"] == "own":
            by_renderer.setdefault(rows[result["row"]]["renderer"], []).append(result["matrix"])
    return S.renderer_scores(by_renderer, table)


# ========================================================================================================
# HELPERS
# ========================================================================================================
def _part(model_name: str, name: str) -> str:
    if model_name == "unet_ft":
        return "all"
    if model_name == "deeplab_ft":
        return "backbone" if name.startswith("m.backbone.") else "head"
    for prefix, part in (("backbone.", "backbone"), ("aspp.", "aspp")):
        if name.startswith(prefix):
            return part
    return "decoder"


def _new_acc() -> dict:
    return {"loss": 0.0, "ce": 0.0, "dice": 0.0, "consistency": 0.0, "kd": 0.0, "views": 0, "crops": 0,
            "wall_s": 0.0, "stall_s": 0.0}


def flipped(net, images: torch.Tensor, dims) -> torch.Tensor:
    """net's logits for images flipped over dims, flipped back (dims empty: the images as they are)."""
    return torch.flip(net(torch.flip(images, list(dims))), list(dims)) if dims else net(images)


def _micro_step(run: Run, item: dict, epoch: int) -> dict | None:
    """Forward/backward one view (one crop at a time in late epochs); None when a loss was not finite."""
    args, device = run.args, run.device
    images = infer.to_tensor(item["images"], device)
    targets = item["targets"].to(device, non_blocking=True).long()
    same = item["same_label"].to(device, non_blocking=True)
    chunks = [slice(r, r + 1) for r in range(images.shape[0])] if run.late(epoch) else [slice(0, images.shape[0])]
    scale = 1.0 / (SHARED["views_per_step"] * len(chunks))
    totals = {"loss": 0.0, "ce": 0.0, "dice": 0.0, "consistency": 0.0, "kd": 0.0}
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    distill, teachers = run.config.get("distill"), run.teachers
    if item.get("clean") and run.clean_teachers:         # a clean view: distilled from the clean-image teachers
        distill, teachers = run.config["clean"], run.clean_teachers
    for chunk in chunks:
        teacher_probs = None
        if teachers:                                     # first, so their activations are freed before the student's
            with torch.no_grad():
                with autocast:
                    teacher_logits = [flipped(teacher, images[chunk], dims) for teacher in teachers
                                      for dims in distill.get("flips") or [[]]]
                teacher_probs = teacher_probabilities(teacher_logits, distill["temperature"])
            del teacher_logits
        with autocast:
            logits = run.model(images[chunk])
        logits = logits.float()
        loss, parts = ce_dice(logits, targets[chunk], run.table["scored_ids"], SHARED["dice_weight"])
        consistency = renderer_consistency(logits, same) if args.consistency == "js" else None
        if consistency is not None:
            loss = loss + args.consistency_weight * consistency
        kd = None
        if teacher_probs is not None:
            kd = distillation(logits, teacher_probs, targets[chunk], distill["temperature"])
            loss = loss + distill["weight"] * kd
        if not bool(torch.isfinite(loss)):
            return None
        (loss * scale).backward()
        totals["loss"] += float(loss) / len(chunks)
        totals["ce"] += float(parts["ce"]) / len(chunks)
        totals["dice"] += float(parts["dice"]) / len(chunks)
        totals["consistency"] += (float(consistency) if consistency is not None else 0.0) / len(chunks)
        totals["kd"] += (float(kd) if kd is not None else 0.0) / len(chunks)
    return totals


def _optimizer_step(run: Run, skip: bool) -> None:
    """Set the scheduled learning rates, then step and update the EMA, or skip a window with a non-finite loss."""
    warmup, total = run.schedule
    scale = lr_scale(run.step, warmup, total)
    for group in run.optimizer.param_groups:
        group["lr"] = group["base_lr"] * scale
    if skip:
        run.skipped += 1
        run.nonfinite_run += 1
        if run.nonfinite_run >= MAX_NONFINITE:
            raise RuntimeError(f"{MAX_NONFINITE} optimizer steps in a row had a non-finite loss; stopping")
    else:
        run.optimizer.step()
        run.ema.update_parameters(run.model)
        run.nonfinite_run = 0
    run.optimizer.zero_grad(set_to_none=True)
    run.step += 1


def _score_epoch(run: Run, row: dict, epoch: int, probe_rows: list[dict], val_rows: list[dict], meta: dict,
                 table: dict, stop_event: threading.Event) -> bool:
    """Add the epoch's probe and val (screen) scores to row; return whether anything was scored.

    Skipped once stop_event is set (also between frames); a CUDA out-of-memory error skips that score only. Either
    way the epoch was saved before, and training/select.py can fill val afterwards.
    """
    args, net = run.args, run.ema.module
    jobs = []
    if probe_rows and args.probe_every and (epoch + 1) % args.probe_every == 0:
        jobs.append(("probe", probe_rows, False))
    if val_rows and args.val_every and (epoch + 1) % args.val_every == 0:
        jobs.append(("val", val_rows, True))
    scored = False
    for prefix, rows, screen in jobs:
        if stop_event.is_set():
            break
        if run.device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            scores = _scores(net, rows, meta, table, run, bf16=screen, stop_event=stop_event)
        except ScoringInterrupted as stop:
            print(f"[g3-seg train] epoch {epoch + 1} {prefix} scoring {stop}", flush=True)
            break
        except torch.cuda.OutOfMemoryError:
            print(f"[g3-seg train] epoch {epoch + 1} {prefix} scoring ran out of GPU memory; skipped", flush=True)
            continue
        if prefix == "probe":
            row.update(score_columns("probe", scores, per_class=False))
        else:
            row.update(val_set="val", val_status="final", scored_by="in_training_screen",
                       **score_columns("val", scores))
        scored = True
    if run.device.type == "cuda":
        torch.cuda.empty_cache()
    return scored


def _scores(net, rows: list[dict], meta: dict, table: dict, run: Run, *, bf16: bool = False,
            stop_event=None) -> dict:
    """Full-frame scores of the EMA network on rows (fp32, or bf16 to screen), through eval.score.score_frames."""
    spec = ModelSpec("ema", run.args.model, "ema", "native", None, None, net=net)
    results = score_frames([spec], rows, roots(meta), run.device, table=table, workers=run.args.eval_workers,
                           log_every=0, bf16=bf16, stop_event=stop_event)
    return frame_scores(results, rows, table)


def _epoch_row(run: Run, epoch: int) -> dict:
    acc, views = run.acc, max(1, run.acc["views"])
    peak = torch.cuda.max_memory_reserved(run.device) / 2**20 if run.device.type == "cuda" else None
    return {"epoch": epoch + 1, "step": run.step, "wall_s": round(acc["wall_s"], 3),
            "lr_max": max(group["lr"] for group in run.optimizer.param_groups),
            "loss": acc["loss"] / views, "loss_ce": acc["ce"] / views, "loss_dice": acc["dice"] / views,
            "loss_consistency": acc["consistency"] / views, "loss_kd": acc["kd"] / views,
            "skipped_steps": run.skipped, "crops": acc["crops"],
            "crops_per_s": round(acc["crops"] / acc["wall_s"], 4) if acc["wall_s"] else None,
            "loader_stall_frac": round(acc["stall_s"] / acc["wall_s"], 4) if acc["wall_s"] else None,
            "peak_reserved_mib": peak}


def _arch(config: dict) -> dict | None:
    """The network snapshots record: the start snapshot's, UNetWidth for a run at another width, else the model's own
    (None)."""
    if config.get("init_checkpoint"):
        return config["init_checkpoint"]["arch"]
    width = config.get("width")
    return {"class": "UNetWidth", "kwargs": {"nc": NUM_CLASSES, "width": int(width)}} if width else None


def _provenance(run: Run, epoch: int) -> dict:
    return {**run.init, "dataset_id": run.config["dataset_id"], "train_fingerprint": run.config["train_fingerprint"],
            "train_seeds": run.config["train_seeds"], "epoch": epoch, "step": run.step, "run_dir": str(run.args.out),
            "code_sha256": run.config["code_sha256"]}


def _config(args, meta: dict, variant_summary: dict | None = None, sensor: dict | None = None,
            appearance: dict | None = None, parts: dict | None = None, ramp: dict | None = None,
            copy_paste: dict | None = None, distill: dict | None = None, geometry: dict | None = None,
            affine: dict | None = None, background: dict | None = None, reflection: dict | None = None,
            clean: dict | None = None, start: dict | None = None, amp_mix: dict | None = None,
            randconv: dict | None = None) -> dict:
    g2_root = Path(getattr(args, "g2_root", None) or meta["roots"]["g2"])
    cache_root = args.cache_root or g2_root / "datasets" / "cache"
    train_renderers = getattr(args, "train_renderers", None)
    return {"schema": "g3-seg-train-config-v1", "model": args.model, "dataset": str(args.dataset),
            "dataset_id": meta.get("dataset_id"), "train_fingerprint": meta["train_fingerprint"],
            "train_seeds": [int(seed) for seed in meta["splits"]["train"]["seeds"]],
            "g2_root": str(g2_root), "cache_root": str(cache_root), "recipe": RECIPES[args.model],
            "shared": {**SHARED, "betas": list(SHARED["betas"])}, "seed": args.seed, "init_seed": args.init_seed,
            "width": getattr(args, "width", None), "init_checkpoint": start,
            "snapshot_epochs": sorted(set(args.snapshot_epochs)) if getattr(args, "snapshot_epochs", None) else None,
            "lr_scale": args.lr_scale if getattr(args, "lr_scale", 1.0) != 1.0 else None,
            "epochs": args.epochs, "bn": args.bn, "consistency": args.consistency,
            "consistency_weight": args.consistency_weight, "aug": args.aug, "crop": args.crop,
            "late_crop": args.late_crop, "late_epochs": args.late_epochs, "workers": args.workers,
            "train_renderers": None if not train_renderers else [name for name in RENDERERS if name in train_renderers],
            "raster_variants": variant_summary, "sensor": sensor, "appearance": appearance, "parts": parts,
            "ramp": ramp, "copy_paste": copy_paste, "distill": distill, "geometry": geometry, "affine": affine,
            "background": background, "reflection": reflection, "clean": clean, "amp_mix": amp_mix,
            "randconv": randconv,
            "args": {key: [str(item) for item in value]
                     if isinstance(value, list) and key in ("raster_variants", "teacher", "clean_teacher")
                     else str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "code_sha256": checkpoints.code_hashes("models", "training", "eval", "dataset"),
            "environment": _environment()}


def _environment() -> dict:
    import PIL
    import torchvision

    cuda = torch.cuda.is_available()
    # str(): torch.__version__ is a TorchVersion, which a weights_only load of ckpt_last.pt would refuse.
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "numpy": str(np.__version__), "pillow": str(PIL.__version__),
            "cuda": None if torch.version.cuda is None else str(torch.version.cuda),
            "device": torch.cuda.get_device_name(0) if cuda else "cpu"}


def _timed(on_step, step_times: list):
    """Wrap on_step to record each optimizer step's wall-clock end (for probe.json)."""
    def hook(run):
        step_times.append(time.perf_counter())
        if on_step is not None:
            on_step(run)
    return hook


def _probe_report(run: Run, step_times: list) -> dict:
    """Peak memory, crops/s, s/step (median after the first tenth) and loader stall fraction of a probe run."""
    gaps = [b - a for a, b in zip(step_times, step_times[1:])]
    settled = gaps[max(1, len(gaps) // 10):] or gaps
    cuda = run.device.type == "cuda"
    return {"schema": "g3-seg-train-probe-v1", "model": run.args.model, "steps": run.step,
            "views_per_step": SHARED["views_per_step"],
            "peak_reserved_mib": torch.cuda.max_memory_reserved(run.device) / 2**20 if cuda else None,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(run.device) / 2**20 if cuda else None,
            "s_per_step": statistics.median(settled) if settled else None,
            "crops_per_s": run.acc["crops"] / run.acc["wall_s"] if run.acc["wall_s"] else None,
            "loader_stall_frac": run.acc["stall_s"] / run.acc["wall_s"] if run.acc["wall_s"] else None,
            "slices_recipe": RECIPES[run.args.model]["slices"],
            "slices_granted": os.environ.get("SLURM_SHARDS_ON_NODE"),
            "gpu_mem_budget_mib": os.environ.get("JWST_GPU_MEM_BUDGET_MIB"),
            "deterministic": bool(run.args.deterministic), "environment": _environment()}


if __name__ == "__main__":
    raise SystemExit(main())
