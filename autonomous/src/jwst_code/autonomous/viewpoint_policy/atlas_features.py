"""Image features of a viewpoint atlas: every perception model segments every image of every atlas pose, and
mask_features turns each mask into the 24 values the policies read. Writes ATLAS/atlas.npz (--out names another
file; the Atlas the episodes load) and, for the models named with --keep-masks-suffix, the predicted masks for the
report's images.

Images per pose:
- evaluation: "raster" (the nominal Raster render), "rt" (RTX real time) and "pt" (path traced, 128 spp);
- domain-randomized training images, as the full-DR segmenter trained on them: "dr0" is the nominal render and "dr1"
  to "dr<K>" the K randomized renders of the folder --dr-name (default raster_dr; atlas_raster writes another
  randomization's renders to another folder), each with one draw of the training camera randomization
  (SENSOR_RANDOMIZATION), seeded per (seed, pose, image).

    python -m autonomous.viewpoint_policy.atlas_features ATLAS --models-dir DIR MODEL [MODEL ...]
        [--snapshot snapshots/epoch_020_ema.pt] [--dr-name raster_dr] [--out atlas.npz]
The jwst-base python (torch and the segmentation models), GPU.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from autonomous.viewpoint_policy.atlas import FEATURE_SIZE, Atlas, mask_features, truth_camera_axes

SENSOR_STREAM = 2
EVALUATION = ("raster", "rt", "pt")
DR_NAME = "raster_dr"


def source_path(atlas_dir: Path, variant: str, pose: int, dr_name: str = DR_NAME) -> Path:
    """The rendered image of one pose: raster, raster_dr<k> (randomized render k of folder dr_name), rt or pt."""
    if variant == "raster":
        return atlas_dir / "raster_nominal" / f"frame_{pose:06d}" / "rgb_raster_dr01.png"
    if variant.startswith("raster_dr"):
        return atlas_dir / dr_name / f"frame_{pose:06d}" / f"rgb_raster_dr{int(variant[9:]):02d}.png"
    return atlas_dir / "rtx" / variant / f"pose_{pose:04d}.png"


def atlas_image(atlas_dir: Path, variant: str, pose: int, *, sensor: dict, seed: int,
                dr_name: str = DR_NAME) -> np.ndarray:
    """uint8 (H, W, 3) of one atlas image; dr<k> is randomized render k (0: the nominal) with its camera draw."""
    from G2_benchmark.dataset.images import decode_rgb
    from G2_benchmark.training.data import _sensor

    if not variant.startswith("dr"):
        return decode_rgb(source_path(atlas_dir, variant, pose))
    k = int(variant[2:])
    rgb = decode_rgb(source_path(atlas_dir, "raster" if k == 0 else f"raster_dr{k}", pose, dr_name))
    return _sensor(rgb, np.random.default_rng([seed, pose, k, SENSOR_STREAM]), sensor)


def build(atlas_dir: Path, models_dir: Path, models: list[str], *, randomized: int = 4, seed: int = 50,
          keep_masks_suffix: str = "_s50", keep_images: int = 16, snapshot: str = "snapshots/epoch_020_ema.pt",
          dr_name: str = DR_NAME, out_name: str = "atlas.npz", device: str = "cuda", segmenter=None,
          workers: int = 6, prefetch: int = 2, log=print) -> dict:
    """segmenter(checkpoint path, device) -> callable(rgb) -> {"mask": (H, W) uint8}; default the trained models'.

    workers threads decode (and camera-randomize) the images of the next prefetch poses while the models segment the
    current one; every draw is seeded per pose and image, so the result does not depend on the threads. The kept
    training images go to dr_images/ (dr_images_<dr_name>/ for another randomized folder) and the summary beside
    the atlas file, named after it.
    """
    from PIL import Image

    from G2_benchmark.training.data import load_sensor

    if segmenter is None:
        from G2_benchmark.models.infer import Segmenter

        segmenter = Segmenter.from_checkpoint
    truth = np.load(atlas_dir / "truth.npz")
    count = len(truth["directions"])
    sensor = load_sensor()
    variants = [*EVALUATION, *(f"dr{k}" for k in range(randomized + 1))]
    sources = [*EVALUATION, *(f"raster_dr{k}" for k in range(1, randomized + 1))]
    missing = [str(source_path(atlas_dir, v, p, dr_name)) for v in sources for p in range(count)
               if not source_path(atlas_dir, v, p, dr_name).is_file()]
    kept_images = atlas_dir / ("dr_images" if dr_name == DR_NAME else f"dr_images_{dr_name}")
    if missing:
        raise FileNotFoundError(f"{len(missing)} atlas images are missing, e.g. {missing[0]}")
    segmenters = {name: segmenter(models_dir / name / snapshot, device) for name in models}
    features = {name: {v: np.zeros((count, FEATURE_SIZE), dtype=np.float32) for v in variants} for name in models}
    keep_masks = {name for name in models if name.endswith(keep_masks_suffix)}
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        def images(pose):
            return [pool.submit(atlas_image, atlas_dir, variant, pose, sensor=sensor, seed=seed, dr_name=dr_name)
                    for variant in variants]

        ahead = [images(pose) for pose in range(min(max(1, prefetch), count))]
        for pose in range(count):
            pending = ahead.pop(0)
            if pose + len(ahead) + 1 < count:
                ahead.append(images(pose + len(ahead) + 1))
            for variant, future in zip(variants, pending):
                rgb = future.result()
                if variant.startswith("dr") and pose < keep_images:
                    out = kept_images / variant / f"pose_{pose:04d}.png"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(rgb).save(out, compress_level=1)
                for name, segment in segmenters.items():
                    mask = segment(rgb)["mask"]
                    features[name][variant][pose] = mask_features(mask)
                    if name in keep_masks:
                        out = atlas_dir / "pred" / name / variant / f"pose_{pose:04d}.png"
                        out.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(mask).save(out, compress_level=1)
            if pose % 32 == 0:
                log(f"[atlas features] {pose + 1}/{count} poses, {time.perf_counter() - started:.0f} s")
    axes = truth_camera_axes(truth["rotations"], truth["camera_rotation"]) if "rotations" in truth.files else None
    atlas = Atlas(truth["directions"], float(truth["standoff_m"]), truth["visible"], truth["sample_region"], features,
                  {"truth": str(atlas_dir / "truth.npz"), "models": {name: str(models_dir / name) for name in models},
                   "variants": variants, "randomized_renders": dr_name, "snapshot": snapshot,
                   "sensor_randomization": sensor, "sensor_seed": [seed, SENSOR_STREAM],
                   "table_sha256": str(truth["table_sha256"]),
                   "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, axes)
    digest = atlas.save(atlas_dir / out_name)
    summary = {name: {v: {"mean_fraction_by_class": features[name][v][:, 0::3].mean(0).round(4).tolist()}
                      for v in variants} for name in models}
    (atlas_dir / f"{Path(out_name).stem}_features_summary.json").write_text(
        json.dumps({"sha256": digest, **summary}, indent=1), encoding="utf-8")
    return {"atlas": str(atlas_dir / out_name), "sha256": digest, "poses": count, "models": models,
            "variants": variants, "seconds": round(time.perf_counter() - started)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("atlas", type=Path, help="folder with truth.npz and the Raster and RTX renders")
    parser.add_argument("models", nargs="+", help="model folder names under --models-dir")
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--snapshot", default="snapshots/epoch_020_ema.pt", help="checkpoint inside a model folder")
    parser.add_argument("--dr-name", default=DR_NAME, help="folder of the randomized Raster renders")
    parser.add_argument("--out", default="atlas.npz", help="atlas file written in ATLAS")
    parser.add_argument("--randomized", type=int, default=4, help="randomized Raster renders per pose")
    parser.add_argument("--seed", type=int, default=50, help="seed of the camera randomization draws")
    parser.add_argument("--keep-masks-suffix", default="_s50", help="keep the masks of models ending with this")
    parser.add_argument("--keep-images", type=int, default=16, help="randomized training images kept (first poses)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=6, help="threads decoding the next poses' images")
    args = parser.parse_args(argv)
    result = build(args.atlas, args.models_dir, args.models, randomized=args.randomized, seed=args.seed,
                   keep_masks_suffix=args.keep_masks_suffix, keep_images=args.keep_images, snapshot=args.snapshot,
                   dr_name=args.dr_name, out_name=args.out, device=args.device, workers=args.workers,
                   log=lambda line: print(line, flush=True))
    import torch

    if torch.cuda.is_available():
        result["peak_cuda_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
