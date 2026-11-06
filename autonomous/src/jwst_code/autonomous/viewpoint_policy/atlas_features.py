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

A model folder that holds ensemble.json (segmenters.py: a flip-averaged ensemble of several checkpoints) is read as
that ensemble; any other folder through its --snapshot checkpoint.

A run resumes: the finished poses' features are saved to <atlas file stem>_partial.npz every --save-every poses and
on SIGTERM (a Slurm time limit or scancel; the run then exits 75), the next run with the same settings continues
after them, and a run that finds the atlas built with the same settings exits at once (build has the details). The
partial file and the summary sit beside the atlas file, so an --out in its own folder (an AWS job's declared output
folder) keeps everything the run writes there except the kept masks and images, which stay under ATLAS.

    python -m autonomous.viewpoint_policy.atlas_features ATLAS --models-dir DIR MODEL [MODEL ...]
        [--snapshot snapshots/epoch_020_ema.pt] [--dr-name raster_dr] [--out atlas.npz] [--save-every 16]
The jwst-base python (torch and the segmentation models), GPU.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import threading
import time

import numpy as np

from autonomous.viewpoint_policy.atlas import FEATURE_SIZE, Atlas, file_sha256, mask_features, truth_camera_axes

SENSOR_STREAM = 2
EVALUATION = ("raster", "rt", "pt")
DR_NAME = "raster_dr"
EXIT_INTERRUPTED = 75                   # as the segmentation trainer: stopped by SIGTERM with the finished work saved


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
          workers: int = 6, prefetch: int = 2, save_every: int = 16, stop=None, log=print) -> dict:
    """segmenter(checkpoint path, device) -> callable(rgb) -> {"mask": (H, W) uint8}; default the trained models'.

    workers threads decode (and camera-randomize) the images of the next prefetch poses while the models segment the
    current one; every draw is seeded per pose and image, so the result does not depend on the threads. The kept
    training images go to dr_images/ (dr_images_<dr_name>/ for another randomized folder) and the summary beside
    the atlas file, named after it.

    Resuming: the features of the finished poses go to <atlas file stem>_partial.npz every save_every poses and when
    stop() turns true (checked before each image; a pose cut short is segmented again), and the result then has
    "stopped" and no atlas. A later call with the same settings (models and their checkpoints' bytes, snapshot,
    variants, randomized folder, seed, camera randomization, truth table) continues after those poses, and a call
    that finds the atlas file built with the same settings (its summary records them) returns it without segmenting
    anything. A partial file of other settings is refused rather than mixed in.
    """
    from PIL import Image

    from G2_benchmark.training.data import load_sensor

    if segmenter is None:
        from autonomous.viewpoint_policy.segmenters import load_segmenter as segmenter
    stop = stop or (lambda: False)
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
    checkpoints = {name: (models_dir / name / "ensemble.json" if (models_dir / name / "ensemble.json").is_file()
                          else models_dir / name / snapshot) for name in models}
    settings = json.loads(json.dumps({
        "models": list(models), "snapshot": snapshot,
        "checkpoint_sha256": {name: file_sha256(path) if path.is_file() else None
                              for name, path in checkpoints.items()},
        "variants": variants, "randomized_renders": dr_name, "sensor_randomization": sensor,
        "sensor_seed": [seed, SENSOR_STREAM], "table_sha256": str(truth["table_sha256"]), "poses": count}))
    out_path = atlas_dir / out_name                      # an absolute out_name puts the atlas file in another folder
    summary_path = out_path.with_name(f"{out_path.stem}_features_summary.json")
    partial_path = out_path.with_name(f"{out_path.stem}_partial.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file() and summary_path.is_file() and not partial_path.exists():
        built = json.loads(summary_path.read_text(encoding="utf-8"))
        if built.get("settings") == settings and built.get("sha256") == file_sha256(out_path):
            log(f"[atlas features] {out_path.name} is already built with these settings")
            return {"atlas": str(out_path), "sha256": built["sha256"], "poses": count, "models": models,
                    "variants": variants, "seconds": 0, "already_built": True}
    features = {name: {v: np.zeros((count, FEATURE_SIZE), dtype=np.float32) for v in variants} for name in models}
    start = 0
    if partial_path.is_file():
        with np.load(partial_path) as data:
            if json.loads(bytes(data["settings"]).decode("utf-8")) != settings:
                raise ValueError(f"{partial_path} holds features of other settings; remove it to start again")
            start = int(data["done"])
            for name in models:
                for variant in variants:
                    features[name][variant][:start] = data[f"features__{name}__{variant}"][:start]
        log(f"[atlas features] resuming after {start}/{count} poses ({partial_path.name})")

    def save_partial(done):
        temporary = partial_path.with_name(partial_path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, done=np.int64(done),
                     settings=np.frombuffer(json.dumps(settings).encode("utf-8"), dtype=np.uint8),
                     **{f"features__{name}__{v}": features[name][v] for name in models for v in variants})
        os.replace(temporary, partial_path)                 # a kill while writing leaves the last one whole

    segmenters = {name: segmenter(path, device) for name, path in checkpoints.items()}
    keep_masks = {name for name in models if name.endswith(keep_masks_suffix)}
    started = time.perf_counter()
    done, stopped = start, False
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        def images(pose):
            return [pool.submit(atlas_image, atlas_dir, variant, pose, sensor=sensor, seed=seed, dr_name=dr_name)
                    for variant in variants]

        ahead = [images(pose) for pose in range(start, min(start + max(1, prefetch), count))]
        for pose in range(start, count):
            pending = ahead.pop(0)
            if pose + len(ahead) + 1 < count:
                ahead.append(images(pose + len(ahead) + 1))
            for variant, future in zip(variants, pending):
                stopped = stop()
                if stopped:
                    break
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
            if stopped:
                pool.shutdown(wait=True, cancel_futures=True)      # the images read ahead are not needed
                break
            done = pose + 1
            if done < count and done % max(1, save_every) == 0:
                save_partial(done)
            if pose % 32 == 0:
                log(f"[atlas features] {pose + 1}/{count} poses, {time.perf_counter() - started:.0f} s")
    seconds = round(time.perf_counter() - started)
    if done < count:
        save_partial(done)
        log(f"[atlas features] stopped after {done}/{count} poses, {seconds} s; {partial_path.name} keeps them")
        return {"atlas": None, "partial": str(partial_path), "done": done, "poses": count, "models": models,
                "variants": variants, "seconds": seconds, "stopped": True}
    axes = truth_camera_axes(truth["rotations"], truth["camera_rotation"]) if "rotations" in truth.files else None
    atlas = Atlas(truth["directions"], float(truth["standoff_m"]), truth["visible"], truth["sample_region"], features,
                  {"truth": str(atlas_dir / "truth.npz"), "models": {name: str(models_dir / name) for name in models},
                   "variants": variants, "randomized_renders": dr_name, "snapshot": snapshot,
                   "checkpoint_sha256": settings["checkpoint_sha256"],
                   "sensor_randomization": sensor, "sensor_seed": [seed, SENSOR_STREAM],
                   "table_sha256": str(truth["table_sha256"]),
                   "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, axes)
    digest = atlas.save(out_path)
    summary = {name: {v: {"mean_fraction_by_class": features[name][v][:, 0::3].mean(0).round(4).tolist()}
                      for v in variants} for name in models}
    summary_path.write_text(json.dumps({"sha256": digest, "settings": settings, **summary}, indent=1),
                            encoding="utf-8")
    partial_path.unlink(missing_ok=True)
    return {"atlas": str(out_path), "sha256": digest, "poses": count, "models": models, "variants": variants,
            "seconds": seconds, "resumed_from": start}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("atlas", type=Path, help="folder with truth.npz and the Raster and RTX renders")
    parser.add_argument("models", nargs="+", help="model folder names under --models-dir")
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--snapshot", default="snapshots/epoch_020_ema.pt", help="checkpoint inside a model folder")
    parser.add_argument("--dr-name", default=DR_NAME, help="folder of the randomized Raster renders")
    parser.add_argument("--out", default="atlas.npz",
                        help="atlas file, in ATLAS or at an absolute path; its summary and partial file go beside it")
    parser.add_argument("--randomized", type=int, default=4, help="randomized Raster renders per pose")
    parser.add_argument("--seed", type=int, default=50, help="seed of the camera randomization draws")
    parser.add_argument("--keep-masks-suffix", default="_s50", help="keep the masks of models ending with this")
    parser.add_argument("--keep-images", type=int, default=16, help="randomized training images kept (first poses)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=6, help="threads decoding the next poses' images")
    parser.add_argument("--save-every", type=int, default=16, help="poses between saves of the partial file")
    args = parser.parse_args(argv)
    stopping = threading.Event()

    def on_sigterm(signum, frame):
        print(f"[atlas features] signal {signum}: saving the finished poses", flush=True)
        stopping.set()

    signal.signal(signal.SIGTERM, on_sigterm)
    result = build(args.atlas, args.models_dir, args.models, randomized=args.randomized, seed=args.seed,
                   keep_masks_suffix=args.keep_masks_suffix, keep_images=args.keep_images, snapshot=args.snapshot,
                   dr_name=args.dr_name, out_name=args.out, device=args.device, workers=args.workers,
                   save_every=args.save_every, stop=stopping.is_set, log=lambda line: print(line, flush=True))
    import torch

    if torch.cuda.is_available():
        result["peak_cuda_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print(json.dumps(result), flush=True)
    return EXIT_INTERRUPTED if result.get("stopped") else 0


if __name__ == "__main__":
    raise SystemExit(main())
