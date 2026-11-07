"""Decode the dataset's PNGs and keep a content-addressed uint8 RGB cache for training.

RT/PT photos are RGBA PNGs; every decoder drops alpha with PIL's convert("RGB"), as Group 2's trainer does
(perception_baseline.py:687). Masks are mode-L family ids, refused when they hold ids outside {0..9, 255}. Only RGB
is cached: a 2464x2056 frame is 15.2 MB as a raw .npy that memory-maps, while masks are 13-70 KB PNGs that decode in
about 15 ms. A cache entry is named by the source PNG's sha256 (<root>/<sha[:2]>/<sha>.npy), so identical images share
one entry and a changed source cannot hit a stale one. No interface imports. decode_worker_init sets up every
DataLoader worker that decodes these files (training crops and scoring frames).

Usage from the package root: python -m G2_benchmark.dataset.images --dataset <dataset dir> [--cache-root DIR]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import time
import uuid

import numpy as np

from G2_benchmark.capture.source_index import file_sha256
from G2_benchmark.dataset.tables import META_NAME, read_dataset, roots


CACHE_SCHEMA = "g3-seg-rgb-cache-v1"
MASK_IDS = frozenset([*range(10), 255])
# A cache entry being rewritten is short for a moment (the AWS lane re-copies a job's declared inputs onto its node when
# the job starts, also under a run already reading them there): such a read is tried again before the PNG is decoded.
CACHE_READ_TRIES = int(os.environ.get("G3_CACHE_READ_TRIES", "5"))
CACHE_READ_WAIT_S = float(os.environ.get("G3_CACHE_READ_WAIT_S", "2.0"))


# ========================================================================================================
# DECODING
# ========================================================================================================
def decode_rgb(path) -> np.ndarray:
    """uint8 (H, W, 3) of one PNG; alpha dropped."""
    from PIL import Image

    with Image.open(path) as image:
        return np.array(image.convert("RGB"))          # a writable copy (torch refuses read-only buffers)


def decode_mask(path) -> np.ndarray:
    """uint8 (H, W) family ids of one mode-L mask PNG; refuse other modes and ids outside {0..9, 255}."""
    from PIL import Image

    with Image.open(path) as image:
        if image.mode != "L":
            raise ValueError(f"{path}: family-id masks are mode L, not {image.mode}")
        mask = np.asarray(image)
    present = np.flatnonzero(np.bincount(mask.reshape(-1), minlength=256))
    if not set(present.tolist()) <= MASK_IDS:
        raise ValueError(f"{path}: mask holds ids outside the family table: {sorted(set(present.tolist()) - MASK_IDS)}")
    return mask


def decode_worker_init(worker_id: int) -> None:
    """DataLoader worker setup for training and scoring: one intra-op thread; SIGTERM and SIGINT ignored.

    Slurm's --signal and preemption signal every process of the step. PyTorch's own worker handler would let a
    worker die of a SIGTERM its parent did not send, and the main process would then fail with "DataLoader worker
    killed" before it can save; ignoring the signal leaves the stop to the main process.
    """
    import torch

    torch.set_num_threads(1)
    if os.name == "posix":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)


# ========================================================================================================
# CACHE: LOOKUP, READ AND BUILD
# ========================================================================================================
def cache_file(cache_root, sha256: str) -> Path:
    return Path(cache_root) / sha256[:2] / f"{sha256}.npy"


def open_rgb(row: dict, data_roots: dict, cache_root=None) -> np.ndarray:
    """The uint8 RGB of one row: memory-mapped from the cache when present, else decoded from its PNG. An entry that
    fails to load is read again up to CACHE_READ_TRIES times, CACHE_READ_WAIT_S apart, then decoded from its PNG."""
    if cache_root is not None and row.get("image_sha256"):
        entry = cache_file(cache_root, row["image_sha256"])
        for attempt in range(CACHE_READ_TRIES):
            if not entry.is_file():
                break
            try:
                return np.load(entry, mmap_mode="r")
            except (ValueError, OSError, EOFError):
                if attempt + 1 < CACHE_READ_TRIES:
                    time.sleep(CACHE_READ_WAIT_S)
    return decode_rgb(Path(data_roots[row["image_root"]]) / row["image_path"])


def uncached_rows(rows, cache_root) -> list[dict]:
    """The rows open_rgb would decode from PNG instead of the cache (no image hash, or no entry yet)."""
    return [row for row in rows
            if not row.get("image_sha256") or not cache_file(cache_root, row["image_sha256"]).is_file()]


def build_cache(dataset_dir, cache_root, *, splits=("train",), workers: int = 16) -> dict:
    """Decode every image of the given splits into the cache once; return counts.

    Each source is re-hashed against the row's image_sha256 before it is decoded (a mismatch is refused); an entry
    that already loads as uint8 HxWx3 is reused. Entries are written to a temporary and published with os.replace.
    """
    rows, meta = read_dataset(dataset_dir)
    data_roots = roots(meta)
    wanted = {}
    for row in rows:
        if row["split"] in splits:
            if not row.get("image_sha256"):
                raise ValueError(f"{row['row_id']}: the dataset was built without image hashes; rebuild it")
            wanted.setdefault(row["image_sha256"], Path(data_roots[row["image_root"]]) / row["image_path"])
    cache_root = Path(cache_root)

    def one(item):
        sha256, source = item
        entry = cache_file(cache_root, sha256)
        if _valid_entry(entry):
            return "reused", entry.stat().st_size
        if file_sha256(source) != sha256:
            raise ValueError(f"{source}: sha256 differs from the dataset row")
        rgb = decode_rgb(source)
        entry.parent.mkdir(parents=True, exist_ok=True)
        temporary = entry.with_name(f"{entry.stem}.{uuid.uuid4().hex}.tmp.npy")
        try:
            np.save(temporary, rgb, allow_pickle=False)
            os.replace(temporary, entry)
        finally:
            temporary.unlink(missing_ok=True)
        return "built", entry.stat().st_size

    with ThreadPoolExecutor(max(1, workers)) as pool:
        results = list(pool.map(one, sorted(wanted.items())))
    return {"schema": CACHE_SCHEMA, "cache_root": str(cache_root), "splits": list(splits), "entries": len(results),
            "built": sum(state == "built" for state, _ in results),
            "reused": sum(state == "reused" for state, _ in results), "bytes": sum(size for _, size in results)}


def main(argv=None) -> int:
    """Fill the RGB cache for a dataset's splits and print the counts."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True, help="dataset folder holding rows.csv and dataset.json")
    parser.add_argument("--cache-root", type=Path, help="cache folder (default <G2 root>/datasets/cache)")
    parser.add_argument("--splits", nargs="+", default=["train"], help="splits to cache (default train)")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    cache_root = args.cache_root or default_cache_root(args.dataset)
    print(json.dumps(build_cache(args.dataset, cache_root, splits=tuple(args.splits), workers=args.workers)),
          flush=True)
    return 0


def default_cache_root(dataset_dir) -> Path:
    """<G2 root>/datasets/cache, from the dataset's recorded G2 root."""
    meta = json.loads((Path(dataset_dir) / META_NAME).read_text(encoding="utf-8"))
    return Path(meta["roots"]["g2"]) / "datasets" / "cache"


def _valid_entry(entry: Path) -> bool:
    if not entry.is_file():
        return False
    try:
        array = np.load(entry, mmap_mode="r")
    except (ValueError, OSError):
        return False
    return array.dtype == np.uint8 and array.ndim == 3 and array.shape[2] == 3


if __name__ == "__main__":
    raise SystemExit(main())
