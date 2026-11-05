"""Seal a frame-level train/val/test split for one generated run, for B6 development results.

Writes splits.json (the trainer's own DATASET_SEED hash rule, minus frames the nominal validator
failed), family_support.json (group2 pixel support per split) and manifest.json into OUT, then makes
OUT read-only. The split measures pose generalization within one scene configuration, not held-out
families; it is not a B3 registry entry (D-chuang-009).

  python seal_frame_split.py DATASET OUT --nominal <nominal_validation.json> [--frames 10000]
         [--seed 50] [--resolution 1920x1080] [--workers 16] [--no-seal]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
SCOPE = ("One run, seed {seed}, poses drawn independently per frame (frame_indexed_reseed). The split measures "
         "generalization across poses within one scene configuration, not to held-out families; it is not a "
         "B3-registered family split. Checkpoint selection uses val only; test is scored once per reported run.")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_trainer(dataset, splits, seed):
    """Import the maintained trainer as a library with the split table as its split authority."""
    os.environ.update(DATASET=str(dataset), SPLITS=str(splits), DATASET_SEED=str(seed), TAXONOMY="group2",
                      RENDERER="rt", OUT=str(Path(splits).parent / "_trainer_import"), MLFLOW_ENABLED="0")
    sys.path.insert(0, str(REPO / "benchmark/src/perception"))
    import perception_baseline as pb
    return pb


def hash_split(seed, frame, train_frac=0.70, val_frac=0.15):
    """The trainer's split_of() fallback, restated so the table can be built before the trainer loads it."""
    h = int(hashlib.sha256(f"{seed}:{frame}".encode()).hexdigest(), 16) % 1000 / 1000.0
    return "train" if h < train_frac else "val" if h < train_frac + val_frac else "test"


def family_support(pb, items, workers):
    """Pixel count and frame presence per group2 family, per split, from the semantic masks."""
    families = {i: n for n, i in pb.NAME2ID.items()}
    counts = {s: np.zeros(pb.NUM_CLASSES, dtype=np.int64) for s in ("train", "val", "test")}
    present = {s: np.zeros(pb.NUM_CLASSES, dtype=np.int64) for s in ("train", "val", "test")}

    def count(item):
        seg = np.asarray(Image.open(item[1]).convert("RGB"), dtype=np.int64)
        packed = (seg[..., 0] << 16) | (seg[..., 1] << 8) | seg[..., 2]
        cmap = pb.color_map(item[2])
        keys = np.array([(r << 16) | (g << 8) | b for (r, g, b) in cmap], dtype=np.int64)
        vals = np.array(list(cmap.values()), dtype=np.int64)
        order = np.argsort(keys)
        keys, vals = keys[order], vals[order]
        pos = np.searchsorted(keys, packed).clip(max=len(keys) - 1)
        ids = np.where(keys[pos] == packed, vals[pos], 0)
        return item[3], np.bincount(ids.ravel(), minlength=pb.NUM_CLASSES)

    with ThreadPoolExecutor(workers) as pool:
        for n, (split, fc) in enumerate(pool.map(count, items), 1):
            counts[split] += fc
            present[split] += fc > 0
            if n % 1000 == 0:
                print(f"  {n}/{len(items)} masks counted", flush=True)
    out = {}
    for split in ("train", "val", "test"):
        obj = sum(int(counts[split][i]) for i in range(pb.NUM_CLASSES) if families[i] != "background")
        out[split] = {families[i]: {"pixels": int(counts[split][i]), "frames_present": int(present[split][i]),
                                    "object_share_pct": None if families[i] == "background" or not obj
                                    else round(100 * int(counts[split][i]) / obj, 4)}
                      for i in range(pb.NUM_CLASSES)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--nominal", type=Path, required=True, help="nominal_validation.json from validate_group1_sample.py")
    p.add_argument("--frames", type=int, default=10000)
    p.add_argument("--seed", type=int, default=50, help="DATASET_SEED of the hash rule (the run's generation seed)")
    p.add_argument("--resolution", default="1920x1080")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--no-seal", action="store_true", help="leave OUT writable (testing)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)

    nominal = json.loads(a.nominal.read_text())
    failed = [r for r in nominal["frames"] if r["status"] != "pass"]
    excluded = sorted(r["frame"] for r in failed)
    reasons = sorted({r["error"] for r in failed})
    print(f"nominal status={nominal['status']} excluded={len(excluded)} reasons={reasons}")

    frames = [f"{i:04d}" for i in range(a.frames)]
    table = {f: hash_split(a.seed, f) for f in frames if f not in set(excluded)}
    splits = a.out / "splits.json"
    splits.write_text(json.dumps(table, indent=0) + "\n")
    counts = {s: sum(v == s for v in table.values()) for s in ("train", "val", "test")}
    print(f"splits: {counts}")

    pb = load_trainer(a.dataset, splits, a.seed)
    items = pb.index_dataset()
    if sorted(it[3] for it in items) != sorted(table.values()):
        raise SystemExit("trainer indexed a different frame set than the table; refusing to seal")
    for f in frames[:50]:
        if f in table and pb.split_of(f) != table[f]:
            raise SystemExit(f"trainer split_of({f}) disagrees with the table")
    print(f"trainer indexed {len(items)} frames under split_source={pb.SPLIT_KEY}")

    support = family_support(pb, items, a.workers)
    (a.out / "family_support.json").write_text(json.dumps(support, indent=1) + "\n")
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = {
        "sealed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sealed_by": os.environ["USER"],
        "cpa_item": "B6 / G2-06, G2-22",
        "dataset": str(a.dataset),
        "source_run_manifest_sha256": sha256(a.dataset.parent / "run_manifest.json"),
        "nominal_validation_sha256": sha256(a.nominal),
        "resolution": a.resolution,
        "renderer_for_training": "rt",
        "policy": f'frame-level: sha256(f"{a.seed}:{{frame_id}}") % 1000 / 1000 < 0.70 train, < 0.85 val, else test; '
                  f"the trainer's own split_of() at commit {commit}",
        "scope": SCOPE.format(seed=a.seed),
        "excluded_frames": excluded,
        "excluded_reason": "; ".join(reasons) + f" ({a.nominal.name})" if reasons else "none",
        "counts": counts,
        "files": {n: sha256(a.out / n) for n in ("family_support.json", "splits.json")},
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    if not a.no_seal:
        for path in [a.out, *a.out.iterdir()]:
            path.chmod(path.stat().st_mode & ~0o222)
    print(f"sealed {a.out}: " + " ".join(f"{n}={h[:12]}" for n, h in manifest["files"].items()))


if __name__ == "__main__":
    main()
