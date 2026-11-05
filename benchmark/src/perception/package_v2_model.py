#!/usr/bin/env python3
"""E2: assemble a frozen v2 model package for the Group 3 inference adapter from sealed training records.

One package holds the frozen scoring profile, semantic contract, trainer and scorer at the training commit,
the per-seed best checkpoints with their metrics and throughput records, a `dataset` link to the shared v2
delivery, the model card and a release.json whose pins (SHA-256 and bytes) cover every frozen file. The
adapter (observation_adapter.py) reads `model` and the checkpoint pins from release.json. Every seed must
share the dataset, split and class-table fingerprints and the network named by --model, or the build stops.

    python package_v2_model.py --out <package dir> --release-id scene_v2_deeplab_20261015 --model deeplabv3_r50 \\
        --seed 1=<record dir with unet_best.pt, perception_metrics.json, throughput.json> --seed 2=... --seed 3=... \\
        --dataset-root <shared v2 delivery root> --trainer-commit <sha> --scoring benchmark/releases/scene_v2_deeplab/scoring.json \\
        --model-card benchmark/releases/scene_v2_deeplab/model_card.md [--known-defect ...] [--do-not-use-on ...] [--seal]

The package is written once; --seal makes files 0440 and directories 0550 afterwards. Paths under a user's
scratch or home directory are refused in release.json so the package can be cited from the repository.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PRIVATE = re.compile(r"/data/scratch/|/home/")
REPO_PINS = {  # name -> repository path copied into frozen/<name>/
    "semantic_contract": "digital_twin/interface/v1/semantic_labels_v1.json",
    "class_alias_map": "benchmark/interface/class_alias_map.json",
    "dataset_schema": "benchmark/interface/synthetic_schema_v2.json",
}
COMMIT_PINS = {  # name -> repository path taken from the training commit
    "model_and_evaluation": "benchmark/src/perception/perception_baseline.py",
    "scorer": "benchmark/src/perception/metrics.py",
}
SEED_FILES = ("unet_best.pt", "perception_metrics.json", "throughput.json", "perception_baseline_report.md")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pin(path, kind, source):
    return {"kind": kind, "path": source, "sha256": sha256(path), "bytes": os.path.getsize(path)}


def git_show(commit, path, dest):
    data = subprocess.run(["git", "-C", REPO, "show", f"{commit}:{path}"], check=True, capture_output=True).stdout
    with open(dest, "wb") as f:
        f.write(data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--release-id", required=True)
    ap.add_argument("--model", required=True, choices=("unet", "deeplabv3_r50"))
    ap.add_argument("--tier", type=int, default=None, help="alignment tier: 1 from-scratch UNet, 2 pretrained DeepLabV3-R50")
    ap.add_argument("--seed", action="append", required=True, metavar="K=DIR", help="seed number and its sealed record directory")
    ap.add_argument("--dataset-root", required=True, help="shared v2 delivery root (contains dataset/)")
    ap.add_argument("--split", required=True, help="the sealed splits.json the seeds were trained on")
    ap.add_argument("--trainer-commit", required=True, help="repository commit the checkpoints were trained at")
    ap.add_argument("--scoring", required=True, help="frozen scoring profile (repository path)")
    ap.add_argument("--model-card", required=True, help="model card (repository path)")
    ap.add_argument("--backbone", default=None, help="pinned backbone weights file, recorded for provenance (deeplabv3_r50)")
    ap.add_argument("--decision", action="append", default=[], help="decisions.md ids that select this package")
    ap.add_argument("--source-record", action="append", default=[], help="records/ directories the seeds come from")
    ap.add_argument("--known-defect", action="append", default=[])
    ap.add_argument("--do-not-use-on", action="append", default=[])
    ap.add_argument("--recommended-seed", type=int, default=None)
    ap.add_argument("--seal", action="store_true")
    a = ap.parse_args(argv)

    out = os.path.abspath(a.out)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; packages are written once")
    seeds = {}
    for spec in a.seed:
        k, d = spec.split("=", 1)
        seeds[int(k)] = os.path.abspath(d)
    for k, d in seeds.items():
        for f in SEED_FILES[:3]:
            if not os.path.exists(os.path.join(d, f)):
                raise SystemExit(f"seed {k}: {os.path.join(d, f)} missing")

    frozen = os.path.join(out, "frozen")
    os.makedirs(os.path.join(frozen, "scoring_profile"))
    shutil.copy(os.path.join(REPO, a.scoring), os.path.join(frozen, "scoring_profile", "scoring.json"))
    pins = {"scoring_profile": pin(os.path.join(frozen, "scoring_profile", "scoring.json"), "repository", a.scoring)}
    for name, rel in REPO_PINS.items():
        os.makedirs(os.path.join(frozen, name))
        dest = os.path.join(frozen, name, os.path.basename(rel))
        shutil.copy(os.path.join(REPO, rel), dest)
        pins[name] = pin(dest, "repository", rel)
    for name, rel in COMMIT_PINS.items():
        os.makedirs(os.path.join(frozen, name))
        dest = os.path.join(frozen, name, os.path.basename(rel))
        git_show(a.trainer_commit, rel, dest)
        pins[name] = dict(pin(dest, "repository", rel), commit=a.trainer_commit)
    os.makedirs(os.path.join(frozen, "split"))
    shutil.copy(a.split, os.path.join(frozen, "split", "splits.json"))
    pins["split"] = pin(os.path.join(frozen, "split", "splits.json"), "retained", os.path.abspath(a.split))

    scoring = json.load(open(os.path.join(frozen, "scoring_profile", "scoring.json")))
    fingerprints, summary = {}, {}
    for k in sorted(seeds):
        d = seeds[k]
        sd = os.path.join(frozen, f"seed_{k}_checkpoint")
        os.makedirs(sd)
        for f in SEED_FILES:
            if os.path.exists(os.path.join(d, f)):
                shutil.copy(os.path.join(d, f), os.path.join(sd, f))
        pins[f"seed_{k}_checkpoint"] = pin(os.path.join(sd, "unet_best.pt"), "retained", os.path.join(d, "unet_best.pt"))
        pins[f"seed_{k}_metrics"] = pin(os.path.join(sd, "perception_metrics.json"), "retained", os.path.join(d, "perception_metrics.json"))
        pins[f"seed_{k}_throughput"] = pin(os.path.join(sd, "throughput.json"), "retained", os.path.join(d, "throughput.json"))
        m = json.load(open(os.path.join(sd, "perception_metrics.json")))
        t = json.load(open(os.path.join(sd, "throughput.json")))
        if m.get("model") != a.model or t.get("model") != a.model:
            raise SystemExit(f"seed {k}: records say model {m.get('model')}/{t.get('model')}, not {a.model}")
        if int(m.get("seed", k)) != k:
            raise SystemExit(f"seed {k}: perception_metrics.json records seed {m.get('seed')}")
        fp = (m["dataset_fingerprint"], m["split_fingerprint"], m["class_table_digest"], m["img"], m["taxonomy"], m["renderer"])
        fingerprints[k] = fp
        if m["class_table_digest"] != scoring["class_table_digest"]:
            raise SystemExit(f"seed {k}: class table {m['class_table_digest']} != scoring profile {scoring['class_table_digest']}")
        if m["core_classes"] != scoring["core_classes"]:
            raise SystemExit(f"seed {k}: core classes {m['core_classes']} != scoring profile {scoring['core_classes']}")
        summary[str(k)] = {
            "mIoU_core": round(m["mIoU_core"], 4), "mIoU_all": round(m["mIoU_all"], 4), "best_val_mIoU_core": round(m["best_val_mIoU"], 4),
            "bootstrap_ci_core": {x: m["bootstrap_ci"][x] for x in ("lo", "hi", "level", "n_frames", "n_boot")},
            "per_class_IoU": {c: round(v, 4) for c, v in m["per_class_IoU"].items()},
            "core_classes_missing": m.get("core_classes_missing", []),
            "recipe": {x: t.get(x) for x in ("lr", "lr_schedule", "warmup_epochs", "class_weights", "aug", "batch", "accum_steps", "amp", "channels_last", "epochs_completed", "train_fraction", "train_frames")},
            "inference_latency_ms": t.get("inference_latency"), "peak_vram_gb": m.get("peak_vram_gb"), "slurm_job": t.get("slurm_job"), "created_utc": m.get("created_utc"),
        }
    if len(set(fingerprints.values())) != 1:
        raise SystemExit(f"seeds disagree on dataset/split/class table: {fingerprints}")
    fp = fingerprints[min(fingerprints)]

    os.symlink(os.path.join(os.path.abspath(a.dataset_root), "dataset"), os.path.join(out, "dataset"))
    shutil.copy(os.path.join(REPO, a.model_card), os.path.join(out, "model_card.md"))
    pins["model_card"] = pin(os.path.join(out, "model_card.md"), "repository", a.model_card)
    backbone = None
    if a.backbone:
        backbone = {"path": os.path.abspath(a.backbone), "sha256": sha256(a.backbone), "bytes": os.path.getsize(a.backbone),
                    "licence_note": "torchvision ResNet-50 IMAGENET1K_V1 weights, pinned in the trainer (BACKBONE_SHA256); shared asset, no download at train or inference time"}

    release = {
        "schema": "benchmark-development-model-release-v1",
        "release_id": a.release_id,
        "scope": f"Development-only {a.model} component-segmentation pilot trained on the scene v2 10K candidate; not a v2 release acceptance",
        "model": a.model, "tier": a.tier, "checkpoint_file": "unet_best.pt",
        "model_seeds": sorted(seeds), "recommended_model_seed": a.recommended_seed,
        "seed_selection": "recommended seed has the highest best-validation mIoU_core; test scores never select",
        "training_commit": a.trainer_commit,
        "training_data": {"shared_dataset_root": os.path.abspath(a.dataset_root), "dataset_fingerprint": fp[0], "split_fingerprint": fp[1],
                          "class_table_digest": fp[2], "img": fp[3], "taxonomy": fp[4], "renderer": fp[5],
                          "note": "The seeds were trained on a byte-identical working copy of the shared candidate (same renderer run); fingerprints are the trainer's over the indexed frames and the split file."},
        "backbone": backbone,
        "seed_summary": summary,
        "scope_card": {
            "development_only": True, "model": a.model, "tier": a.tier,
            "training_scene": "jwst_inspect_scene_v2 10K candidate (group1_v2_10k_11173), RT renders, D-chuang-010 split membership",
            "known_defects": a.known_defect, "do_not_use_on": a.do_not_use_on,
        },
        "decisions": a.decision, "source_records": [os.path.abspath(r) for r in a.source_record],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pins": pins,
    }
    text = json.dumps(release, indent=2)
    if PRIVATE.search(text):
        raise SystemExit("release.json would name a private (scratch or home) path; refuse")
    with open(os.path.join(out, "release.json"), "w") as f:
        f.write(text + "\n")

    manifest = []
    for root, _dirs, files in os.walk(out):
        for f in sorted(files):
            p = os.path.join(root, f)
            if os.path.islink(p):
                continue
            manifest.append(f"{sha256(p)}  {os.path.relpath(p, out)}")
    with open(os.path.join(out, "MANIFEST.sha256"), "w") as f:
        f.write("\n".join(sorted(manifest, key=lambda s: s.split("  ", 1)[1])) + "\n")
    if a.seal:
        for root, dirs, files in os.walk(out, topdown=False):
            for f in files:
                p = os.path.join(root, f)
                if not os.path.islink(p):
                    os.chmod(p, 0o440)
            for d in dirs:
                if not os.path.islink(os.path.join(root, d)):  # the dataset link points at a shared, root-owned tree
                    os.chmod(os.path.join(root, d), 0o550)
        os.chmod(out, 0o550)
    print(json.dumps({"package": out, "release_id": a.release_id, "model": a.model, "seeds": sorted(seeds), "files": len(manifest),
                      "mIoU_core": {k: v["mIoU_core"] for k, v in summary.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
