"""The files a training campaign (training.campaign) reads, written as the plan the AWS lane stages (aws_inputs,
aws_outputs), so a paid node receives what its runs open and nothing else.

A run trained on some renderers reads, per training view, the RGB cache entry of each trained renderer's image, that
row's label and the RT row's label (the crop window); the Group 2 original checkpoint the model is built from (its
manifest checks the bytes on every start, resumes included); the probe frames of the trained renderers; and, for the
in-training screens and the doubling scores (eval.score at fp32, every renderer), every row of the score set: image and
labels. The campaign root (run folders, configs, the campaign file) travels whole and comes back as the output, and
distillation teachers, clean-view teachers and a run's own start snapshot (START_FLAGS) travel by their recorded paths,
which a resume checks. A campaign's cache_root and g2_root (a mirror the node can create, passed to the runs as
--cache-root and --g2-root) replace the runs' recorded ones.

Usage from the package root:
    python -m G2_benchmark.training.run_inputs <campaign.json> --out <plan.json>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from G2_benchmark.dataset.images import cache_file
from G2_benchmark.dataset.tables import read_dataset, roots, write_json
from G2_benchmark.eval.score import eval_rows
from G2_benchmark.models.checkpoints import CONTENDER_INIT, ORIGINAL_MANIFEST, original_checkpoint

PLAN_SCHEMA = "g3-seg-campaign-plan-v1"
LABEL_KEYS = ("gt_path", "gt_rt_path")
# Snapshots a run reads besides the data: distillation teachers, clean-view teachers and its own start.
START_FLAGS = ("--teacher", "--clean-teacher", "--init-checkpoint")


def read_campaign(path) -> dict:
    """The campaign file (training.campaign.CAMPAIGN_SCHEMA), its root and dataset made absolute."""
    from G2_benchmark.training.campaign import CAMPAIGN_SCHEMA

    campaign = json.loads(Path(path).read_text(encoding="utf-8"))
    if campaign.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError(f"{path} is not a {CAMPAIGN_SCHEMA} campaign")
    for key in ("root", "dataset", "model", "train_renderers", "score_set", "runs"):
        if key not in campaign:
            raise ValueError(f"{path} lacks {key}")
    return campaign


def option_values(args: list[str], flag: str) -> list[str]:
    """The values following flag in an argument list, up to the next option."""
    values, taking = [], False
    for item in args:
        if item == flag:
            taking = True
        elif item.startswith("--"):
            taking = False
        elif taking:
            values.append(item)
    return values


def run_config(campaign: dict, run: dict) -> dict:
    path = Path(campaign["root"]) / "models" / run["name"] / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: the campaign resumes existing runs; their config.json must be in place")
    return json.loads(path.read_text(encoding="utf-8"))


def campaign_inputs(campaign: dict) -> tuple[list[Path], dict]:
    """(sorted input paths, byte totals by category); every listed file is checked to exist."""
    dataset = Path(campaign["dataset"])
    rows, meta = read_dataset(dataset)
    data_roots = roots(meta)
    trained = set(campaign["train_renderers"])
    configs = [run_config(campaign, run) for run in campaign["runs"]]
    caches = {campaign.get("cache_root") or config["cache_root"] for config in configs}
    g2_roots = {campaign.get("g2_root") or config["g2_root"] for config in configs}
    if len(caches) != 1 or len(g2_roots) != 1:
        raise ValueError(f"the campaign's runs read several caches {sorted(caches)} or G2 roots {sorted(g2_roots)}")
    cache_root, g2_root = Path(caches.pop()), Path(g2_roots.pop())
    groups: dict[str, set[Path]] = {name: set() for name in ("tables", "original", "cache", "labels", "frames",
                                                              "teachers", "campaign")}
    groups["tables"] |= {dataset / "rows.csv", dataset / "dataset.json"}
    if campaign["model"] in CONTENDER_INIT:        # a pretrained contender starts from its --init-checkpoint alone
        kind, default_seed = CONTENDER_INIT[campaign["model"]]
        for config in configs:
            seed = default_seed if config.get("init_seed") is None else int(config["init_seed"])
            groups["original"] |= {g2_root / ORIGINAL_MANIFEST, original_checkpoint(g2_root, kind, seed)[0]}

    def labels(row):
        root = data_roots[row["image_root"]]
        return {root / row[key] for key in LABEL_KEYS if row.get(key)}

    by_view: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row["split"] == "train" and row["duplicate_of"] is None:
            by_view.setdefault(row["physical_view_id"], {})[row["renderer"]] = row
    for view in by_view.values():
        groups["labels"] |= labels(view["rt"])
        for name, row in view.items():
            if name not in trained:
                continue
            groups["labels"] |= labels(row)
            entry = cache_file(cache_root, row["image_sha256"]) if row.get("image_sha256") else None
            if entry is None or not entry.is_file():
                raise FileNotFoundError(f"training row {row['row_id']} has no RGB cache entry under {cache_root}")
            groups["cache"].add(entry)
    probe_views = set(meta["probe_views"])
    scored = [row for row in rows if row["split"] == "train" and row["renderer"] in trained
              and row["physical_view_id"] in probe_views]
    scored += eval_rows(rows, campaign["score_set"])
    for row in scored:
        groups["frames"].add(data_roots[row["image_root"]] / row["image_path"])
        groups["labels"] |= labels(row)
    for run in campaign["runs"]:
        for flag in START_FLAGS:
            groups["teachers"] |= {Path(path) for path in option_values(run.get("args", []), flag)}
    groups["campaign"].add(Path(campaign["root"]))
    totals, missing = {}, []
    for name, paths in groups.items():
        size = 0
        for path in paths:
            if not path.exists():
                missing.append(str(path))
            elif path.is_file():
                size += path.stat().st_size
        totals[name] = {"files": len(paths), "bytes": size}
    if missing:
        raise FileNotFoundError(f"{len(missing)} campaign inputs are missing, e.g. {missing[:3]}")
    every = sorted({Path(os.path.normpath(path)) for paths in groups.values() for path in paths})
    return every, totals


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="plan JSON (aws_inputs, aws_outputs)")
    args = parser.parse_args(argv)
    campaign = read_campaign(args.campaign)
    paths, totals = campaign_inputs(campaign)
    for name, total in totals.items():
        print(f"[campaign inputs] {name}: {total['files']} paths, {total['bytes'] / 2**30:.2f} GiB", flush=True)
    plan = {"schema": PLAN_SCHEMA, "campaign": str(args.campaign.resolve()),
            "aws_inputs": [str(path) for path in paths], "aws_outputs": [str(Path(campaign["root"]))],
            "totals": totals}
    write_json(args.out, plan)
    total = sum(item["bytes"] for item in totals.values())
    print(f"[campaign inputs] {len(paths)} paths, {total / 2**30:.2f} GiB of files besides the campaign root; "
          f"plan {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
