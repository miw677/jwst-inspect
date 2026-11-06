"""Choose a run's epoch on the val split, calibrate a per-class logit bias there, and write best.pt.

1. Screen every EMA snapshot on every frame_stride-th val view (all its renderers), bf16 by default; all snapshots of
   one run share each decoded frame (score_frames, models_per_pass at a time). epochs.csv gets the val_* columns with
   scored_by post_hoc_screen. An epoch whose screen is already in epochs.csv with the same settings (the in-training
   screen, or an earlier post-hoc one: every SCREEN_FRAME_STRIDE-th view, bf16, same EMA snapshot) is reused, so
   only missing epochs are screened; --rescreen screens every snapshot again.
2. Rescore the top_k snapshots at fp32 on the full val set (scored_by post_hoc) and take the best val_macro_8x3
   (ties: the earlier epoch).
3. Calibrate a bias b_1..b_8 on a stratified pixel sample of the chosen snapshot's val logits (up to px_per_class
   per class and frame, weighted by inverse inclusion): coordinate ascent over [-2, 2] in steps of 0.25, two passes,
   maximising the sample's macro IoU over 8 classes x renderers. It is kept only if one full-val rescore beats the
   unbiased val_macro_8x3.
4. best.pt (our checkpoint format with logit_bias) and selection.json.
Test data is never read here. The run must have trained on the dataset's training split (same train_fingerprint);
--allow-train-mismatch selects anyway after the seed-leak check of eval.score.check_training_set, and selection.json
records both fingerprints and train_match. Usage from the package root:
    python -m G2_benchmark.training.select --run <G2>/models/<model>/run_<job> --dataset <dataset with final val>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from G2_benchmark.dataset.images import decode_worker_init
from G2_benchmark.dataset.tables import read_dataset, roots, write_json
from G2_benchmark.eval import summary as S
from G2_benchmark.eval.score import (
    SCREEN_FRAME_STRIDE, FrameDataset, check_training_set, contender_spec, eval_rows, score_frames)
from G2_benchmark.models import checkpoints, infer
from G2_benchmark.models.taxonomy import class_table
from G2_benchmark.training.train import (
    EPOCHS_NAME, SNAPSHOT_DIR, epoch_fields, frame_scores, score_columns, write_epochs)


BEST_NAME = "best.pt"
SELECTION_NAME = "selection.json"
BIAS_GRID = tuple(np.round(np.arange(-2.0, 2.0 + 1e-9, 0.25), 4))
BIAS_PASSES = 2
# epochs.csv val scores made with the screen settings (SCREEN_FRAME_STRIDE, bf16) on a snapshot's EMA weights
SCREEN_SOURCES = ("in_training_screen", "post_hoc_screen")


# ========================================================================================================
# SNAPSHOT SCORING AND EPOCH CHOICE
# ========================================================================================================
def score_snapshots(run_dir, dataset_dir, eval_set: str = "val", frame_stride: int = SCREEN_FRAME_STRIDE,
                    screen_bf16: bool = True, *, epochs=None, device="cuda", workers: int = 4,
                    models_per_pass: int = 10, scored_by: str = "post_hoc_screen") -> list[dict]:
    """Score the run's EMA snapshots (all, or those of epochs) on eval_set; fill epochs.csv; return one row each."""
    run_dir = Path(run_dir)
    rows, meta = read_dataset(dataset_dir)
    table = class_table(meta["classes"])
    members = eval_rows(rows, eval_set, frame_stride)
    model = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["model"]
    snapshots = sorted((run_dir / SNAPSHOT_DIR).glob("epoch_*_ema.pt"))
    if epochs is not None:
        snapshots = [path for path in snapshots if _epoch(path) in set(epochs)]
    if not snapshots:
        raise ValueError(f"{run_dir}: no EMA snapshots to score")
    scored = []
    for start in range(0, len(snapshots), max(1, models_per_pass)):
        chunk = snapshots[start:start + max(1, models_per_pass)]
        specs = [contender_spec(model, path) for path in chunk]
        results = score_frames(specs, members, roots(meta), device, table=table, workers=workers, bf16=screen_bf16)
        for k, path in enumerate(chunk):
            scores = frame_scores([result for result in results if result["spec"] == k], members, table)
            scored.append({"epoch": _epoch(path), "snapshot": f"{SNAPSHOT_DIR}/{path.name}",
                           **score_columns("val", scores)})
    status = meta["splits"][eval_set]["status"]
    _update_epochs(run_dir, scored, table, meta["renderers"], eval_set=eval_set, status=status, scored_by=scored_by)
    return scored


def choose_epoch(rows: list[dict], top_k: int = 3, rescore=None) -> int:
    """The epoch with the best val_macro_8x3 among the top_k screened rows, after rescore(epochs) -> {epoch: macro}."""
    ranked = sorted((row for row in rows if row["val_macro_8x3"] is not None),
                    key=lambda row: (-row["val_macro_8x3"], row["epoch"]))[:top_k]
    if not ranked:
        raise ValueError("No snapshot has a val_macro_8x3 score")
    final = rescore([row["epoch"] for row in ranked]) if rescore else {row["epoch"]: row["val_macro_8x3"]
                                                                        for row in ranked}
    final = {epoch: value for epoch, value in final.items() if value is not None}
    if not final:
        raise ValueError("No rescored snapshot has a val_macro_8x3 score")
    return min(final, key=lambda epoch: (-final[epoch], epoch))


# ========================================================================================================
# LOGIT-BIAS CALIBRATION
# ========================================================================================================
def calibrate_bias(net, dataset_dir, eval_set: str = "val", px_per_class: int = 2048, *, device="cuda",
                   workers: int = 4, seed: int = 50) -> tuple[np.ndarray, dict]:
    """Return (bias of 10, report) maximising the sampled val macro IoU; channels 0 and 9 stay 0."""
    rows, meta = read_dataset(dataset_dir)
    table = class_table(meta["classes"])
    members = eval_rows(rows, eval_set)
    logits, labels, lanes, weights = _sample_logits(net, members, meta, table, px_per_class, device, workers, seed)
    shape = (int(lanes.max()) + 1, logits.shape[1], logits.shape[1])

    def objective(bias):
        matrices = np.zeros(shape)
        np.add.at(matrices, (lanes, labels, np.argmax(logits + bias, axis=1)), weights)
        return float(S.macro_8xr(matrices, table["scored_ids"]))

    bias = np.zeros(logits.shape[1], dtype=np.float64)
    start = best = objective(bias)
    for _ in range(BIAS_PASSES):
        for c in table["scored_ids"]:
            for value in BIAS_GRID:
                trial = bias.copy()
                trial[c] = value
                score = objective(trial)
                if score > best + 1e-12:
                    best, bias = score, trial
    return bias.astype(np.float32), {"sample_pixels": int(labels.size), "sample_macro_before": start,
                                     "sample_macro_after": best, "grid": list(BIAS_GRID), "passes": BIAS_PASSES}


def write_best(run_dir, epoch: int, bias, selection: dict) -> Path:
    """best.pt (the chosen snapshot with its bias, our checkpoint format) and selection.json."""
    run_dir = Path(run_dir)
    snapshot = run_dir / SNAPSHOT_DIR / f"epoch_{epoch:03d}_ema.pt"
    net, meta = checkpoints.load_checkpoint(snapshot)
    checkpoints.save_checkpoint(run_dir / BEST_NAME, meta["model"], net.state_dict(), classes=meta["classes"],
                                provenance={**meta["provenance"], "selected_epoch": epoch,
                                            "snapshot": snapshot.name},
                                logit_bias=None if bias is None else [float(value) for value in bias],
                                arch=meta["arch"])
    write_json(run_dir / SELECTION_NAME, {**selection, "epoch": epoch, "best": BEST_NAME,
                                          "logit_bias": None if bias is None else [float(v) for v in bias]})
    return run_dir / BEST_NAME


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="training run folder")
    parser.add_argument("--dataset", type=Path, required=True, help="dataset holding the val split")
    parser.add_argument("--eval-set", default="val", choices=("val",))
    parser.add_argument("--frame-stride", type=int, default=SCREEN_FRAME_STRIDE)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--no-screen-bf16", action="store_true")
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument("--px-per-class", type=int, default=2048)
    parser.add_argument("--models-per-pass", type=int, default=10)
    parser.add_argument("--rescreen", action="store_true", help="screen every snapshot, even ones already screened")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--allow-train-mismatch", action="store_true",
                        help="select a run trained on another training split (after the seed-leak check)")
    args = parser.parse_args(argv)
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    rows, meta = read_dataset(args.dataset)
    train_match = check_training_set(config.get("train_fingerprint"), config.get("train_seeds"), meta,
                                     eval_rows(rows, args.eval_set), allow_mismatch=args.allow_train_mismatch,
                                     label=str(args.run))
    common = {"device": args.device, "workers": args.workers}
    same_screen = args.frame_stride == SCREEN_FRAME_STRIDE and not args.no_screen_bf16 and not args.rescreen
    screened = _screened(args.run, args.eval_set) if same_screen else []
    reused = sorted(row["epoch"] for row in screened)
    missing = sorted({_epoch(path) for path in (args.run / SNAPSHOT_DIR).glob("epoch_*_ema.pt")} - set(reused))
    if missing:
        screened += score_snapshots(args.run, args.dataset, args.eval_set, args.frame_stride,
                                    not args.no_screen_bf16, epochs=missing, models_per_pass=args.models_per_pass,
                                    **common)

    full = {}

    def rescore(epochs):
        rows = score_snapshots(args.run, args.dataset, args.eval_set, 1, False, epochs=epochs,
                               models_per_pass=args.models_per_pass, scored_by="post_hoc", **common)
        full.update({row["epoch"]: row["val_macro_8x3"] for row in rows})
        return {epoch: full[epoch] for epoch in epochs}

    epoch = choose_epoch(screened, args.top_k, rescore)
    unbiased = full[epoch]
    selection = {"schema": "g3-seg-selection-v1", "eval_set": args.eval_set, "dataset": str(args.dataset),
                 "train_fingerprint": config.get("train_fingerprint"),
                 "dataset_train_fingerprint": meta.get("train_fingerprint"), "train_match": train_match,
                 "frame_stride_screen": args.frame_stride, "screen_bf16": not args.no_screen_bf16,
                 "screen_reused_epochs": reused, "screen_new_epochs": missing,
                 "top_k": args.top_k, "val_macro_8x3": unbiased, "bias": None}
    bias = None
    if not args.no_bias:
        snapshot = args.run / SNAPSHOT_DIR / f"epoch_{epoch:03d}_ema.pt"
        candidate, report = calibrate_bias(checkpoints.load_checkpoint(snapshot)[0], args.dataset, args.eval_set,
                                           args.px_per_class, **common)
        biased = _full_score(args, snapshot, candidate)
        kept = biased is not None and unbiased is not None and biased > unbiased
        selection["bias"] = {**report, "val_macro_8x3_with_bias": biased, "kept": kept}
        bias = candidate if kept else None
    print(json.dumps({"best": str(write_best(args.run, epoch, bias, selection)), "epoch": epoch,
                      "val_macro_8x3": unbiased, "bias_kept": bias is not None}), flush=True)
    return 0


# ========================================================================================================
# HELPERS
# ========================================================================================================
def _epoch(path: Path) -> int:
    return int(path.name.split("_")[1])


def _screened(run_dir: Path, eval_set: str) -> list[dict]:
    """{epoch, val_macro_8x3} of the epochs already screened on eval_set with the screen settings (epochs.csv)."""
    with (run_dir / EPOCHS_NAME).open(encoding="utf-8", newline="") as stream:
        return [{"epoch": int(row["epoch"]), "val_macro_8x3": float(row["val_macro_8x3"])}
                for row in csv.DictReader(stream)
                if row.get("scored_by") in SCREEN_SOURCES and row.get("val_set") == eval_set and row.get("val_macro_8x3")]


def _update_epochs(run_dir: Path, scored: list[dict], table: dict, renderers, **values) -> None:
    path = run_dir / EPOCHS_NAME
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_epoch = {row["epoch"]: row for row in scored}
    for row in rows:
        update = by_epoch.get(int(row["epoch"]))
        if update is not None:
            row.update({key: value for key, value in update.items() if key.startswith("val_")},
                       val_set=values["eval_set"], val_status=values["status"], scored_by=values["scored_by"])
    write_epochs(run_dir, rows, epoch_fields(table, renderers))


def _full_score(args, snapshot: Path, bias) -> float | None:
    """Full-val fp32 val_macro_8x3 of one snapshot with a logit bias."""
    rows, meta = read_dataset(args.dataset)
    table = class_table(meta["classes"])
    members = eval_rows(rows, args.eval_set)
    spec = contender_spec(json.loads((args.run / "config.json").read_text(encoding="utf-8"))["model"], snapshot)
    spec.logit_bias = np.asarray(bias, dtype=np.float32)
    results = score_frames([spec], members, roots(meta), args.device, table=table, workers=args.workers)
    return frame_scores(results, members, table)["macro_8xR"]


def _sample_logits(net, rows, meta, table, px_per_class, device, workers, seed):
    """Stratified pixel sample of full-frame fp32 logits: (logits [N,10], labels, renderer lanes, weights)."""
    device = infer.require_device(device)
    net = net.to(device).to(memory_format=torch.channels_last).eval()
    loader = torch.utils.data.DataLoader(FrameDataset(rows, roots(meta), ("native",), {}, table["inspector_id"]),
                                         batch_size=None, num_workers=workers,
                                         prefetch_factor=2 if workers else None,
                                         worker_init_fn=decode_worker_init if workers else None)
    lane_of = {name: k for k, name in enumerate(sorted({row["renderer"] for row in rows}))}
    parts = {"logits": [], "labels": [], "lanes": [], "weights": []}
    with infer.eval_precision():
        for item in loader:
            row = rows[int(item["row"])]
            gt = item["gt"].numpy().reshape(-1)
            rng = np.random.default_rng([seed, int(item["row"])])
            picked, weight = [], []
            for c in [0, *table["scored_ids"]]:
                where = np.flatnonzero(gt == c)
                if where.size:
                    take = rng.choice(where, size=min(px_per_class, where.size), replace=False)
                    picked.append(take)
                    weight.append(np.full(take.size, where.size / take.size))
            if not picked:
                continue
            index = np.concatenate(picked)
            logits = infer.logits_at(net, infer.to_tensor(item["inputs"]["native"], device), item["gt"].shape)
            flat = logits[0].reshape(logits.shape[1], -1)[:, torch.as_tensor(index, device=device)]
            parts["logits"].append(flat.T.cpu().numpy().astype(np.float64))
            parts["labels"].append(gt[index].astype(np.int64))
            parts["lanes"].append(np.full(index.size, lane_of[row["renderer"]]))
            parts["weights"].append(np.concatenate(weight))
    if not parts["labels"]:
        raise ValueError("No valid val pixels to calibrate on")
    return tuple(np.concatenate(parts[key]) for key in ("logits", "labels", "lanes", "weights"))


if __name__ == "__main__":
    raise SystemExit(main())
