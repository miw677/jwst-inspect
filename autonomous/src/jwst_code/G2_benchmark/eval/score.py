"""Score models on one eval set: per-frame confusions, per_frame.csv, summary.csv, predicted masks and overlays.

Every model in one call shares one pass over the frames: each (frame, renderer) is decoded once (PNG, no cache) and
predicted by every model at full frame, fp32 with TF32 (models.infer.eval_precision). The untrained originals are
scored as model a0_original, 6 checkpoints x input modes g2_squash (Group 2's 1920x1080 resize) and native; each
contender from its best.pt (native, with its calibrated logit bias). Per (model, frame, renderer) there are up to two
10x10 confusions with metrics.Confusion's rule (targets and predictions outside [0, 10) dropped):
  own        against the row's own GT (models.taxonomy.metric_target: Inspector and 255 ignored);
  consensus  against the pixels where the view's RT and Raster GT agree (only views with all three renderers).
The confusion string in per_frame.csv lets summary.csv and comparison.csv be rebuilt without inference. Training
uses score_frames for its probe and validation scores, so scoring has one owner.

A contender must have been trained on the eval dataset's training split: its checkpoint's train_fingerprint must equal
the dataset's. --allow-train-mismatch scores it anyway (a pilot run on a later dataset) after checking that no eval
row shares a seed with the run's training flights; its rows carry train_match = false and comparison.csv leaves them
out. model_id names each scored model once: a second run of one contender takes a tag (NAME:TAG=best.pt gives
model_id NAME/TAG and masks under pred/TAG/), and all variants of one model are scored in one call, since its folder
is written once.

Outputs eval/<model>/<eval_set>/{per_frame.csv, summary.csv, pred/, overlays/}. They are written into a hidden
sibling .<eval_set>.partial-<id> and renamed at the end, so a crash or a requeue never leaves a half-written folder
(a dead attempt's partial folder can be removed by hand); an existing non-empty folder is refused. Prediction masks:
pred/<flight_id>/<step:08d>/<renderer>.png, one level deeper for a0_original (pred/<variant>_<input_mode>/...) and
for a tagged contender (pred/<tag>/...). Usage from the package root:
    python -m G2_benchmark.eval.score --dataset <dataset> --eval-set optionb --models a0_original
    python -m G2_benchmark.eval.score --dataset <dataset> --eval-set test --models unet_ft=<run>/best.pt ...

Stress test: --camera-model <json> passes every image, of every renderer, through one fixed camera (eval.camera_model:
exposure, optics, sensor noise, hot pixels, JPEG) before the models see it, each frame seeded by its row id; the
camera's parameters are written beside the results as camera_model.json. Without it nothing changes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np
import torch

from G2_benchmark.capture.source_index import file_sha256
from G2_benchmark.dataset.images import decode_mask, decode_rgb, decode_worker_init
from G2_benchmark.dataset.tables import RENDERERS, read_dataset, roots, write_csv
from G2_benchmark.eval import camera_model as C
from G2_benchmark.eval import summary as S
from G2_benchmark.models import checkpoints, infer
from G2_benchmark.models.taxonomy import NUM_CLASSES, class_table, consensus_target, metric_target


A0_MODEL = "a0_original"
A0_MODES = ("g2_squash", "native")
MASK_SCOPES = ("own", "consensus")
PER_FRAME_NAME = "per_frame.csv"
SUMMARY_NAME = "summary.csv"
CAMERA_NAME = "camera_model.json"
WRITER_THREADS = 3
MAX_PENDING_WRITES = 8 * WRITER_THREADS
# Screening settings shared by in-training validation and training/select.py: every 2nd view, bf16.
SCREEN_FRAME_STRIDE = 2
FRAME_FIELDS = ("row_id", "physical_view_id", "duplicate_of", "capture_run_id", "capture_id", "flight_id", "seed",
                "episode_id", "frame_id", "step", "sim_time_s", "phase", "route_type", "segment", "active_region",
                "renderer")
POSE_FIELDS = ("range_m", "cam_to_target_center_m", "nn_train_pos_m", "nn_train_ang_deg", "seen", "view_cluster")
# Model fields of every per_frame.csv row (train_match: true, false, or empty for a0_original).
MODEL_FIELDS = ("model_id", "model", "variant", "input_mode", "checkpoint_sha256", "init_seed", "train_fingerprint",
                "dataset_train_fingerprint", "train_match")


class ScoringInterrupted(RuntimeError):
    """score_frames saw its stop event (the trainer's SIGTERM) and stopped between frames."""


# ========================================================================================================
# MODEL SPECS
# ========================================================================================================
@dataclass
class ModelSpec:
    """One scored model: identity, input mode, checkpoint (hash-checked on load) and optional logit bias.

    kind names an original's architecture (unet, deeplabv3_r50) for a0 specs and is None for our checkpoints; net
    holds an already loaded network (the trainer's EMA), which load() then returns instead of reading the file.
    pred_subdir is the level under pred/ that keeps this spec's masks apart from other variants of its model.
    init_seed, train_fingerprint and train_seeds come from a contender checkpoint's provenance (None for a0).
    """
    model_id: str
    model: str
    variant: str
    input_mode: str
    checkpoint: Path | None
    checkpoint_sha256: str | None
    logit_bias: np.ndarray | None = None
    kind: str | None = None
    net: torch.nn.Module | None = field(default=None, repr=False, compare=False)
    pred_subdir: str = ""
    init_seed: int | None = None
    train_fingerprint: str | None = None
    train_seeds: tuple | None = None

    def load(self, device) -> torch.nn.Module:
        if self.net is not None:
            net = self.net
        elif self.kind is not None:
            net = checkpoints.load_original(self.kind, self.checkpoint, self.checkpoint_sha256)
        else:
            if file_sha256(self.checkpoint) != self.checkpoint_sha256:
                raise ValueError(f"{self.checkpoint}: sha256 changed since the spec was made")
            net = checkpoints.load_checkpoint(self.checkpoint)[0]
        return net.to(device).to(memory_format=torch.channels_last).eval()


def a0_specs(g2_root, modes=A0_MODES) -> list[ModelSpec]:
    """The six originals x input modes as a0_original/<kind>_s<k>/<mode>."""
    specs = []
    for kind in checkpoints.ORIGINAL_KINDS:
        for seed in checkpoints.ORIGINAL_SEEDS:
            path, digest = checkpoints.original_checkpoint(g2_root, kind, seed)
            specs += [ModelSpec(f"{A0_MODEL}/{kind}_s{seed}/{mode}", A0_MODEL, f"{kind}_s{seed}", mode, path, digest,
                                kind=kind, pred_subdir=f"{kind}_s{seed}_{mode}") for mode in modes]
    return specs


def contender_spec(model_name: str, best_pt, tag: str | None = None) -> ModelSpec:
    """A contender's selected checkpoint (native input, its stored logit bias) as model_id NAME, or NAME/TAG."""
    best_pt = Path(best_pt)
    if tag is not None and (not tag.replace("_", "").replace("-", "").isalnum()):
        raise ValueError(f"Contender tag {tag!r}: use letters, digits, '_' and '-' only")
    blob = torch.load(best_pt, map_location="cpu", weights_only=True)
    if blob.get("schema") != checkpoints.CHECKPOINT_SCHEMA or blob["model"] != model_name:
        raise ValueError(f"{best_pt}: not a {checkpoints.CHECKPOINT_SCHEMA} checkpoint of {model_name}")
    bias = None if blob.get("logit_bias") is None else np.asarray(blob["logit_bias"], dtype=np.float32)
    provenance = blob.get("provenance") or {}
    seeds = provenance.get("train_seeds")
    return ModelSpec(model_name if tag is None else f"{model_name}/{tag}", model_name, tag or best_pt.stem,
                     blob["input"]["input_mode"], best_pt, file_sha256(best_pt), logit_bias=bias,
                     pred_subdir=tag or "", init_seed=provenance.get("init_seed"),
                     train_fingerprint=provenance.get("train_fingerprint"),
                     train_seeds=None if seeds is None else tuple(int(seed) for seed in seeds))


def check_training_set(train_fingerprint: str | None, train_seeds, meta: dict, rows: list[dict], *,
                       allow_mismatch: bool = False, label: str = "model") -> bool:
    """True when a model was trained on this dataset's training split (the same train_fingerprint).

    Another fingerprint is refused unless allow_mismatch. Even then a seed shared by the model's training flights and
    the scored rows is refused (a leak), as is a model without recorded training seeds; the allowed mismatch returns
    False, so its rows can be labelled.
    """
    expected = meta.get("train_fingerprint")
    if train_fingerprint is not None and train_fingerprint == expected:
        return True
    if not allow_mismatch:
        raise ValueError(f"{label} was trained on training rows {train_fingerprint}, not this dataset's {expected}; "
                         "pass --allow-train-mismatch to score it as a labelled side result")
    if train_seeds is None:
        raise ValueError(f"{label} records no training seeds, so the scored rows cannot be checked for a leak")
    if shared := sorted({row["seed"] for row in rows} & {int(seed) for seed in train_seeds}):
        raise ValueError(f"{label}: scored rows share seeds {shared} with the model's training flights")
    return False


def eval_rows(rows: list[dict], eval_set: str, frame_stride: int = 1) -> list[dict]:
    """Deduplicated rows of eval_set, keeping every frame_stride-th view in (flight, step) order (all renderers)."""
    members = [row for row in rows if row["eval_set"] == eval_set and row["duplicate_of"] is None]
    if not members:
        raise ValueError(f"No rows in eval set {eval_set!r}")
    order = {row["physical_view_id"]: (row["flight_id"], row["step"]) for row in members}
    kept = set(sorted(order, key=order.get)[::max(1, frame_stride)])
    return [row for row in members if row["physical_view_id"] in kept]


# ========================================================================================================
# FRAMES AND THE SCORING PASS
# ========================================================================================================
class FrameDataset(torch.utils.data.Dataset):
    """Item i = one (frame, renderer) row: model inputs per mode, the own metric target and, for views with all
    three renderers, the consensus target. Decoding (and the stress test's camera, when given) runs in the loader
    workers."""

    def __init__(self, rows: list[dict], data_roots: dict, modes, consensus_gt: dict, inspector_id: int,
                 camera: dict | None = None):
        self.rows, self.roots, self.modes = rows, data_roots, tuple(modes)
        self.consensus_gt, self.inspector_id, self.camera = consensus_gt, inspector_id, camera

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        root = self.roots[row["image_root"]]
        rgb = decode_rgb(root / row["image_path"])
        if self.camera is not None:
            rgb = C.apply(rgb, row["row_id"], self.camera)
        item = {"row": index, "inputs": {mode: infer.prepare(rgb, mode) for mode in self.modes},
                "gt": metric_target(decode_mask(root / row["gt_path"]), self.inspector_id)}
        pair = self.consensus_gt.get(row["physical_view_id"])
        if pair is not None:
            item["consensus"] = consensus_target(decode_mask(root / pair[0]), decode_mask(root / pair[1]),
                                                 self.inspector_id)
        return item


def confusion_matrix(pred: torch.Tensor, target: torch.Tensor, n: int = NUM_CLASSES) -> np.ndarray:
    """10x10 int64 confusion (rows truth) with metrics.Confusion.update's rule, computed on pred's device."""
    p, t = pred.reshape(-1).long(), target.reshape(-1).long()
    valid = (t >= 0) & (t < n) & (p >= 0) & (p < n)
    return torch.bincount(t[valid] * n + p[valid], minlength=n * n).reshape(n, n).cpu().numpy().astype(np.int64)


def score_frames(specs: list[ModelSpec], rows: list[dict], data_roots: dict, device, *, table: dict,
                 pred_dirs: dict | None = None, workers: int = 8, bf16: bool = False, log_every: int = 50,
                 stop_event=None, camera: dict | None = None) -> list[dict]:
    """One pass over rows, every spec per frame; return [{"spec", "row", "scope", "matrix", "pred_path"}].

    pred_dirs {model: eval folder}, when given, receives each model's uint8 prediction masks (pred_relative paths,
    returned in "pred_path"), written by WRITER_THREADS threads. bf16 is for screening only. A set stop_event (a
    threading.Event) raises ScoringInterrupted before the next frame. Loader workers ignore SIGTERM
    (dataset.images.decode_worker_init): Slurm signals every process of the step, and the caller decides when to stop.
    """
    device = infer.require_device(device)
    nets = [spec.load(device) for spec in specs]
    modes = sorted({spec.input_mode for spec in specs})
    loader = torch.utils.data.DataLoader(
        FrameDataset(rows, data_roots, modes, _consensus_pairs(rows), table["inspector_id"], camera),
        batch_size=None,
        num_workers=workers, pin_memory=device.type == "cuda", prefetch_factor=2 if workers else None,
        worker_init_fn=decode_worker_init if workers else None)
    results, pending = [], deque()
    started = time.perf_counter()
    with ThreadPoolExecutor(WRITER_THREADS) as writers, infer.eval_precision(bf16):
        for count, item in enumerate(loader, 1):
            if stop_event is not None and stop_event.is_set():
                raise ScoringInterrupted(f"stopped after {count - 1} of {len(rows)} frames")
            row = rows[int(item["row"])]
            targets = {"own": item["gt"].to(device)}
            if "consensus" in item:
                targets["consensus"] = item["consensus"].to(device)
            inputs = {mode: infer.to_tensor(item["inputs"][mode], device) for mode in modes}
            out_hw = tuple(targets["own"].shape)
            for k, (spec, net) in enumerate(zip(specs, nets)):
                pred = infer.predict(net, inputs[spec.input_mode], out_hw, spec.logit_bias)
                pred_path = None
                if pred_dirs and spec.model in pred_dirs:
                    pred_path = pred_relative(spec, row)
                    pending.append(writers.submit(_write_mask, pred_dirs[spec.model] / pred_path,
                                                  pred.cpu().numpy()))
                for scope, target in targets.items():
                    results.append({"spec": k, "row": int(item["row"]), "scope": scope,
                                    "matrix": confusion_matrix(pred, target), "pred_path": pred_path})
            while len(pending) > MAX_PENDING_WRITES:
                pending.popleft().result()
            if log_every and (count == 1 or count % log_every == 0 or count == len(rows)):
                peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
                print(f"[g3-seg score] {count}/{len(rows)} frames x {len(specs)} models "
                      f"{time.perf_counter() - started:.0f}s peak_allocated_mib={peak}", flush=True)
        for future in pending:
            future.result()
    return results


def pred_relative(spec: ModelSpec, row: dict) -> str:
    """pred/<variant dir>/<flight_id>/<step:08d>/<renderer>.png relative to the model's eval folder."""
    parts = ["pred", spec.pred_subdir, row["flight_id"], f"{row['step']:08d}", f"{row['renderer']}.png"]
    return "/".join(part for part in parts if part)


# ========================================================================================================
# PER-FRAME ROWS AND THE EVAL FOLDER
# ========================================================================================================
def per_frame_rows(results: list[dict], rows: list[dict], specs: list[ModelSpec], table: dict, *, eval_set: str,
                   split_status: str, meta: dict, data_roots: dict, train_match: dict | None = None) -> list[dict]:
    """per_frame.csv rows (one per frame x renderer x mask_scope), each also carrying its matrix for summaries.

    train_match {model_id: bool} comes from check_training_set (contenders only; empty for a0_original).
    """
    out, train_match = [], train_match or {}
    for result in results:
        spec, row, matrix = specs[result["spec"]], rows[result["row"]], result["matrix"]
        per_class = S.pooled([matrix])
        record = {"model_id": spec.model_id, "model": spec.model, "variant": spec.variant,
                  "input_mode": spec.input_mode, "checkpoint_sha256": spec.checkpoint_sha256,
                  "init_seed": spec.init_seed, "train_fingerprint": spec.train_fingerprint,
                  "dataset_train_fingerprint": meta.get("train_fingerprint"),
                  "train_match": train_match.get(spec.model_id), "eval_set": eval_set,
                  "split": row["split"], "split_status": split_status, "dataset_id": meta.get("dataset_id"),
                  **{key: row.get(key) for key in (*FRAME_FIELDS, *POSE_FIELDS)}, "mask_scope": result["scope"]}
        for c, name in enumerate(table["names"]):
            stats = per_class[c]
            record.update({f"gt_px_{name}": stats["gt_px"], f"pred_px_{name}": stats["pred_px"],
                           f"tp_{name}": stats["tp"], f"fp_{name}": stats["fp"], f"fn_{name}": stats["fn"],
                           f"iou_{name}": stats["iou"]})
        metrics = S.frame_metrics(matrix, table)
        record.update({"mIoU_8class": metrics["mIoU_8class"], "mIoU_core": metrics["mIoU_core"],
                       "pixel_accuracy": metrics["pixel_accuracy"], "valid_px": int(matrix.sum()),
                       "confusion": " ".join(str(int(value)) for value in matrix.reshape(-1)),
                       "rgb_path": str(data_roots[row["image_root"]] / row["image_path"]),
                       "gt_path": str(data_roots[row["image_root"]] / row["gt_path"]),
                       "pred_path": result["pred_path"], "matrix": matrix})
        out.append(record)
    return out


def per_frame_fields(table: dict) -> list[str]:
    per_class = [f"{stat}_{name}" for name in table["names"] for stat in ("gt_px", "pred_px", "tp", "fp", "fn", "iou")]
    return [*MODEL_FIELDS, "eval_set", "split", "split_status", "dataset_id", *FRAME_FIELDS, "mask_scope",
            *POSE_FIELDS, *per_class, "mIoU_8class", "mIoU_core", "pixel_accuracy", "valid_px", "confusion",
            "rgb_path", "gt_path", "pred_path"]


def read_per_frame(path) -> list[dict]:
    """per_frame.csv back as typed rows with their 10x10 matrix rebuilt from the confusion column."""
    import csv

    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["matrix"] = np.array(row["confusion"].split(), dtype=np.int64).reshape(NUM_CLASSES, NUM_CLASSES)
        row["seen"] = {"true": True, "false": False}.get(row["seen"])
        row["duplicate_of"] = row["duplicate_of"] or None
    return rows


def score(dataset_dir, eval_set: str, specs: list[ModelSpec], eval_root, device, *, workers: int = 8,
          write_pred: bool = True, write_overlays: bool = True, n_boot: int = S.N_BOOT,
          allow_train_mismatch: bool = False, camera: dict | None = None) -> dict[str, Path]:
    """Score specs on one eval set; write eval/<model>/<eval_set>/ per model; return {model: folder}. camera (a
    loaded eval.camera_model) passes every image through that camera first and is written as camera_model.json."""
    from G2_benchmark.eval import overlays

    rows, meta = read_dataset(dataset_dir)
    table, data_roots = class_table(meta["classes"]), roots(meta)
    members = [row for row in rows if row["eval_set"] == eval_set]
    if not members:
        raise ValueError(f"Dataset {dataset_dir} has no rows in eval set {eval_set!r}")
    keys = [(row["flight_id"], row["step"], row["renderer"]) for row in members]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Eval set {eval_set}: (flight_id, step, renderer) must name each row once")
    names = [spec.model_id for spec in specs]
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"Models named more than once: {repeated}; tag another run of a model as NAME:TAG=best.pt")
    train_match = {spec.model_id: check_training_set(spec.train_fingerprint, spec.train_seeds, meta, members,
                                                     allow_mismatch=allow_train_mismatch, label=spec.model_id)
                   for spec in specs if spec.kind is None}
    by_model = defaultdict(list)
    for k, spec in enumerate(specs):
        by_model[spec.model].append(k)
    folders = {model: Path(eval_root) / model / eval_set for model in by_model}
    for folder in folders.values():
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"Eval folder already holds results: {folder}")
    partial = {model: folder.parent / f".{eval_set}.partial-{uuid.uuid4().hex[:12]}"
               for model, folder in folders.items()}
    for model, folder in partial.items():
        folder.mkdir(parents=True)
        label = ""
        if camera is not None:
            (folder / CAMERA_NAME).write_text(json.dumps(camera, indent=1) + "\n", encoding="utf-8")
            label = f" with camera {camera['name']}"
        print(f"[g3-seg score] writing {folders[model]} through {folder.name}{label}", flush=True)
    results = score_frames(specs, members, data_roots, device, table=table,
                           pred_dirs=partial if write_pred else None, workers=workers, camera=camera)
    split_status = meta["splits"][eval_set]["status"]
    for model, indices in by_model.items():
        frames = per_frame_rows([result for result in results if result["spec"] in indices], members, specs, table,
                                eval_set=eval_set, split_status=split_status, meta=meta, data_roots=data_roots,
                                train_match=train_match)
        write_csv(partial[model] / PER_FRAME_NAME, frames, per_frame_fields(table))
        write_csv(partial[model] / SUMMARY_NAME, S.summary_rows(frames, table, n_boot=n_boot), S.SUMMARY_FIELDS)
        if write_pred and write_overlays:
            overlays.write_overlays(frames, partial[model], table)
    for model, folder in folders.items():
        if folder.is_dir():
            folder.rmdir()                      # empty (checked above); Windows cannot rename onto an existing folder
        os.replace(partial[model], folder)
    return folders


def main(argv=None) -> int:
    """Score a0_original and/or contenders (<name>=<best.pt>) on one eval set of a dataset."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--eval-set", required=True, choices=("val", "test", "optionb"))
    parser.add_argument("--models", nargs="+", required=True, metavar="a0_original|NAME[:TAG]=BEST_PT")
    parser.add_argument("--eval-root", type=Path, help="default <G2 root>/eval")
    parser.add_argument("--modes", nargs="+", default=list(A0_MODES), choices=infer.INPUT_MODES,
                        help="input modes of a0_original (default both)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-pred", action="store_true", help="skip prediction masks (and overlays)")
    parser.add_argument("--no-overlays", action="store_true")
    parser.add_argument("--allow-train-mismatch", action="store_true",
                        help="score contenders trained on another training split (rows labelled train_match=false)")
    parser.add_argument("--camera-model", type=Path,
                        help="stress test: pass every image through this fixed camera (eval.camera_model JSON)")
    args = parser.parse_args(argv)
    _, meta = read_dataset(args.dataset)
    g2_root = Path(meta["roots"]["g2"])
    specs = []
    for token in args.models:
        name, _, path = token.partition("=")
        name, _, tag = name.partition(":")
        if token == A0_MODEL:
            specs += a0_specs(g2_root, args.modes)
        elif path and name in checkpoints.CONTENDERS:
            specs.append(contender_spec(name, path, tag or None))
        else:
            raise SystemExit(f"--models takes {A0_MODEL} or <contender>[:<tag>]=<best.pt>, not {token!r}")
    folders = score(args.dataset, args.eval_set, specs, args.eval_root or g2_root / "eval", args.device,
                    workers=args.workers, write_pred=not args.no_pred, write_overlays=not args.no_overlays,
                    allow_train_mismatch=args.allow_train_mismatch,
                    camera=C.load(args.camera_model) if args.camera_model is not None else None)
    print(json.dumps({model: str(folder) for model, folder in folders.items()}), flush=True)
    return 0


# ========================================================================================================
# HELPERS
# ========================================================================================================
def _consensus_pairs(rows: list[dict]) -> dict[str, tuple[str, str]]:
    """{view: (RT GT path, Raster GT path)} for views with rt, pt and raster rows (same image root)."""
    by_view = defaultdict(dict)
    for row in rows:
        by_view[row["physical_view_id"]][row["renderer"]] = row
    return {view: (members["rt"]["gt_path"], members["raster"]["gt_path"]) for view, members in by_view.items()
            if set(members) == set(RENDERERS)}


def _write_mask(path: Path, mask: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(path, compress_level=1)


if __name__ == "__main__":
    raise SystemExit(main())
