"""eval/comparison.csv: every scored model side by side, with each contender's gain over its untrained start.

One row per (model_id, eval_set, renderer, mask_scope, subset in all/seen/unseen), from the models' summary.csv.
"Before" references are pre-registered: each contender against the a0 original it starts from, the kind of
models.checkpoints.CONTENDER_INIT at the init_seed its checkpoint records (UNet seed 3 for unet_ft and DeepLab seed 1
for deeplab_ft and deeplabv3plus unless a run started elsewhere); the a0 input mode is whichever of g2_squash and
native scores the higher macro_8xR on eval/a0_original/val, or g2_squash (rule default_no_val) while no final val
exists. The macro gain's interval is a paired cluster bootstrap: the same cluster draws for model and reference on
the same frames. Eval sets whose split status is not final are left out (optionb is always final), and so are rows
of models trained on another training split (train_match false). The pre-registered headline (primary = true) is
test / renderer all / own masks / all views; selection uses val only.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from G2_benchmark.dataset.tables import RENDERERS, write_csv
from G2_benchmark.eval import summary as S
from G2_benchmark.eval.score import A0_MODEL, PER_FRAME_NAME, SUMMARY_NAME, read_per_frame
from G2_benchmark.models.checkpoints import CONTENDER_INIT
from G2_benchmark.models.taxonomy import NUM_CLASSES


COMPARISON_NAME = "comparison.csv"
COMPARED_SUBSETS = ("all", "seen", "unseen")
PRIMARY = ("test", "all", "own", "all")           # eval_set, renderer, mask_scope, subset
MEANS = ("mIoU_8class", "mIoU_core", "macro_8xR")
SELECTION_SPLIT = "val"
DEFAULT_MODE = "g2_squash"


# ========================================================================================================
# INPUTS: SUMMARIES AND BEFORE REFERENCES
# ========================================================================================================
def load_summaries(eval_root) -> list[dict]:
    """Every eval/<model>/<eval_set>/summary.csv row, with iou and its interval as floats."""
    rows = []
    for path in sorted(Path(eval_root).glob(f"*/*/{SUMMARY_NAME}")):
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                for key in ("iou", "iou_ci_lo", "iou_ci_hi"):
                    row[key] = float(row[key]) if row[key] else None
                rows.append(row)
    return rows


def a0_val_rows(summaries: list[dict]) -> list[dict]:
    """The a0_original headline macro_8xR rows on a final val split: the evidence for each original's input mode."""
    return [row for row in summaries if row["model"] == A0_MODEL and row["eval_set"] == SELECTION_SPLIT
            and row["split_status"] == "final" and row["metric_row"] == "macro_8xR"
            and (row["renderer"], row["mask_scope"], row["subset"]) == ("all", "own", "all")]


def before_ref(a0_val: list[dict], model: str, init_seed=None) -> dict | None:
    """{"ref": a0 model_id, "rule": better_on_val | default_no_val} of one contender run, None for other models.

    init_seed is the Group 2 seed the run started from (its checkpoint provenance); empty means CONTENDER_INIT's.
    """
    if model not in CONTENDER_INIT:
        return None
    kind, seed = CONTENDER_INIT[model]
    variant = f"{kind}_s{int(seed if init_seed in (None, '') else init_seed)}"
    scores = {row["input_mode"]: row["iou"] for row in a0_val if row["variant"] == variant and row["iou"] is not None}
    if scores:
        mode, rule = max(sorted(scores), key=lambda name: scores[name]), "better_on_val"
    else:
        mode, rule = DEFAULT_MODE, "default_no_val"
    return {"ref": f"{A0_MODEL}/{variant}/{mode}", "rule": rule}


def paired_gain_ci(eval_root, model_id: str, ref_id: str, eval_set: str, *, renderer: str = "all",
                   scope: str = "own", subset: str = "all", n_boot: int = S.N_BOOT, seed: int = 0,
                   cache: dict | None = None) -> tuple[float | None, float | None]:
    """Percentile interval of macro_8xR(model) - macro_8xR(ref) under the same cluster draws on the same frames.

    cache {path: rows} keeps parsed per_frame.csv files across calls.
    """
    eval_root, cache = Path(eval_root), {} if cache is None else cache
    stacks = []
    for name in (model_id, ref_id):
        path = eval_root / name.split("/", 1)[0] / eval_set / PER_FRAME_NAME
        if path not in cache:
            cache[path] = read_per_frame(path)
        frames = [row for row in cache[path]
                  if row["model_id"] == name and row["mask_scope"] == scope and not row["duplicate_of"]
                  and (renderer == "all" or row["renderer"] == renderer)
                  and (subset == "all" or row["seen"] is (subset == "seen"))]
        stacks.append(frames)
    if {row["row_id"] for row in stacks[0]} != {row["row_id"] for row in stacks[1]} or not stacks[0]:
        raise ValueError(f"{model_id} and {ref_id} did not score the same frames of {eval_set}")
    clusters = sorted({row["view_cluster"] for row in stacks[0]})
    renderers = [name for name in RENDERERS if any(row["renderer"] == name for row in stacks[0])]
    scored = range(1, NUM_CLASSES - 1)
    draws = [S.macro_8xr(S.bootstrap_sums(S.cluster_matrices(frames, clusters, renderers), n_boot, seed), scored)
             for frames in stacks]
    return S.percentile_ci(draws[0] - draws[1])


# ========================================================================================================
# COMPARISON TABLE
# ========================================================================================================
def write_comparison(eval_root, *, n_boot: int = S.N_BOOT) -> Path:
    """Write eval/comparison.csv and return its path."""
    eval_root = Path(eval_root)
    summaries = [row for row in load_summaries(eval_root) if row["split_status"] == "final"
                 and row["subset"] in COMPARED_SUBSETS and row.get("train_match") != "false"]
    grouped = {}
    for row in summaries:
        key = (row["model_id"], row["eval_set"], row["renderer"], row["mask_scope"], row["subset"])
        grouped.setdefault(key, {})[row["metric_row"]] = row
    a0_val = a0_val_rows(summaries)
    class_names = _class_names(summaries)
    rows, cache = [], {}
    for key in sorted(grouped):
        model_id, eval_set, renderer, scope, subset = key
        metrics = grouped[key]
        head = next(iter(metrics.values()))
        record = {"model_id": model_id, "model": head["model"], "variant": head["variant"],
                  "input_mode": head["input_mode"], "eval_set": eval_set, "renderer": renderer, "mask_scope": scope,
                  "subset": subset, "n_frames": head["frames"], "n_clusters": head["n_clusters"],
                  "primary": (eval_set, renderer, scope, subset) == PRIMARY,
                  "selection_split": SELECTION_SPLIT}
        for name in (*class_names, *MEANS):
            column = f"IoU_{name}" if name in class_names else name
            entry = metrics.get(name)
            record.update({column: entry and entry["iou"], f"{column}_ci_lo": entry and entry["iou_ci_lo"],
                           f"{column}_ci_hi": entry and entry["iou_ci_hi"]})
        ref = before_ref(a0_val, head["model"], head.get("init_seed"))
        if ref is not None:
            record.update(before_ref=ref["ref"], before_rule=ref["rule"])
            before = grouped.get((ref["ref"], eval_set, renderer, scope, subset), {})
            for name in (*class_names, *MEANS):
                column = f"IoU_{name}" if name in class_names else name
                mine, theirs = metrics.get(name), before.get(name)
                if mine and theirs and mine["iou"] is not None and theirs["iou"] is not None:
                    record[f"gain_{column}"] = mine["iou"] - theirs["iou"]
            if renderer == "all" and before.get("macro_8xR"):
                lo, hi = paired_gain_ci(eval_root, model_id, ref["ref"], eval_set, scope=scope, subset=subset,
                                        n_boot=n_boot, cache=cache)
                record.update(gain_macro_ci_lo=lo, gain_macro_ci_hi=hi)
        rows.append(record)
    path = eval_root / COMPARISON_NAME
    write_csv(path, rows, comparison_fields(class_names))
    return path


def comparison_fields(class_names) -> list[str]:
    columns = [*(f"IoU_{name}" for name in class_names), *MEANS]
    with_ci = [field for column in columns for field in (column, f"{column}_ci_lo", f"{column}_ci_hi")]
    return ["model_id", "model", "variant", "input_mode", "eval_set", "renderer", "mask_scope", "subset",
            "before_ref", "before_rule", "n_frames", "n_clusters", *with_ci, *(f"gain_{column}" for column in columns),
            "gain_macro_ci_lo", "gain_macro_ci_hi", "primary", "selection_split"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-root", type=Path, required=True, help="<G2 root>/eval")
    args = parser.parse_args(argv)
    print(json.dumps({"comparison": str(write_comparison(args.eval_root))}), flush=True)
    return 0


def _class_names(summaries: list[dict]) -> list[str]:
    """Scored class names in summary order (background and the aggregate rows excluded)."""
    names = []
    for row in summaries:
        name = row["metric_row"]
        if name not in names and name not in (*S.METRIC_ROWS, "macro_8xR", "background"):
            names.append(name)
    return names


if __name__ == "__main__":
    raise SystemExit(main())
