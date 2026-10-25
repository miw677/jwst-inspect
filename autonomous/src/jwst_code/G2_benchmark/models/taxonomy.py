"""Class policy of the segmentation models: the 10-family table, scored and core classes, and the target rules.

The family table itself is owned by interface.group2.component_gt and reaches models, training and scoring only
through a dataset manifest (dataset.json "classes"), so this module checks a table instead of importing one. Ids 0-9
are background, the 8 Segment NBV families and the Inspector; 255 is ignore. The Inspector keeps its output channel
(as in Group 2's checkpoints) but is never a target: GT 9 becomes 255 for both loss and metrics, while a predicted 9 on
a valid pixel stays a prediction and counts as a miss of the true class (metrics.Confusion drops only targets and
predictions outside [0, n)). numpy only.
"""
from __future__ import annotations

import numpy as np


NUM_CLASSES = 10
IGNORE_ID = 255
BACKGROUND = "background"
INSPECTOR = "inspector"
# Group 2's ratified core set (G2-06); the 8-class mean covers ids 1..8.
CORE_NAMES = ("sunshield", "mirror", "bus")


# ========================================================================================================
# CLASS TABLE
# ========================================================================================================
def class_table(classes: dict[str, int]) -> dict:
    """Check a manifest family table and return the scoring view of it.

    The table must hold ids 0..9 exactly once, with background 0 and inspector 9, and name every core class.
    Returns id2name {id: name}, names (by id), scored_ids (1..8) and scored_names, core_names and inspector_id.
    """
    ids = sorted(classes.values())
    if ids != list(range(NUM_CLASSES)) or any(type(value) is not int for value in classes.values()):
        raise ValueError(f"Family table must hold ids 0..{NUM_CLASSES - 1} once each: {classes}")
    if classes.get(BACKGROUND) != 0 or classes.get(INSPECTOR) != NUM_CLASSES - 1:
        raise ValueError(f"Family table must map {BACKGROUND} to 0 and {INSPECTOR} to {NUM_CLASSES - 1}: {classes}")
    if missing := [name for name in CORE_NAMES if name not in classes]:
        raise ValueError(f"Family table lacks the core classes {missing}")
    id2name = {value: name for name, value in classes.items()}
    names = [id2name[value] for value in range(NUM_CLASSES)]
    scored_ids = list(range(1, NUM_CLASSES - 1))
    return {"id2name": id2name, "names": names, "scored_ids": scored_ids,
            "scored_names": [id2name[value] for value in scored_ids], "core_names": list(CORE_NAMES),
            "inspector_id": classes[INSPECTOR]}


# ========================================================================================================
# TARGET RULES: METRICS, LOSS AND CROSS-RENDERER CONSENSUS
# ========================================================================================================
def metric_target(gt: np.ndarray, inspector_id: int = NUM_CLASSES - 1) -> np.ndarray:
    """Return a copy of one uint8 GT mask with the Inspector set to ignore; refuse ids outside {0..9, 255}."""
    gt = np.asarray(gt)
    if gt.dtype != np.uint8:
        raise ValueError(f"GT masks are uint8 family ids, not {gt.dtype}")
    counts = np.bincount(gt.reshape(-1), minlength=256)
    if counts[NUM_CLASSES:IGNORE_ID].any():
        bad = np.flatnonzero(counts[NUM_CLASSES:IGNORE_ID]) + NUM_CLASSES
        raise ValueError(f"GT mask holds ids outside the family table: {bad.tolist()}")
    target = gt.copy()
    target[target == inspector_id] = IGNORE_ID
    return target


def loss_target(gt: np.ndarray, gt_rt: np.ndarray | None = None, inspector_id: int = NUM_CLASSES - 1) -> np.ndarray:
    """The training target of one crop: metric_target, plus RT-ignore pixels for a Raster row.

    gt_rt is the same view's RT/PT GT; where it is ignore (UNLABELLED bands the Raster labels as a family) the
    Raster target is ignored too, so no renderer is trained on a label the RTX truth does not confirm.
    """
    target = metric_target(gt, inspector_id)
    if gt_rt is not None:
        if np.shape(gt_rt) != target.shape:
            raise ValueError("Raster and RT GT crops must have the same shape")
        target[np.asarray(gt_rt) == IGNORE_ID] = IGNORE_ID
    return target


def consensus_target(gt_rt: np.ndarray, gt_raster: np.ndarray, inspector_id: int = NUM_CLASSES - 1) -> np.ndarray:
    """Pixels where the RT and Raster metric targets agree and are valid; ignore elsewhere (cross-renderer scope)."""
    rt, raster = metric_target(gt_rt, inspector_id), metric_target(gt_raster, inspector_id)
    if rt.shape != raster.shape:
        raise ValueError("RT and Raster GT must have the same shape")
    rt[rt != raster] = IGNORE_ID
    return rt
