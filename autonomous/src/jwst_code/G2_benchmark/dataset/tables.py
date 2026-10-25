"""The dataset's on-disk format: rows.csv columns, typed reading of rows.csv plus dataset.json, and atomic CSV/JSON.

dataset.build writes the format; training and scoring read it through here, so neither imports the builder (which
reaches the interface family table). No interface imports. One rows.csv row is one frame x renderer; dataset.json
holds the split spec, the class table, the roots that row paths are relative to, and the split statistics.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import uuid


ROWS_NAME = "rows.csv"
META_NAME = "dataset.json"
RENDERERS = ("rt", "pt", "raster")
# Columns in reading order; the per-class pixel counts (gt_px_<name>) come from the dataset's class table.
IDENTITY_FIELDS = ("row_id", "physical_view_id", "duplicate_of", "renderer", "renderer_detail", "split", "eval_set",
                   "capture_run_id", "capture_id", "flight_id", "seed", "episode_id", "frame_id", "step",
                   "sim_time_s", "phase", "capture_kind")
ROUTE_FIELDS = ("route_type", "selected_regions_flight", "inspection_task_id", "active_region", "region_visit_id",
                "region_visit_status", "segment")
POSE_FIELDS = ("range_m", "cam_to_target_center_m", "cam_pos_x", "cam_pos_y", "cam_pos_z", "cam_axis_x",
               "cam_axis_y", "cam_axis_z", "nn_train_view", "nn_train_pos_m", "nn_train_ang_deg", "seen",
               "view_cluster")
FILE_FIELDS = ("image_root", "image_path", "image_sha256", "gt_path", "gt_sha256", "gt_rt_path")
RASTER_FIELDS = ("raster_run", "raster_qc_clipped", "raster_qc_black", "raster_hdr_max", "lighting")
INT_FIELDS = {"seed", "episode_id", "frame_id", "step", "inspection_task_id", "region_visit_id", "ignore_px_own",
              "ignore_px_union"}
FLOAT_FIELDS = {"sim_time_s", "range_m", "cam_to_target_center_m", "cam_pos_x", "cam_pos_y", "cam_pos_z",
                "cam_axis_x", "cam_axis_y", "cam_axis_z", "nn_train_pos_m", "nn_train_ang_deg", "raster_qc_clipped",
                "raster_qc_black", "raster_hdr_max"}
BOOL_FIELDS = {"seen"}


# ========================================================================================================
# COLUMNS AND TYPED READING
# ========================================================================================================
def row_fields(class_names) -> list[str]:
    """rows.csv columns for a class table given as names in id order."""
    counts = [f"gt_px_{name}" for name in class_names] + ["ignore_px_own", "ignore_px_union"]
    return [*IDENTITY_FIELDS, *ROUTE_FIELDS, *POSE_FIELDS, *FILE_FIELDS, *counts, *RASTER_FIELDS]


def read_dataset(dataset_dir) -> tuple[list[dict], dict]:
    """Return (typed rows in file order, dataset.json); empty cells read as None."""
    dataset_dir = Path(dataset_dir)
    meta = json.loads((dataset_dir / META_NAME).read_text(encoding="utf-8"))
    with (dataset_dir / ROWS_NAME).open(encoding="utf-8", newline="") as stream:
        rows = [{key: _typed(key, value) for key, value in row.items()} for row in csv.DictReader(stream)]
    return rows, meta


def roots(meta: dict) -> dict[str, Path]:
    """{image_root name: folder} that row paths are relative to."""
    return {name: Path(path) for name, path in meta["roots"].items() if path is not None}


def _typed(key: str, value: str):
    if value == "":
        return None
    if key in INT_FIELDS or key.startswith("gt_px_"):
        return int(value)
    if key in FLOAT_FIELDS:
        return float(value)
    if key in BOOL_FIELDS:
        if value not in ("true", "false"):
            raise ValueError(f"{key} must be true or false, not {value!r}")
        return value == "true"
    return value


# ========================================================================================================
# ATOMIC WRITERS (LF, UTF-8)
# ========================================================================================================
def write_csv(path, rows: list[dict], fields) -> None:
    """Write rows (missing keys empty, None empty, bools true/false, non-finite floats refused) atomically."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fields), lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _cell(key, row.get(key)) for key in fields})
    write_text(path, buffer.getvalue())


def write_json(path, value) -> None:
    """Indented JSON (non-finite numbers refused), written atomically with LF line ends."""
    write_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_text(path, text: str) -> None:
    """Publish one complete, synced text file through an exclusively created temporary in the same folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _cell(key: str, value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{key}: non-finite value {value}")
    return value
