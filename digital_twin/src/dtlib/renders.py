"""Host-side readers for capture_suite output: the report, one view's buffers with sidecar and labels, and the host PNG path."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from programs.imagestats import SEGMENTATION_PNG_ENCODINGS, encode_ids_png, encode_normals_png, exposure_metrics, flatten_alpha, luminance, subject_mask

__all__ = ["exposure_metrics", "load_sweep_frame", "load_view", "read_capture_report", "subject_luminance", "write_pngs"]

SEGMENTATION_SUFFIXES = ("semantic_segmentation", "instance_segmentation", "instance_id_segmentation")


def read_capture_report(path: Path) -> dict[str, Any]:
    """Read a capture report and check it is one this reader understands."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    schema = payload.get("schema")
    if schema not in ("capture_report_v2", None):
        raise ValueError(f"{path} carries schema {schema!r}, expected capture_report_v2")
    if "captures" not in payload:
        raise ValueError(f"{path} has no captures list")
    return payload


def load_view(render_dir: Path, name: str) -> dict[str, Any]:
    """Load every buffer of one view with its sidecar and labels json; arrays keyed by annotator name."""
    sidecar_path = render_dir / f"{name}.sidecar.json"
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"sidecar absent for view {name!r}: {sidecar_path}")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    arrays: dict[str, np.ndarray] = {}
    for annotator, entry in sidecar.get("buffers", {}).items():
        path = render_dir / entry["path"]
        if not path.is_file():
            raise FileNotFoundError(f"buffer absent for view {name!r} annotator {annotator}: {path}")
        arrays[annotator] = np.load(path, allow_pickle=False)
    labels_path = render_dir / (sidecar.get("labels_json") or f"{name}.labels.json")
    labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.is_file() else None
    return {"name": name, "sidecar": sidecar, "labels": labels, "arrays": arrays, "dir": render_dir}


def subject_luminance(view: dict[str, Any], depth_background_factor: float) -> np.ndarray:
    """Subject-pixel Rec. 709 luminance of one loaded view, cutting background at factor times the camera-to-target distance from the sidecar pose."""
    sidecar = view["sidecar"]
    name = sidecar.get("view", view.get("name"))
    position, look_at = sidecar.get("position"), sidecar.get("look_at")
    if not position or not look_at:
        raise ValueError(f"view {name!r} sidecar carries no position/look_at; the background cut needs the camera pose")
    distance = math.dist(position, look_at)
    if distance <= 0:
        raise ValueError(f"view {name!r} has position equal to look_at; the background cut needs a camera distance")
    rgb = view["arrays"].get("rgb")
    depth = view["arrays"].get("distance_to_camera")
    if rgb is None or depth is None:
        raise ValueError(f"view {name!r} lacks rgb or distance_to_camera buffers; subject luminance needs both")
    return luminance(rgb)[subject_mask(depth, float(depth_background_factor) * distance)]


def load_sweep_frame(sweep_dir: Path, frame: dict[str, Any]) -> dict[str, Any]:
    """Load one lod_sweep frame (rgb and, when recorded, depth) in the view shape grid_figure draws."""
    rgb_path = sweep_dir / frame["rgb"]
    if not rgb_path.is_file():
        raise FileNotFoundError(f"sweep frame absent: {rgb_path}")
    arrays: dict[str, np.ndarray] = {"rgb": np.load(rgb_path, allow_pickle=False)}
    if frame.get("depth"):
        arrays["distance_to_camera"] = np.load(sweep_dir / frame["depth"], allow_pickle=False)
    stats = frame.get("rgb_stats") or {}
    name = f"{frame['arm']}/{frame['camera']}/spp{int(frame['spp'])}/r{int(frame['repeat'])}"
    return {"name": name, "sidecar": {"view": name, "rgb_stats": stats, "arm": frame["arm"], "camera": frame["camera"], "spp": frame["spp"], "repeat": frame["repeat"]}, "labels": None, "arrays": arrays, "dir": sweep_dir}


def _save_png(path: Path, array: np.ndarray) -> Path:
    temporary = path.with_suffix(".tmp.png")
    Image.fromarray(np.ascontiguousarray(array)).save(temporary, format="PNG")
    temporary.replace(path)
    if path.stat().st_size == 0:
        raise OSError(f"PNG write produced an empty file: {path}")
    return path


def write_pngs(render_dir: Path, *, overwrite: bool = False) -> list[Path]:
    """Write the PNGs the container deferred (png_writer host) with the same encodings the container uses, and update the sidecars."""
    written: list[Path] = []
    for sidecar_path in sorted(render_dir.glob("*.sidecar.json")):
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        changed = False
        for annotator, entry in sidecar.get("buffers", {}).items():
            if entry.get("png_writer") not in ("host", None) and not overwrite:
                continue
            array_path = render_dir / entry["path"]
            if annotator == "rgb":
                target = render_dir / f"{sidecar['view']}__rgb.png"
                if target.exists() and not overwrite:
                    continue
                _save_png(target, flatten_alpha(np.load(array_path, allow_pickle=False)))
                entry.update({"png": target.name, "png_encoding": "rgb8_alpha_flattened", "png_writer": "host"})
            elif annotator in SEGMENTATION_SUFFIXES:
                target = render_dir / f"{sidecar['view']}__{annotator}.png"
                if target.exists() and not overwrite:
                    continue
                packed, encoding = encode_ids_png(np.load(array_path, allow_pickle=False))
                if encoding not in SEGMENTATION_PNG_ENCODINGS:
                    raise ValueError(f"unexpected id encoding {encoding!r}")
                _save_png(target, packed)
                entry.update({"png": target.name, "png_encoding": encoding, "png_writer": "host"})
            elif annotator == "normals":
                target = render_dir / f"{sidecar['view']}__normals.png"
                if target.exists() and not overwrite:
                    continue
                packed, encoding = encode_normals_png(np.load(array_path, allow_pickle=False))
                _save_png(target, packed)
                entry.update({"png": target.name, "png_encoding": encoding, "png_writer": "host"})
            else:
                continue
            written.append(target)
            changed = True
        if changed:
            temporary = sidecar_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(sidecar, indent=2, default=str) + "\n", encoding="utf-8")
            temporary.replace(sidecar_path)
    print(f"[RENDERS pngs] dir={render_dir} written={len(written)}", flush=True)
    return written
