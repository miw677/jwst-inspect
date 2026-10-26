"""Verify Scripted capture sources and index every frame with its archived RT/PT images and GT masks.

A source directory captures/sources/<capture_run_id>/ holds manifest.json, source_scene.usdc, frames.jsonl and
source_frames/<frame_id:06d>/component_ids.png, written once by the capture export. Each frames.jsonl row is
hash-bound to its original frame record, whose image paths still name the retired
/data/scratch/<user>/group2_model/datasets/raw/ tree. Rows are never rewritten: the index finds each frame's
archive under captures/raw/ and stores paths relative to the captures root, next to which it is written.

Usage from the package root: python -m G2_benchmark.capture.source_index [--captures-root DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import uuid

from autonomous.evaluation.artifact_io import atomic_json, json_safe


SOURCE_SCHEMA = "group3-scripted-static-replay-source-v1"
LIGHTING_CONDITION = "L0_formal_fixed"
INDEX_SCHEMA = "g3-capture-index-v1"
INDEX_NAME = "index.jsonl"
INDEX_MANIFEST_NAME = "index_manifest.json"
# Retired archive root recorded in every original frame (any account); its tree now lives under captures/raw/.
OLD_RAW_PREFIX = re.compile(r"^/data/scratch/[^/]+/group2_model/datasets/raw/")
# Index column -> frame record field whose basename is the archived file name.
ARCHIVE_IMAGES = {"rt_rgb": "realtime_rgb", "pt_rgb": "pathtraced_rgb", "archive_gt": "component_gt"}
# Keys of every frames.jsonl row; the frame record and the GT mask are bound to the row by its hashes.
ROW_KEYS = frozenset({"frame", "light_world_transforms", "scene_sha256", "lighting_state_sha256",
                      "source_component_gt", "source_component_gt_sha256", "source_frame_sha256",
                      "source_record_sha256"})


# ========================================================================================================
# IDENTITIES: FILE AND STRUCTURED-VALUE HASHES
# ========================================================================================================
def file_sha256(path) -> str:
    """Hash file bytes without loading image or scene payloads into memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def value_sha256(value) -> str:
    """Hash a JSON value canonically (sorted keys, compact, ASCII); byte-identical to the capture export's hash."""
    return hashlib.sha256(json.dumps(json_safe(value), sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


# ========================================================================================================
# SOURCES: LOAD AND VERIFY ONE CAPTURE SOURCE, LOCATE A FRAME'S ARCHIVED FILES
# ========================================================================================================
def load_source(source_dir, *, verify: bool = True) -> tuple[dict, list[dict]]:
    """Return (manifest, rows) of one capture source in frames.jsonl order.

    With verify, require every row's ROW_KEYS, re-hash the source scene and each row's GT mask, and check each row's
    record and frame hashes and its binding to the manifest's scene, lighting, capture run and flight.
    """
    source_dir = Path(source_dir)
    if not (source_dir / "manifest.json").is_file() or not (source_dir / "frames.jsonl").is_file():
        raise ValueError(f"{source_dir}: not a capture source (manifest.json/frames.jsonl missing)")
    manifest = json.loads((source_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SOURCE_SCHEMA or manifest.get("lighting_condition") != LIGHTING_CONDITION:
        raise ValueError(f"{source_dir}: expected a fixed-L0 Scripted capture source")
    rows = [json.loads(line) for line in (source_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    frame_ids = [row["frame"]["frame_id"] for row in rows]
    if not rows or len(set(frame_ids)) != len(frame_ids):
        raise ValueError(f"{source_dir}: frames.jsonl must list each captured frame once")
    if verify:
        if file_sha256(source_dir / manifest["scene_file"]) != manifest["scene_sha256"]:
            raise ValueError(f"{source_dir}: source scene changed")
        for row in rows:
            _verify_row(source_dir, manifest, row)
    return manifest, rows


def archive_dir(frame: dict, raw_root) -> Path:
    """Return the frame's archive directory raw_root/<flight>/captures/cadence_<n>/<episode_key>/step_<step:08d>.

    The path is built from the frame fields and must equal the recorded archive_record's directory after the retired
    raw prefix is replaced by raw_root.
    """
    storage = frame["image_storage"]
    if storage.get("archive_selected") is not True or not storage.get("archive_record"):
        raise ValueError(f"frame {frame['frame_id']}: not in the permanent archive")
    raw_root = Path(raw_root)
    directory = (raw_root / frame["source_flight_id"] / "captures" / f"cadence_{storage['save_interval_steps']}"
                 / frame["episode_key"] / f"step_{frame['control_step']:08d}")
    recorded = storage["archive_record"]
    match = OLD_RAW_PREFIX.match(recorded)
    relocated = raw_root / recorded[match.end():] if match else Path(recorded)
    # Resolve both sides so a symlinked, relative or '..' spelling of the same archive still matches.
    if relocated.resolve() != (directory / "frame.json").resolve():
        raise ValueError(f"frame {frame['frame_id']}: archive_record {recorded} disagrees with {directory}")
    return directory


def archive_files(frame: dict, raw_root) -> dict[str, Path]:
    """Return the frame's archived {rt_rgb, pt_rgb, archive_gt} paths in archive_dir; callers check existence.

    Each archived file keeps the basename of the frame's own recorded live path (rgb_rt.png, rgb_pt.png,
    component_ids.png).
    """
    directory = archive_dir(frame, raw_root)
    return {key: directory / PurePosixPath(frame[field]).name for key, field in ARCHIVE_IMAGES.items()}


# ========================================================================================================
# CAPTURE INDEX: BUILD, WRITE AND COMMAND LINE
# ========================================================================================================
def build_capture_index(captures_root) -> list[dict]:
    """Verify every source under captures_root/sources and return one index row per frame.

    Row paths are POSIX and relative to captures_root. Each archived RT, PT and GT file must exist, and the archived
    GT must be byte-identical to the permanent source GT.
    """
    captures_root = Path(captures_root)
    sources = sorted(path for path in (captures_root / "sources").iterdir() if path.is_dir())
    if not sources:
        raise ValueError(f"No capture sources under {captures_root / 'sources'}")
    index = []
    for source_dir in sources:
        index.extend(index_source(captures_root, source_dir, *load_source(source_dir)))
    return index


def index_source(captures_root, source_dir, manifest: dict, rows: list[dict]) -> list[dict]:
    """Return the index rows of one verified source (load_source output) found under captures_root.

    The directory must be named by its capture run, and each frame's archived files must exist under
    captures_root/raw with the archived GT byte-identical to the source GT. The collection wrapper runs this on a
    finished export before publishing it, so one bad source never reaches build_capture_index.
    """
    captures_root, source_dir = Path(captures_root), Path(source_dir)
    if manifest["capture_run_id"] != source_dir.name:
        raise ValueError(f"{source_dir}: directory is not named by its capture run")
    source = {"source": source_dir.relative_to(captures_root).as_posix(),
              "source_manifest_sha256": file_sha256(source_dir / "manifest.json"),
              "source_frames_sha256": file_sha256(source_dir / "frames.jsonl")}
    return [_index_row(captures_root, source_dir, row, source) for row in rows]


def write_capture_index(rows: list[dict], out_path) -> dict:
    """Write rows to out_path (JSON Lines) and index_manifest.json beside it; return the manifest.

    out_path must sit in the captures root the rows were built from, because row paths are relative to it.
    """
    out_path = Path(out_path)
    views = [row["physical_view_id"] for row in rows]
    if not rows or len(set(views)) != len(views):
        raise ValueError("Capture index needs at least one row and unique physical views")
    sources = {}
    for row in rows:
        entry = sources.setdefault(row["source"], {
            "source": row["source"], "capture_run_id": row["capture_run_id"],
            "source_flight_id": row["source_flight_id"], "source_manifest_sha256": row["source_manifest_sha256"],
            "source_frames_sha256": row["source_frames_sha256"], "frames": 0})
        entry["frames"] += 1
    missing = [source for source in sources if not (out_path.parent / source / "manifest.json").is_file()]
    if missing:
        raise ValueError(f"Index location does not hold the indexed sources: {missing}")
    _atomic_text(out_path, "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
    manifest = {"schema": INDEX_SCHEMA, "index_file": out_path.name, "index_sha256": file_sha256(out_path),
                "frames": len(rows), "paths_relative_to": "directory of index_file",
                "sources": list(sources.values())}
    atomic_json(out_path.with_name(INDEX_MANIFEST_NAME), manifest, nonfinite="error")
    return manifest


def default_captures_root() -> Path:
    """Return <output root>/G2_model_output/captures, honoring the package's output-root overrides."""
    from interface.task_storage import default_output_root

    return Path(default_output_root()) / "G2_model_output" / "captures"


def main(argv=None) -> int:
    """Index every capture source and write <captures root>/index.jsonl plus index_manifest.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--captures-root", type=Path,
                        help="Folder holding sources/ and raw/ (default <output root>/G2_model_output/captures)")
    args = parser.parse_args(argv)
    captures_root = args.captures_root or default_captures_root()
    manifest = write_capture_index(build_capture_index(captures_root), captures_root / INDEX_NAME)
    print(json.dumps({"index": str(captures_root / INDEX_NAME), "frames": manifest["frames"],
                      "sources": len(manifest["sources"])}), flush=True)
    return 0


# ========================================================================================================
# HELPERS: SOURCE ROW CHECKS, INDEX ROWS AND ATOMIC TEXT
# ========================================================================================================
def _verify_row(source_dir: Path, manifest: dict, row: dict) -> None:
    """Check one row against its own hashes, the manifest bindings and its permanent GT bytes."""
    frame = row["frame"]
    where = f"{source_dir} frame {frame['frame_id']}"
    if missing := sorted(ROW_KEYS - row.keys()):
        raise ValueError(f"{where}: row is missing {', '.join(missing)}")
    record = {key: value for key, value in row.items() if key != "source_record_sha256"}
    if value_sha256(record) != row["source_record_sha256"] or value_sha256(frame) != row["source_frame_sha256"]:
        raise ValueError(f"{where}: source record or original frame record changed")
    if (row["scene_sha256"] != manifest["scene_sha256"]
            or row["lighting_state_sha256"] != manifest["lighting_state_sha256"]
            or frame["capture_run_id"] != manifest["capture_run_id"]
            or frame["source_flight_id"] != manifest["source_flight_id"]):
        raise ValueError(f"{where}: row belongs to another scene, lighting, capture run or flight")
    if file_sha256(source_dir / row["source_component_gt"]) != row["source_component_gt_sha256"]:
        raise ValueError(f"{where}: permanent component GT changed")


def _index_row(captures_root: Path, source_dir: Path, row: dict, source: dict) -> dict:
    """Locate one frame's archived files and collect its identity, hashes and pixel counts."""
    frame = row["frame"]
    images = archive_files(frame, captures_root / "raw")
    for path in (images["rt_rgb"].with_name("frame.json"), *images.values()):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"frame {frame['frame_id']}: archived file is missing or empty: {path}")
    if file_sha256(images["archive_gt"]) != row["source_component_gt_sha256"]:
        raise ValueError(f"frame {frame['frame_id']}: archived GT differs from the permanent source GT")
    return {
        "capture_run_id": frame["capture_run_id"], "source_flight_id": frame["source_flight_id"],
        "frame_id": frame["frame_id"], "physical_view_id": f"{frame['capture_run_id']}:{frame['frame_id']}",
        **{key: frame[key] for key in ("episode_id", "seed", "control_step", "phase")},
        **{key: path.relative_to(captures_root).as_posix() for key, path in images.items()},
        "source_gt": (source_dir / row["source_component_gt"]).relative_to(captures_root).as_posix(),
        "source_gt_sha256": row["source_component_gt_sha256"], "source_frame_sha256": row["source_frame_sha256"],
        "source_record_sha256": row["source_record_sha256"], **source,
        "visible_pixel_count": frame["visible_pixel_count"], "ignore_pixel_count": frame["ignore_pixel_count"],
    }


def _atomic_text(path: Path, text: str) -> None:
    """Publish one complete, synced text file through an exclusively created temporary, as atomic_json does."""
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
