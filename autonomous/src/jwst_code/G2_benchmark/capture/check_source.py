"""Check one capture source on the CPU after its flight, and compare it with a reference source or its Raster render.

Contract checks (each recorded as passed, failed or skipped): load_source with verification; the index rows of this
source (archived RT/PT/GT present, archived GT equal to the source GT); flight_poses (camera on its mount, lamps rigid
on the body); exactly the 12 L0 lights in the manifest and in every row; the manifest's lighting_state_sha256
recomputed from its lights, tone settings, exposure and calibration; and, when pxr is installed, apply_pose_usd for
every frame on source_scene.usdc at COMPOSED_ATOL (opened with an anonymous session layer, never saved). The lighting
hash is also compared with the 2026-10-22 L0 value; that comparison is recorded, not a gate.

Optional diagnostics, never contract failures:
  --reference SOURCE --frames N ...  same frames of another source: equal body and camera poses are the precondition;
                                     then decoded component_ids arrays and visible pixel counts, and the mean and 99th
                                     percentile absolute difference of the live RT and PT images.
  --raster DIR                       a render_flight output of this source: per-class IoU of its mask against the RT
                                     GT over pixels where the GT is neither ignore (255) nor Inspector (9) and the
                                     Raster is not ignore, for classes with at least 256 GT pixels in a frame.

Usage from the package root (pxr comes from $RASTER_PYTHON or usd-core; without it the USD check is skipped):
  python -m G2_benchmark.capture.check_source --source <captures>/sources/capture_<id> --output REPORT.json
Exit status: 1 a contract check failed; otherwise 2 for unusable arguments or comparison inputs; 0 passed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

# Support both python -m G2_benchmark.capture.check_source and running this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from autonomous.evaluation.artifact_io import atomic_json
from G2_benchmark.capture.flight_export import L0_LIGHTING_STATE_SHA256, lighting_state_sha256
from G2_benchmark.capture.pose_restore import COMPOSED_ATOL, apply_pose_usd, flight_poses
from G2_benchmark.capture.source_index import archive_files, index_source, load_source
from G2_benchmark.raster.families import FAMILY_IDS, IGNORE_ID
from G2_benchmark.raster.light_keys import light_paths_by_key


# ========================================================================================================
# REPORT CONTRACT AND COMPARISON LIMITS
# ========================================================================================================
SCHEMA = "g3-capture-source-check-v1"
# Body/camera pose agreement (stage units, unitless rotation entries) that makes two frames the same view.
POSE_ATOL = 1e-6
# Raster IoU: classes need this many GT pixels in a frame; the Inspector is unlabelled in the Raster scene.
MIN_CLASS_PIXELS = 256
INSPECTOR_ID = FAMILY_IDS["inspector"]
IOU_CLASSES = {name: value for name, value in FAMILY_IDS.items() if value != INSPECTOR_ID}
# What a failed check raises: missing or unreadable files, malformed records, pxr (Tf) errors.
CHECK_ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError)


# ========================================================================================================
# COMMAND LINE
# ========================================================================================================
def main(argv=None) -> int:
    """Check one source, run the requested comparisons and write the JSON report (exit status in the docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="captures/sources/capture_<id>")
    parser.add_argument("--output", type=Path, required=True, help="new JSON report path")
    parser.add_argument("--reference", type=Path, help="another captures/sources/capture_<id> to compare with")
    parser.add_argument("--frames", type=int, nargs="+", help="frame ids compared with --reference")
    parser.add_argument("--raster", type=Path, help="render_flight output directory of this source")
    args = parser.parse_args(argv)
    if (args.reference is None) != (args.frames is None):
        parser.error("--reference and --frames go together")
    if args.output.exists():
        parser.error(f"--output already exists: {args.output}")
    source = args.source.expanduser().resolve()
    if source.parent.name != "sources":
        parser.error(f"--source must be a captures/sources/capture_<id> directory: {source}")
    report = {"schema": SCHEMA, "source": str(source), "checked_utc": datetime.now(timezone.utc).isoformat(),
              **contract_checks(source, source.parent.parent)}
    try:
        if report["checks"]["load_source"]["status"] == "passed":
            manifest, rows = load_source(source, verify=False)
            report["checks"]["apply_pose_usd"] = usd_pose_check(source, manifest, rows)
            report["passed"] = report["passed"] and report["checks"]["apply_pose_usd"]["status"] != "failed"
            if args.reference is not None:
                report["reference"] = reference_comparison(source, rows, args.reference.expanduser().resolve(),
                                                           args.frames)
            if args.raster is not None:
                report["raster"] = raster_comparison(source, rows, args.raster.expanduser().resolve())
    except CHECK_ERRORS as exc:
        # The source loaded; a comparison that cannot run is an input problem (exit status 2 unless the contract
        # failed, which status 1 reports first).
        report["comparison_error"] = f"{type(exc).__name__}: {exc}"
    atomic_json(args.output, report, nonfinite="error")
    print(json.dumps({"output": str(args.output), "passed": report["passed"],
                      "lighting_matches_l0": report.get("lighting_matches_l0"),
                      "failed": [name for name, check in report["checks"].items() if check["status"] == "failed"],
                      **({"comparison_error": report["comparison_error"]} if "comparison_error" in report else {})}),
          flush=True)
    return 1 if not report["passed"] else 2 if "comparison_error" in report else 0


# ========================================================================================================
# CONTRACT: THE CHECKS A SOURCE MUST PASS BEFORE ANY TOOL READS IT
# ========================================================================================================
def contract_checks(source_dir, captures_root) -> dict:
    """Run the pure CPU contract checks of one source; return {passed, frames, checks, lighting fields}.

    captures_root holds raw/<flight>/captures; collect_flight passes it for an export not yet in sources/. Checks
    after a failed load are skipped; the others run independently so one report names every failure.
    """
    source_dir, captures_root = Path(source_dir), Path(captures_root)
    try:
        manifest, rows = load_source(source_dir, verify=True)
    except CHECK_ERRORS as exc:
        skipped = {"status": "skipped", "detail": "the source did not load"}
        return {"passed": False, "frames": 0, "checks": {"load_source": _failed(exc), **{
            name: dict(skipped) for name in ("index", "flight_poses", "light_keys", "lighting_state")}}}

    def light_set():
        paths = {light["path"] for light in manifest["lights"]}
        light_paths_by_key(paths)
        if any(set(row["light_world_transforms"]) != paths for row in rows):
            raise ValueError("a row's light_world_transforms names other lights than the manifest")
        return f"{len(paths)} lights"

    def lighting_state():
        recomputed = lighting_state_sha256(manifest["lights"], manifest["tone_settings"], manifest["camera_exposure"],
                                           manifest["camera_calibration"],
                                           inspector_prim=manifest["scene"]["inspector_prim"])
        if recomputed != manifest["lighting_state_sha256"]:
            raise ValueError(f"manifest lighting_state_sha256 is not its lighting state ({recomputed})")
        return recomputed

    checks = {
        "load_source": _passed(f"{len(rows)} frames"),
        "index": _run(lambda: f"{len(index_source(captures_root, source_dir, manifest, rows))} index rows"),
        "flight_poses": _run(lambda: f"{len(flight_poses(rows))} frames"),
        "light_keys": _run(light_set), "lighting_state": _run(lighting_state),
    }
    return {"passed": all(check["status"] == "passed" for check in checks.values()), "frames": len(rows),
            "capture_run_id": manifest["capture_run_id"], "source_flight_id": manifest["source_flight_id"],
            "checks": checks, "lighting_state_sha256": manifest["lighting_state_sha256"],
            "lighting_matches_l0": manifest["lighting_state_sha256"] == L0_LIGHTING_STATE_SHA256}


def usd_pose_check(source_dir, manifest, rows) -> dict:
    """Author every frame's recorded poses on the source scene and require the composed matrices (COMPOSED_ATOL).

    Skipped, not failed, without pxr. The scene opens with its own anonymous session layer as the edit target.
    """
    try:
        from pxr import Usd
    except ImportError:
        return {"status": "skipped", "detail": "pxr is not installed; rerun with $RASTER_PYTHON or usd-core"}

    def apply_all():
        stage = Usd.Stage.Open(str(Path(source_dir) / manifest["scene_file"]))
        stage.SetEditTarget(stage.GetSessionLayer())
        for row in rows:
            apply_pose_usd(stage, row)
        return f"{len(rows)} frames composed within {COMPOSED_ATOL:g}"

    return _run(apply_all)


# ========================================================================================================
# DIAGNOSTICS: A REFERENCE SOURCE AND A RASTER RENDER
# ========================================================================================================
def reference_comparison(source_dir, rows, reference_dir, frame_ids) -> dict:
    """Compare frames of this source with the same frame ids of a reference source (see the module docstring).

    Raises ValueError when the reference does not load or lacks a frame. A frame whose body or camera pose
    differs is reported as a failed precondition and its images are not compared.
    """
    from G2_benchmark.raster.compare_renders import read_labels, read_rgb

    try:
        _, reference_rows = load_source(reference_dir, verify=True)
    except CHECK_ERRORS as exc:
        raise ValueError(f"--reference {reference_dir} does not load: {exc}") from exc
    ours, theirs = _rows_by_id(rows), _rows_by_id(reference_rows)
    missing = [frame_id for frame_id in frame_ids if frame_id not in ours or frame_id not in theirs]
    if missing:
        raise ValueError(f"frames {missing} are not in both sources")
    frames = []
    for frame_id in frame_ids:
        row, reference = ours[frame_id], theirs[frame_id]
        pose_error = {key: float(np.max(np.abs(np.asarray(row["frame"][key], dtype=float)
                                               - np.asarray(reference["frame"][key], dtype=float))))
                      for key in ("body_world_pose_xyzw_gt", "camera_world_transform_gt")}
        entry = {"frame_id": frame_id, "pose_max_abs_difference": pose_error,
                 "same_pose": all(value <= POSE_ATOL for value in pose_error.values())}
        if entry["same_pose"]:
            gt, reference_gt = (read_labels(Path(directory) / item["source_component_gt"])
                                for directory, item in ((source_dir, row), (reference_dir, reference)))
            entry.update(gt_arrays_equal=bool(np.array_equal(gt, reference_gt)),
                         visible_pixel_counts_equal=(row["frame"]["visible_pixel_count"]
                                                     == reference["frame"]["visible_pixel_count"]))
            for key in ("rt_rgb", "pt_rgb"):
                image, reference_image = (read_rgb(archive_files(item["frame"], Path(directory).parent.parent
                                                                 / "raw")[key]).astype(np.int16)
                                          for directory, item in ((source_dir, row), (reference_dir, reference)))
                difference = np.abs(image - reference_image)
                entry[key] = {"mean_abs_difference": float(difference.mean()),
                              "p99_abs_difference": float(np.percentile(difference, 99))}
        frames.append(entry)
    return {"source": str(reference_dir), "frames": frames,
            "all_same_pose": all(frame["same_pose"] for frame in frames),
            "all_gt_equal": all(frame.get("gt_arrays_equal") is True and frame.get("visible_pixel_counts_equal")
                                for frame in frames)}


def raster_comparison(source_dir, rows, raster_dir) -> dict:
    """Score a Raster render of this source against its RT GT per class (see the module docstring).

    Pooled IoU sums intersections and unions over every frame where the class has MIN_CLASS_PIXELS GT pixels. Raises
    ValueError when the output is not a complete render of this source.
    """
    from G2_benchmark.raster.compare_renders import read_labels
    from G2_benchmark.raster.render_flight import INDEX_NAME, REPORT_NAME

    report_path = Path(raster_dir) / REPORT_NAME
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        index = [json.loads(line) for line in (Path(raster_dir) / INDEX_NAME).read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    except CHECK_ERRORS as exc:
        raise ValueError(f"--raster {raster_dir} is not a render_flight output: {exc}") from exc
    if report.get("status") != "complete" or Path(report["source"]["dir"]).resolve() != Path(source_dir).resolve():
        raise ValueError(f"{report_path} is not a complete render of {source_dir}")
    by_id = _rows_by_id(rows)
    totals = {name: [0, 0, 0] for name in IOU_CLASSES}          # intersection, union, frames counted
    frames = []
    for entry in index:
        row = by_id.get(entry["frame_id"])
        if row is None:
            raise ValueError(f"Raster frame {entry['frame_id']} is not in {source_dir}")
        gt = read_labels(Path(source_dir) / row["source_component_gt"])
        raster = read_labels(Path(raster_dir) / entry["files"]["mask"])
        if raster.shape != gt.shape:
            raise ValueError(f"Raster frame {entry['frame_id']} is {raster.shape}, the GT {gt.shape}")
        valid = (gt != IGNORE_ID) & (gt != INSPECTOR_ID) & (raster != IGNORE_ID)
        per_class = {}
        for name, value in IOU_CLASSES.items():
            truth, predicted = valid & (gt == value), valid & (raster == value)
            if truth.sum() < MIN_CLASS_PIXELS:
                continue
            intersection, union = int((truth & predicted).sum()), int((truth | predicted).sum())
            per_class[name] = intersection / union
            totals[name][0] += intersection
            totals[name][1] += union
            totals[name][2] += 1
        frames.append({"frame_id": entry["frame_id"], "iou": per_class})
    pooled = {name: {"iou": intersection / union, "frames": count}
              for name, (intersection, union, count) in totals.items() if count}
    return {"dir": str(raster_dir), "frames": frames, "pooled_iou": pooled,
            "rule": {"ignored_gt": [IGNORE_ID, INSPECTOR_ID], "ignored_raster": [IGNORE_ID],
                     "min_class_pixels": MIN_CLASS_PIXELS}}


# ========================================================================================================
# HELPERS: CHECK RESULTS AND FRAME LOOKUP
# ========================================================================================================
def _run(check) -> dict:
    """Run one check: its return value is the detail of a pass, one of CHECK_ERRORS a failure."""
    try:
        return _passed(check())
    except CHECK_ERRORS as exc:
        return _failed(exc)


def _passed(detail) -> dict:
    return {"status": "passed", "detail": str(detail)}


def _failed(exc) -> dict:
    return {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"}


def _rows_by_id(rows) -> dict:
    return {row["frame"]["frame_id"]: row for row in rows}


if __name__ == "__main__":
    raise SystemExit(main())
