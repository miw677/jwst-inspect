#!/usr/bin/env python3
"""Inspector validation renders through the project capture contract: prepare the lit stage and views on the host, render inside the allocation, judge the result."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))

from observatory import inspector_capture as ic  # noqa: E402

SETS = ("mission", "alternate")


def _attempt_root() -> Path:
    root = Path(os.environ["DT_ATTEMPT_ROOT"])
    if not (root / "attempt.json").is_file():
        raise SystemExit(f"DT_ATTEMPT_ROOT does not name an allocated attempt: {root}")
    return root


def _out_dir(root: Path, label: str, set_name: str) -> Path:
    return root / "outputs" / "renders" / label / set_name


def prepare(args: argparse.Namespace) -> int:
    """Compose the lit stage and write the declared views for each requested lighting set; no GPU."""
    root = _attempt_root()
    K = ic.registry(args.run_mode)
    knobs = K.values()
    sun = ic.sun_from_published_layer(Path(knobs["INSPECTOR_SUN_SOURCE_LAYER"]), str(knobs["INSPECTOR_SUN_SOURCE_VARIANT"]))
    angles = {
        "mission": (float(knobs["INSPECTOR_SUN_AZIMUTH_DEG"]), float(knobs["INSPECTOR_SUN_ELEVATION_DEG"])),
        "alternate": (float(knobs["INSPECTOR_SUN_ALTERNATE_AZIMUTH_DEG"]), float(knobs["INSPECTOR_SUN_ALTERNATE_ELEVATION_DEG"])),
    }
    for set_name in args.sets:
        out_dir = _out_dir(root, args.label, set_name)
        if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite_prepare:
            raise SystemExit(f"refusing to prepare into a non-empty set directory: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        direction = ic.direction_from_angles(*angles[set_name])
        record = ic.build_lighting_stage(args.asset, out_dir / "lit_stage.usdc", vehicle_path=args.vehicle_path, sun=sun, sun_direction=direction, set_name=set_name)
        low, high = record["bounds_m"]
        from pxr import Gf

        views = ic.declared_views((Gf.Vec3d(*low), Gf.Vec3d(*high)), width=int(knobs["INSPECTOR_CAPTURE_WIDTH"]), height=int(knobs["INSPECTOR_CAPTURE_HEIGHT"]), focal_mm=float(knobs["INSPECTOR_VIEW_FOCAL_MM"]), aperture_mm=float(knobs["INSPECTOR_VIEW_APERTURE_MM"]), fit_margin=float(knobs["INSPECTOR_VIEW_FIT_MARGIN"]), close_focal_mm=float(knobs["INSPECTOR_CLOSE_FOCAL_MM"]), close_distance_m=float(knobs["INSPECTOR_CLOSE_DISTANCE_M"]), orbit_views=int(knobs["INSPECTOR_ORBIT_VIEWS"]), orbit_elevation_deg=float(knobs["INSPECTOR_ORBIT_ELEVATION_DEG"]))
        if args.view_names:
            wanted = set(args.view_names.split(","))
            views = [v for v in views if v["name"] in wanted]
            if len(views) != len(wanted):
                raise SystemExit(f"unknown view names in --view-names: {sorted(wanted - {v['name'] for v in views})}")
        if args.view_limit:
            views = views[: args.view_limit]
        # the exposure ladder calibrates on the whole-vehicle view that faces the sun most directly; a shadowed calibration view has no admissible exposure
        toward_sun = np.asarray([float(v) for v in direction])
        whole = [v for v in views if v.get("tag") == "whole"] or views
        calibration = max(whole, key=lambda v: float(np.dot((np.asarray(v["position"]) - np.asarray(v["look_at"])) / np.linalg.norm(np.asarray(v["position"]) - np.asarray(v["look_at"])), toward_sun)))["name"]
        ic.write_json(out_dir / "prepared.json", {"schema": "inspector-capture-prepared-v1", "label": args.label, "set": set_name, "stage": record, "views": views, "calibration_view": calibration, "knobs": {k: v for k, v in knobs.items() if k.startswith("INSPECTOR_")}, "run_mode": K.run_mode, "require_semantic_classes": args.require_semantic_classes, "annotators": args.annotators})
        print(f"[INSPECTOR prepared] label={args.label} set={set_name} views={len(views)} calibration_view={calibration} stage={record['stage']} out_dir={out_dir}", flush=True)
    return 0


def render(args: argparse.Namespace) -> int:
    """Run the capture step inside the allocation for each prepared set; the verdict step is separate and mandatory."""
    root = _attempt_root()
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("render runs inside a Slurm allocation; the capture step is an srun --overlap job step")
    K = ic.registry(args.run_mode)
    failures = 0
    for set_name in args.sets:
        out_dir = _out_dir(root, args.label, set_name)
        prepared = json.loads((out_dir / "prepared.json").read_text(encoding="utf-8"))
        views = prepared["views"]
        result = ic.capture_set(name=f"inspector_{args.label}_{set_name}", stage_path=Path(prepared["stage"]["stage"]), views=views, out_dir=out_dir, log_path=root / "logs" / f"capture_{args.label}_{set_name}_{os.environ['SLURM_JOB_ID']}.log", K=K, require_semantic_classes=int(prepared["require_semantic_classes"]), annotators=str(prepared["annotators"]), calibration_view=str(prepared.get("calibration_view", views[0]["name"])))
        print(f"[INSPECTOR render] label={args.label} set={set_name} status={result.status} reason={result.reason!r} elapsed_s={result.elapsed_s:.1f} log={result.log_path}", flush=True)
        if not result.ok:
            failures += 1
    return 1 if failures else 0


def verify(args: argparse.Namespace) -> int:
    """Judge each set: report status, every view, colour on the depth foreground; a miss exits non-zero so the scheduler outcome follows the result."""
    root = _attempt_root()
    K = ic.registry(args.run_mode)
    floor = float(K.values()["INSPECTOR_MIN_FOREGROUND_NONZERO"])
    min_lit = int(K.values()["INSPECTOR_MIN_LIT_PIXELS"])
    min_view = float(K.values()["INSPECTOR_MIN_VIEW_NONZERO"])
    failed = 0
    for set_name in args.sets:
        out_dir = _out_dir(root, args.label, set_name)
        prepared_path = out_dir / "prepared.json"
        expected = len(json.loads(prepared_path.read_text(encoding="utf-8"))["views"]) if prepared_path.is_file() else 0
        payload = ic.verdict(out_dir, min_foreground_nonzero=floor, expected_views=expected, min_lit_pixels=min_lit, min_view_nonzero=min_view)
        if payload["status"] != "PASSED":
            failed += 1
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-mode", choices=("full", "test"), default=None, help="overrides DT_RUN_MODE for the knob registry")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="compose the lit stage and declared views on the host")
    p.add_argument("--asset", type=Path, required=True, help="standalone inspector stage (metres, Z up) with the vehicle under --vehicle-path")
    p.add_argument("--vehicle-path", default="/World/VeritasH")
    p.add_argument("--label", required=True, help="render set label under outputs/renders/")
    p.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    p.add_argument("--require-semantic-classes", type=int, default=0, help="minimum distinct semantic classes per view; 0 for an unlabelled baseline")
    p.add_argument("--annotators", default="rgb,distance_to_camera,normals")
    p.add_argument("--view-limit", type=int, default=0, help="bounded diagnostic: keep only the first N declared views")
    p.add_argument("--view-names", default="", help="bounded diagnostic: comma-separated declared view names to keep")
    p.add_argument("--overwrite-prepare", action="store_true")
    p.set_defaults(func=prepare)
    r = sub.add_parser("render", help="run the capture step inside the allocation")
    r.add_argument("--label", required=True)
    r.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    r.set_defaults(func=render)
    v = sub.add_parser("verify", help="judge the finished sets and fail on any invalid colour buffer")
    v.add_argument("--label", required=True)
    v.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    v.set_defaults(func=verify)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
