#!/usr/bin/env python3
"""Render published side-by-side stages to final-quality PNGs with sidecars, from a three-quarter and a face-on framing of each stage's bounds."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

from pxr import Usd, UsdGeom  # noqa: E402  stage bounds for the framing views

from dtlib import assetpaths, config, renders, renderstage  # noqa: E402  pinned paths, knob resolution, capture path

# every ceiling is an environment knob with a documented default
WIDTH = int(os.environ.get("DT_SBS_WIDTH", "1920"))
HEIGHT = int(os.environ.get("DT_SBS_HEIGHT", "1080"))
SPP = int(os.environ.get("DT_SBS_SPP", "1024"))
STEP_TIMEOUT_S = float(os.environ.get("DT_SBS_STEP_TIMEOUT_S", "7200"))
REACH_FACTOR = float(os.environ.get("DT_SBS_REACH_FACTOR", "1.1"))


def load_spec(path: Path) -> dict:
    """Read a side-by-side spec and refuse a stage that is not a pinned, existing shared-asset version."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("schema") != "dt-side-by-side-render-spec-v1":
        raise SystemExit(f"{path}: schema {spec.get('schema')!r} is not dt-side-by-side-render-spec-v1")
    if not spec.get("stages"):
        raise SystemExit(f"{path}: no stages")
    for target, stage in spec["stages"].items():
        stage = Path(stage)
        if "/versions/" not in stage.as_posix() or assetpaths.resolve(stage) != stage:
            raise SystemExit(f"{path}: {target} stage {stage} is not a pinned versions/<version>/ path")
        if not stage.is_file():
            raise SystemExit(f"{path}: {target} stage {stage} does not exist")
    return spec


def stage_views(stage_path: Path) -> tuple[list[dict], dict]:
    """Compute a three-quarter and a face-on framing view from the stage's world bounds."""
    stage = Usd.Stage.Open(str(stage_path))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    if box.IsEmpty():
        raise SystemExit(f"{stage_path} has no renderable bounds")
    lo, hi = box.GetMin(), box.GetMax()
    centre = [(lo[i] + hi[i]) / 2 for i in range(3)]
    diagonal = sum((hi[i] - lo[i]) ** 2 for i in range(3)) ** 0.5
    reach = diagonal * REACH_FACTOR
    views = [
        {"name": "three_quarter", "position": [centre[0] + reach * 0.7, centre[1] - reach * 0.7, centre[2] + reach * 0.5], "look_at": centre},
        {"name": "face_on", "position": [centre[0] + reach, centre[1], centre[2] + reach * 0.15], "look_at": centre},
    ]
    meta = {"bounds_min": list(lo), "bounds_max": list(hi), "diagonal_m": diagonal, "reach_m": reach}
    return views, meta


def knobs_for(target: str) -> tuple[dict, str]:
    """Resolve the exposure and Kit knobs from the same layered config the pipeline uses, with the frozen config hash."""
    layers = [PACKAGE / "config" / "common" / "pipeline.yaml", PACKAGE / "config" / "targets" / target / "target.yaml", PACKAGE / "config" / "experiments" / "validation_renders_v1.yaml"]
    K = config.Registry("side_by_side_render", layers)
    K("EXPOSURE_TONEMAP_OP", 1, int)
    K("EXPOSURE_FILM_ISO", 100.0, float, units="ISO")
    K("EXPOSURE_F_NUMBER", 5.0, float)
    K("EXPOSURE_RESPONSIVITY", 1.0, float)
    K("EXPOSURE_SRGB_TO_GAMMA", True, config.as_bool)
    K("EXPOSURE_LADDER", "2.0,2e-9,1")
    K("EXPOSURE_LADDER_SPP", 32, int, units="samples")
    K("EXPOSURE_BAND_LOW", 0.05, float, units="fraction")
    K("EXPOSURE_BAND_HIGH", 0.90, float, units="fraction")
    K("EXPOSURE_TARGET_MEDIAN", 0.2121, float, units="fraction")
    K("EXPOSURE_CLIPPED_MAX", 0.25, float, units="fraction")
    K("EXPOSURE_SUBJECT_MIN_FRACTION", 0.02, float, units="fraction")
    K("EXPOSURE_DEPTH_BACKGROUND_FACTOR", 3.0, float)
    K("EXPOSURE_PROBE_STOPS", 2.0, float, units="stops")
    K("EXPOSURE_SETTLE_STEPS", 1, int, units="steps")
    K("RENDER_DENOISER", True, config.as_bool)
    K("KIT_EXPERIENCE", "/isaac-sim/apps/isaacsim.exp.base.kit")
    K("KIT_WARMUP_STEPS", 2, int, units="steps")
    K.freeze()
    return K.values(), K.config_hash


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="side-by-side spec: target name to pinned published stage")
    parser.add_argument("--out-dir", type=Path, required=True, help="the allocated attempt's outputs directory")
    args = parser.parse_args()
    spec = load_spec(args.spec)
    started = time.perf_counter()
    print(f"[SBS] spec={args.spec} targets={list(spec['stages'])} px={WIDTH}x{HEIGHT} spp={SPP} reach_factor={REACH_FACTOR} out={args.out_dir} job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)
    failures = 0
    for target, stage in spec["stages"].items():
        stage_path = Path(stage)
        print(f"[SBS start] target={target} stage={stage_path} px={WIDTH}x{HEIGHT} spp={SPP}", flush=True)
        views, bounds = stage_views(stage_path)
        out_dir = args.out_dir / target
        out_dir.mkdir(parents=True, exist_ok=True)
        values, config_hash = knobs_for(target)
        result = renderstage.capture(
            name=f"side_by_side_{target}",
            stage_path=stage_path,
            views=views,
            out_dir=out_dir,
            log_path=out_dir / "capture.log",
            width=WIDTH,
            height=HEIGHT,
            total_spp=SPP,
            knobs=values,
            exposure_mode="ladder",
            exposure_time_s=float(str(values["EXPOSURE_LADDER"]).split(",")[0]),
            calibration_view="three_quarter",
            annotators="rgb,distance_to_camera",
            require_semantic_classes=0,
            max_unlabelled_fraction=1.0,
            timeout_s=STEP_TIMEOUT_S,
        )
        print(f"[SBS capture] target={target} status={result.status} elapsed_s={result.elapsed_s:.1f} reason={result.reason}", flush=True)
        if result.status == "FAILED":
            failures += 1
            continue
        pngs = renders.write_pngs(out_dir, overwrite=True)
        sidecar = {
            "schema": "side-by-side-render-v2",
            "stage": str(stage_path),
            "target": target,
            "views": views,
            "bounds": bounds,
            "width": WIDTH,
            "height": HEIGHT,
            "total_spp": SPP,
            "exposure_mode": "ladder",
            "exposure_scope": "set",
            "config_hash": config_hash,
            "cache_key": result.cache_key[:16],
            "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"),
            "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pngs": [p.relative_to(out_dir).as_posix() for p in pngs],
        }
        (out_dir / "render_sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")
        print(f"[SBS done] target={target} pngs={len(pngs)} out={out_dir}", flush=True)
    print(f"[SBS finish] targets={len(spec['stages'])} failures={failures} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
