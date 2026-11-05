#!/usr/bin/env python3
"""Render a whole-view presentation gallery: six canonical angles per rebuilt telescope and wide pair views per side-by-side stage, under a declared dome fill."""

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

from pxr import Usd, UsdGeom  # noqa: E402  world bounds

from dtlib import assetpaths, config, renders, renderstage  # noqa: E402  pinned paths, knob resolution, capture path
from dtlib.render_category import GALLERY_FILL_PRIM  # noqa: E402  the prim the capture program authors the fill at

# every ceiling is an environment knob with a documented default
WIDTH = int(os.environ.get("DT_GALLERY_WIDTH", "1920"))
HEIGHT = int(os.environ.get("DT_GALLERY_HEIGHT", "1080"))
SPP = int(os.environ.get("DT_GALLERY_SPP", "1024"))
FOCAL_MM = float(os.environ.get("DT_GALLERY_FOCAL_MM", "24.0"))
APERTURE_MM = float(os.environ.get("DT_GALLERY_APERTURE_MM", "36.0"))
MARGIN = float(os.environ.get("DT_GALLERY_FIT_MARGIN", "1.15"))
STEP_TIMEOUT_S = float(os.environ.get("DT_GALLERY_STEP_TIMEOUT_S", "7200"))
KINDS = ("axes", "pair")

# canonical axis views: name, camera direction from centre, up vector (stage up is Z)
AXIS_VIEWS = [
    ("front", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    ("back", (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    ("starboard", (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("port", (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("top", (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    ("bottom", (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
]


def load_spec(path: Path) -> dict:
    """Read a gallery spec and refuse a subject whose stage is not a pinned, existing shared-asset version."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("schema") != "dt-twin-render-gallery-spec-v1":
        raise SystemExit(f"{path}: schema {spec.get('schema')!r} is not dt-twin-render-gallery-spec-v1")
    if not isinstance(spec.get("fill_intensity"), int | float):
        raise SystemExit(f"{path}: fill_intensity must be a number, the dome fill the gallery declares")
    if not spec.get("subjects"):
        raise SystemExit(f"{path}: no subjects")
    for name, subject in spec["subjects"].items():
        stage = Path(subject["stage"])
        if subject.get("kind") not in KINDS:
            raise SystemExit(f"{path}: subject {name} kind {subject.get('kind')!r} is not one of {KINDS}")
        if "/versions/" not in stage.as_posix() or assetpaths.resolve(stage) != stage:
            raise SystemExit(f"{path}: subject {name} stage {stage} is not a pinned versions/<version>/ path")
        if not stage.is_file():
            raise SystemExit(f"{path}: subject {name} stage {stage} does not exist")
    return spec


def world_bounds(stage_path: Path) -> tuple[list[float], list[float]]:
    """Aligned world bounds of the stage's renderable content, as centre and extent."""
    stage = Usd.Stage.Open(str(stage_path))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    box = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    if box.IsEmpty():
        raise SystemExit(f"{stage_path} has no renderable bounds")
    lo, hi = box.GetMin(), box.GetMax()
    return [(lo[i] + hi[i]) / 2 for i in range(3)], [hi[i] - lo[i] for i in range(3)]


def fit_distance(width_m: float, height_m: float, depth_m: float) -> float:
    """Camera distance from the model centre that fits the perpendicular extent with margin."""
    tan_h = (APERTURE_MM / 2) / FOCAL_MM
    tan_v = tan_h * (HEIGHT / WIDTH)
    need = max((width_m / 2) / tan_h, (height_m / 2) / tan_v)
    return need * MARGIN + depth_m / 2


def axis_views(centre: list[float], extent: list[float]) -> list[dict]:
    """Six whole-fit canonical views around the model."""
    views = []
    for name, direction, up in AXIS_VIEWS:
        # perpendicular image plane extents for this axis, honouring the up vector
        axis = max(range(3), key=lambda i: abs(direction[i]))
        others = [i for i in range(3) if i != axis]
        up_axis = max(range(3), key=lambda i: abs(up[i]))
        h_axis = [i for i in others if i != up_axis][0] if up_axis in others else others[0]
        v_axis = up_axis if up_axis in others else others[1]
        d = fit_distance(extent[h_axis], extent[v_axis], extent[axis])
        position = [centre[i] + direction[i] * d for i in range(3)]
        views.append({"name": name, "position": position, "look_at": list(centre), "up": list(up), "focal_length_mm": FOCAL_MM, "horizontal_aperture_mm": APERTURE_MM})
    return views


def pair_views(centre: list[float], extent: list[float]) -> list[dict]:
    """A straight and a gently elevated wide view of the pair, both whole-fit; the pair separates along Y."""
    d = fit_distance(extent[1], extent[2], extent[0])
    straight = {"name": "pair_wide", "position": [centre[0] + d, centre[1], centre[2] + d * 0.05], "look_at": list(centre), "up": [0.0, 0.0, 1.0], "focal_length_mm": FOCAL_MM, "horizontal_aperture_mm": APERTURE_MM}
    d_hero = fit_distance(max(extent[1], extent[0]) * 1.1, extent[2], extent[0])
    hero = {"name": "pair_hero", "position": [centre[0] + d_hero * 0.85, centre[1] - d_hero * 0.35, centre[2] + d_hero * 0.35], "look_at": list(centre), "up": [0.0, 0.0, 1.0], "focal_length_mm": FOCAL_MM, "horizontal_aperture_mm": APERTURE_MM}
    return [straight, hero]


def knobs_for(target: str) -> tuple[dict, str]:
    """Resolve exposure and Kit knobs from the same layered config the pipeline uses, with the frozen config hash."""
    layers = [PACKAGE / "config" / "common" / "pipeline.yaml", PACKAGE / "config" / "targets" / target / "target.yaml", PACKAGE / "config" / "experiments" / "validation_renders_v1.yaml"]
    K = config.Registry("twin_render_gallery", layers)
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
    parser.add_argument("spec", type=Path, help="gallery spec: the declared fill intensity and the subjects, each a pinned published stage with its kind and target")
    parser.add_argument("--out-dir", type=Path, required=True, help="the allocated attempt's outputs directory")
    args = parser.parse_args()
    spec = load_spec(args.spec)
    # the knob, read here, overrides the fill the spec declares; the sidecar records which one applied
    fill_env = os.environ.get("DT_GALLERY_FILL_INTENSITY")
    fill_intensity = float(fill_env) if fill_env is not None else float(spec["fill_intensity"])
    fill_source = "DT_GALLERY_FILL_INTENSITY" if fill_env is not None else f"spec {args.spec.name}"
    started = time.perf_counter()
    print(f"[GALLERY] spec={args.spec} subjects={list(spec['subjects'])} px={WIDTH}x{HEIGHT} spp={SPP} focal_mm={FOCAL_MM} aperture_mm={APERTURE_MM} fill_intensity={fill_intensity} from={fill_source} out={args.out_dir} job={os.environ.get('SLURM_JOB_ID', 'absent')}", flush=True)
    failures = 0
    for subject, entry in spec["subjects"].items():
        stage_path = Path(entry["stage"])
        centre, extent = world_bounds(stage_path)
        views = axis_views(centre, extent) if entry["kind"] == "axes" else pair_views(centre, extent)
        out_dir = args.out_dir / subject
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[GALLERY start] subject={subject} stage={stage_path.name} views={len(views)} extent_m={[round(e, 2) for e in extent]} px={WIDTH}x{HEIGHT} spp={SPP}", flush=True)
        values, config_hash = knobs_for(entry["target"])
        result = renderstage.capture(
            name=f"gallery_{subject}",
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
            render_category="presentation",
            gallery_fill_intensity=fill_intensity,
            calibration_view=None if entry["kind"] == "axes" else views[0]["name"],
            exposure_scope="view" if entry["kind"] == "axes" else "set",
            annotators="rgb,distance_to_camera",
            require_semantic_classes=0,
            max_unlabelled_fraction=1.0,
            timeout_s=STEP_TIMEOUT_S,
        )
        print(f"[GALLERY capture] subject={subject} status={result.status} elapsed_s={result.elapsed_s:.1f} reason={result.reason}", flush=True)
        if result.status == "FAILED":
            failures += 1
            continue
        pngs = renders.write_pngs(out_dir, overwrite=True)
        sidecar = {
            "schema": "twin-render-gallery-v2",
            "subject": subject,
            "stage": str(stage_path),
            "target": entry["target"],
            "gallery_fill_prim": GALLERY_FILL_PRIM,
            "gallery_fill_intensity": fill_intensity,
            "gallery_fill_source": fill_source,
            "views": views,
            "bounds_centre_m": centre,
            "extent_m": extent,
            "width": WIDTH,
            "height": HEIGHT,
            "total_spp": SPP,
            "focal_length_mm": FOCAL_MM,
            "horizontal_aperture_mm": APERTURE_MM,
            "fit_margin": MARGIN,
            "exposure_mode": "ladder",
            "exposure_scope": "view" if entry["kind"] == "axes" else "set",
            "config_hash": config_hash,
            "cache_key": result.cache_key[:16],
            "slurm_job": os.environ.get("SLURM_JOB_ID", "absent"),
            "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pngs": [p.relative_to(out_dir).as_posix() for p in pngs],
        }
        (out_dir / "render_sidecar.json").write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")
        print(f"[GALLERY done] subject={subject} pngs={len(pngs)} out={out_dir}", flush=True)
    print(f"[GALLERY finish] subjects={len(spec['subjects'])} failures={failures} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
