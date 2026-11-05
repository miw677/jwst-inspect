"""Render the dependency-case layers of one telescope_package_handoff_v1 run through the inspector capture contract and record what the renderer made of each module path form."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402

from dtlib import renderstage  # noqa: E402
from observatory import inspector_capture as ic  # noqa: E402

VEHICLE = os.environ.get("DEP_RENDER_VEHICLE", "/World/VeritasH")
VIEWS = os.environ.get("DEP_RENDER_VIEWS", "front,oblique_front_right").split(",")
# the published inspector mission set's calibrated exposure, held fixed so every case renders under the same camera (validation_renders/candidate/mission/capture_report.json exposure.base)
EXPOSURE_S = float(os.environ.get("DEP_RENDER_EXPOSURE_S", "0.000244140625"))
DIFF_LEVEL = int(os.environ.get("DEP_RENDER_DIFF_LEVEL", "8"))
REFERENCE, MISSING = os.environ.get("DEP_RENDER_REFERENCE", "bare_name"), os.environ.get("DEP_RENDER_MISSING", "absolute_private")
CASES = dict(item.split("=", 1) for item in os.environ.get("DEP_RENDER_CASES", "bare_name=bare_name,bare_name_repeat=bare_name,absolute_private=absolute_private,directory=directory,file_uri=file_uri,omniverse_uri=omniverse_uri").split(","))
# one concurrent launch per case by default, as the render plan sizes it (plan_render_r2.json of attempt 00c0c1)
WORKERS = int(os.environ.get("DEP_RENDER_WORKERS", str(len(CASES))))
MDL_LINE = re.compile(r"mdl|neuraylib", re.IGNORECASE)
PROBLEM = re.compile(r"error|fail|could not|cannot|unable|not found|invalid", re.IGNORECASE)


def lit_layer(case_layer: Path, path: Path, sun: dict, direction: Gf.Vec3d) -> tuple[Path, str, str]:
    """Write a layer that sublayers one case layer unflattened, so its asset paths reach the renderer as authored, and adds the published sun."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    source = Sdf.Layer.FindOrOpen(str(case_layer))
    overridden: list[Sdf.Path] = []
    source.Traverse(Sdf.Path.absoluteRootPath, lambda spec: overridden.append(spec) if spec.IsPropertyPath() and spec.name == "info:mdl:sourceAsset" else None)
    if len(overridden) != 1:
        raise RuntimeError(f"case layer {case_layer} overrides {len(overridden)} source assets, expected one")
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths.append(str(case_layer))
    layer.defaultPrim = source.defaultPrim
    for key in ("metersPerUnit", "upAxis"):
        layer.pseudoRoot.SetInfo(key, source.pseudoRoot.GetInfo(key))
    stage = Usd.Stage.Open(layer)
    stage.SetEditTarget(layer)
    light = UsdLux.DistantLight.Define(stage, ic.SUN_PATH)
    light.CreateAngleAttr().Set(float(sun["angle_deg"]))
    light.CreateColorAttr().Set(Gf.Vec3f(*sun["color"]))
    light.CreateIntensityAttr().Set(float(sun["intensity_lux"]))
    light.CreateNormalizeAttr().Set(True)
    light.CreateEnableColorTemperatureAttr().Set(False)
    travel = Gf.Vec3d(-direction[0], -direction[1], -direction[2])
    UsdGeom.Xformable(light.GetPrim()).AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0.0, 0.0, -1.0), travel).GetQuat()))
    layer.Save()
    return path, str(overridden[0].GetPrimPath()), stage.GetAttributeAtPath(overridden[0]).Get().path


def mdl_problems(log: Path) -> list[str]:
    """The Kit log lines about MDL modules that report a problem."""
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    return [line.strip() for line in lines if MDL_LINE.search(line) and PROBLEM.search(line)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="a telescope_package_handoff_v1 run directory holding dependency_cases/")
    parser.add_argument("--out", type=Path, required=True, help="directory for the lit layers, captures, logs and dependency_render.json")
    args = parser.parse_args(argv)
    case_root = args.run / "dependency_cases"
    K = ic.registry()
    knobs = K.values()
    sun = ic.sun_from_published_layer(Path(knobs["INSPECTOR_SUN_SOURCE_LAYER"]), str(knobs["INSPECTOR_SUN_SOURCE_VARIANT"]))
    direction = ic.direction_from_angles(float(knobs["INSPECTOR_SUN_AZIMUTH_DEG"]), float(knobs["INSPECTOR_SUN_ELEVATION_DEG"]))
    width, height, spp = int(knobs["INSPECTOR_CAPTURE_WIDTH"]), int(knobs["INSPECTOR_CAPTURE_HEIGHT"]), int(knobs["INSPECTOR_CAPTURE_TOTAL_SPP"])
    print(f"[DEP RENDER start] run={args.run} cases={CASES} views={VIEWS} exposure_s={EXPOSURE_S} workers={WORKERS} px={width}x{height} spp={spp} sun={sun['source_variant']}", flush=True)
    layers = {}
    for case, source_case in CASES.items():
        path, shader, composed = lit_layer(case_root / source_case / "stage.usda", args.out / case / "lit_stage.usda", sun, direction)
        layers[case] = {"layer": path, "shader": shader, "source_asset": composed}
        print(f"[DEP RENDER layer] case={case} source={source_case} layer={path} shader={shader} composed_source_asset={composed}", flush=True)
    bounds = ic.vehicle_bounds(Usd.Stage.Open(str(layers[REFERENCE]["layer"])), VEHICLE)
    views = [v for v in ic.declared_views(bounds, width=width, height=height, focal_mm=float(knobs["INSPECTOR_VIEW_FOCAL_MM"]), aperture_mm=float(knobs["INSPECTOR_VIEW_APERTURE_MM"]), fit_margin=float(knobs["INSPECTOR_VIEW_FIT_MARGIN"]), close_focal_mm=float(knobs["INSPECTOR_CLOSE_FOCAL_MM"]), close_distance_m=float(knobs["INSPECTOR_CLOSE_DISTANCE_M"]), orbit_views=0, orbit_elevation_deg=float(knobs["INSPECTOR_ORBIT_ELEVATION_DEG"])) if v["name"] in VIEWS]
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    requests = {
        case: {"name": f"dependency_{case}", "stage_path": info["layer"], "views": views, "out_dir": args.out / case / "capture", "log_path": args.out / "logs" / f"{case}.log",
               "width": width, "height": height, "total_spp": spp, "knobs": knobs, "exposure_mode": "fixed", "exposure_time_s": EXPOSURE_S, "annotators": "rgb,distance_to_camera",
               "require_semantic_classes": 0, "max_unlabelled_fraction": 1.0, "timeout_s": float(knobs["INSPECTOR_CAPTURE_TIMEOUT_S"]), "cache": None}
        for case, info in layers.items()
    }
    results = renderstage.capture_many(requests, workers=WORKERS)
    failed = {case: r.reason for case, r in results.items() if not r.ok}
    if failed:
        raise SystemExit(f"[DEP RENDER FAILED] {failed}")

    def rgb(case: str, view: str) -> np.ndarray:
        return np.load(args.out / case / "capture" / f"{view}__rgb.npy")[..., :3].astype(np.int16)

    rows = []
    for case, info in layers.items():
        problems = mdl_problems(args.out / "logs" / f"{case}.log")
        row = {"case": case, "source_case": CASES[case], "shader": info["shader"], "source_asset": info["source_asset"], "mdl_problem_lines": len(problems),
               "module_not_found": any("could not find module" in line for line in problems), "render_elapsed_s": round(results[case].elapsed_s, 1)}
        for view in VIEWS:
            mine = rgb(case, view)
            for ref in (REFERENCE, MISSING):
                diff = np.abs(mine - rgb(ref, view))
                row[f"{view}_mean_abs_vs_{ref}"] = round(float(diff.mean()), 4)
                row[f"{view}_frac_over_{DIFF_LEVEL}_vs_{ref}"] = round(float((diff.max(axis=-1) > DIFF_LEVEL).mean()), 6)
        rows.append(row)
        print(f"[DEP RENDER case] {json.dumps(row)}", flush=True)
    report = {"run": str(args.run), "cases": CASES, "reference": REFERENCE, "missing": MISSING, "views": VIEWS, "exposure_time_s": EXPOSURE_S, "diff_level": DIFF_LEVEL, "workers": WORKERS,
              "elapsed_s": round(time.perf_counter() - started, 1), "sun": sun, "capture_reports": {case: str(r.report_path) for case, r in results.items()}, "rows": rows,
              "mdl_problem_lines": {case: mdl_problems(args.out / "logs" / f"{case}.log")[:40] for case in layers}}
    out = args.out / "dependency_render.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[DEP RENDER done] out={out} elapsed_s={report['elapsed_s']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
