#!/usr/bin/env python
"""Convert the raw source geometry (GLB) to USD inside the pinned container via omni.kit.asset_converter and report exactly what came out."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CONVERTER_EXTENSION = "omni.kit.asset_converter"
SCHEMA = "raw_import_report_v1"


def sha256_file(path: Path) -> str:
    """Hash one file so the report pins the exact bytes converted."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_stage(path: Path) -> dict[str, Any]:
    """Open the converted stage and measure its declared conventions and geometry inventory."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"converted stage did not open: {path}")
    meshes = 0
    points = 0
    faces = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            meshes += 1
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            points += len(pts) if pts else 0
            faces += len(counts) if counts else 0
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=False)
    box = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    default_prim = stage.GetDefaultPrim()
    return {
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "default_prim": str(default_prim.GetPath()) if default_prim else "",
        "meshes": meshes,
        "points": points,
        "faces": faces,
        "bound_min": [float(v) for v in box.GetMin()],
        "bound_max": [float(v) for v in box.GetMax()],
    }


def convert(source: Path, out_usd: Path, context_fields: dict[str, Any]) -> dict[str, Any]:
    """Run one converter task and fail loudly with the converter's own status and message when it does not finish."""
    import omni.kit.asset_converter as asset_converter

    context = asset_converter.AssetConverterContext()
    for name, value in context_fields.items():
        if not hasattr(context, name):
            raise AttributeError(f"AssetConverterContext has no field {name!r}; the pinned converter exposes {sorted(context.to_dict())}")
        setattr(context, name, value)
    print(f"[IMPORT convert] source={source} out={out_usd} context={json.dumps(context.to_dict(), sort_keys=True)}", flush=True)

    last = {"logged": 0.0}

    def on_progress(current: int, total: int) -> None:
        now = time.perf_counter()
        if now - last["logged"] >= 5.0 or current >= total:
            last["logged"] = now
            print(f"[IMPORT progress] {current}/{total}", flush=True)

    started = time.perf_counter()
    task = asset_converter.get_instance().create_converter_task(str(source), str(out_usd), on_progress, context)
    success = asyncio.get_event_loop().run_until_complete(task.wait_until_finished())
    elapsed = time.perf_counter() - started
    if not success:
        raise RuntimeError(f"asset converter failed after {elapsed:,.1f}s: status={task.get_status()} message={task.get_error_message()}")
    print(f"[IMPORT convert] status=finished elapsed_s={elapsed:,.1f}", flush=True)
    return {"elapsed_s": round(elapsed, 3), "context": context.to_dict()}


def main(argv: list[str] | None = None) -> int:
    """Start Kit with the converter extension, convert the source, inspect the output, and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="raw source geometry file (GLB)")
    parser.add_argument("--out-usd", type=Path, required=True, help="output USD path the converter writes")
    parser.add_argument("--report", type=Path, required=True, help="report json path")
    parser.add_argument("--ignore-animations", action=argparse.BooleanOptionalAction, default=True, help="skip animation import for the static telescope")
    parser.add_argument("--ignore-camera", action=argparse.BooleanOptionalAction, default=True, help="skip source cameras; the canonical rig is authored separately")
    parser.add_argument("--ignore-light", action=argparse.BooleanOptionalAction, default=False, help="skip source lights")
    parser.add_argument("--use-meter-as-world-unit", action=argparse.BooleanOptionalAction, default=False, help="declare meters on the output stage instead of the converter default")
    parser.add_argument("--create-world-root", action=argparse.BooleanOptionalAction, default=True, help="create /World as the output default prim")
    parser.add_argument("--embed-textures", action=argparse.BooleanOptionalAction, default=False, help="embed textures instead of writing them beside the USD")
    parser.add_argument("--merge-all-meshes", action=argparse.BooleanOptionalAction, default=False, help="collapse the mesh inventory to one mesh")
    parser.add_argument("--keep-all-materials", action=argparse.BooleanOptionalAction, default=True, help="keep materials even when unreferenced")
    args = parser.parse_args(argv)

    source = args.source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"raw source absent: {source}")
    source_sha = sha256_file(source)
    print(f"[IMPORT start] source={source} bytes={source.stat().st_size:,} sha256={source_sha[:16]} retrieved_at={datetime.now(UTC).isoformat()}", flush=True)

    from programs import kit_app

    contract = kit_app.load_contract()
    app, startup = kit_app.start(contract, "import_raw", require_extra=(CONVERTER_EXTENSION,))
    status = "FAILED"
    failure = ""
    payload: dict[str, Any] = {}
    try:
        args.out_usd.parent.mkdir(parents=True, exist_ok=True)
        before = {p: p.stat().st_mtime for p in args.out_usd.parent.rglob("*") if p.is_file()}
        outcome = convert(source, args.out_usd, {
            "ignore_animations": args.ignore_animations,
            "ignore_camera": args.ignore_camera,
            "ignore_light": args.ignore_light,
            "use_meter_as_world_unit": args.use_meter_as_world_unit,
            "create_world_as_default_root_prim": args.create_world_root,
            "embed_textures": args.embed_textures,
            "merge_all_meshes": args.merge_all_meshes,
            "keep_all_materials": args.keep_all_materials,
        })
        if not args.out_usd.is_file():
            raise RuntimeError(f"converter reported success but wrote no file at {args.out_usd}")
        measured = inspect_stage(args.out_usd)
        if measured["meshes"] and (measured["faces"] == 0 or measured["points"] == 0):
            raise RuntimeError(f"converter wrote {measured['meshes']} meshes with faces={measured['faces']} points={measured['points']}; the source geometry did not decode (compressed glTF extensions such as KHR_draco_mesh_compression must be decoded before conversion)")
        produced = sorted(p for p in args.out_usd.parent.rglob("*") if p.is_file() and p != args.report and (p not in before or p.stat().st_mtime > before[p]))
        payload = {
            "converter": outcome,
            "stage": measured,
            "out_usd": str(args.out_usd),
            "out_usd_sha256": sha256_file(args.out_usd),
            "produced_files": [{"path": str(p.relative_to(args.out_usd.parent)), "bytes": p.stat().st_size} for p in produced],
        }
        status = "MEASURED"
        print(f"[IMPORT done] meshes={measured['meshes']:,} faces={measured['faces']:,} points={measured['points']:,} up_axis={measured['up_axis']} meters_per_unit={measured['meters_per_unit']} files={len(produced)}", flush=True)
    except Exception as exc:  # noqa: BLE001 - the report carries the failure; the exit code follows it
        failure = f"{type(exc).__name__}: {exc}"
        print(f"[IMPORT failed] {failure}", flush=True)
    report = {
        "schema": SCHEMA,
        "status": status,
        "failure": failure,
        "source": str(source),
        "source_sha256": source_sha,
        "source_bytes": source.stat().st_size,
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "extension": CONVERTER_EXTENSION,
        "startup": startup,
        **payload,
    }
    tmp = args.report.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.report)
    print(f"[IMPORT report] status={status} path={args.report}", flush=True)
    kit_app.shutdown(app)
    return 0 if status == "MEASURED" else 1


if __name__ == "__main__":
    sys.exit(main())
