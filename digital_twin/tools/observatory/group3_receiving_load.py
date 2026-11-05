"""Group 3 receiving load of the published inspector package: reference the relocatable stage under an Isaac Lab style environment mount inside the consumer's own container and record what composes.

Runs with the consumer interpreter (the Isaac Sim container's python) inside a headless Kit application, since that is where Group 3 opens assets and where the container's USD lives; the receipt proves the package opens there, not where it was built.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

RECEIPT_SCHEMA = "inspector-microsat-v2-receiving-load-v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="published inspector package directory (manifest.json inside)")
    parser.add_argument("receipt", type=Path, help="receipt path to write")
    parser.add_argument("--mount", default=os.environ.get("OBS_GROUP3_MOUNT_PRIM", "/World/envs/env_0/Inspector"), help="consumer mount prim path")
    args = parser.parse_args()
    started = time.perf_counter()
    package = args.package.resolve()
    manifest = json.loads((package / "manifest.json").read_text())
    stage_path = package / manifest["stage"]
    # the consumer context: a headless Kit application, which is what makes the container's USD importable
    app = None
    try:
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True, "multi_gpu": False, "max_gpu_count": 1})
        print(f"[RECEIVE kit] headless Isaac Sim application started in {time.perf_counter() - started:.1f} s", flush=True)
    except ModuleNotFoundError:
        print("[RECEIVE kit] no Isaac Sim application in this interpreter; using its bare USD", flush=True)
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdUtils

    print(f"[RECEIVE start] package={package} stage={stage_path.name} interpreter={sys.executable} usd={Usd.GetVersion()} mount={args.mount}", flush=True)
    # the consumer stage: metres, Z up, one environment mount that references the package stage the way an Isaac Lab scene would
    consumer = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(consumer, 1.0)
    UsdGeom.SetStageUpAxis(consumer, UsdGeom.Tokens.z)
    mount = UsdGeom.Xform.Define(consumer, args.mount)
    mount.GetPrim().GetReferences().AddReference(str(stage_path))
    composition_errors = [str(e) for e in consumer.GetCompositionErrors()] if hasattr(consumer, "GetCompositionErrors") else []
    prims = list(Usd.PrimRange(mount.GetPrim()))
    meshes = [p for p in prims if p.IsA(UsdGeom.Mesh)]
    materials = [p for p in prims if p.IsA(UsdShade.Material)]
    lights = [p for p in prims if p.IsA(UsdLux.BoundableLightBase) or p.IsA(UsdLux.DiskLight)]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
    box = cache.ComputeWorldBound(mount.GetPrim()).ComputeAlignedRange()
    bounds = [[float(v) for v in box.GetMin()], [float(v) for v in box.GetMax()]]
    classes: dict[str, int] = {}
    for p in prims:
        attr = p.GetAttribute("semantic:class")
        if attr and attr.HasAuthoredValue():
            label = str(attr.Get())
            classes[label] = classes.get(label, 0) + 1
    # v5 packages type every drive with inspector:articulation (wing drives, lamp pan and tilt); v4 packages carried inspector:driveLimitRad on the wings only
    articulations = {str(p.GetPath()): str(p.GetAttribute("inspector:articulation").Get()) for p in prims if p.HasAttribute("inspector:articulation")}
    hinges = [path for path, kind in articulations.items() if kind == "drive"] or [str(p.GetPath()) for p in prims if p.HasAttribute("inspector:driveLimitRad")]
    engineering = json.loads((package / manifest.get("engineering", "engineering.json")).read_text())
    camera_mounts = [m["name"] for m in engineering["camera"]["mounts"]]
    frame_graph = json.loads((package / "frame_graph.json").read_text())
    spec_bytes = (package / "inspector_spec.yaml").stat().st_size
    # every texture the package stage names must resolve from the package; the renderer's native MDL modules are the only allowed unresolved dependencies
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(stage_path)))
    unresolved_textures = [str(u) for u in unresolved if not str(u).endswith(".mdl")]
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "consumer_group": "autonomous",
        "context": {
            "interpreter": sys.executable,
            "usd_version": list(Usd.GetVersion()),
            "container": os.environ.get("SLURM_JOB_ID"),
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "package": str(package),
        "package_manifest_sha256": sha256(package / "manifest.json"),
        "stage_sha256": sha256(stage_path),
        "mount_prim": args.mount,
        "prims": len(prims),
        "meshes": len(meshes),
        "materials": len(materials),
        "lights": [str(p.GetPath()) for p in lights],
        "wing_hinges": hinges,
        "articulations": articulations,
        "bounds_m": bounds,
        "semantic_classes": classes,
        "camera_mounts": camera_mounts,
        "frame_graph_nodes": len(frame_graph["nodes"]),
        "spec_bytes": spec_bytes,
        "composition_errors": len(composition_errors),
        "composition_error_text": composition_errors[:8],
        "resolved_dependencies": len(layers) + len(assets),
        "unresolved_textures": len(unresolved_textures),
        "unresolved_texture_paths": unresolved_textures[:8],
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"[RECEIVE done] prims={receipt['prims']} meshes={receipt['meshes']} materials={receipt['materials']} lights={len(lights)} hinges={len(hinges)} classes={len(classes)} composition_errors={receipt['composition_errors']} unresolved_textures={receipt['unresolved_textures']} receipt={args.receipt}",
        flush=True,
    )
    if app is not None:
        app.close()
    if composition_errors or unresolved_textures or not meshes:
        print("[RECEIVE FAIL] the package does not compose cleanly in the consumer context", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
