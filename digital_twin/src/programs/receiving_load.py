"""Consumer-side receiving load of a published package inside the pinned container: reference the stage under a consumer mount prim, then record composition, dependencies, units, labels and bounds as a receipt.

Runs inside a headless Isaac Sim application, the context a consumer opens assets in and the one that makes the container's USD importable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from programs import devicemem

LABEL_ATTRIBUTE = "semantics:labels:class"
KIT_CONTEXT = {"started": False}
# a dependency outside these roots resolves only for an account that can read it, so a consumer cannot load it
ALLOWED_ROOTS_DEFAULT = tuple(p.strip().rstrip("/") for p in os.environ.get("HANDOFF_ALLOWED_ROOTS", "/data/shared/assets,/data/shared/raw").split(",") if p.strip())
# the renderer's own install inside the pinned image, which every consumer's container carries (its material modules resolve here)
NATIVE_ROOTS_DEFAULT = tuple(p.strip().rstrip("/") for p in os.environ.get("HANDOFF_NATIVE_ROOTS", "/isaac-sim").split(",") if p.strip())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def under(path: str, roots: tuple[str, ...]) -> bool:
    """Whether an absolute path lies under any of the roots."""
    return any(path == root or path.startswith(root + "/") for root in roots)


def reference_sites(layers: list, roots: tuple[str, ...]) -> list[dict]:
    """Every sublayer, reference and payload in the given layers whose target lies outside the roots, whether or not this account can read it."""
    sites = []
    for layer in layers:
        for sub in layer.subLayerPaths:
            target = layer.ComputeAbsolutePath(sub)
            if not under(target, roots):
                sites.append({"layer": layer.realPath or layer.identifier, "prim": "", "arc": "sublayer", "target": target})

        def visit(path: Any, layer: Any = layer) -> None:
            spec = layer.GetObjectAtPath(path)
            if spec is None or not hasattr(spec, "referenceList"):
                return
            for arc, items in (("reference", spec.referenceList.GetAddedOrExplicitItems()), ("payload", spec.payloadList.GetAddedOrExplicitItems())):
                for item in items:
                    if not item.assetPath:
                        continue
                    target = layer.ComputeAbsolutePath(item.assetPath)
                    if not under(target, roots):
                        sites.append({"layer": layer.realPath or layer.identifier, "prim": str(path), "arc": arc, "target": target})

        layer.Traverse(layer.pseudoRoot.path, visit)
    return sites


def receive(stage_path: Path, mount_prim: str, *, package_root: Path | None = None, allowed_roots: tuple[str, ...] = ALLOWED_ROOTS_DEFAULT, native_roots: tuple[str, ...] = NATIVE_ROOTS_DEFAULT) -> dict:
    """Open the stage standalone for its declared units and default prim, then reference it under the mount prim the way a consumer composes it; every dependency is classified against the published roots so the verdict does not depend on who runs it."""
    from pxr import Usd, UsdGeom, UsdShade, UsdUtils

    started = time.perf_counter()
    source = Usd.Stage.Open(str(stage_path))
    if source is None:
        raise RuntimeError(f"stage did not open: {stage_path}")
    default_prim = source.GetDefaultPrim()
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(stage_path))
    consumer = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(consumer, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(consumer, UsdGeom.GetStageMetersPerUnit(source))
    mount = consumer.DefinePrim(mount_prim, "Xform")
    mount.GetReferences().AddReference(str(stage_path))
    if not hasattr(consumer, "GetCompositionErrors"):
        raise RuntimeError(f"this USD build ({Usd.GetVersion()}) has no Stage.GetCompositionErrors; the receipt cannot report composition errors")
    errors = [str(error) for error in consumer.GetCompositionErrors()]
    root = str(Path(package_root).resolve()) if package_root else str(Path(stage_path).resolve().parent)
    dependencies = [{"path": layer.realPath or layer.identifier, "kind": "layer"} for layer in layers] + [{"path": str(asset), "kind": "asset"} for asset in assets]
    for dep in dependencies:
        dep["inside_package"] = under(dep["path"], (root,))
        dep["origin"] = "package" if dep["inside_package"] else "published" if under(dep["path"], allowed_roots) else "renderer" if under(dep["path"], native_roots) else "outside"
        dep["allowed"] = dep["origin"] != "outside"
    lock = []
    for dep in dependencies:
        if dep["inside_package"] or not Path(dep["path"]).is_file():
            continue
        lock.append({"path": dep["path"], "kind": dep["kind"], "origin": dep["origin"], "allowed": dep["allowed"], "bytes": Path(dep["path"]).stat().st_size, "sha256": sha256_file(Path(dep["path"]))})
    sites = reference_sites(list(layers), (*allowed_roots, *native_roots))
    prims = meshes = materials = 0
    classes: dict[str, int] = {}
    for prim in consumer.Traverse():
        prims += 1
        if prim.IsA(UsdGeom.Mesh):
            meshes += 1
        if prim.IsA(UsdShade.Material):
            materials += 1
        attr = prim.GetAttribute(LABEL_ATTRIBUTE)
        if attr and attr.HasValue():
            for label in attr.Get() or []:
                classes[str(label)] = classes.get(str(label), 0) + 1
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(mount).ComputeAlignedRange()
    return {
        "schema": "package-receiving-load-v1",
        "stage": str(stage_path),
        "stage_sha256": sha256_file(stage_path),
        "mount_prim": mount_prim,
        "default_prim": str(default_prim.GetPath()) if default_prim else "",
        "up_axis": str(UsdGeom.GetStageUpAxis(source)),
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(source)),
        "prims": prims,
        "meshes": meshes,
        "materials": materials,
        "semantic_classes": dict(sorted(classes.items())),
        "layers": len(layers),
        "assets": len(assets),
        "unresolved": [str(item) for item in unresolved],
        "package_root": root,
        "allowed_roots": list(allowed_roots),
        "native_roots": list(native_roots),
        "out_of_root": sorted({dep["path"] for dep in dependencies if not dep["allowed"]} | {site["target"] for site in sites}),
        "out_of_root_sites": sites,
        "dependency_lock": lock,
        "composition_errors": len(errors),
        "composition_error_text": errors[:20],
        "bounds_m": [[float(v) for v in bounds.GetMin()], [float(v) for v in bounds.GetMax()]] if not bounds.IsEmpty() else None,
        "context": {"usd_version": list(Usd.GetVersion()), "job_id": os.environ.get("SLURM_JOB_ID", ""), "interpreter": sys.executable, "kit_application": KIT_CONTEXT["started"]},
        "elapsed_s": round(time.perf_counter() - started, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, action="append", required=True, help="published stage to receive; repeat for several")
    parser.add_argument("--mount", action="append", required=True, help="consumer mount prim per stage, in the same order")
    parser.add_argument("--package-root", type=Path, action="append", default=None, help="published package root per stage, in the same order")
    parser.add_argument("--allowed-root", action="append", default=None, help="a published root a consumer can read; repeat for several (default HANDOFF_ALLOWED_ROOTS)")
    parser.add_argument("--native-root", action="append", default=None, help="the renderer's install inside the image; repeat for several (default HANDOFF_NATIVE_ROOTS)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if len(args.stage) != len(args.mount):
        raise SystemExit("one --mount per --stage")
    if args.package_root is not None and len(args.package_root) != len(args.stage):
        raise SystemExit("one --package-root per --stage")
    roots = tuple(r.rstrip("/") for r in args.allowed_root) if args.allowed_root else ALLOWED_ROOTS_DEFAULT
    natives = tuple(r.rstrip("/") for r in args.native_root) if args.native_root else NATIVE_ROOTS_DEFAULT
    started = time.perf_counter()
    app = None
    try:
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True, "multi_gpu": False, "max_gpu_count": 1})
        KIT_CONTEXT["started"] = True
        print(f"[RECEIVE kit] headless Isaac Sim application started in {time.perf_counter() - started:.1f} s interpreter={sys.executable}", flush=True)
    except ModuleNotFoundError:
        print(f"[RECEIVE kit] no Isaac Sim application in {sys.executable}; using its bare USD", flush=True)
    memory = devicemem.MemoryTracker()
    memory.baseline()
    receipts = []
    package_roots = args.package_root or [None] * len(args.stage)
    for stage_path, mount, package_root in zip(args.stage, args.mount, package_roots, strict=True):
        print(f"[RECEIVE start] stage={stage_path} mount={mount} package_root={package_root} allowed_roots={','.join(roots)} native_roots={','.join(natives)}", flush=True)
        receipt = receive(stage_path, mount, package_root=package_root, allowed_roots=roots, native_roots=natives)
        receipt["device_memory"] = {k: v for k, v in memory.sample(stage_path.name).items() if k in ("process_mib", "device_used_mib", "attribution", "source", "measured")}
        receipts.append(receipt)
        print(f"[RECEIVE done] stage={stage_path.name} prims={receipt['prims']} meshes={receipt['meshes']} classes={len(receipt['semantic_classes'])} unresolved={len(receipt['unresolved'])} composition_errors={receipt['composition_errors']} out_of_root_sites={len(receipt['out_of_root_sites'])} locked_dependencies={len(receipt['dependency_lock'])} elapsed_s={receipt['elapsed_s']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    peak = memory.peak()
    temporary.write_text(json.dumps({"receipts": receipts, "device_memory": peak, "elapsed_s": round(time.perf_counter() - started, 1)}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(f"[RECEIVE report] path={args.out} stages={len(receipts)} peak_process_mib={peak.get('peak_process_mib')} attribution={peak.get('attribution')} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    if app is not None:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
