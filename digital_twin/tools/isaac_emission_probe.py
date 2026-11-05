"""Probe the pinned Isaac Sim container for the LWIR route of the fault pack: whether an emission or self-illumination AOV exists and reads out, and which sensor processing graph nodes and extensions it ships.

Runs with the container interpreter (/isaac-sim/python.sh) as a job step. It records what exists; it builds no thermal graph.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


ROOTS = [Path(p) for p in knob("DT_PROBE_ROOTS", "/isaac-sim/exts,/isaac-sim/extscache,/isaac-sim/extsDeprecated,/isaac-sim/extsPhysics,/isaac-sim/kit/exts,/isaac-sim/kit/extscore,/isaac-sim/kit/extsbuild").split(",")]  # extension trees scanned
TOKENS = knob("DT_PROBE_TOKENS", "PtSelfIllumination,SelfIllumination,PtEmission,Emission,SensorProcessing,sensor_processing,omni.sensors,isaacsim.sensors.rtx,GenericModelOutput,thermal,LWIR,infrared").split(",")  # names searched for
SUFFIXES = tuple(knob("DT_PROBE_SUFFIXES", ".py,.ogn,.json,.toml,.kit,.usda,.md,.txt,.h,.mdl,.lua,.yaml").split(","))  # text files scanned
MAX_FILE_BYTES = int(knob("DT_PROBE_MAX_FILE_BYTES", str(4 * 1024 * 1024)))  # larger files are counted as skipped
MAX_HITS = int(knob("DT_PROBE_MAX_HITS", "200"))  # hits kept per token; the count is always complete
STEPS = int(knob("DT_PROBE_STEPS", "16"))  # warm-up render steps before the camera is re-posed
POST_STEPS = int(knob("DT_PROBE_POST_STEPS", "8"))  # render steps after the re-pose, before the AOV is read
RESOLUTION = int(knob("DT_PROBE_RESOLUTION", "128"))  # square render product side of the readout check
AOV = knob("DT_PROBE_AOV", "PtSelfIllumination")  # AOV named by the plan


def say(msg: str) -> None:
    print(msg, flush=True)


def static_scan() -> dict:
    """Count every token occurrence in the shipped extension trees and keep the first hits per token."""
    started = time.time()
    hits = {t: [] for t in TOKENS}
    counts = {t: 0 for t in TOKENS}
    files = {t: set() for t in TOKENS}
    scanned = skipped = 0
    ogn_sensor = []
    roots = [r for r in ROOTS if r.is_dir()]
    say(f"[PROBE static before] roots={[str(r) for r in roots]} missing={[str(r) for r in ROOTS if not r.is_dir()]} tokens={TOKENS}")
    for root in roots:
        for dirpath, _, names in os.walk(root):
            for name in names:
                path = Path(dirpath) / name
                if path.suffix == ".ogn" and ("sensor" in str(path).lower()):
                    ogn_sensor.append(str(path))
                if not name.endswith(SUFFIXES):
                    continue
                try:
                    if path.stat().st_size > MAX_FILE_BYTES:
                        skipped += 1
                        continue
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    skipped += 1
                    continue
                scanned += 1
                for token in TOKENS:
                    if token not in text:
                        continue
                    files[token].add(str(path))
                    for number, line in enumerate(text.splitlines(), 1):
                        if token in line:
                            counts[token] += 1
                            if len(hits[token]) < MAX_HITS:
                                hits[token].append(f"{path}:{number}: {line.strip()[:200]}")
            if scanned and scanned % 20000 == 0:
                say(f"[PROBE static during] scanned={scanned} elapsed={time.time() - started:.1f} s")
    result = {"roots": [str(r) for r in roots], "files_scanned": scanned, "files_skipped": skipped, "elapsed_s": time.time() - started,
              "token_counts": counts, "token_files": {t: len(f) for t, f in files.items()}, "token_hits": hits, "sensor_ogn_files": sorted(ogn_sensor)}
    say(f"[PROBE static after] scanned={scanned} skipped={skipped} counts={counts} sensor_ogn={len(ogn_sensor)} elapsed={result['elapsed_s']:.1f} s")
    return result


def attempt(record: dict, key: str, fn) -> None:
    """Run one runtime check and record its value or the exception it raised."""
    try:
        record[key] = {"ok": True, "value": fn()}
    except Exception as exc:  # the probe's finding is the error itself; it is recorded, printed and reported
        record[key] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}
    say(f"[PROBE runtime] {key} ok={record[key]['ok']} {str(record[key].get('value', record[key].get('error')))[:400]}")


def runtime_probe() -> dict:
    """Start headless Isaac Sim, list annotators, node types and sensor extensions, and try to read the self-illumination AOV off an emissive sphere."""
    record: dict = {}
    started = time.time()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "max_gpu_count": 1, "renderer": "PathTracing"})
    record["startup_s"] = time.time() - started
    say(f"[PROBE runtime before] Isaac Sim headless start {record['startup_s']:.1f} s, AOV={AOV} steps={STEPS} resolution={RESOLUTION}")
    import carb
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    attempt(record, "kit_version", lambda: omni.kit.app.get_app().get_build_version())
    attempt(record, "sensor_extensions", lambda: sorted({f"{e['id']} enabled={e['enabled']}" for e in manager.get_extensions() if any(k in e["id"].lower() for k in ("sensor", "syntheticdata", "replicator", "rtx"))}))
    import omni.graph.core as og

    def node_types():
        names = og.get_registered_nodes() if hasattr(og, "get_registered_nodes") else []
        return {"api": "og.get_registered_nodes", "total": len(names), "sensor_or_rtx": sorted(n for n in names if any(k in n.lower() for k in ("sensor", "rtx", "lidar", "radar", "thermal", "infrared")))}

    attempt(record, "omnigraph_node_types", node_types)
    import omni.replicator.core as rep

    def annotators():
        names = list(rep.AnnotatorRegistry.get_registered_annotators())
        return {"total": len(names), "matching": sorted(n for n in names if any(k in n.lower() for k in ("illum", "emiss", "pt", "thermal")))}

    attempt(record, "replicator_annotators", annotators)
    attempt(record, "render_mode", lambda: carb.settings.get_settings().get("/rtx/rendermode"))

    def readout():
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom, UsdShade

        stage = omni.usd.get_context().get_stage()
        sphere = UsdGeom.Sphere.Define(stage, "/World/Probe/Emitter")
        sphere.GetRadiusAttr().Set(1.0)
        material = UsdShade.Material.Define(stage, "/World/Probe/Looks/Emissive")
        shader = UsdShade.Shader.Define(stage, "/World/Probe/Looks/Emissive/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(material)
        # a USD camera looks down its -Z, so placing it on +Z at the origin's height points it at the sphere
        camera = UsdGeom.Camera.Define(stage, "/World/Probe/Camera")
        place = UsdGeom.XformCommonAPI(camera.GetPrim())
        place.SetTranslate(Gf.Vec3d(0.0, 0.0, 5.0))
        product = rep.create.render_product(str(camera.GetPath()), (RESOLUTION, RESOLUTION))
        registered = AOV in rep.AnnotatorRegistry.get_registered_annotators()
        if not registered:
            rep.AnnotatorRegistry.register_annotator_from_aov(aov=AOV, output_data_type=None, output_channels=4)
        ann = rep.AnnotatorRegistry.get_annotator(AOV)
        ann.attach([product])
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([product])
        import numpy as np

        warm = []
        for step in range(STEPS):
            rep.orchestrator.step(rt_subframes=1)
            warm.append(float(np.asarray(rgb.get_data()).max()) if np.asarray(rgb.get_data()).size else None)
            if step % max(1, STEPS // 4) == 0:
                say(f"[PROBE runtime during] warm-up step {step + 1}/{STEPS} rgb_max={warm[-1]}")
        # the colour pass wakes on the first transform change after warm-up (src/programs/kit_app.py warm_up)
        place.SetTranslate(Gf.Vec3d(0.0, 0.0, 4.0))
        posed = []
        for step in range(POST_STEPS):
            rep.orchestrator.step(rt_subframes=1)
            posed.append(float(np.asarray(rgb.get_data()).max()) if np.asarray(rgb.get_data()).size else None)
            say(f"[PROBE runtime during] posed step {step + 1}/{POST_STEPS} rgb_max={posed[-1]} aov_max={float(np.asarray(ann.get_data()).max())}")
        data = np.asarray(ann.get_data())
        colour = np.asarray(rgb.get_data())
        centre = data[RESOLUTION // 2, RESOLUTION // 2] if data.ndim >= 2 else None
        corner = data[0, 0] if data.ndim >= 2 else None
        return {"registered_before": registered, "shape": list(data.shape), "dtype": str(data.dtype), "min": float(data.min()) if data.size else None,
                "max": float(data.max()) if data.size else None, "nonzero_fraction": float((data != 0).mean()) if data.size else None,
                "centre": None if centre is None else np.asarray(centre).tolist(), "corner": None if corner is None else np.asarray(corner).tolist(),
                "rgb_shape": list(colour.shape), "rgb_max": float(colour.max()) if colour.size else None, "rgb_max_warmup": warm, "rgb_max_posed": posed,
                "emitter_mask_fraction": float((colour[..., :3].max(axis=-1) > 0).mean()) if colour.ndim == 3 else None}

    attempt(record, "self_illumination_readout", readout)
    record["elapsed_s"] = time.time() - started
    say(f"[PROBE runtime after] elapsed={record['elapsed_s']:.1f} s")
    return record, app


def main() -> int:
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    say(f"[PROBE start] interpreter={sys.executable} out={out}")
    result = {"schema": "isaac_emission_probe_v1", "image": os.environ.get("DT_CONTAINER_IMAGE", "/data/shared/containers/isaac-sim-6.1.0.sqsh"), "static": static_scan()}
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["runtime"], app = runtime_probe()
    readout = result["runtime"].get("self_illumination_readout", {})
    value = readout.get("value") or {}
    result["verdict"] = {"aov": AOV, "aov_named_in_container": result["static"]["token_counts"].get(AOV, 0) > 0,
                         "aov_reads_out": bool(readout.get("ok")), "rgb_control_nonzero": bool(value.get("rgb_max")),
                         "aov_nonzero_on_emitter": bool(value.get("max")) if readout.get("ok") else False,
                         "sensor_ogn_files": len(result["static"]["sensor_ogn_files"])}
    # written before the application closes, because SimulationApp.close ends the interpreter
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    say(f"[PROBE done] verdict={json.dumps(result['verdict'])} record={out}")
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
