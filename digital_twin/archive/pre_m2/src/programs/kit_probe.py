#!/usr/bin/env python
"""Probe the container: start Kit from the contract and print one JSON verdict of what the render programs will find.

Reports whether PIL, pynvml and nvidia-smi are reachable, whether pxr.UsdSemantics imports, the Replicator version,
the tonemap, auto-exposure and denoiser settings as held at startup, and one device memory reading. It also probes
the capability surface later stages code against: which extensions enable (asset converter, PhysX, OmniPVD), the
extension catalog matching configured patterns, where the MDL material modules live on the image filesystem, the
RTX debug-view setting, and whether warp and pymeshlab import inside the container. Nothing is rendered; the
verdict is the evidence the smoke test and the operator read before spending GPU time.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from programs import exposure as exposure_control
from programs.devicemem import read_device_memory
from programs.kit_app import load_contract, shutdown, start

VERDICT_SCHEMA = "kit_probe_v3"

# Capability surface the recovery plan codes against; every entry is a knob so a reviewer can extend the probe without editing source.
PROBE_EXTENSIONS = tuple(p for p in os.environ.get("DT_PROBE_EXTENSIONS", "omni.kit.asset_converter,omni.physx,omni.physx.pvd").split(",") if p)
PHYSX_GETTERS = tuple(p for p in os.environ.get("DT_PROBE_PHYSX_GETTERS", "get_physx_interface,get_physx_simulation_interface,get_physx_scene_query_interface,get_physx_cooking_interface").split(",") if p)
PHYSX_MODULES = tuple(p for p in os.environ.get("DT_PROBE_PHYSX_MODULES", "omni.physx.bindings._physx,pxr.PhysxSchema").split(",") if p)
CATALOG_PATTERNS = tuple(p for p in os.environ.get("DT_PROBE_CATALOG_PATTERNS", "asset_converter,physx,pvd,mdl,material,debug").split(",") if p)
MDL_FIND_ROOTS = tuple(p for p in os.environ.get("DT_PROBE_MDL_ROOTS", "/isaac-sim").split(",") if p)
MDL_FIND_NAMES = tuple(p for p in os.environ.get("DT_PROBE_MDL_NAMES", "OmniPBR.mdl,OmniSurface.mdl,OmniGlass.mdl").split(",") if p)
DEBUG_VIEW_SETTINGS = tuple(p for p in os.environ.get("DT_PROBE_DEBUG_SETTINGS", "/rtx/debugView/target").split(",") if p)
PVD_SETTINGS = tuple(p for p in os.environ.get("DT_PROBE_PVD_SETTINGS", "/physics/omniPvdOutputEnabled,/persistent/physics/omniPvdOvdRecordingDirectory").split(",") if p)
MDL_FIND_TIMEOUT_S = float(os.environ.get("DT_PROBE_MDL_FIND_TIMEOUT_S", "120"))


def importable(module: str) -> dict[str, Any]:
    try:
        loaded = importlib.import_module(module)
    except ImportError as exc:
        return {"importable": False, "error": str(exc), "version": None}
    return {"importable": True, "error": None, "version": getattr(loaded, "__version__", None)}


def extension_toggles(names: tuple[str, ...]) -> dict[str, Any]:
    """Try to enable each named extension and record whether it registered at all."""
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    out: dict[str, Any] = {}
    for name in names:
        was = bool(manager.is_extension_enabled(name))
        enabled = was or bool(manager.set_extension_enabled_immediate(name, True))
        out[name] = {"enabled": enabled, "was_enabled": was}
        print(f"[PROBE extension] name={name} enabled={enabled} was_enabled={was}", flush=True)
    return out


def extension_catalog(patterns: tuple[str, ...]) -> list[dict[str, Any]]:
    """List every registered extension whose id contains one of the patterns, so nothing is asserted from memory."""
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    rows = [
        {"id": str(ext.get("id", "")), "enabled": bool(ext.get("enabled", False))}
        for ext in manager.get_extensions()
        if any(pattern in str(ext.get("id", "")) for pattern in patterns)
    ]
    rows.sort(key=lambda row: row["id"])
    print(f"[PROBE catalog] patterns={','.join(patterns)} matches={len(rows)}", flush=True)
    return rows


def find_mdl_modules(roots: tuple[str, ...], names: tuple[str, ...], timeout_s: float) -> dict[str, Any]:
    """Locate the named MDL modules on the image filesystem; the paths found are the evidence material authoring cites."""
    existing = [root for root in roots if Path(root).is_dir()]
    if not existing or not names:
        return {"roots_searched": existing, "hits": {name: [] for name in names}, "error": "no searchable roots" if not existing else None}
    expression: list[str] = []
    for name in names:
        if expression:
            expression.append("-o")
        expression.extend(["-name", name])
    command = ["find", *existing, "(", *expression, ")", "-type", "f"]
    started = time.perf_counter()
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return {"roots_searched": existing, "hits": {name: [] for name in names}, "error": f"find exceeded timeout_s={timeout_s:,.0f}"}
    hits: dict[str, list[str]] = {name: [] for name in names}
    for line in completed.stdout.splitlines():
        for name in names:
            if line.endswith(f"/{name}"):
                hits[name].append(line)
    print(f"[PROBE mdl] roots={','.join(existing)} names={','.join(names)} found={sum(len(v) for v in hits.values())} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return {"roots_searched": existing, "hits": hits, "error": None}


def settings_readback(paths: tuple[str, ...]) -> dict[str, Any]:
    """Read raw carb settings values; None means the key does not exist in this build."""
    import carb.settings

    settings = carb.settings.get_settings()
    return {path: settings.get(path) for path in paths}


def asset_converter_probe(toggles: dict[str, Any]) -> dict[str, Any]:
    """Import the asset converter module after the enable attempt and record the API surface import_raw will call."""
    if not toggles.get("omni.kit.asset_converter", {}).get("enabled"):
        return {"importable": False, "error": "extension did not enable", "has_get_instance": False}
    try:
        converter = importlib.import_module("omni.kit.asset_converter")
    except ImportError as exc:
        return {"importable": False, "error": str(exc), "has_get_instance": False}
    return {
        "importable": True,
        "error": None,
        "has_get_instance": hasattr(converter, "get_instance"),
        "has_context": hasattr(converter, "AssetConverterContext"),
        "version": getattr(converter, "__version__", None),
    }


def physx_api_probe(toggles: dict[str, Any]) -> dict[str, Any]:
    """Enumerate the PhysX python surface the episode program calls, so nothing is coded from memory."""
    out: dict[str, Any] = {"importable": False, "error": None, "getters": {}, "modules": {}}
    if not toggles.get("omni.physx", {}).get("enabled"):
        out["error"] = "omni.physx did not enable"
        return out
    try:
        physx = importlib.import_module("omni.physx")
    except ImportError as exc:
        out["error"] = str(exc)
        return out
    out["importable"] = True
    for getter in PHYSX_GETTERS:
        function = getattr(physx, getter, None)
        if function is None:
            out["getters"][getter] = None
            continue
        try:
            out["getters"][getter] = sorted(name for name in dir(function()) if not name.startswith("_"))
        except Exception as exc:  # an interface that cannot acquire is itself the evidence
            out["getters"][getter] = f"acquire failed: {exc}"
    for module_name in PHYSX_MODULES:
        try:
            module = importlib.import_module(module_name)
            out["modules"][module_name] = sorted(name for name in dir(module) if not name.startswith("_"))
        except ImportError as exc:
            out["modules"][module_name] = f"import failed: {exc}"
    print(f"[PROBE physx] importable=True getters={sum(1 for v in out['getters'].values() if isinstance(v, list))}/{len(PHYSX_GETTERS)} modules={sum(1 for v in out['modules'].values() if isinstance(v, list))}/{len(PHYSX_MODULES)}", flush=True)
    return out


def probe(contract: dict[str, Any], *, memory_probe: str, out_path: Path | None) -> dict[str, Any]:
    """Start Kit, read back the render settings and the environment, write the verdict before close."""
    started = time.perf_counter()
    app, kit_report = start(contract, tag="kit_probe", require_extra=("omni.replicator.core",))
    replicator = importable("omni.replicator.core")
    toggles = extension_toggles(PROBE_EXTENSIONS)
    capabilities = {
        "extensions": toggles,
        "catalog": extension_catalog(CATALOG_PATTERNS),
        "asset_converter": asset_converter_probe(toggles),
        "mdl_modules": find_mdl_modules(MDL_FIND_ROOTS, MDL_FIND_NAMES, MDL_FIND_TIMEOUT_S),
        "physx_api": physx_api_probe(toggles),
        "debug_view_settings": settings_readback(DEBUG_VIEW_SETTINGS),
        "omnipvd_settings": settings_readback(PVD_SETTINGS),
        "warp": importable("warp"),
        "pymeshlab": importable("pymeshlab"),
    }
    verdict = {
        "schema": VERDICT_SCHEMA,
        "pil": importable("PIL"),
        "pynvml": importable("pynvml"),
        "nvidia_smi": {"available": shutil.which("nvidia-smi") is not None, "path": shutil.which("nvidia-smi")},
        "usd_semantics": importable("pxr.UsdSemantics"),
        "replicator": replicator,
        "capabilities": capabilities,
        "render_settings": exposure_control.render_settings_readback(),
        "tonemap_ops": list(exposure_control.TONEMAP_OPS),
        "memory": read_device_memory(memory_probe),
        "memory_probe": memory_probe,
        "kit": kit_report,
        "python": sys.version,
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
    verdict["tonemap_op_name"] = exposure_control.TONEMAP_OPS[int(verdict["render_settings"][f"{exposure_control.TONEMAP_PREFIX}/op"])] if isinstance(verdict["render_settings"].get(f"{exposure_control.TONEMAP_PREFIX}/op"), int) else None
    text = json.dumps(verdict, indent=2, default=str)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = out_path.with_suffix(out_path.suffix + ".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(out_path)
    print(f"[PROBE verdict] {text}", flush=True)
    print(
        f"[PROBE done] status=MEASURED pil={verdict['pil']['importable']} pynvml={verdict['pynvml']['importable']} nvidia_smi={verdict['nvidia_smi']['available']} usd_semantics={verdict['usd_semantics']['importable']} replicator={replicator['version']} asset_converter={capabilities['asset_converter']['importable']} mdl_found={sum(len(v) for v in capabilities['mdl_modules']['hits'].values())} warp={capabilities['warp']['importable']} tonemap_op={verdict['tonemap_op_name']} histogram={verdict['render_settings'].get(exposure_control.HISTOGRAM_ENABLED_PATH)!r} denoiser={verdict['render_settings'].get(exposure_control.DENOISER_ENABLED_PATH)!r} memory_measured={verdict['memory']['measured']} out={out_path}",
        flush=True,
    )
    shutdown(app)
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--contract", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="where the JSON verdict is written, in addition to stdout")
    parser.add_argument("--memory-probe", choices=("auto", "pynvml", "nvidia-smi", "none"), default="auto")
    args = parser.parse_args(argv)
    print(f"[PROBE start] contract={args.contract or 'DT_KIT_CONTRACT'} memory_probe={args.memory_probe} out={args.out}", flush=True)
    probe(load_contract(args.contract), memory_probe=args.memory_probe, out_path=args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
