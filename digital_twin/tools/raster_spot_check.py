#!/usr/bin/env python
"""Check the rasterized arm against the RTX path tracer on inspector v3's shadow-proof views (G1-27 with G1-23).

The sealed shadow_proof_v1 attempt rendered the mission scene candidates through the path tracer: the v2 navigation
camera with the floods off (A), on (B) and under Group 3's L0 lighting (F), and the v3 telephoto without its light (Z)
and with its strobed spots (C), plus a sunlit reference per candidate. This tool renders the same views through the
arm with inspector v3's RTX spot calibration, re-renders the telephoto views through the path tracer as published and
with the release's untagged MDL detail normal maps tagged raw, and scores every arm frame against each reference at
the view's own exposure. Phases run in order inside one GPU grant: plan, rtx, raster, compare.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from dtlib.config import Registry, as_str_list  # noqa: E402

SCHEMA = "raster_spot_check_v1"
NORMAL_INPUTS = ("normalmap_texture", "geometry_normal_image")


def registry() -> Registry:
    """The check's knobs over the shared pipeline layer, every value overridable as DT_<NAME>."""
    return Registry("raster_spot_check", [PACKAGE_ROOT / "config/common/pipeline.yaml", PACKAGE_ROOT / "config/experiments/raster_spot_check_v1.yaml"])


def resolve(reg: Registry) -> dict[str, Any]:
    """Resolve every parameter once, in one place."""
    k: dict[str, Any] = {}
    k["proof_record"] = Path(str(reg("RSC_PROOF_RECORD", "")))
    k["conditions"] = as_str_list(reg("RSC_CONDITIONS", "A,B,F,Z,C,sunlit_reference_v2,sunlit_reference_v3", str))
    k["rtx_conditions"] = as_str_list(reg("RSC_RTX_CONDITIONS", "Z,C,sunlit_reference_v3", str))
    k["rtx_variants"] = as_str_list(reg("RSC_RTX_VARIANTS", "asis,raw", str))
    k["spot_calibration"] = str(reg("RSC_SPOT_CALIBRATION", ""))
    k["certificates"] = {item.split("=", 1)[0]: (PACKAGE_ROOT / item.split("=", 1)[1]).resolve() for item in as_str_list(reg("RSC_CERTIFICATES", "", str))}
    k["raster_python"] = str(reg("RSC_RASTER_PYTHON", "")) or os.environ.get("DT_RASTER_ENV_PYTHON", f"/data/scratch/{os.environ.get('USER', 'unknown')}/envs/raster-nvdiffrast/bin/python")
    k["clipping"] = str(reg("RSC_CLIPPING", "0.5,2000"))
    k["timed_renders"] = int(reg("RSC_TIMED_RENDERS", 1))
    k["lit_level"] = float(reg("RSC_LIT_LEVEL", 8.0))
    k["fallback_materials"] = str(reg("RSC_FALLBACK_MATERIALS", "refuse"))
    k["capture_timeout_s"] = float(reg("RSC_CAPTURE_TIMEOUT_S", 7200.0))
    k["panel_pool"] = int(reg("RSC_PANEL_POOL", 4))
    k["fixture_renders"] = [Path(item) for item in as_str_list(reg("RSC_FIXTURE_RENDERS", "", str))]
    k["fixture_variant_prim"] = str(reg("RSC_FIXTURE_VARIANT_PRIM", "/World/Fixture"))
    k["fixture_skip_views"] = as_str_list(reg("RSC_FIXTURE_SKIP_VIEWS", "dark", str))
    k["arm_lanes"] = as_str_list(reg("RSC_ARM_LANES", "preview,preview_normals", str))
    k["report_classes"] = as_str_list(reg("RSC_REPORT_CLASSES", "fixture_panel", str))
    k["inspector_asset"] = str(reg("RSC_INSPECTOR_ASSET", ""))
    k["inspector_source_prim"] = str(reg("RSC_INSPECTOR_SOURCE_PRIM", "/World/VeritasH"))
    k["config_hash"] = reg.freeze()
    if not k["proof_record"].is_dir():
        raise FileNotFoundError(f"RSC_PROOF_RECORD {k['proof_record']} is not a sealed attempt")
    return k


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def condition(view: str) -> str:
    """The shadow-proof condition a view renders, read from its name."""
    return view.split("__")[-1]


def selections(view: dict[str, Any], variant_prim: str) -> list[tuple[str, str, str]]:
    """Every variant selection a view composes: its own set on the launch's variant prim and its auxiliary sets, in the order the capture applied them."""
    rows = [(a["prim"], a["set"], a["selection"]) for a in view.get("auxiliary_variants", [])]
    if view.get("variant"):
        rows.append((variant_prim, view["variant"]["set"], view["variant"]["selection"]))
    return rows


def arm_dir(attempt: Path, lane: str, launch: str, group: str) -> Path:
    """Where one arm lane writes one composition's frames; the base lane keeps the first layout."""
    return attempt / "outputs" / ("raster" if lane == "preview" else f"raster_{lane}") / launch / group


def fixture_launches(k: dict[str, Any]) -> list[dict[str, Any]]:
    """Each sealed fixture render as a launch: its stage from the record's own stages folder, its captures as views, its frames as the sealed reference."""
    launches = []
    for render_dir in k["fixture_renders"]:
        report = json.loads((render_dir / "capture_report.json").read_text())
        stage = render_dir.parents[1] / "stages" / Path(report["stage"]).name
        if not stage.is_file():
            raise FileNotFoundError(f"fixture render {render_dir} names stage {report['stage']}, not found as {stage}")
        views = [{"name": c["view"], "position": c["position"], "look_at": c["look_at"], "up": c.get("up"), "focal_length_mm": c["focal_length_mm"], "horizontal_aperture_mm": c["horizontal_aperture_mm"],
                  "vertical_aperture_mm": float(c["camera_params"]["cameraAperture"][1]), "variant": c.get("variant"), "auxiliary_variants": c.get("auxiliary_variants") or [], "exposure": c["exposure"], "renderer": c["renderer"]}
                 for c in report["captures"] if c["view"] not in k["fixture_skip_views"]]
        launches.append({"launch": f"fixture_{render_dir.parents[1].name[:15]}_{render_dir.name}", "kind": "fixture", "stage": str(stage), "stage_sha256": sha256(stage), "sealed_dir": str(render_dir), "variant_prim": k["fixture_variant_prim"],
                         "material_variant": False, "width": int(report["width"]), "height": int(report["height"]), "total_spp": int(report["total_spp"]), "target": "fixture", "views": views, "rtx_views": []})
    return launches


def rebind_inspector(stage_path: Path, out: Path, inspector_root: str, asset: str, source_prim: str) -> dict[str, Any]:
    """The candidate with the inspector's references in their composed order, each that resolves kept and the one that does not replaced by the published asset; a sealed stage names private builds by token, so its own reference resolves nowhere."""
    from pxr import Ar, Sdf, Usd

    probe = Usd.Stage.Open(str(stage_path))
    prim = probe.GetPrimAtPath(inspector_root)
    if not prim:
        raise ValueError(f"{stage_path} has no inspector prim {inspector_root}")
    composed, unresolved = [], []
    local = set(probe.GetLayerStack())
    # only the inspector prim's own opinions in the stage's layer stack author its reference list; deeper specs belong to the arcs it composes
    for spec in [s for s in prim.GetPrimStack() if s.layer in local and s.path == Sdf.Path(inspector_root)]:
        refs = spec.referenceList
        if refs.isExplicit or list(refs.appendedItems) or list(refs.deletedItems) or list(refs.orderedItems):
            raise ValueError(f"{spec.layer.identifier}:{spec.path} edits the inspector's references by other than prepending; rebind it by hand")
        for ref in refs.prependedItems:
            path = Sdf.ComputeAssetPathRelativeToLayer(spec.layer, ref.assetPath)
            if Ar.GetResolver().Resolve(path):
                composed.append({"asset": path, "prim": str(ref.primPath), "layer": spec.layer.identifier, "resolved": True})
            else:
                unresolved.append({"asset": ref.assetPath, "prim": str(ref.primPath), "layer": spec.layer.identifier, "resolved": False})
                composed.append({"asset": asset, "prim": source_prim, "replaces": ref.assetPath, "resolved": bool(Ar.GetResolver().Resolve(asset))})
    if not unresolved:
        return {"stage": str(stage_path), "rebound": False, "references": composed}
    if len(unresolved) > 1 or not composed[[i for i, r in enumerate(composed) if "replaces" in r][0]]["resolved"]:
        raise ValueError(f"{stage_path} inspector references {unresolved} cannot be rebound to {asset}")
    out.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(out))
    layer.subLayerPaths.append(str(stage_path))
    for key in ("metersPerUnit", "upAxis", "defaultPrim"):
        source = probe.GetRootLayer().pseudoRoot.GetInfo(key) if probe.GetRootLayer().pseudoRoot.HasInfo(key) else None
        if source is not None:
            layer.pseudoRoot.SetInfo(key, source)
    spec = Sdf.CreatePrimInLayer(layer, inspector_root)
    spec.referenceList.explicitItems = [Sdf.Reference(r["asset"], Sdf.Path(r["prim"])) for r in composed]
    layer.Save()
    return {"stage": str(out), "sealed_stage": str(stage_path), "rebound": True, "references": composed, "unresolved": unresolved}


def verify_stage(stage_path: Path, views: list[dict[str, Any]], inspector_root: str) -> dict[str, Any]:
    """Refuse a stage whose composition reports any error, or a view whose variant selection it does not offer; count the inspector's shaped point lights."""
    from pxr import Usd, UsdLux

    stage = Usd.Stage.Open(str(stage_path))
    errors = [str(e) for e in stage.GetCompositionErrors()]
    if errors:
        raise ValueError(f"{stage_path} composes with {len(errors)} errors: {errors[:3]}")
    stage.SetEditTarget(stage.GetSessionLayer())
    offered = {}
    for view in views:
        for prim, vset, selection in selections(view, inspector_root):
            names = stage.GetPrimAtPath(prim).GetVariantSet(vset).GetVariantNames()
            if selection not in names:
                raise ValueError(f"{stage_path} offers no {vset}={selection} on {prim} for {view['name']}: {names[:6]}")
            offered[(prim, vset)] = len(names)
    shaped = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(inspector_root)) if p.HasAPI(UsdLux.ShapingAPI)]
    return {"composition_errors": 0, "variant_sets": len(offered), "shaped_lights": len(shaped)}


def cmd_plan(attempt: Path, k: dict[str, Any]) -> int:
    """Read every sealed launch and its views, and choose the views each phase renders."""
    started = time.perf_counter()
    outputs = k["proof_record"] / "attempt" / "outputs"
    knobs_path = next((outputs / "runs").glob("*/reports/resolved_config.yaml"))
    import yaml

    proof_knobs = {name: entry["value"] for name, entry in yaml.safe_load(knobs_path.read_text())["knobs"].items()}
    inspector_root = str(proof_knobs["SP_INSPECTOR_ROOT"])
    launches = []
    for cache_dir in sorted((outputs / "cache").iterdir()):
        report = json.loads((cache_dir / "capture_report.json").read_text())
        views = json.loads((cache_dir / "views.json").read_text())
        captured = {c["view"]: c for c in report["captures"]}
        chosen = [v for v in views if condition(v["name"]) in k["conditions"]]
        if not chosen:
            continue
        sealed = Path(report["stage"])
        binding = rebind_inspector(sealed, attempt / "outputs" / "stages" / cache_dir.name / "inspector_rebound.usda", inspector_root, k["inspector_asset"], k["inspector_source_prim"])
        stage = Path(binding["stage"])
        checks = verify_stage(stage, chosen, inspector_root)
        launches.append({"launch": cache_dir.name, "kind": "scene", "stage": str(stage), "stage_sha256": sha256(stage), "sealed_stage": str(sealed), "sealed_stage_sha256": sha256(sealed), "inspector_binding": binding, "stage_checks": checks,
                         "sealed_dir": str(cache_dir), "variant_prim": inspector_root, "material_variant": True,
                         "width": int(report["width"]), "height": int(report["height"]), "total_spp": int(report["total_spp"]),
                         "target": next(a["selection"] for a in chosen[0]["auxiliary_variants"] if a["set"] == "target"),
                         "views": [{**v, "exposure": captured[v["name"]]["exposure"], "renderer": captured[v["name"]]["renderer"]} for v in chosen],
                         "rtx_views": [v["name"] for v in chosen if condition(v["name"]) in k["rtx_conditions"]]})
        print(f"[RSC plan] launch={cache_dir.name} stage={sealed.name} rebound={binding['rebound']} references={[Path(r['asset']).name for r in binding['references']]} shaped_lights={checks['shaped_lights']} composition_errors={checks['composition_errors']} "
              f"target={launches[-1]['target']} views={len(chosen)} rtx_views={len(launches[-1]['rtx_views'])} conditions={sorted({condition(v['name']) for v in chosen})}", flush=True)
    for launch in fixture_launches(k):
        launch["stage_checks"] = verify_stage(Path(launch["stage"]), launch["views"], launch["variant_prim"])
        launches.append(launch)
        print(f"[RSC plan fixture] launch={launch['launch']} stage={Path(launch['stage']).name} views={[v['name'] for v in launch['views']]} shaped_lights={launch['stage_checks']['shaped_lights']} composition_errors={launch['stage_checks']['composition_errors']}", flush=True)
    plan = {"schema": SCHEMA, "config_hash": k["config_hash"], "proof_record": str(k["proof_record"]), "proof_knobs": str(knobs_path), "proof_knobs_sha256": sha256(knobs_path), "inspector_root": inspector_root,
            "inspector_asset": k["inspector_asset"], "inspector_asset_sha256": sha256(Path(k["inspector_asset"])),
            "spot_calibration": k["spot_calibration"], "spot_calibration_sha256": sha256(Path(k["spot_calibration"])), "launches": launches, "elapsed_s": round(time.perf_counter() - started, 2)}
    atomic_json(attempt / "outputs" / "plan.json", plan)
    print(f"[RSC plan done] launches={len(launches)} views={sum(len(row['views']) for row in launches)} rtx_views={sum(len(row['rtx_views']) for row in launches)} plan={attempt / 'outputs' / 'plan.json'} elapsed_s={plan['elapsed_s']}", flush=True)
    return 0


def raw_wrapper(candidate: Path, out: Path, views: list[dict[str, Any]], inspector_root: str) -> dict[str, Any]:
    """A wrapper over a candidate that tags raw every untagged MDL normal-map asset input any of the views' compositions reaches; an opinion on a path a view does not compose renders nothing."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    layer = Sdf.Layer.CreateNew(str(out))
    layer.subLayerPaths.append(str(candidate))
    stage = Usd.Stage.Open(layer)
    touched: dict[tuple[str, str], dict[str, Any]] = {}
    for view in views:
        probe = Usd.Stage.Open(str(candidate))
        probe.SetEditTarget(probe.GetSessionLayer())
        for prim, vset, selection in selections(view, inspector_root):
            probe.GetPrimAtPath(prim).GetVariantSet(vset).SetVariantSelection(selection)
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(probe))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(probe))
        for prim in probe.Traverse():
            if not prim.IsA(UsdShade.Shader) or UsdShade.Shader(prim).GetImplementationSource() != "sourceAsset":
                continue
            for name in NORMAL_INPUTS:
                held = UsdShade.Shader(prim).GetInput(name)
                if held and held.Get() and not held.GetAttr().GetColorSpace() and (str(prim.GetPath()), name) not in touched:
                    stage.OverridePrim(prim.GetPath()).CreateAttribute(f"inputs:{name}", Sdf.ValueTypeNames.Asset, custom=False).SetColorSpace("raw")
                    touched[(str(prim.GetPath()), name)] = {"shader": str(prim.GetPath()), "input": name, "file": Path(held.Get().path).name}
    layer.Save()
    return {"wrapper": str(out), "inputs": list(touched.values())}


def cmd_rtx(attempt: Path, k: dict[str, Any]) -> int:
    """Re-render the telephoto views through the path tracer as published and with the detail normal maps tagged raw, with the shadow proof's own knobs."""
    import yaml

    from dtlib import allocation, renderstage
    from dtlib import cache as cache_lib

    plan = json.loads((attempt / "outputs" / "plan.json").read_text())
    proof_knobs = {name: entry["value"] for name, entry in yaml.safe_load(Path(plan["proof_knobs"]).read_text())["knobs"].items()}
    granted = allocation.detect()
    print(f"[RSC rtx start] job={granted.job_id} budget_mib={granted.budget_mib} required_mib={proof_knobs['SP_REQUIRED_MIB']} variants={k['rtx_variants']}", flush=True)
    allocation.require(granted, int(proof_knobs["SP_REQUIRED_MIB"]), what="one shadow-proof capture launch")
    rows = []
    for launch in plan["launches"]:
        views = [v for v in launch["views"] if v["name"] in launch["rtx_views"]]
        if not views:
            continue
        for variant in k["rtx_variants"]:
            stage_path = Path(launch["stage"])
            record = None
            if variant == "raw":
                record = raw_wrapper(stage_path, attempt / "outputs" / "stages" / launch["launch"] / "candidate_raw.usda", views, launch.get("variant_prim", plan["inspector_root"]))
                stage_path = Path(record["wrapper"])
                print(f"[RSC rtx wrapper] launch={launch['launch']} tagged={len(record['inputs'])} files={sorted({r['file'] for r in record['inputs']})}", flush=True)
            out_dir = attempt / "outputs" / "rtx" / variant / launch["launch"]
            request_views = [{key: value for key, value in view.items() if key not in ("exposure", "renderer")} for view in views]
            result = renderstage.capture(name=f"rsc_{variant}_{launch['launch']}", stage_path=stage_path, views=request_views, out_dir=out_dir, log_path=out_dir / "capture.log", width=launch["width"], height=launch["height"],
                                         total_spp=launch["total_spp"], knobs=proof_knobs, exposure_mode="fixed", exposure_time_s=float(views[0]["exposure_time_s"]), calibration_view=views[0]["name"],
                                         annotators="rgb,distance_to_camera,normals,semantic_segmentation,instance_segmentation,HdrColor", require_semantic_classes=1, timeout_s=k["capture_timeout_s"],
                                         cache=cache_lib.Cache(attempt / "outputs" / "cache", enabled=True), extra_flags=["--variant-prim", plan["inspector_root"], "--no-fail-on-saturated"])
            rows.append({"launch": launch["launch"], "variant": variant, "views": len(views), "ok": result.ok, "reason": result.reason, "tagged": len(record["inputs"]) if record else 0, "out_dir": str(out_dir)})
            print(f"[RSC rtx launch] launch={launch['launch']} variant={variant} views={len(views)} ok={result.ok} reason={result.reason or 'none'}", flush=True)
            if not result.ok:
                raise RuntimeError(f"RTX capture {variant} {launch['launch']} failed: {result.reason}; log {out_dir / 'capture.log'}")
    atomic_json(attempt / "outputs" / "rtx" / "launches.json", rows)
    print(f"[RSC rtx done] captures={len(rows)}", flush=True)
    return 0


def cmd_raster(attempt: Path, k: dict[str, Any]) -> int:
    """Render every planned view through the arm, one launch per distinct composition, with inspector v3's spot calibration."""
    from pxr import Sdf, Usd, UsdGeom

    from dtlib import materialvariant

    plan = json.loads((attempt / "outputs" / "plan.json").read_text())
    program = PACKAGE_ROOT / "src" / "programs" / "nvdiffrast_capture.py"
    env = {**os.environ, "DT_NVDR_SPOT_CALIBRATION": plan["spot_calibration"], "DT_NVDR_FALLBACK_MATERIALS": k["fallback_materials"], "PYTHONUNBUFFERED": "1"}
    print(f"[RSC raster start] program={program} sha256={sha256(program)[:16]} python={k['raster_python']} calibration={plan['spot_calibration']} fallback={k['fallback_materials']}", flush=True)
    rows = []
    for launch in plan["launches"]:
        prim = launch.get("variant_prim", plan["inspector_root"])
        groups: dict[str, list[dict[str, Any]]] = {}
        for view in launch["views"]:
            key = hashlib.sha256(json.dumps(selections(view, prim)).encode()).hexdigest()[:12]
            groups.setdefault(key, []).append(view)
        # a fixture stage carries plain preview surfaces and no material variants, so only the base lane applies
        lanes = k["arm_lanes"] if launch.get("material_variant", True) else ["preview"]
        for key, views in groups.items():
            stage_dir = attempt / "outputs" / "stages" / "arm" / launch["launch"] / key
            selected_path = stage_dir / "selected.usda"
            if not selected_path.exists():
                stage_dir.mkdir(parents=True, exist_ok=True)
                probe = Usd.Stage.Open(launch["stage"])
                layer = Sdf.Layer.CreateNew(str(selected_path))
                layer.subLayerPaths.append(launch["stage"])
                selected = Usd.Stage.Open(layer)
                UsdGeom.SetStageMetersPerUnit(selected, UsdGeom.GetStageMetersPerUnit(probe))
                UsdGeom.SetStageUpAxis(selected, UsdGeom.GetStageUpAxis(probe))
                for variant_prim, vset, selection in selections(views[0], prim):
                    selected.OverridePrim(variant_prim).GetVariantSets().GetVariantSet(vset).SetVariantSelection(selection)
                layer.Save()
            views_path = stage_dir / "views.json"
            atomic_json(views_path, [{"name": v["name"], "position": v["position"], "look_at": v["look_at"], "up": v.get("up"), "focal_length_mm": v["focal_length_mm"], "horizontal_aperture_mm": v["horizontal_aperture_mm"], "vertical_aperture_mm": v["vertical_aperture_mm"]} for v in views])
            for lane in lanes:
                out_dir = arm_dir(attempt, lane, launch["launch"], key)
                report = out_dir / "nvdiffrast_capture.json"
                if report.exists():
                    print(f"[RSC raster resume] lane={lane} launch={launch['launch']} group={key} views={len(views)} report={report}", flush=True)
                else:
                    if not launch.get("material_variant", True):
                        wrapper = selected_path
                    else:
                        wrapper = stage_dir / f"{lane}.usda"
                        if not wrapper.exists():
                            materialvariant.author_wrapper(selected_path, wrapper, selection="preview", detail_normals=lane == "preview_normals")
                    started = time.perf_counter()
                    out_dir.mkdir(parents=True, exist_ok=True)
                    with (out_dir / "nvdiffrast_capture.log").open("w") as log:
                        code = subprocess.run([k["raster_python"], str(program), "--stage", str(wrapper), "--views", str(views_path), "--out-dir", str(out_dir), "--report", str(report), "--width", str(launch["width"]), "--height", str(launch["height"]),
                                               "--clipping", k["clipping"], "--timed-renders", str(k["timed_renders"])], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                    if code:
                        raise RuntimeError(f"arm launch {lane} {launch['launch']}/{key} exited {code}; log {out_dir / 'nvdiffrast_capture.log'}")
                    print(f"[RSC raster launch] lane={lane} launch={launch['launch']} group={key} views={len(views)} conditions={sorted({condition(v['name']) for v in views})} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
                payload = json.loads(report.read_text())
                rows.extend({"lane": lane, "launch": launch["launch"], "group": key, "view": c["view"], "spots": len(payload["model"].get("spots", [])), "lights": len(payload["scene"]["lights"]), "unmodelled_lights": len(payload["scene"]["unmodelled_lights"]),
                             "implicit": payload["scene"].get("implicit"), "tangent_corners": payload["scene"].get("tangent_corners"), "fallback_materials": len(payload["scene"].get("fallback_materials") or {}), "out_dir": str(out_dir)} for c in payload["captures"])
    atomic_json(attempt / "outputs" / "raster" / "launches.json", rows)
    print(f"[RSC raster done] views={len(rows)} launches={len({(r['lane'], r['launch'], r['group']) for r in rows})} lanes={sorted({r['lane'] for r in rows})}", flush=True)
    return 0


def cmd_compare(attempt: Path, k: dict[str, Any]) -> int:
    """Score every arm frame and every re-rendered reference against each path-traced reference of its view, on the device, in eight-bit levels at the view's own exposure."""
    import csv

    import numpy as np
    import torch

    from dtlib import lanefixtures

    if not torch.cuda.is_available():
        raise RuntimeError("compare reads every frame on the device; run inside a GPU grant")
    device = torch.device("cuda", 0)
    plan = json.loads((attempt / "outputs" / "plan.json").read_text())
    raster_rows = json.loads((attempt / "outputs" / "raster" / "launches.json").read_text())
    arm_dirs = {(r.get("lane", "preview"), r["launch"], r["view"]): Path(r["out_dir"]) for r in raster_rows}
    ratios = {target: float(json.loads(path.read_text())["reference_gain_ratio"]) for target, path in k["certificates"].items()}
    weights = torch.tensor((0.2126, 0.7152, 0.0722), device=device)
    print(f"[RSC compare start] device={torch.cuda.get_device_name(0)} ratios={ratios} lit_level={k['lit_level']} panel_pool={k['panel_pool']}", flush=True)
    from PIL import Image

    panels = attempt / "outputs" / "reports" / "panels"
    panels.mkdir(parents=True, exist_ok=True)
    panel_index: list[dict[str, Any]] = []
    rows = []
    for launch in plan["launches"]:
        sealed_dir = Path(launch.get("sealed_dir") or k["proof_record"] / "attempt" / "outputs" / "cache" / launch["launch"])
        for view in launch["views"]:
            name, exposure = view["name"], view["exposure"]
            camera_gain = lanefixtures.rtx_exposure_gain(float(exposure["exposure_time_s"]), float(exposure["film_iso"]), float(exposure["f_number"]), float(exposure["responsivity"]))
            gain = camera_gain * ratios[launch["target"]]
            labels = json.loads((sealed_dir / f"{name}.labels.json").read_text())["annotators"]["semantic_segmentation"]["idToLabels"]
            semantic = torch.from_numpy(np.load(sealed_dir / f"{name}__semantic_segmentation.npy").astype(np.int64)).to(device)
            background = [int(i) for i, entry in labels.items() if entry.get("class") in ("BACKGROUND", "UNLABELLED")]
            # the inspector's own parts carry the inspector token among their comma-joined classes and are not the target
            inspector = [int(i) for i, entry in labels.items() if "inspector" in str(entry.get("class", "")).split(",")]
            target = ~torch.isin(semantic, torch.tensor(background + inspector or [-1], device=device))
            inspector_pixels = int(torch.isin(semantic, torch.tensor(inspector or [-1], device=device)).sum())
            regions = {"target": target}
            for name_class in k["report_classes"]:
                ids = [int(i) for i, entry in labels.items() if name_class in str(entry.get("class", "")).split(",")]
                if ids:
                    regions[name_class] = torch.isin(semantic, torch.tensor(ids, device=device))
            references = {"sealed": sealed_dir}
            for variant in k["rtx_variants"]:
                path = attempt / "outputs" / "rtx" / variant / launch["launch"]
                if (path / f"{name}__HdrColor.npy").exists():
                    references[variant] = path

            def display(linear: Any, scale: float) -> Any:
                return torch.clamp(torch.round(linear * scale * 255.0), 0, 255).float()

            # the certified reading: the path tracer's HdrColor, which the capture writes after the camera's exposure, as the fixture certificate read it; the stored rgb's encoding changed between capture program revisions
            frames, encodings = {}, {}
            for ref, path in references.items():
                hdr = torch.nan_to_num(torch.from_numpy(np.load(path / f"{name}__HdrColor.npy")[..., :3].astype(np.float64)).to(device)).clamp(min=0.0)
                frames[ref] = display(hdr, 1.0)
                stored = torch.from_numpy(np.load(path / f"{name}__rgb.npy")[..., :3].astype(np.float64)).to(device)
                as_srgb = torch.clamp(torch.round(torch.from_numpy(lanefixtures.srgb_encode(np.clip(hdr.cpu().numpy(), 0.0, 1.0))).to(device) * 255.0), 0, 255)
                encodings[ref] = {"rgb_vs_linear_levels": float((stored - frames[ref]).abs().mean(-1)[target].mean()), "rgb_vs_srgb_levels": float((stored - as_srgb).abs().mean(-1)[target].mean())}
            candidates = {}
            for lane in k["arm_lanes"]:
                if (lane, launch["launch"], name) in arm_dirs:
                    radiance = torch.from_numpy(np.load(arm_dirs[(lane, launch["launch"], name)] / f"{name}__HdrColor.npy")[..., :3].astype(np.float64)).to(device)
                    candidates["arm" if lane == "preview" else f"arm_{lane.removeprefix('preview_')}"] = display(radiance, gain)
            arms = list(candidates)
            candidates.update({f"rtx_{ref}": frame for ref, frame in frames.items() if ref != "sealed"})
            # one panel per view, the references then each arm lane left to right, pooled on the device; its sidecar names the columns
            columns = [*frames, *arms]
            strip = torch.cat([torch.nn.functional.avg_pool2d((frames[c] if c in frames else candidates[c]).permute(2, 0, 1)[None], k["panel_pool"])[0] for c in columns], dim=2)
            panel = panels / f"{launch['launch']}__{name}.png"
            Image.fromarray(strip.round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()).save(panel)
            panel_index.append({"panel": panel.name, "launch": launch["launch"], "view": name, "condition": condition(name), "columns": columns, "pool": k["panel_pool"]})
            for candidate, frame in candidates.items():
                for ref, reference in frames.items():
                    if candidate == f"rtx_{ref}":
                        continue
                    diff = (frame - reference).abs().mean(-1)
                    luma, ref_luma = frame @ weights, reference @ weights
                    for region, mask in regions.items():
                        count = int(mask.sum())
                        lit = mask & (ref_luma >= k["lit_level"])
                        both = lit & (luma >= k["lit_level"])
                        rows.append({"launch": launch["launch"], "kind": launch.get("kind", "scene"), "target": launch["target"], "view": name, "condition": condition(name), "region": region, "candidate": candidate, "reference": ref, "gain": gain, "camera_gain": camera_gain,
                                     "ref_rgb_vs_linear_levels": encodings[ref]["rgb_vs_linear_levels"], "ref_rgb_vs_srgb_levels": encodings[ref]["rgb_vs_srgb_levels"],
                                     "target_pixels": count, "inspector_pixels": inspector_pixels, "mapd_levels_target": float(diff[mask].mean()) if count else float("nan"),
                                     "ref_lit_fraction": float(lit.sum() / max(count, 1)), "lit_fraction": float((mask & (luma >= k["lit_level"])).sum() / max(count, 1)),
                                     "lit_luma_ratio_median": float((luma[both] / ref_luma[both]).median()) if int(both.sum()) else float("nan"), "lit_pixels": int(both.sum()),
                                     "mean_level": float(luma[mask].mean()) if count else float("nan"), "ref_mean_level": float(ref_luma[mask].mean()) if count else float("nan")})
        print(f"[RSC compare launch] launch={launch['launch']} target={launch['target']} views={len(launch['views'])} rows={len(rows)}", flush=True)
    out = attempt / "outputs" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "compare_per_view.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        summary.setdefault((row["target"], row["condition"], row["region"], row["candidate"], row["reference"]), []).append(row)
    table = []
    for (target_name, cond, region, candidate, ref), members in sorted(summary.items()):
        def mean(key: str, members: list[dict[str, Any]] = members) -> float:
            values = [m[key] for m in members if m[key] == m[key]]
            return float(sum(values) / len(values)) if values else float("nan")
        table.append({"target": target_name, "condition": cond, "region": region, "candidate": candidate, "reference": ref, "views": len(members), "mapd_levels_target": mean("mapd_levels_target"), "lit_luma_ratio_median": mean("lit_luma_ratio_median"),
                      "lit_fraction": mean("lit_fraction"), "ref_lit_fraction": mean("ref_lit_fraction"), "mean_level": mean("mean_level"), "ref_mean_level": mean("ref_mean_level"),
                      "ref_rgb_vs_linear_levels": mean("ref_rgb_vs_linear_levels"), "ref_rgb_vs_srgb_levels": mean("ref_rgb_vs_srgb_levels")})
    with (out / "compare_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print("[RSC summary] " + " ".join(f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}" for key, value in row.items()), flush=True)
    atomic_json(out / "summary.json", {"schema": SCHEMA, "config_hash": k["config_hash"], "ratios": ratios, "rows": len(rows), "summary": table})
    atomic_json(panels / "panels.sidecar.json", {"schema": SCHEMA, "reading": "eight-bit display levels: references from HdrColor, the arm from radiance times camera gain times the reference gain ratio", "panels": panel_index,
                                                 "metrics": [{key: row[key] for key in ("launch", "view", "region", "candidate", "reference", "mapd_levels_target", "lit_luma_ratio_median", "lit_fraction", "ref_lit_fraction")} for row in rows]})
    print(f"[RSC compare done] rows={len(rows)} summary={out / 'compare_summary.csv'}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("plan", "rtx", "raster", "compare"))
    parser.add_argument("--attempt", type=Path, required=True)
    args = parser.parse_args(argv)
    k = resolve(registry())
    print(f"[RSC {args.phase}] attempt={args.attempt} config_hash={k['config_hash'][:16]} proof_record={k['proof_record']}", flush=True)
    return {"plan": cmd_plan, "rtx": cmd_rtx, "raster": cmd_raster, "compare": cmd_compare}[args.phase](args.attempt, k)


if __name__ == "__main__":
    sys.exit(main())
