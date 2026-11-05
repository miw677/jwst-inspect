#!/usr/bin/env python
"""Derive a corrected scene release from a published version (G1-05, G1-13, G1-14, G1-25 and G1-27; Group 3 item 7, D-apmc5-699 and D-apmc5-702).

A published release keeps its bytes; the derived version differs only where the correction demands. This tool copies
the published version under its new release name and applies one correction: by default it tags raw every MDL
normal-map asset input that carries no colour space, so RTX reads the map as data instead of decoding it as sRGB; with
SDR_CORRECTION=rebind it retargets the material bindings a correction file's rules select. Either way it proves on every
layer that nothing else changed. It then replays every published validation view from its sidecar on the derived release
and on the published one with the same capture code, so the two frame sets differ by the correction alone, and scores both
against each other and against the published frames. Phases run in order inside one GPU grant: derive, render, compare.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from dtlib.config import Registry, as_str_list  # noqa: E402
from dtlib.materials import NORMAL_MAP_INPUTS  # noqa: E402

SCHEMA = "scene_derived_release_v1"
PUBLISHER_FILES = ("PUBLICATION.json", "PUBLICATION_MANIFEST.csv", "REPRODUCE.json")
RENDERS = "validation_renders"
CORRECTION_TEXT = {
    "normal_map_colour_space": {"manifest": "MDL normal-map inputs tagged raw", "change": "every MDL normal-map asset input that carried no colour space is tagged raw; every other byte is the source version's, the root layer renamed"},
    "rebind": {"manifest": "material bindings retargeted by the correction file", "change": "the material bindings the correction file's rules select are retargeted in the layer that authors them; every other byte is the source version's, the root layer renamed"},
}


def registry() -> Registry:
    """The derivation's knobs over the shared pipeline layer, every value overridable as DT_<NAME>."""
    return Registry("scene_derived_release", [PACKAGE_ROOT / "config/common/pipeline.yaml", PACKAGE_ROOT / "config/experiments/scene_derived_release_v1.yaml"])


def resolve(reg: Registry) -> dict[str, Any]:
    """Resolve every parameter once, in one place."""
    k: dict[str, Any] = {}
    k["source"] = Path(str(reg("SDR_SOURCE", "")))
    k["source_name"] = str(reg("SDR_SOURCE_NAME", ""))
    k["release_name"] = str(reg("SDR_RELEASE_NAME", ""))
    k["target"] = str(reg("SDR_TARGET", ""))
    k["variant_set"] = str(reg("SDR_VARIANT_SET", "lighting"))
    k["presets"] = as_str_list(reg("SDR_PRESETS", "", str))
    k["required_mib"] = int(reg("SDR_REQUIRED_MIB", 6800))
    k["capture_workers"] = int(reg("SDR_CAPTURE_WORKERS", 5))
    k["capture_timeout_s"] = float(reg("SDR_CAPTURE_TIMEOUT_S", 7200.0))
    k["changed_level"] = float(reg("SDR_CHANGED_LEVEL", 1.0))
    k["correction"] = str(reg("SDR_CORRECTION", "normal_map_colour_space"))
    k["rebind_spec"] = str(reg("SDR_REBIND_SPEC", ""))
    k["config_hash"] = reg.freeze()
    if k["correction"] not in ("normal_map_colour_space", "rebind"):
        raise ValueError(f"SDR_CORRECTION {k['correction']!r} is neither normal_map_colour_space nor rebind")
    if k["correction"] == "rebind" and not (PACKAGE_ROOT / k["rebind_spec"]).is_file():
        raise FileNotFoundError(f"SDR_REBIND_SPEC {k['rebind_spec']!r} names no correction file under {PACKAGE_ROOT}")
    if not (k["source"] / f"{k['source_name']}.usda").is_file():
        raise FileNotFoundError(f"SDR_SOURCE {k['source']} holds no {k['source_name']}.usda")
    if not k["release_name"] or k["release_name"] == k["source_name"]:
        raise ValueError(f"SDR_RELEASE_NAME {k['release_name']!r} must name a new release, not the source {k['source_name']!r}")
    return k


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_dir(attempt: Path, k: dict[str, Any]) -> Path:
    return attempt / "outputs" / "package" / k["release_name"]


def untagged_normal_inputs(layer: Any) -> list[Any]:
    """Every attribute spec of a layer, variants included, that holds an MDL normal-map asset with no colour space."""
    from pxr import Sdf

    found: list[Any] = []

    def visit(path: Any) -> None:
        spec = layer.GetObjectAtPath(path)
        if isinstance(spec, Sdf.AttributeSpec) and spec.name in {f"inputs:{n}" for n in NORMAL_MAP_INPUTS} and spec.typeName == Sdf.ValueTypeNames.Asset:
            if spec.default and spec.default.path and not (spec.HasInfo("colorSpace") and spec.GetInfo("colorSpace")):
                found.append(spec)

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return found


def tag_text_layer(path: Path, specs: list[Any]) -> list[dict[str, str]]:
    """Add colorSpace = "raw" to each attribute line in a text layer, refusing any line that is not unique or already carries metadata."""
    text = path.read_text(encoding="utf-8")
    rows = []
    for spec in specs:
        name, asset = spec.name, spec.default.path
        pattern = re.compile(rf"^(?P<indent>[ \t]*)asset {re.escape(name)} = @{re.escape(asset)}@[ \t]*$", re.MULTILINE)
        hits = list(pattern.finditer(text))
        if len(hits) != 1:
            raise RuntimeError(f"{path.name}: {len(hits)} lines declare {name} = @{asset}@ without metadata; the text edit needs exactly one")
        indent = hits[0].group("indent")
        line = hits[0].group(0)
        text = text[: hits[0].start()] + f'{line} (\n{indent}    colorSpace = "raw"\n{indent})' + text[hits[0].end():]
        rows.append({"layer": path.name, "path": str(spec.path), "input": name.split(":", 1)[1], "asset": asset})
    path.write_text(text, encoding="utf-8")
    return rows


def prove_only_tags(source: Path, derived: Path, tagged: list[str]) -> None:
    """The derived layer, with the added colour spaces cleared, exports to exactly the source layer's text."""
    from pxr import Sdf

    before, after = Sdf.Layer.OpenAsAnonymous(str(source)), Sdf.Layer.OpenAsAnonymous(str(derived))
    for path in tagged:
        spec = after.GetAttributeAtPath(Sdf.Path(path))
        if spec is None or spec.GetInfo("colorSpace") != "raw":
            raise RuntimeError(f"{derived.name}: {path} is not tagged raw after the edit")
        spec.ClearInfo("colorSpace")
    if before.ExportToString() != after.ExportToString():
        raise RuntimeError(f"{derived.name}: the layer differs from {source.name} beyond the colour-space tags")


def retarget(spec: Any, old: str, new: str) -> bool:
    """Replace one target path in whichever list op item list holds it, keeping the list form; True when it held the old path."""
    from pxr import Sdf

    ops = spec.targetPathList
    for name in ("explicitItems", "prependedItems", "appendedItems", "addedItems"):
        items = list(getattr(ops, name))
        if Sdf.Path(old) in items:
            # the list editor is a proxy onto the spec, so assigning its items edits the layer
            setattr(ops, name, [Sdf.Path(new) if p == Sdf.Path(old) else p for p in items])
            return True
    return False


def selected_bindings(stage: Any, rule: dict[str, Any]) -> list[Any]:
    """Every mesh or geometry subset a rule selects: of its class, from a source prim under one of its components, bound to its from material."""
    from pxr import UsdShade

    hits = []
    for prim in stage.Traverse():
        if prim.GetTypeName() not in ("Mesh", "GeomSubset"):
            continue
        mesh = prim if prim.GetTypeName() == "Mesh" else prim.GetParent()
        label = mesh.GetAttribute("semantic:class")
        if not label or label.Get() != rule["class"]:
            continue
        sources = [str(s.path) + "/" for s in mesh.GetPrimStack() if Path(s.layer.identifier).name == rule["source_layer"]]
        if not sources or not any(f"/{c}/" in sources[0] for c in rule["source_components"]):
            continue
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if material and str(material.GetPath()) == rule["from_material"]:
            hits.append(prim)
    return hits


def apply_rebinds(source: Path, out: Path, k: dict[str, Any]) -> list[dict[str, str]]:
    """Retarget, in the package layer that authors it, every binding the correction file's rules select, and prove each changed layer differs by those targets alone."""
    import yaml
    from pxr import Sdf, Usd, UsdShade

    spec_path = PACKAGE_ROOT / k["rebind_spec"]
    rules = yaml.safe_load(spec_path.read_text(encoding="utf-8"))["rules"]
    stage = Usd.Stage.Open(str(out / f"{k['release_name']}.usda"))
    rows: list[dict[str, str]] = []
    for rule in rules:
        hits = selected_bindings(stage, rule)
        if not hits:
            raise RuntimeError(f"{spec_path.name}: a rule for {rule['class']} under {rule['source_components']} selects no binding to {rule['from_material']}")
        for prim in hits:
            rel = prim.GetRelationship("material:binding")
            local = [s for s in rel.GetPropertyStack(Usd.TimeCode.Default()) if Path(s.layer.realPath).is_relative_to(out)]
            if not local or not retarget(local[0], rule["from_material"], rule["to_material"]):
                raise RuntimeError(f"{prim.GetPath()}: no package layer authors its binding to {rule['from_material']}")
            rows.append({"layer": str(Path(local[0].layer.realPath).relative_to(out)), "path": str(local[0].path), "from": rule["from_material"], "to": rule["to_material"], "prim": str(prim.GetPath())})
            print(f"[SDR derive rebind] prim={prim.GetPath()} layer={rows[-1]['layer']} {rule['from_material'].rsplit('/', 1)[-1]} -> {rule['to_material'].rsplit('/', 1)[-1]}", flush=True)
    for layer_rel in sorted({r["layer"] for r in rows}):
        layer = Sdf.Layer.FindOrOpen(str(out / layer_rel))
        layer.Save()
        before, after = Sdf.Layer.OpenAsAnonymous(str(source / layer_rel)), Sdf.Layer.OpenAsAnonymous(str(out / layer_rel))
        for row in (r for r in rows if r["layer"] == layer_rel):
            if not retarget(after.GetRelationshipAtPath(Sdf.Path(row["path"])), row["to"], row["from"]):
                raise RuntimeError(f"{layer_rel}: {row['path']} does not target {row['to']} after the edit")
        if before.ExportToString() != after.ExportToString():
            raise RuntimeError(f"{layer_rel}: the layer differs from the source beyond the retargeted bindings")
        print(f"[SDR derive layer] layer={layer_rel} rebound={sum(r['layer'] == layer_rel for r in rows)} proof=only_binding_targets", flush=True)
    stage = Usd.Stage.Open(str(out / f"{k['release_name']}.usda"))
    for row in rows:
        material, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(row["prim"])).ComputeBoundMaterial()
        if not material or str(material.GetPath()) != row["to"]:
            raise RuntimeError(f"{row['prim']} resolves to {material.GetPath() if material else None}, not {row['to']}, after the edit")
    return [{**r, "source_sha256": sha256(source / r["layer"]), "derived_sha256": sha256(out / r["layer"])} for r in rows]


def apply_normal_map_tags(source: Path, out: Path) -> list[dict[str, str]]:
    """Tag raw every untagged MDL normal-map input in the copied layers and prove each changed layer differs by those tags alone."""
    from pxr import Sdf

    tagged: list[dict[str, str]] = []
    for layer_path in sorted(out.rglob("*.usd*")):
        layer = Sdf.Layer.FindOrOpen(str(layer_path))
        specs = untagged_normal_inputs(layer)
        if not specs:
            continue
        original = source / layer_path.relative_to(out)
        if layer_path.suffix == ".usda":
            rows = tag_text_layer(layer_path, specs)
        else:
            rows = [{"layer": layer_path.name, "path": str(s.path), "input": s.name.split(":", 1)[1], "asset": s.default.path} for s in specs]
            for spec in specs:
                spec.SetInfo("colorSpace", "raw")
            layer.Save()
        Sdf.Layer.FindOrOpen(str(layer_path)).Reload(force=True)
        prove_only_tags(original, layer_path, [r["path"] for r in rows])
        tagged += [{**r, "source_sha256": sha256(original), "derived_sha256": sha256(layer_path)} for r in rows]
        print(f"[SDR derive layer] layer={layer_path.relative_to(out)} tagged={len(rows)} inputs={sorted(r['asset'] for r in rows)} proof=only_colour_space", flush=True)
    return tagged


def cmd_derive(attempt: Path, k: dict[str, Any]) -> int:
    """Copy the published version under its new name, apply the configured correction, and prove nothing else changed."""
    from pxr import Usd, UsdShade

    started = time.perf_counter()
    source, out = k["source"], package_dir(attempt, k)
    if out.exists():
        shutil.rmtree(out)
    files = sorted(p for p in source.rglob("*") if p.is_file() and p.relative_to(source).parts[0] not in (RENDERS, *PUBLISHER_FILES))
    print(f"[SDR derive start] source={source} files={len(files)} release={k['release_name']} correction={k['correction']} out={out}", flush=True)
    for path in files:
        rel = path.relative_to(source)
        rel = Path(f"{k['release_name']}.usda") if rel == Path(f"{k['source_name']}.usda") else rel
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out / rel)
    corrections = apply_rebinds(source, out, k) if k["correction"] == "rebind" else apply_normal_map_tags(source, out)
    stage = Usd.Stage.Open(str(out / f"{k['release_name']}.usda"))
    published = Usd.Stage.Open(str(source / f"{k['source_name']}.usda"))
    errors = [str(e) for e in stage.GetCompositionErrors()]
    if errors:
        raise RuntimeError(f"derived release composes with {len(errors)} errors: {errors[:3]}")
    remaining = [] if k["correction"] == "rebind" else [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdShade.Shader) for n in NORMAL_MAP_INPUTS if UsdShade.Shader(p).GetInput(n) and UsdShade.Shader(p).GetInput(n).Get() and UsdShade.Shader(p).GetInput(n).GetAttr().GetColorSpace() != "raw"]
    prims, prims_published = [str(p.GetPath()) for p in stage.TraverseAll()], [str(p.GetPath()) for p in published.TraverseAll()]
    if remaining or prims != prims_published:
        raise RuntimeError(f"derived release check failed: untagged={remaining[:3]} prims={len(prims)} published={len(prims_published)}")
    record = {"schema": SCHEMA, "source": str(source), "source_name": k["source_name"], "release_name": k["release_name"], "source_manifest_sha256": sha256(source / "PUBLICATION_MANIFEST.csv"),
              "correction": k["correction"], "correction_spec": k["rebind_spec"] or None, "corrections": corrections, "tagged": corrections if k["correction"] == "normal_map_colour_space" else [],
              "copied_files": len(files), "composition_errors": 0, "prims": len(prims), "prims_match_source": True, "config_hash": k["config_hash"], "elapsed_s": round(time.perf_counter() - started, 2)}
    atomic_json(attempt / "outputs" / "derive.json", record)
    print(f"[SDR derive done] correction={k['correction']} changes={len(corrections)} layers={len({t['layer'] for t in corrections})} prims={len(prims)} composition_errors=0 record={attempt / 'outputs' / 'derive.json'} elapsed_s={record['elapsed_s']}", flush=True)
    return 0


def layer_values(layers: list[Path]) -> dict[str, Any]:
    """Every knob the validation stage's layers declare, later layers and DT_<NAME> overriding earlier ones, as its notebook resolves them."""
    import yaml

    values: dict[str, Any] = {}
    for layer in layers:
        for name, entry in (yaml.safe_load(layer.read_text(encoding="utf-8")) or {}).get("knobs", {}).items():
            values[name] = entry.get("value") if isinstance(entry, dict) else entry
    reg = Registry("validation_renders", layers)
    for name, value in values.items():
        if name != "RUN_MODE":
            reg(name, value)
    return reg.values()


def lighting_prim(stage_path: Path, variant_set: str) -> str:
    """The prim that carries the release's lighting variant set."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(stage_path))
    holders = [str(p.GetPath()) for p in stage.Traverse() if p.GetVariantSets().HasVariantSet(variant_set)]
    if len(holders) != 1:
        raise RuntimeError(f"{stage_path.name}: {len(holders)} prims carry the {variant_set} variant set")
    return holders[0]


def preset_wrapper(root: Path, out: Path, prim: str, variant_set: str, selection: str) -> Path:
    """A layer over a release root that selects one lighting preset, as the validation renders did."""
    from pxr import Sdf, Usd, UsdGeom

    out.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(out))
    layer.subLayerPaths.append(str(root))
    stage = Usd.Stage.Open(layer)
    base = Usd.Stage.Open(str(root))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(base))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(base))
    stage.SetDefaultPrim(stage.GetPrimAtPath(base.GetDefaultPrim().GetPath()))
    stage.OverridePrim(prim).GetVariantSet(variant_set).SetVariantSelection(selection)
    layer.Save()
    return out


def wrapper_selection(sidecar: dict[str, Any], variant_set: str) -> str | None:
    """The preset a sidecar's stage selects when that stage is a derived release's preset wrapper, which carries the selection instead of the view."""
    from pxr import Sdf

    if sidecar.get("variant") or not sidecar.get("stage") or not Path(sidecar["stage"]).is_file():
        return None
    layer = Sdf.Layer.OpenAsAnonymous(sidecar["stage"])
    selections: set[str] = set()

    def visit(path: Any) -> None:
        if not path.IsPrimPath():
            return
        spec = layer.GetPrimAtPath(path)
        if spec and variant_set in spec.variantSelections:
            selections.add(spec.variantSelections[variant_set])

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return next(iter(selections)) if len(selections) == 1 else None


def cmd_render(attempt: Path, k: dict[str, Any]) -> int:
    """Replay every published validation view from its sidecar on the derived and the published release with one capture code."""
    from dtlib import allocation, renderstage
    from dtlib import cache as cache_lib

    granted = allocation.detect()
    allocation.require(granted, k["required_mib"] * k["capture_workers"], what=f"{k['capture_workers']} concurrent validation capture launches")
    validation_knobs = layer_values([PACKAGE_ROOT / "config/common/pipeline.yaml", PACKAGE_ROOT / f"config/targets/{k['target']}/target.yaml", PACKAGE_ROOT / "config/experiments/validation_renders_v1.yaml"])
    source_root, derived_root = k["source"] / f"{k['source_name']}.usda", package_dir(attempt, k) / f"{k['release_name']}.usda"
    prim = lighting_prim(source_root, k["variant_set"])
    presets = sorted(d.name for d in (k["source"] / RENDERS).iterdir() if d.is_dir() and (not k["presets"] or d.name in k["presets"]))
    print(f"[SDR render start] job={granted.job_id} budget_mib={granted.budget_mib} required_mib={k['required_mib']} workers={k['capture_workers']} presets={presets} lighting_prim={prim}", flush=True)
    requests: dict[str, dict[str, Any]] = {}
    meta: dict[str, dict[str, Any]] = {}
    for preset in presets:
        published = k["source"] / RENDERS / preset
        report = json.loads((published / "capture_report.json").read_text())
        sidecars = [json.loads(p.read_text()) for p in sorted(published.glob("*.sidecar.json"))]
        first = sidecars[0]
        if any(s["variant"] != {"set": k["variant_set"], "selection": preset} and wrapper_selection(s, k["variant_set"]) != preset for s in sidecars):
            raise RuntimeError(f"{preset}: a sidecar selects another lighting preset than its folder")
        if len({s["exposure"]["exposure_time_s"] for s in sidecars}) != 1:
            raise RuntimeError(f"{preset}: the sidecars carry several exposure times; a fixed replay needs the one exposure the set was rendered at")
        calibration_view = report["exposure"]["calibration_view"]
        views = [{"name": s["view"], "position": s["position"], "look_at": s["look_at"], "focal_length_mm": s["focal_length_mm"], "horizontal_aperture_mm": s["horizontal_aperture_mm"], **({"up": s["up"]} if s.get("up") else {})} for s in sidecars]
        knobs = {**validation_knobs, "EXPOSURE_TONEMAP_OP": first["exposure"]["tonemap_op"], "EXPOSURE_FILM_ISO": first["exposure"]["film_iso"], "EXPOSURE_F_NUMBER": first["exposure"]["f_number"],
                 "EXPOSURE_RESPONSIVITY": first["exposure"]["responsivity"], "EXPOSURE_SRGB_TO_GAMMA": first["exposure"]["srgb_to_gamma"], "RENDER_DENOISER": bool(first["denoiser"])}
        for lane, root, out_dir in (("derived", derived_root, package_dir(attempt, k) / RENDERS / preset), ("published", source_root, attempt / "outputs" / "published_replay" / preset)):
            wrapper = preset_wrapper(root, attempt / "outputs" / "stages" / lane / f"{preset}.usda", prim, k["variant_set"], preset)
            name = f"sdr_{lane}_{preset}"
            requests[name] = {"name": name, "stage_path": wrapper, "views": views, "out_dir": out_dir, "log_path": attempt / "logs" / f"capture_{lane}_{preset}.log",
                              "width": int(first["width"]), "height": int(first["height"]), "total_spp": int(first["total_spp"]), "knobs": knobs, "render_category": report.get("render_category", "presentation"),
                              "exposure_mode": "fixed", "exposure_time_s": float(first["exposure"]["exposure_time_s"]), "exposure_scope": "set", "calibration_view": calibration_view, "annotators": ",".join(first["buffers"]),
                              "timeout_s": k["capture_timeout_s"], "cache": cache_lib.Cache(attempt / "outputs" / "cache", enabled=True), "cache_family": SCHEMA}
            meta[name] = {"preset": preset, "lane": lane, "views": len(views), "calibration_view": calibration_view, "exposure_time_s": first["exposure"]["exposure_time_s"], "out_dir": str(out_dir)}
    results = renderstage.capture_many(requests, workers=k["capture_workers"])
    rows = [{**meta[name], "ok": result.ok, "reason": result.reason} for name, result in results.items()]
    for row in rows:
        print(f"[SDR render launch] preset={row['preset']} lane={row['lane']} views={row['views']} calibration_view={row['calibration_view']} exposure_time_s={row['exposure_time_s']} ok={row['ok']} reason={row['reason'] or 'none'}", flush=True)
    atomic_json(attempt / "outputs" / "render.json", rows)
    failed = [row for row in rows if not row["ok"]]
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(rows)} captures failed: {[(r['preset'], r['lane'], r['reason']) for r in failed]}")
    print(f"[SDR render done] launches={len(rows)}", flush=True)
    return 0


def level_stats(a: Any, b: Any, changed_level: float) -> dict[str, float]:
    """Mean and largest absolute eight-bit difference over the colour channels, and the share of pixels moved past the changed level."""
    import numpy as np

    d = np.abs(a[..., :3].astype(np.int16) - b[..., :3].astype(np.int16))
    return {"mapd_levels": float(d.mean()), "max_levels": int(d.max()), "changed_fraction": float((d.max(axis=-1) > changed_level).mean())}


def cmd_compare(attempt: Path, k: dict[str, Any]) -> int:
    """Score the derived frames against the published release replayed by the same code, and that replay against the published frames."""
    import numpy as np

    out = package_dir(attempt, k)
    rows = []
    for preset_dir in sorted((out / RENDERS).iterdir()):
        for sidecar in sorted(preset_dir.glob("*.sidecar.json")):
            view = json.loads(sidecar.read_text())["view"]
            frames = {lane: np.load(base / preset_dir.name / f"{view}__rgb.npy") for lane, base in (("derived", out / RENDERS), ("replay", attempt / "outputs" / "published_replay"), ("published", k["source"] / RENDERS))}
            depth = {lane: np.load(base / preset_dir.name / f"{view}__distance_to_camera.npy") for lane, base in (("derived", out / RENDERS), ("replay", attempt / "outputs" / "published_replay"))}
            finite = np.isfinite(depth["derived"]) & np.isfinite(depth["replay"])
            row = {"preset": preset_dir.name, "view": view, "depth_max_abs_m": float(np.abs(depth["derived"][finite] - depth["replay"][finite]).max()) if finite.any() else 0.0}
            row.update({f"tags_{key}": v for key, v in level_stats(frames["derived"], frames["replay"], k["changed_level"]).items()})
            row.update({f"replay_{key}": v for key, v in level_stats(frames["replay"], frames["published"], k["changed_level"]).items()})
            rows.append(row)
            print(f"[SDR compare view] preset={row['preset']} view={view} tags_mapd={row['tags_mapd_levels']:.4f} tags_changed={row['tags_changed_fraction']:.4f} replay_mapd={row['replay_mapd_levels']:.4f} depth_max_abs_m={row['depth_max_abs_m']:.3g}", flush=True)
    reports = attempt / "outputs" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    with (reports / "compare.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {key: {"mean": float(np.mean([r[key] for r in rows])), "max": float(np.max([r[key] for r in rows]))} for key in rows[0] if key not in ("preset", "view")}
    write_release_records(attempt, k, summary)
    atomic_json(reports / "summary.json", {"schema": SCHEMA, "views": len(rows), "summary": summary})
    print(f"[SDR compare done] views={len(rows)} tags_mapd_mean={summary['tags_mapd_levels']['mean']:.4f} replay_mapd_mean={summary['replay_mapd_levels']['mean']:.4f} depth_max_abs_m={summary['depth_max_abs_m']['max']:.3g} report={reports / 'compare.csv'}", flush=True)
    return 0


def write_release_records(attempt: Path, k: dict[str, Any], summary: dict[str, Any]) -> None:
    """The derived release's asset manifest and derivation record, from the published manifest and the files this run wrote."""
    out, source = package_dir(attempt, k), k["source"]
    derive = json.loads((attempt / "outputs" / "derive.json").read_text())
    run_id = json.loads((attempt / "attempt.json").read_text())["attempt_id"]
    corrections = derive.get("corrections", derive["tagged"])
    changed = {Path(t["layer"]).name for t in corrections}
    described = CORRECTION_TEXT[derive.get("correction", "normal_map_colour_space")]
    with (source / "asset_manifest.csv").open(encoding="utf-8") as handle:
        published = list(csv.DictReader(handle))
    fields = list(published[0])
    rows = []
    for row in published:
        path = row["path"]
        if path.startswith(f"{RENDERS}/") or path == "asset_manifest.csv":
            continue
        new = f"{k['release_name']}.usda" if path == f"{k['source_name']}.usda" else path
        if Path(new).name in changed or new != path:
            row = {**row, "path": new, "bytes": str((out / new).stat().st_size), "sha256": sha256(out / new), "source": f"derived by attempt {run_id} from {k['source_name']} {path}: {described['manifest']}"}
        rows.append(row)
    template = next(r for r in published if r["path"].startswith(f"{RENDERS}/"))
    for path in sorted(p for p in (out / RENDERS).rglob("*") if p.is_file()):
        rel = str(path.relative_to(out))
        rows.append({**template, "path": rel, "bytes": str(path.stat().st_size), "sha256": sha256(path), "source": f"rendered by attempt {run_id} from {k['release_name']}, replaying the {k['source_name']} validation sidecars"})
    with (out / "asset_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(out / "DERIVATION.json", {"schema": SCHEMA, "release": k["release_name"], "derived_from": k["source_name"], "source_version": str(source), "source_manifest_sha256": derive["source_manifest_sha256"],
                                          "change": described["change"], "correction": derive.get("correction", "normal_map_colour_space"), "correction_spec": derive.get("correction_spec"),
                                          "tagged_inputs": derive["tagged"], "corrections": corrections, "prims_match_source": derive["prims_match_source"], "composition_errors": derive["composition_errors"],
                                          "validation_renders": "replayed from the source sidecars by this attempt; the source's own acceptance_report.json is carried unchanged as the gate this derivation inherits",
                                          "comparison": summary, "attempt": run_id})
    commit = subprocess.run(["git", "-C", str(PACKAGE_ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    published_reproduce = json.loads((source / "REPRODUCE.json").read_text())
    knobs = f"DT_SDR_SOURCE={source} DT_SDR_SOURCE_NAME={k['source_name']} DT_SDR_RELEASE_NAME={k['release_name']} DT_SDR_TARGET={k['target']}" + (f" DT_SDR_CORRECTION=rebind DT_SDR_REBIND_SPEC={k['rebind_spec']}" if k["correction"] == "rebind" else "")
    atomic_json(out / "REPRODUCE.json", {
        "schema": "jwst-asset-reproduce-v1", "repository": "jwst-inspect/jwst_inspect", "commit": commit,
        "entry_point": f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && A=$(python tools/allocate_attempt.py --study reuse_reproduction --experiment {SCHEMA} --input {source / 'PUBLICATION_MANIFEST.csv'} | tail -1) && {knobs} DT_ATTEMPT_ROOT=$A sbatch --comment=\"$(jwst-gpu-plan comment <plan.json>)\" sbatch/run_scene_derived_release.sbatch; the release is outputs/package/{k['release_name']}",
        "environment": "kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; Isaac Sim container /data/shared/containers/isaac-sim-6.1.0.sqsh; Python 3.11",
        "inputs": [{"path": str(source / "PUBLICATION_MANIFEST.csv"), "sha256": derive["source_manifest_sha256"]}, *published_reproduce.get("inputs", [])],
        "run_record": f"/data/groups/digital_twin/records/runs/reuse_reproduction/{run_id}",
    })
    print(f"[SDR records] manifest_rows={len(rows)} changed_layers={sorted(changed)} derivation={out / 'DERIVATION.json'} commit={commit[:12]}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("phase", choices=["derive", "render", "compare"])
    parser.add_argument("--attempt", required=True, type=Path)
    args = parser.parse_args(argv)
    k = resolve(registry())
    commit = subprocess.run(["git", "-C", str(PACKAGE_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"[SDR {args.phase}] attempt={args.attempt} config_hash={k['config_hash'][:16]} commit={commit[:12]} source={k['source']} release={k['release_name']}", flush=True)
    return {"derive": cmd_derive, "render": cmd_render, "compare": cmd_compare}[args.phase](args.attempt, k)


if __name__ == "__main__":
    sys.exit(main())
