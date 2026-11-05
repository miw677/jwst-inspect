#!/usr/bin/env python3
"""dtkit: Digital Twin toolkit; headless structural validation of a USD stage against the scene contract, with governed allowlists, report checks, JSON reports, and real exit codes."""
import json
import math
import os
import sys
import datetime
import hashlib
from pathlib import Path
import yaml
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf

EXIT_PASS = 0
EXIT_FAIL = 2

def sha256_file(path, chunk_bytes=1 << 20):
    """Return the sha256 hex digest of a file read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_bytes), b""):
            h.update(chunk)
    return h.hexdigest()

def prims_by_class(prims):
    """Map semantic:class values to the prims carrying them."""
    out = {}
    for prim in prims:
        attr = prim.GetAttribute("semantic:class")
        if attr.IsValid() and attr.Get():
            out.setdefault(attr.Get(), []).append(prim)
    return out

def first_radius(prim_lists, class_names):
    """Return the radius attribute of the first prim carrying any of the class names."""
    for cls in class_names:
        for prim in prim_lists.get(cls, []):
            attr = prim.GetAttribute("radius")
            if attr.IsValid() and attr.Get() is not None:
                return float(attr.Get())
    return None

def validate_structural(stage_path, contract, allowlist_classes, allowlist_checks, name, out_dir):
    """Validate one stage against the contract, write the JSON report, and return the exit code."""
    origin_margin = float(os.environ.get("DTKIT_ORIGIN_MARGIN_FRAC", "0.1"))
    checks = []
    def add(check_id, description, ok, measured, allowlisted=False, kind="gate"):
        result = "pass" if ok else ("report" if kind == "report" else ("fail_allowlisted" if allowlisted else "fail"))
        checks.append({"check_id": check_id, "description": description, "measured": str(measured), "kind": kind, "result": result})
    stage = Usd.Stage.Open(str(stage_path))
    add("S01", "stage opens", stage is not None, stage_path)
    if stage is not None:
        req = contract["stage_requirements"]
        up = UsdGeom.GetStageUpAxis(stage)
        mpu = UsdGeom.GetStageMetersPerUnit(stage)
        add("S02", f"up axis is {req['up_axis']}", up == req["up_axis"], up)
        add("S03", f"meters per unit is {req['meters_per_unit']}", math.isclose(mpu, req["meters_per_unit"]), mpu)
        default_prim = stage.GetDefaultPrim()
        add("S04", "default prim authored", bool(default_prim), default_prim.GetName() if default_prim else "none")
        if default_prim:
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            box = cache.ComputeWorldBound(default_prim).ComputeAlignedRange()
            if not box.IsEmpty():
                size = Gf.Vec3d(box.GetSize()).GetLength()
                grown = Gf.Range3d(Gf.Vec3d(box.GetMin()) - Gf.Vec3d(size * origin_margin), Gf.Vec3d(box.GetMax()) + Gf.Vec3d(size * origin_margin))
                add("S05", "origin lies within the default prim bounds (plus margin)", grown.Contains(Gf.Vec3d(0, 0, 0)), f"bounds {box.GetMin()} to {box.GetMax()}")
            else:
                add("S05", "origin lies within the default prim bounds (plus margin)", False, "empty bounds")
        prims = list(stage.Traverse())
        unresolved = 0
        for prim in prims:
            for attr in prim.GetAttributes():
                if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                    value = attr.Get()
                    if isinstance(value, Sdf.AssetPath) and value.path and not value.resolvedPath:
                        unresolved += 1
        add("S06", "zero unresolved asset references", unresolved == 0, f"{unresolved} unresolved", "S06" in allowlist_checks)
        by_class = prims_by_class(prims)
        labeled_count = sum(len(v) for v in by_class.values())
        coverage = labeled_count / max(len(prims), 1)
        add("L01", f"semantic label coverage at or above {contract['label_rules']['component_subtree_coverage_floor']}",
            coverage >= contract["label_rules"]["component_subtree_coverage_floor"], round(coverage, 3), "L01" in allowlist_checks)
        for rule in contract.get("zone_rules", []):
            if rule["rule"] == "keep_out_inside_standoff":
                inner = first_radius(by_class, rule["inner_class_any"])
                outer = first_radius(by_class, rule["outer_class_any"])
                ok = inner is not None and outer is not None and inner < outer
                add(rule["id"], "keep-out radius strictly inside the standoff radius", ok, f"inner {inner} outer {outer}", rule["id"] in allowlist_checks)
            elif rule["rule"] == "corridor_reaches_beyond_standoff":
                outer = first_radius(by_class, rule["outer_class_any"])
                height = None
                for cls in rule["corridor_class_any"]:
                    for prim in by_class.get(cls, []):
                        attr = prim.GetAttribute("height")
                        if attr.IsValid() and attr.Get() is not None:
                            height = float(attr.Get())
                ok = height is not None and outer is not None and height >= outer
                add(rule["id"], "approach corridor reaches at least to the standoff shell", ok, f"corridor height {height} standoff {outer}", rule["id"] in allowlist_checks)
        meshes = [p for p in prims if p.IsA(UsdGeom.Mesh)]
        bound = 0
        unresolved_binding = 0
        for mesh in meshes:
            material, rel = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
            if material and material.GetPrim().IsValid():
                bound += 1
            elif rel and rel.GetTargets():
                unresolved_binding += 1
        binding_fraction = bound / max(len(meshes), 1)
        add("M01", "material binding fraction (reported until scene v1.1)", True, f"{binding_fraction:.3f} bound on {len(meshes)} meshes", kind="report")
        add("M02", "every authored material binding resolves", unresolved_binding == 0, f"{unresolved_binding} unresolved bindings")
        if default_prim:
            refs = contract["report_checks"]["scale_vs_reference"]["reference_dims_m"]
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            box = cache.ComputeWorldBound(default_prim).ComputeAlignedRange()
            largest = max(box.GetSize()) if not box.IsEmpty() else float("nan")
            ratios = {k: round(largest * mpu / v, 3) for k, v in refs.items()}
            add("SC01", "largest extent versus cited reference dims (reported; gates at scene v1.1)", True, f"largest {largest:.2f} units, ratios {ratios}", kind="report")
        allowlisted_failures = sum(1 for c in checks if c["result"] == "fail_allowlisted")
        allowlist_budget = len(contract.get("allowlist", [])) + len(allowlist_checks)
        add("A01", "allowlist growth guard: allowlisted failures within the governed budget", allowlisted_failures <= allowlist_budget, f"{allowlisted_failures} of budget {allowlist_budget}")
        for comp in contract["components"]:
            found = len(by_class.get(comp["class"], []))
            add(f"C-{comp['class']}", f"at least {comp['min_instances']} prims labeled {comp['class']}",
                found >= comp["min_instances"], f"{found} found", comp["class"] in allowlist_classes)
    gate_results = [c["result"] for c in checks if c["kind"] == "gate"]
    verdict = "fail" if "fail" in gate_results else ("expected_gap_smoke_pass" if "fail_allowlisted" in gate_results else "pass")
    report = {"stage": str(stage_path), "name": name, "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "stage_sha256": sha256_file(stage_path), "verdict": verdict, "allowlist": contract.get("allowlist", []), "checks": checks}
    out_path = Path(out_dir) / f"validator_{name}.json"
    tmp = Path(str(out_path) + ".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    os.replace(tmp, out_path)
    print(f"dtkit validate structural {name}: verdict {verdict}, {len(checks)} checks, report {out_path}")
    return EXIT_PASS if verdict != "fail" else EXIT_FAIL

def main():
    """Positional interface: dtkit.py validate structural <stage> <contract_yaml> <out_dir> [allowlist_classes_csv] [allowlist_checks_csv] [name]."""
    if len(sys.argv) < 6 or sys.argv[1] != "validate" or sys.argv[2] != "structural":
        print("usage: dtkit.py validate structural <stage> <contract_yaml> <out_dir> [allowlist_classes_csv] [allowlist_checks_csv] [name]")
        return EXIT_FAIL
    stage, contract_yaml, out_dir = sys.argv[3], sys.argv[4], sys.argv[5]
    allowlist_classes = [s for s in (sys.argv[6].split(",") if len(sys.argv) > 6 else []) if s]
    allowlist_checks = [s for s in (sys.argv[7].split(",") if len(sys.argv) > 7 else []) if s]
    name = sys.argv[8] if len(sys.argv) > 8 else Path(stage).stem
    contract = yaml.safe_load(Path(contract_yaml).read_text())
    return validate_structural(stage, contract, allowlist_classes, allowlist_checks, name, out_dir)

if __name__ == "__main__":
    sys.exit(main())
