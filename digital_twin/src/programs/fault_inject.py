"""Author a G1-24 visual fault variant from the fault registry as an override layer over a published target stage, with its truth record, or survey how finely each damageable class is tessellated."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

SURVEY_COLUMNS = ("semantic_class", "meshes", "faces_median", "area_m2_median", "face_edge_m_p05", "face_edge_m_median", "face_edge_m_p95", "stage", "stage_sha256")
PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _package_path(value: str | Path) -> Path:
    """A registry path resolved against the package root when it is relative, so the program runs from any directory."""
    path = Path(value)
    return path if path.is_absolute() else PACKAGE_ROOT / path


def _recorded_path(value: str | Path) -> str:
    """A path as a record names it: package-relative inside the package, so a published record carries no private clone root."""
    path = Path(value).resolve()
    return str(path.relative_to(PACKAGE_ROOT)) if path.is_relative_to(PACKAGE_ROOT) else str(path)


def bound_material_name(prim) -> str | None:
    """The name of the material a mesh is bound to, the material family the appearance layers author."""
    from pxr import UsdShade

    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    return material.GetPath().name if material else None


def selected_meshes(stage, selector: dict):
    """Meshes whose semantic class is one of the selector's classes and, when it names material families, whose bound material is one of them."""
    from pxr import UsdGeom

    classes = set(selector.get("semantic_classes") or [])
    materials = set(selector.get("material_families") or [])
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        attr = prim.GetAttribute("semantics:labels:class")
        labels = attr.Get() if attr else None
        if labels and classes.intersection(labels) and (not materials or bound_material_name(prim) in materials):
            yield prim


def _classed_meshes(stage, semantic_class: str):
    yield from selected_meshes(stage, {"semantic_classes": [semantic_class]})


def _selector(token: str) -> dict:
    """A survey token `class` or `class:material` as a site selector."""
    semantic_class, _, material = token.partition(":")
    return {"semantic_classes": [semantic_class], "material_families": [material] if material else []}


def face_geometry(prim, xform_cache) -> tuple[np.ndarray, np.ndarray]:
    """World-space centroid and area of every face of a mesh, fan-triangulated."""
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    matrix = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
    world = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]
    centroids = np.empty((len(counts), 3))
    areas = np.empty(len(counts))
    start = 0
    for face, count in enumerate(counts):
        corners = world[indices[start:start + count]]
        start += count
        centroids[face] = corners.mean(axis=0)
        areas[face] = sum(0.5 * np.linalg.norm(np.cross(corners[k] - corners[0], corners[k + 1] - corners[0])) for k in range(1, count - 1))
    return centroids, areas


def survey(stage_path: Path, classes: list[str], out: Path) -> Path:
    """Per damageable class, how many meshes carry it and how finely they are tessellated, written as a table with a sidecar."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(stage_path))
    cache = UsdGeom.XformCache()
    digest = _sha256(stage_path)
    rows = []
    for semantic_class in classes:
        faces, areas, edges = [], [], []
        for prim in selected_meshes(stage, _selector(semantic_class)):
            _, face_areas = face_geometry(prim, cache)
            faces.append(len(face_areas))
            areas.append(face_areas.sum())
            edges.append(float(np.sqrt(2.0 * np.median(face_areas))))
        rows.append({
            "semantic_class": semantic_class, "meshes": len(faces), "faces_median": float(np.median(faces)), "area_m2_median": float(np.median(areas)),
            "face_edge_m_p05": float(np.percentile(edges, 5)), "face_edge_m_median": float(np.median(edges)), "face_edge_m_p95": float(np.percentile(edges, 95)),
            "stage": str(stage_path), "stage_sha256": digest,
        })
        print(f"[FAULT survey] class={semantic_class} meshes={len(faces)} face_edge_median_m={rows[-1]['face_edge_m_median']:.4f}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SURVEY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    sidecar = {"generated_by": "python -m programs.fault_inject survey", "stage": str(stage_path), "stage_sha256": digest, "classes": classes, "table_sha256": _sha256(out), "rule": "face edge is the square root of twice a face's area, the leg of the equivalent right triangle"}
    out.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return out


def _band(size_m: float, bands: dict) -> str | None:
    for name, band in bands.items():
        if band["min_size_m"] <= size_m < band["max_size_m"]:
            return name
    return None


def inject(registry_path: Path, family_id: str, severity: str, seed: int, stage_path: Path, out_dir: Path) -> dict:
    """Author one visual variant: a seeded patch of faces on one mesh of the family's class turned into holes, sized inside the requested severity band, over the published stage."""
    from pxr import Sdf, Usd, UsdGeom

    registry = yaml.safe_load(Path(registry_path).read_text(encoding="utf-8"))
    family = registry["families"]["visual"][family_id]
    if family["injection"]["status"] != "implemented":
        raise SystemExit(f"family {family_id} injection is {family['injection']['status']}: {family['injection'].get('reason', '')}")
    if family["injection"]["program"] != "src/programs/fault_inject.py":
        raise SystemExit(f"family {family_id} is authored by {family['injection']['program']} through {family['injection'].get('entrypoint')}, not by face holes")
    bands = registry["severity_bands"]
    selector = family.get("site_selector") or {"semantic_classes": [family["semantic_class"]]}
    band = bands[severity]
    rng = np.random.default_rng([int(registry["seed_base"]), int(seed), int(hashlib.sha256(f"{family_id}:{severity}".encode()).hexdigest()[:8], 16)])
    target_size = float(rng.uniform(band["min_size_m"], band["max_size_m"]))
    stage = Usd.Stage.Open(str(stage_path))
    cache = UsdGeom.XformCache()
    min_faces = int(family["injection"]["min_faces_in_patch"])
    candidates = []
    for prim in selected_meshes(stage, selector):
        centroids, areas = face_geometry(prim, cache)
        edge = float(np.sqrt(2.0 * np.median(areas)))
        if areas.sum() >= target_size**2 and target_size / max(edge, 1e-9) >= np.sqrt(min_faces):
            candidates.append((str(prim.GetPath()), centroids, areas))
    if not candidates:
        raise SystemExit(f"no {family['semantic_class']} mesh is tessellated finely enough for a {target_size:.4f} m {severity} patch of at least {min_faces} faces")
    low, high = band["min_size_m"] ** 2, band["max_size_m"] ** 2
    chosen = None
    for attempt in range(int(family["injection"]["max_attempts"])):
        path, centroids, areas = candidates[int(rng.integers(len(candidates)))]
        seed_face = int(rng.integers(len(areas)))
        order = np.argsort(np.linalg.norm(centroids - centroids[seed_face], axis=1), kind="stable")
        cumulative = np.cumsum(areas[order])
        inside = np.flatnonzero((cumulative >= low) & (cumulative < high) & (np.arange(1, len(cumulative) + 1) >= min_faces))
        if inside.size:
            chosen = (path, centroids, areas, order, int(inside[np.argmin(np.abs(cumulative[inside] - target_size**2))]) + 1, attempt)
            break
    if chosen is None:
        raise SystemExit(f"no seeded patch of {family['semantic_class']} faces fell inside the {severity} band in {family['injection']['max_attempts']} attempts")
    path, centroids, areas, order, count, attempt = chosen
    holes = np.sort(order[:count])
    removed_area = float(areas[holes].sum())
    size = float(np.sqrt(removed_area))
    achieved = _band(size, bands)
    out_dir.mkdir(parents=True, exist_ok=True)
    override_path = out_dir / "fault_override.usda"
    layer = Sdf.Layer.CreateNew(str(override_path))
    override = Usd.Stage.Open(layer)
    mesh = UsdGeom.Mesh(override.OverridePrim(path))
    mesh.CreateHoleIndicesAttr().Set([int(i) for i in holes])
    layer.Save()
    root_path = out_dir / "damaged_target.usda"
    root = Sdf.Layer.CreateNew(str(root_path))
    root.subLayerPaths = ["./fault_override.usda", os.path.relpath(stage_path, out_dir) if not Path(stage_path).is_absolute() else str(stage_path)]
    root.defaultPrim = stage.GetDefaultPrim().GetName()
    root.Save()
    footprint_table = _package_path(registry["observability"]["footprint_table"])
    if not footprint_table.is_file():
        raise SystemExit(f"footprint table {footprint_table} does not exist")
    with footprint_table.open(encoding="utf-8") as handle:
        footprint = list(csv.DictReader(handle))
    resolvable_at = [float(r["range_m"]) for r in footprint if size >= float(r["resolvable_m"])]
    truth = {
        "schema": "fault_truth_v1", "registry": _recorded_path(registry_path), "registry_sha256": _sha256(registry_path), "family": family_id, "kind": family["kind"],
        "severity_requested": severity, "severity_achieved": achieved, "seed": int(seed), "target_stage": str(stage_path), "target_stage_sha256": _sha256(stage_path),
        "prim": path, "patch_attempt": attempt, "hole_face_indices": [int(i) for i in holes], "faces_removed": int(count), "removed_area_m2": removed_area, "characteristic_size_m": size,
        "centroid_world_m": [float(v) for v in centroids[holes].mean(axis=0)], "semantic_class": str(stage.GetPrimAtPath(path).GetAttribute("semantics:labels:class").Get()[0]),
        "material_family": bound_material_name(stage.GetPrimAtPath(path)),
        "resolvable_at_ranges_m": resolvable_at, "below_resolution_at_ranges_m": [float(r["range_m"]) for r in footprint if size < float(r["resolvable_m"])],
        "truth_access": registry["truth_access"]["register_field"], "override": override_path.name, "damaged_root": root_path.name,
        "authored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "fault_truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    print(f"[FAULT inject] family={family_id} severity={severity}->{achieved} seed={seed} prim={path} faces={count} size_m={size:.4f} out={out_dir}", flush=True)
    return truth


def command(registry_path: Path, family_id: str, severity: str, seed: int, horizon_s: float, out_dir: Path) -> dict:
    """Write one temporal fault command, the causal parameter, onset and duration the runtime applies, which is also its truth record."""
    registry = yaml.safe_load(Path(registry_path).read_text(encoding="utf-8"))
    family = registry["families"]["temporal"][family_id]
    band = family["bands"][severity]
    rng = np.random.default_rng([int(registry["seed_base"]), int(seed), int(hashlib.sha256(f"{family_id}:{severity}".encode()).hexdigest()[:8], 16)])
    onset = float(rng.uniform(family["onset"]["min_fraction"], family["onset"]["max_fraction"])) * horizon_s
    duration = min(float(rng.uniform(family["duration"]["min_fraction"], family["duration"]["max_fraction"])) * horizon_s, horizon_s - onset)
    value = float(rng.uniform(band["min"], band["max"]))
    record = {
        "schema": "fault_command_v1", "registry": _recorded_path(registry_path), "registry_sha256": _sha256(registry_path), "family": family_id, "kind": family["kind"],
        "channel": family["channel"], "severity": severity, "seed": int(seed), "horizon_s": float(horizon_s), "onset_s": onset, "duration_s": duration,
        family["parameter"]["name"]: value, "truth_access": registry["truth_access"]["register_field"],
    }
    if family_id == "attitude_estimate_bias":
        axis = rng.normal(size=3)
        record["axis"] = [float(v) for v in axis / np.linalg.norm(axis)]
        record["mode"] = "dropout" if float(rng.uniform()) < float(family["dropout_probability"]["value"]) else "bias"
    if "thrusters_source" in family:
        sheet, _, key = family["thrusters_source"].partition("#")
        thrusters = yaml.safe_load(Path(sheet).read_text(encoding="utf-8"))
        for part in key.split("."):
            thrusters = thrusters[part]
        record["thruster"] = thrusters[int(rng.integers(len(thrusters)))]["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fault_command.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"[FAULT command] family={family_id} severity={severity} seed={seed} {family['parameter']['name']}={value:.6g} onset_s={onset:.1f} duration_s={duration:.1f} out={out_dir}", flush=True)
    return record


def build_parser() -> argparse.ArgumentParser:
    """The command line every published injection command is parsed by."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("survey", help="tessellation of each damageable class on a stage")
    s.add_argument("--stage", type=Path, required=True)
    s.add_argument("--classes", required=True, help="comma-separated semantic classes")
    s.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("inject", help="author one visual variant and its truth record")
    i.add_argument("--registry", type=Path, required=True)
    i.add_argument("--family", required=True)
    i.add_argument("--severity", required=True)
    i.add_argument("--seed", type=int, default=int(os.environ.get("DT_SEED", "50")))
    i.add_argument("--stage", type=Path, required=True)
    i.add_argument("--out-dir", type=Path, required=True)
    c = sub.add_parser("command", help="write one temporal fault command and its truth record")
    c.add_argument("--registry", type=Path, required=True)
    c.add_argument("--family", required=True)
    c.add_argument("--severity", required=True)
    c.add_argument("--seed", type=int, default=int(os.environ.get("DT_SEED", "50")))
    c.add_argument("--horizon-s", type=float, required=True, help="the episode horizon the onset and duration fractions apply to")
    c.add_argument("--out-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "survey":
        survey(args.stage, [c.strip() for c in args.classes.split(",") if c.strip()], args.out)
    elif args.command == "inject":
        inject(args.registry, args.family, args.severity, args.seed, args.stage, args.out_dir)
    else:
        command(args.registry, args.family, args.severity, args.seed, args.horizon_s, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
