"""Compose an anomaly scene over a pinned published target from configuration: isolated damage layers, truth under simulator_truth.damage_labels, inspector camera presets, lighting presets with confounders, REPRODUCE.json and a manifest."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np  # seeded draws and camera geometry
import yaml  # target configuration and published specifications
from pxr import Gf, Sdf, Usd, UsdGeom  # root layers and camera prims

from programs.anomaly_surface import patch_site  # seeded, camera-facing host patch grown to cover the damage disc
from programs.fault_inject import selected_meshes  # host meshes by semantic class and material family

TRUTH_FIELD = ("simulator_truth", "damage_labels")
REPRODUCE_SCHEMA = "jwst-asset-reproduce-v1"
SITE_ATTEMPTS = int(os.environ.get("DT_SCENES_SITE_ATTEMPTS", "64"))  # seeded host-face draws before a site is refused
MAX_PATCH_FACES = int(os.environ.get("DT_SCENES_MAX_PATCH_FACES", "4096"))  # largest host patch grown around one site
TEXT_SUFFIXES = (".json", ".usda", ".csv", ".yaml", ".md", ".txt")


def sha256_file(path: Path) -> str:
    """Streamed digest of one file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Any) -> Path:
    """Write one JSON document through a temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def seeded_rng(seed: int, global_anomaly_id: int) -> np.random.Generator:
    """The generator of one anomaly: the project seed plus its global anomaly id, so the same id draws the same samples on every target."""
    return np.random.default_rng(int(seed) + int(global_anomaly_id))


def load_target_config(package_root: Path, target: str) -> dict:
    """The anomaly-scene configuration of one target."""
    path = Path(package_root) / "config/targets" / target / "anomaly_scenes.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config.get("target") != target or config.get("schema") != "anomaly_scenes_v1":
        raise ValueError(f"{path} is not an anomaly_scenes_v1 configuration for {target}")
    config["_path"] = str(path)
    config["_sha256"] = sha256_file(path)
    return config


def resolve_pin(pin: dict, assets_root: Path, current_csv: Path) -> dict:
    """The pinned versions/<version> path of a published deliverable with its manifest digest, and whether the published current pointer still names it."""
    root = Path(assets_root) / pin["group"] / pin["deliverable"] / "versions" / pin["version"]
    index = [row for row in csv.DictReader((Path(assets_root) / "INDEX.csv").open(encoding="utf-8", newline=""))
             if row["group"] == pin["group"] and row["deliverable"] == pin["deliverable"] and row["version"] == pin["version"]]
    if len(index) != 1 or Path(index[0]["path"]).resolve() != root.resolve():
        raise RuntimeError(f"the asset index lists {len(index)} rows for {pin}; expected one at {root}")
    publication = json.loads((root / "PUBLICATION.json").read_text(encoding="utf-8"))
    if publication.get("manifest_sha256") != index[0]["manifest_sha256"]:
        raise RuntimeError(f"{root}/PUBLICATION.json manifest {publication.get('manifest_sha256')} differs from the asset index {index[0]['manifest_sha256']}")
    rows = [row for row in csv.DictReader(Path(current_csv).open(encoding="utf-8", newline="")) if row["group"] == pin["group"] and row["deliverable"] == pin["deliverable"]]
    current = rows[0]["current_version"] if rows else None
    record = {**{k: pin[k] for k in ("group", "deliverable", "version")}, "versions_path": str(root), "manifest_sha256": index[0]["manifest_sha256"], "index_status": index[0]["status"],
              "published_utc": index[0]["published_utc"] or publication.get("published_utc"), "current_version": current, "pin_is_current": current == pin["version"]}
    if pin.get("file"):
        path = root / pin["file"]
        if not path.is_file():
            raise FileNotFoundError(f"pinned file {path} is absent")
        record.update(file=str(path), file_sha256=sha256_file(path))
    return record


def camera_model(inspector_spec: Path) -> dict:
    """Pinhole camera of the published inspector: resolution, pitch, focal length, sensor apertures and the focal length in pixels."""
    camera = yaml.safe_load(Path(inspector_spec).read_text(encoding="utf-8"))["camera"]
    width, height = (int(v) for v in camera["resolution_pixels"])
    pitch, focal = float(camera["pixel_pitch_m"]), float(camera["focal_length_m"])
    return {"width": width, "height": height, "pixel_pitch_m": pitch, "focal_length_m": focal, "focal_length_mm": focal * 1e3, "horizontal_aperture_mm": width * pitch * 1e3,
            "vertical_aperture_mm": height * pitch * 1e3, "fx_px": focal / pitch, "ifov_rad": pitch / focal, "reference_hardware": camera.get("reference_hardware")}


def footprint_ranges(table: Path, quantities: dict[str, str]) -> dict[str, dict]:
    """Rows of the inspector footprint table for each named mission quantity, matched on the quantity a row's range source cites."""
    rows = list(csv.DictReader(Path(table).open(encoding="utf-8", newline="")))
    out = {}
    for role, quantity in quantities.items():
        matches = [row for row in rows if row["range_source"].endswith(f"#{quantity}")]
        if len(matches) != 1:
            raise RuntimeError(f"footprint table {table} has {len(matches)} rows citing {quantity}")
        out[role] = {**matches[0], **{k: float(matches[0][k]) for k in ("range_m", "ifov_rad", "footprint_m", "resolvable_m")}, "quantity": quantity}
    return out


def registry_family(registry: dict, family_class: str) -> tuple[str, dict] | tuple[None, None]:
    """The target registry's visual family of a cross-target family class."""
    hits = [(name, family) for name, family in registry["families"]["visual"].items() if family.get("family_class") == family_class]
    if len(hits) > 1:
        raise RuntimeError(f"registry {registry['target']} maps {family_class} to {len(hits)} families")
    return hits[0] if hits else (None, None)


def resolve_host(stage, record: dict, registry: dict, package_root: Path) -> dict:
    """Host meshes of one anomaly record on this target: the registry family of its class, the meshes its selector matches, narrowed by a site constraint when the family has one."""
    family_id, family = registry_family(registry, record["family_class"])
    if family is None:
        return {"status": "no_registry_family", "family_class": record["family_class"], "meshes": 0, "prims": []}
    prims = list(selected_meshes(stage, family["site_selector"]))
    resolution = {"status": "resolved" if prims else "no_host_mesh", "registry_family": family_id, "family_class": record["family_class"], "semantic_class": family["semantic_class"],
                  "site_selector": family["site_selector"], "meshes": len(prims), "prims": [str(p.GetPath()) for p in prims]}
    constraint = family.get("site_constraint") if record.get("host", {}).get("use_site_constraint", True) else None
    if constraint and prims:
        mapping_path = Path(package_root) / constraint["mapping"]
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        narrowed = [p for p in prims if str(p.GetPath()) == mapping["prim_path"]]
        if len(narrowed) != 1:
            raise RuntimeError(f"site constraint {constraint['mapping']} names {mapping['prim_path']}, which matches {len(narrowed)} host meshes")
        source_path = narrowed[0].GetParent().GetAttribute("segment:sourcePath").Get()
        if not source_path or Path(source_path).name != mapping["source_name"]:
            raise RuntimeError(f"host source identity mismatch: expected {mapping['source_name']}, detected {source_path}")
        resolution.update(prims=[mapping["prim_path"]], meshes=1, site_constraint={"mapping": constraint["mapping"], "mapping_sha256": sha256_file(mapping_path), "segment": mapping.get("segment"),
                                                                                 "flight_identity_verified": mapping.get("flight_identity_verified"), "source_name": mapping["source_name"]})
    return resolution


def not_applicable(record: dict, target: str, host: dict | None, reason: str) -> dict:
    """An explicit record that a family is not generated on this target, with its reason; never a stand-in from another target."""
    return {"schema": "anomaly_scene_truth_v1", "status": "not_applicable", "target": target, "global_anomaly_id": int(record["global_anomaly_id"]), "family_class": record["family_class"],
            "host_resolution": {k: v for k, v in (host or {}).items() if k != "prims"} | ({"prims": host["prims"][:8], "prims_listed": min(8, len(host["prims"]))} if host else {}),
            "reason": reason, "substitute": None}


def choose_site(stage, host_paths: list[str], disc_diameter_m: float, facing_point, rng):
    """A seeded host face that faces the reference point and lies clear of borders, holes, material changes and creases, with the host patch grown to hold the physics disc."""
    prims = [stage.GetPrimAtPath(path) for path in host_paths]
    return patch_site(stage, prims, disc_diameter_m, disc_diameter_m, facing_point, rng, None, MAX_PATCH_FACES, SITE_ATTEMPTS)


def look_at_view(name: str, position, look_at, model: dict, lighting: str, tag: str, require_classes: int, focal_mm: float | None = None) -> dict:
    """One capture view of the inspector camera, with the lighting preset selected on the environment prim."""
    return {"name": name, "position": [float(v) for v in position], "look_at": [float(v) for v in look_at], "focal_length_mm": float(focal_mm or model["focal_length_mm"]),
            "horizontal_aperture_mm": model["horizontal_aperture_mm"], "vertical_aperture_mm": model["vertical_aperture_mm"], "tag": tag, "require_semantic_classes": int(require_classes),
            "auxiliary_variants": [{"prim": "/World/Environment", "set": "lighting", "selection": lighting}]}


def camera_presets(site_m, toward_m, ranges: dict[str, dict], model: dict, lighting: str, meters_per_unit: float, require_classes: dict[str, int]) -> list[dict]:
    """Camera presets on the line from the damage site toward the reference camera, one per inspector range."""
    site, toward = np.asarray(site_m, dtype=np.float64), np.asarray(toward_m, dtype=np.float64)
    direction = (toward - site) / np.linalg.norm(toward - site)
    views = []
    for role, row in ranges.items():
        position = (site + direction * row["range_m"]) / meters_per_unit
        views.append({**look_at_view(role, position, site / meters_per_unit, model, lighting, f"{role}@{row['quantity']}", require_classes.get(role, 1)), "range_m": row["range_m"], "range_quantity": row["quantity"]})
    return views


def diagnostic_preset(site_m, toward_m, near_m: float, near_multiple: float, target_px: float, size_m: float, model: dict, lighting: str, meters_per_unit: float) -> dict:
    """A geometry diagnostic view, not an inspector range: beyond the capture camera's near plane, with the focal length that spans the damage over the requested pixel count."""
    site, toward = np.asarray(site_m, dtype=np.float64), np.asarray(toward_m, dtype=np.float64)
    direction = (toward - site) / np.linalg.norm(toward - site)
    range_m = near_m * near_multiple
    focal_mm = target_px * model["pixel_pitch_m"] * range_m / size_m * 1e3
    view = look_at_view("diagnostic", (site + direction * range_m) / meters_per_unit, site / meters_per_unit, model, lighting, "geometry_diagnostic", 1, focal_mm)
    return {**view, "range_m": range_m, "range_quantity": "diagnostic_not_inspector", "target_footprint_px": target_px}


def line_of_sight(world_triangles, triangle_prims, site_m, host_prim: str, views: list[dict], meters_per_unit: float, tolerance_m: float, include_host: bool = True) -> dict[str, dict]:
    """GPU segment test from each camera position to the site against the healthy target's triangles; a hit on other geometry, or on the host mesh itself, before the site blocks the view."""
    from programs.anomaly_visibility import _segment_hits, occluding_viewpoints  # GPU ray casting against the scene triangles

    positions = [(view["name"], view["position"]) for view in views]
    blocked = {row["source_view"]: row for row in occluding_viewpoints(world_triangles, triangle_prims, np.asarray(site_m) / meters_per_unit, host_prim, positions, tolerance_m / meters_per_unit)}
    result = {view["name"]: {"clear": view["name"] not in blocked, "host_checked": include_host, **({"blocker_prim": blocked[view["name"]].get("blocker_prim")} if view["name"] in blocked else {})} for view in views}
    if include_host:
        prims = np.asarray(triangle_prims, dtype=object).astype(str)
        own = (prims == host_prim) | np.char.startswith(prims, host_prim + "/")
        if not own.any():
            raise RuntimeError(f"host {host_prim} has no triangles in the line-of-sight set")
        origins = np.asarray([p for _, p in positions], dtype=np.float64)
        targets = np.repeat((np.asarray(site_m, dtype=np.float64) / meters_per_unit)[None], len(origins), axis=0)
        hit, _which, full = _segment_hits(origins, targets, np.asarray(world_triangles)[own], int(os.environ.get("G1_12S_RAY_CHUNK", "65536")))
        for (name, _), h, length in zip(positions, hit, full, strict=True):
            host_blocks = bool(np.isfinite(h) and h < length - tolerance_m / meters_per_unit)
            result[name]["host_first_crossing_m"] = float(h) * meters_per_unit if np.isfinite(h) else None
            if host_blocks:
                result[name]["clear"] = False
                result[name].setdefault("blocker_prim", host_prim)
                result[name]["blocked_by_host"] = True
    return result


def write_camera_layer(path: Path, views: list[dict], near_far: tuple[float, float], meters_per_unit: float, up_axis: str) -> Path:
    """Camera prims of the presets under /World/AnomalyCameras, so a consumer opens the scene with the same cameras the validation renders used."""
    layer = Sdf.Layer.CreateNew(str(path)) if not Path(path).exists() else Sdf.Layer.FindOrOpen(str(path))
    layer.Clear()
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.Scope.Define(stage, "/World/AnomalyCameras")
    up = Gf.Vec3d(0, 0, 1) if up_axis == "Z" else Gf.Vec3d(0, 1, 0)
    for view in views:
        camera = UsdGeom.Camera.Define(stage, f"/World/AnomalyCameras/{view['name']}")
        view_matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*view["position"]), Gf.Vec3d(*view["look_at"]), up)
        camera.AddTransformOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(view_matrix.GetInverse())
        camera.CreateFocalLengthAttr().Set(float(view["focal_length_mm"]))
        camera.CreateHorizontalApertureAttr().Set(float(view["horizontal_aperture_mm"]))
        camera.CreateVerticalApertureAttr().Set(float(view["vertical_aperture_mm"]))
        camera.CreateClippingRangeAttr().Set(Gf.Vec2f(*near_far))
        prim = camera.GetPrim()
        prim.CreateAttribute("anomaly:preset", Sdf.ValueTypeNames.String, custom=True).Set(view["tag"])
        prim.CreateAttribute("anomaly:range_m", Sdf.ValueTypeNames.Double, custom=True).Set(float(view["range_m"]))
        prim.CreateAttribute("anomaly:lighting_preset", Sdf.ValueTypeNames.Token, custom=True).Set(view["auxiliary_variants"][0]["selection"])
    layer.Save()
    return Path(path)


def compose_root(path: Path, sublayers: list[str], default_prim: str, meters_per_unit: float, up_axis: str, data: dict) -> Path:
    """A root layer that only sublayers its inputs, strongest first, with the source stage metadata."""
    path = Path(path)
    if path.exists():
        path.unlink()
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths = list(sublayers)
    layer.defaultPrim = default_prim
    layer.customLayerData = data
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    UsdGeom.SetStageUpAxis(stage, up_axis)
    layer.Save()
    return path


def lighting_presets(stage, registry: dict, primary: str) -> list[dict]:
    """The pinned scene's lighting variants, each with its role: the family's capture preset or a registry confounder that names it."""
    owner = stage.GetPrimAtPath("/World/Environment")
    names = owner.GetVariantSets().GetVariantSet("lighting").GetVariantNames() if owner else []
    if primary not in names:
        raise RuntimeError(f"primary lighting preset {primary} is not a variant of /World/Environment lighting {names}")
    confounders = {c["source"].rsplit("#", 1)[-1]: c for c in registry.get("confounders", []) if "#" in c.get("source", "") and "lighting_presets" in c["source"]}
    return [{"preset": name, "role": "family_capture" if name == primary else "confounder" if name in confounders else "available",
             **({"confounder_id": confounders[name]["id"], "rule": confounders[name]["rule"]} if name in confounders else {})} for name in names]


def truth_document(records: list[dict], not_applicable_records: list[dict], access_rule: str) -> dict:
    """The scene's truth, carried only under simulator_truth.damage_labels."""
    return {"schema": "anomaly_scene_truth_document_v1", "access": access_rule, TRUTH_FIELD[0]: {TRUTH_FIELD[1]: records}, "not_applicable": not_applicable_records}


def reproduce_record(repository: str, commit: str, entry_point: str, environment: str, inputs: list[Path], run_record: str, extra: dict | None = None) -> dict:
    """REPRODUCE.json content in the jwst-asset-reproduce-v1 shape, every outside input with its digest."""
    if len(commit) != 40:
        raise ValueError(f"commit {commit!r} is not a full 40-character sha")
    return {"schema": REPRODUCE_SCHEMA, "repository": repository, "commit": commit, "entry_point": entry_point, "environment": environment,
            "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in inputs], "run_record": run_record, **(extra or {})}


def write_manifest(root: Path, name: str = "SCENE_MANIFEST.csv") -> dict:
    """A manifest of every file under the scene root with bytes and digest, and the digest of the manifest itself."""
    root = Path(root)
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != name and not p.name.endswith(".tmp")):
        rows.append({"relpath": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = root / name
    temporary = manifest.with_name(manifest.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("relpath", "bytes", "sha256"))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(manifest)
    return {"manifest": str(manifest), "files": len(rows), "total_bytes": sum(r["bytes"] for r in rows), "manifest_sha256": sha256_file(manifest)}


def private_path_scan(root: Path) -> dict[str, list[str]]:
    """Private scratch or home paths named in any text file of the scene, the paths a publication refuses."""
    from dtlib.fault_pack import private_paths  # the publication's own private-path pattern

    hits = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix in TEXT_SUFFIXES:
            found = private_paths(path.read_text(encoding="utf-8", errors="replace"))
            if found:
                hits[str(path.relative_to(root))] = found
    return hits


def projected_size_px(size_m: float, range_m: float, model: dict) -> float:
    """Pixels the damage spans at the image centre at one range."""
    return size_m * model["fx_px"] / range_m if range_m > 0 else math.inf


def site_change(root: Path, healthy_view: str, damaged_view: str, center_px, radius_px: float, change_min: float) -> dict:
    """Largest healthy-to-damaged channel change inside a disc around the projected site, beside the change distribution of the rest of the frame, on the GPU."""
    import cupy as cp  # frame differences on the allocated GPU

    root = Path(root)
    frames = []
    for name in (healthy_view, damaged_view):
        sidecar = json.loads((root / f"{name}.sidecar.json").read_text(encoding="utf-8"))
        frames.append(cp.asarray(np.load(root / sidecar["buffers"]["rgb"]["path"]))[..., :3].astype(cp.float32))
    difference = cp.abs(frames[1] - frames[0]).max(axis=2)
    height, width = difference.shape
    yy, xx = cp.ogrid[:height, :width]
    u, v = (float(c) for c in center_px)
    disc = (xx + 0.5 - u) ** 2 + (yy + 0.5 - v) ** 2 <= float(radius_px) ** 2
    inside, outside = difference[disc], difference[~disc]
    return {"radius_px": float(radius_px), "site_pixels": int(inside.size), "site_max_rgb8": float(inside.max()) if inside.size else 0.0,
            "site_pixels_changed": int(cp.count_nonzero(inside > change_min * 255)), "outside_p99_rgb8": float(cp.quantile(outside, 0.99)), "outside_max_rgb8": float(outside.max()),
            "outside_pixels_changed_fraction": float(cp.count_nonzero(outside > change_min * 255) / outside.size), "change_min_rgb8": change_min * 255}
