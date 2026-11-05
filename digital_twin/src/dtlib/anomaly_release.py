"""Release helpers for jwst_anomaly_scenes: damage locations in flight names, label rows, a mask index and a damage-label USD overlay with its composition check."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml

CARRY_TOL_M = float(os.environ.get("DT_LABEL_CARRY_TOL_M", "1e-6"))  # largest centroid move between releases that still names the same drawn damage
LABEL_MAP_SCHEMA = "damage_label_map_v1"
LABEL_MAP_SCHEMA_V1_1 = "damage_label_map_v1_1"
LABEL_TYPES = ("damage", "damage_part", "anomaly")  # SemanticsLabelsAPI instances the overlay applies beside the host's own "class"
# footprint verdicts in v1's order, then the state the repeat rule added in v1.1; ids are appended, never renumbered
VISIBILITY_STATES = ("visible", "occluded", "below_resolution", "unresolved", "out_of_frame", "marginal")


def sha256_file(path: Path) -> str:
    """Hex digest of one file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_label_map(combined_config: dict, registry_v3: dict, parts: list[str], previous: dict | None = None) -> dict:
    """Damage and part ids: drawn families in the combined configuration's order, its not-drawn families, then registry families; a previous map keeps every id and only gains names at the end."""
    families = list(combined_config["families"]) + [row["family_class"] for row in combined_config.get("not_drawn", [])]
    families += [f["family_class"] for f in registry_v3["families"]["visual"].values() if f.get("family_class")]
    out = previous or {"schema": LABEL_MAP_SCHEMA, "background": {"id": 0, "name": "no_damage"}, "damage": [], "damage_part": []}
    if "visibility_state" not in out:
        out = {**out, "schema": LABEL_MAP_SCHEMA_V1_1, "visibility_state": []}
    for kind, names in (("damage", families), ("damage_part", parts), ("visibility_state", VISIBILITY_STATES)):
        known = {row["name"] for row in out[kind]}
        for name in dict.fromkeys(names):
            if name not in known:
                out[kind].append({"id": max([row["id"] for row in out[kind]], default=0) + 1, "name": name})
                known.add(name)
    return out


def label_ids(label_map: dict, kind: str) -> dict[str, int]:
    """Name to id for one label type of the frozen map."""
    return {row["name"]: row["id"] for row in label_map[kind]}


def component_names(stage, flight_layout: dict, thermal_model: dict) -> dict[str, str]:
    """Human location of every host prim the scenes damage: primary mirror segments by flight label, sunshield membranes by layer number and face."""
    from programs.segment_frame import flight_labels

    names = {}
    for path, row in flight_labels(stage, flight_layout).items():
        names[path.rstrip("/")] = f"primary mirror segment {row['flight']} ({path.split('/')[-1]})"
    membranes = thermal_model["membranes"]["prims"]
    for layer, prim in enumerate(membranes, start=1):
        names[prim] = f"sunshield layer {layer} ({prim.split('/')[-1]})"
    sun_si = thermal_model["coatings"]["sun_si_layers"]
    for layer, prim in zip(sun_si, thermal_model["membranes"]["coated_copies"], strict=True):
        names[prim] = f"sunshield layer {layer}, Si-coated sun face ({prim.split('/')[-1]})"
    return names


def locate(prim: str | None, names: dict[str, str]) -> str:
    """Location text of a prim from its nearest named ancestor, or its top-level component when none is named."""
    if not prim:
        return ""
    probe = prim.rstrip("/")
    while probe:
        if probe in names:
            return names[probe]
        probe = probe.rsplit("/", 1)[0]
    parts = [p for p in prim.split("/") if p]
    return parts[1] if len(parts) > 1 else prim


def leaves(record: dict) -> dict[str, str]:
    """Part name to subtree root of one drawn damage; a damage with one subtree has the single part named by its family."""
    layer = record.get("damage_layer") or {}
    found = {name: (leaf.get("subtree_root") if isinstance(leaf, dict) else leaf) for name, leaf in (layer.get("leaves") or {}).items()}
    found = {k: v for k, v in found.items() if v}
    if not found and layer.get("subtree_root"):
        found = {"patch": layer["subtree_root"]}
    if not found and record.get("anomaly_prim"):
        found = {"patch": record["anomaly_prim"].rsplit("/", 1)[0]}
    return found


def best_status(record: dict) -> dict:
    """Per view kind (the inspector's own survey and close-up views, or the magnified diagnostic views) and footprint, the strongest observability label any capture reached and the ranges where it was observable."""
    order = ("damaged_visible", "damaged_marginal", "damaged_unresolved", "damaged_below_resolution", "damaged_occluded", "damaged_out_of_frame")
    out: dict = {"inspector": {}, "diagnostic": {}}
    for capture in (record.get("observability") or {}).values():
        kind = "diagnostic" if capture.get("range_quantity") == "diagnostic_not_inspector" else "inspector"
        footprints = capture.get("footprints") or {"primary": capture}
        for name, f in footprints.items():
            label = f.get("label")
            if label not in order:
                continue
            row = out[kind].setdefault(name, {"best_label": label, "observable_ranges_m": set()})
            if order.index(label) < order.index(row["best_label"]):
                row["best_label"] = label
            if f.get("observable_positive") and capture.get("range_m") is not None:
                row["observable_ranges_m"].add(float(capture["range_m"]))
    return {kind: {k: {"best_label": v["best_label"], "observable_ranges_m": sorted(v["observable_ranges_m"])} for k, v in rows.items()} for kind, rows in out.items()}


GEOMETRIC_STATUSES = frozenset({"below_resolution", "occluded", "out_of_frame"})


def fold_repeats(doc: dict, repeat_docs: list[dict], verdict) -> tuple[dict, list[dict]]:
    """The scene's truth with every capture footprint replaced by one verdict over the primary and repeat renders, and one row per folded footprint; a footprint whose repeats agree on a geometric status keeps it, since no contrast test decided it."""
    folded = json.loads(json.dumps(doc))
    by_key = [{r["anomaly_key"]: r for r in d["simulator_truth"]["damage_labels"]} for d in repeat_docs]
    rows = []
    for record in folded["simulator_truth"]["damage_labels"]:
        key = record["anomaly_key"]
        for rep in by_key:
            if key not in rep:
                raise ValueError(f"{key} is drawn in the primary run and missing from a repeat")
        for capture_key, capture in (record.get("observability") or {}).items():
            footprints = capture.get("footprints")
            if footprints is None:
                raise ValueError(f"{key}/{capture_key} records no footprints to fold")
            for name, primary in footprints.items():
                results = [primary]
                for rep in by_key:
                    other = ((rep[key].get("observability") or {}).get(capture_key) or {}).get("footprints", {}).get(name)
                    if other is None:
                        raise ValueError(f"{key}/{capture_key}/{name} is measured in the primary run and missing from a repeat")
                    results.append(other)
                statuses = {r["status"] for r in results}
                if len(statuses) == 1 and statuses <= GEOMETRIC_STATUSES:
                    out = {**primary, "repeats": len(results), "repeat_statuses": [r["status"] for r in results], "marginal_reason": None}
                else:
                    out = verdict(results)
                footprints[name] = out
                rows.append({"anomaly_key": key, "capture": capture_key, "footprint": name, "status": out["status"], "repeat_statuses": json.dumps(out["repeat_statuses"]),
                             "repeat_contrast_pixels": json.dumps(out.get("repeat_contrast_pixels")), "repeat_contrast_spread": out.get("repeat_contrast_spread"),
                             "repeat_contrast_required": out.get("repeat_contrast_required"), "marginal_reason": out.get("marginal_reason")})
    return folded, rows


def carried_label_ids(table: Path | None) -> dict[tuple[str, str], dict]:
    """Each row an earlier release published, keyed by (scene, its key in that release), so a later release can carry its label id verbatim when the row names the same damage."""
    if table is None:
        return {}
    import csv

    # an id carried from an older release ends in that release's key, which a newer id in the same scene may also end in
    out: dict[tuple[str, str], dict] = {}
    with Path(table).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["scene"], row_key(row))
            if key in out:
                raise ValueError(f"{table}: two rows of scene {key[0]} share key {key[1]}: {out[key]['label_id']} and {row['label_id']}")
            out[key] = row
    return out


def row_key(row: dict) -> str:
    """A label row's key in its own release: the anomaly key of a drawn damage, G and the global id of a row drawn nowhere."""
    key = row.get("anomaly_key")
    if key and str(key) != "nan":
        return str(key)
    return f"G{int(float(row.get('global_anomaly_id') or 0)):04d}"


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _not_drawn_identity(row: dict) -> tuple[str, str]:
    """A not-drawn row's identity: its family and, for a host conflict, the conflict it records; a not-applicable reason is one row per family whatever its wording."""
    reason = str(row.get("reason") or "")
    return str(row.get("family_class")), reason if reason.startswith("host conflict") else ""


def same_damage(previous: dict, row: dict) -> bool:
    """True when an earlier release's row and this row describe one damage: same family and state, and for a drawn damage the same host, location, size and centroid within DT_LABEL_CARRY_TOL_M."""
    drawn = str(row.get("drawn")) == "True"
    if str(previous.get("drawn")) != str(drawn) or str(previous.get("family_class")) != str(row.get("family_class")):
        return False
    if not drawn:
        return _not_drawn_identity(previous) == _not_drawn_identity(row)
    if str(previous.get("host_prim")) != str(row.get("host_prim")) or str(previous.get("location")) != str(row.get("location")):
        return False
    shift = math.dist([_number(previous.get(f"{a}_m")) for a in "xyz"], [_number(row.get(f"{a}_m")) for a in "xyz"])
    size_prev, size_now = _number(previous.get("characteristic_size_m")), _number(row.get("characteristic_size_m"))
    same_size = (math.isnan(size_prev) and math.isnan(size_now)) or size_prev == size_now or math.isclose(size_prev, size_now, rel_tol=1e-9)
    return shift <= CARRY_TOL_M and same_size


def carry_label_ids(rows: list[dict], carried: dict[tuple[str, str], dict]) -> list[dict]:
    """Give each row the id of the earlier row in its scene that names the same damage, preferring the same key and otherwise any unclaimed match (keys shift when a scene draws a different set); any other row keeps this release's id, so an earlier id is never reused for a different damage."""
    claimed: set[str] = set()
    ids = [row["label_id"] for row in rows]
    for i, row in enumerate(rows):
        previous = carried.get((row["scene"], row["label_id"].rsplit(":", 1)[1]))
        if previous and same_damage(previous, row):
            ids[i] = previous["label_id"]
            claimed.add(previous["label_id"])
    for i, row in enumerate(rows):
        if ids[i] != row["label_id"]:
            continue
        matches = [p for (scene, _), p in sorted(carried.items()) if scene == row["scene"] and p["label_id"] not in claimed and same_damage(p, row)]
        if len(matches) == 1:
            ids[i] = matches[0]["label_id"]
            claimed.add(matches[0]["label_id"])
    return [{**row, "label_id": new_id} for row, new_id in zip(rows, ids)]


def retired_label_ids(carried: dict[tuple[str, str], dict], rows: list[dict]) -> list[dict]:
    """Every earlier id this release does not carry, with why: its key now names a different damage, or the scene no longer holds it."""
    kept = {row["label_id"] for row in rows}
    present = {(row["scene"], row_key(row)): row for row in rows}
    out = []
    for (scene, key), previous in sorted(carried.items()):
        if previous["label_id"] in kept:
            continue
        now = present.get((scene, key))
        out.append({"retired_label_id": previous["label_id"], "scene": scene, "key": key, "family_class": previous.get("family_class"), "drawn": previous.get("drawn"),
                    "reason": "the key names a different damage in this release and no row of the scene names this one" if now else "the scene no longer holds this damage",
                    "now_label_id": now["label_id"] if now else "", "now_family_class": now.get("family_class") if now else ""})
    return out


def label_rows(release: str, scene: str, kind: str, truth_doc: dict, names: dict[str, str], label_map: dict, carried: dict[tuple[str, str], dict] | None = None) -> list[dict]:
    """One row per damage of a scene, drawn or not, with its stable label id (an earlier release's id carried verbatim when it names the same damage, else this release's), ids, location, size, source run, approval and observability summary."""
    damage_id = label_ids(label_map, "damage")
    rows = []
    for record in truth_doc["simulator_truth"]["damage_labels"]:
        combined = record.get("combined") or {}
        source = combined.get("source") or {}
        physics = record.get("physics") or {}
        approval = combined.get("approval") or {}
        family = record["family_class"]
        if family not in damage_id:
            raise ValueError(f"{scene}:{record.get('anomaly_key')} family {family} is not in the frozen label map")
        centroid = record.get("centroid_world_m") or [None] * 3
        normal = record.get("surface_normal_world") or [None] * 3
        parts = leaves(record)
        severity = record.get("severity_band")
        rows.append({
            "label_id": f"{release}:{scene}:{record['anomaly_key']}", "release": release, "scene": scene, "scene_kind": kind, "drawn": True, "status": record.get("status"),
            "anomaly_key": record["anomaly_key"], "global_anomaly_id": record.get("global_anomaly_id"), "family_class": family, "damage_id": damage_id[family],
            "registry_family": record.get("registry_family"), "host_semantic_class": record.get("semantic_class"), "host_prim": record.get("prim"),
            "location": locate(record.get("prim"), names), "anomaly_prim": record.get("anomaly_prim"), "parts": json.dumps(parts, sort_keys=True),
            "x_m": centroid[0], "y_m": centroid[1], "z_m": centroid[2], "normal_x": normal[0], "normal_y": normal[1], "normal_z": normal[2],
            "characteristic_size_m": record.get("characteristic_size_m"), "size_meaning": record.get("characteristic_size_meaning"),
            "physical": json.dumps(record.get("physical"), sort_keys=True, default=float),
            "severity_band": severity.get("name") if isinstance(severity, dict) else severity, "impact_energy_j": record.get("impact_energy_j"),
            "physics_run": physics.get("run_of_record"), "physics_attempt": physics.get("attempt_id"), "physics_sealed_record": physics.get("sealed_record"),
            "scene_run_attempt": source.get("attempt_id"), "scene_run_experiment": source.get("experiment"), "scene_run_job": source.get("slurm_job"),
            "approval_state": approval.get("state"), "approval_decision": approval.get("decision"),
            "gaps": json.dumps([g.get("gap") for g in combined.get("gaps") or []]),
            "resolvable_at_ranges_m": json.dumps(record.get("resolvable_at_ranges_m")), "below_resolution_at_ranges_m": json.dumps(record.get("below_resolution_at_ranges_m")),
            "observability": json.dumps(best_status(record), sort_keys=True)})
    for record in truth_doc.get("not_applicable") or []:
        family = record.get("family_class")
        key = record.get("anomaly_key") or f"G{int(record.get('global_anomaly_id') or 0):04d}"
        rows.append({"label_id": f"{release}:{scene}:{key}", "release": release, "scene": scene,
                     "scene_kind": kind, "drawn": False, "status": record.get("status"), "anomaly_key": record.get("anomaly_key"), "global_anomaly_id": record.get("global_anomaly_id"),
                     "family_class": family, "damage_id": damage_id.get(family), "location": "", "reason": record.get("reason"),
                     "approval_state": (record.get("approval") or {}).get("state"), "approval_decision": (record.get("approval") or {}).get("decision")})
    return carry_label_ids(rows, carried or {})


def scene_presets(scene_dir: Path, truth_doc: dict) -> set[str]:
    """Lighting preset names a scene rendered, from its lighting_presets.json in whichever layout its notebook wrote and from its truth's capture keys."""
    names: set[str] = set()

    def collect(value):
        if isinstance(value, str):
            names.add(value)
        elif isinstance(value, list):
            for item in value:
                collect(item.get("preset") if isinstance(item, dict) else item)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)

    path = scene_dir / "lighting_presets.json"
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
        for key in ("family_presets", "presets", "rendered"):
            collect(doc.get(key))
    for record in truth_doc["simulator_truth"]["damage_labels"]:
        for capture in record.get("observability") or {}:
            names.add(capture.split("/")[0].split("__")[0])
    return names


def mask_rows(scene_dir: Path, scene: str, truth_doc: dict) -> list[dict]:
    """Every mask of a scene with its anomaly, footprint, lighting preset and view, read from its own name against the scene's presets and views."""
    presets = scene_presets(scene_dir, truth_doc)
    views = {v["name"] for v in json.loads((scene_dir / "views.json").read_text(encoding="utf-8"))}
    rows = []
    for path in sorted((scene_dir / "masks").glob("*__damage_mask.npy")):
        tokens = path.name[: -len("__damage_mask.npy")].split("__")
        key, rest = tokens[0], tokens[1:]
        preset = next((t for t in rest if t in presets), None)
        view = next((t for t in rest if t in views), None)
        footprint = "+".join(t for t in rest if t not in (preset, view)) or "primary"
        mask = np.load(path)
        rows.append({"scene": scene, "anomaly_key": key, "footprint": footprint, "preset": preset, "view": view, "file": f"{scene_dir.name}/masks/{path.name}",
                     "height": int(mask.shape[0]), "width": int(mask.shape[1]), "damage_pixels": int(np.count_nonzero(mask)), "sha256": sha256_file(path)})
    return rows


def overlay_text(truth_doc: dict, label_map: dict, root_layer: str, present: set[str] | None = None) -> str:
    """A USD layer that sublayers one scene root and applies damage, part and anomaly labels over every drawn damage subtree the root composes."""
    damage_id, part_id = label_ids(label_map, "damage"), label_ids(label_map, "damage_part")
    lines = ["#usda 1.0", "(", f'    doc = "Damage labels over {root_layer}: semantics:labels:damage, :damage_part and :anomaly on every drawn damage subtree, from truth/simulator_truth.json"',
             f"    subLayers = [@./{root_layer}@]", ")", ""]
    tree: dict = {}
    for record in truth_doc["simulator_truth"]["damage_labels"]:
        family = record["family_class"]
        for part, root in leaves(record).items():
            if present is not None and root not in present:
                continue
            if part not in part_id:
                raise ValueError(f"part {part} of {record['anomaly_key']} is not in the frozen label map; append it to the map")
            part_name = part
            node = tree
            for name in [p for p in root.split("/") if p]:
                node = node.setdefault(name, {})
            node["__labels__"] = (family, part_name, record["anomaly_key"])
        if family not in damage_id:
            raise ValueError(f"family {family} is not in the frozen label map")

    def emit(node: dict, name: str, depth: int) -> None:
        pad = "    " * depth
        labels = node.get("__labels__")
        if labels:
            lines.append(f'{pad}over "{name}" (')
            lines.append(f'{pad}    prepend apiSchemas = ["SemanticsLabelsAPI:damage", "SemanticsLabelsAPI:damage_part", "SemanticsLabelsAPI:anomaly"]')
            lines.append(f"{pad})")
        else:
            lines.append(f'{pad}over "{name}"')
        lines.append(f"{pad}{{")
        if labels:
            lines.append(f'{pad}    token[] semantics:labels:damage = ["{labels[0]}"]')
            lines.append(f'{pad}    token[] semantics:labels:damage_part = ["{labels[1]}"]')
            lines.append(f'{pad}    token[] semantics:labels:anomaly = ["{labels[2]}"]')
        for child, sub in node.items():
            if child != "__labels__":
                emit(sub, child, depth + 1)
        lines.append(f"{pad}}}")

    for name, sub in tree.items():
        emit(sub, name, 0)
        lines.append("")
    return "\n".join(lines) + "\n"


def present_subtrees(root_layer: Path, truth_doc: dict) -> set[str]:
    """Damage subtree roots of the truth that the scene root actually composes."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(root_layer))
    roots = {root for r in truth_doc["simulator_truth"]["damage_labels"] for root in leaves(r).values()}
    return {root for root in roots if stage.GetPrimAtPath(root).IsValid()}


def check_overlay(labeled_root: Path, truth_doc: dict, present: set[str] | None = None) -> dict:
    """Open the labeled root and confirm every composed damage subtree carries its three labels and that no other prim gained a damage label."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(labeled_root))
    expected = {root: (r["family_class"], r["anomaly_key"]) for r in truth_doc["simulator_truth"]["damage_labels"] for root in leaves(r).values() if present is None or root in present}
    missing, wrong, labeled = [], [], 0
    for root, (family, key) in expected.items():
        prim = stage.GetPrimAtPath(root)
        if not prim.IsValid():
            missing.append(root)
            continue
        damage = prim.GetAttribute("semantics:labels:damage").Get()
        anomaly = prim.GetAttribute("semantics:labels:anomaly").Get()
        if list(damage or []) != [family] or list(anomaly or []) != [key]:
            wrong.append({"prim": root, "damage": list(damage or []), "anomaly": list(anomaly or [])})
        labeled += 1
    stray = [str(p.GetPath()) for p in stage.Traverse() if p.HasAttribute("semantics:labels:damage") and str(p.GetPath()) not in expected]
    return {"labeled_root": labeled_root.name, "expected": len(expected), "labeled": labeled, "missing": missing, "wrong": wrong, "stray": stray,
            "status": "PASS" if not (missing or wrong or stray) else "FAIL"}


def write_yaml(path: Path, data: dict, header: str) -> None:
    """Write a YAML file atomically under a one-line comment header."""
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(f"# {header}\n" + yaml.safe_dump(data, sort_keys=False, width=200), encoding="utf-8")
    tmp.replace(path)
