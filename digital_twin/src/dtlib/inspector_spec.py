"""Validate the G1-23 inspector measurement specification and generate its pixel footprint table from the published intrinsics and the mission contract ranges."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import yaml

from dtlib import assetpaths

BASES = ("datasheet", "published", "design_assumption", "measured", "derived", "configuration")
SENSOR_KEYS = ("measurement", "units", "noise_model", "validity_flag", "timestamp")
FOOTPRINT_COLUMNS = ("range_m", "range_source", "ifov_rad", "footprint_m", "resolvable_m")
THERMAL_COLUMNS = ("thermal_ifov_rad", "thermal_footprint_m", "thermal_resolvable_m", "thermal_swath_h_m", "thermal_in_focus_as_shipped", "thermal_in_focus_refocused",
                   "thermal_focus_m", "thermal_defocus_blur_m", "thermal_defocus_blur_px", "thermal_within_coc")
# the Group 2 register sits beside this package in the monorepo; a package-only checkout names it here
REGISTER_OVERRIDE = os.environ.get("DT_MEASUREMENT_REGISTER", "")
# relative tolerance between a typed specification value and its catalog fact
FACT_RTOL = float(os.environ.get("DT_SPEC_FACT_RTOL", "1e-9"))
# tolerance between a typed mount position and its recomputation from the published USD
MOUNT_TOL_M = float(os.environ.get("DT_SPEC_MOUNT_TOL_M", "1e-6"))


def load(path: Path) -> dict[str, Any]:
    """Read a specification document."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _parameters(node: Any, prefix: str) -> list[tuple[str, dict[str, Any]]]:
    """Every dict carrying a value, found under a node, with its dotted name."""
    found = []
    if isinstance(node, dict):
        if "value" in node:
            return [(prefix, node)]
        for key, child in node.items():
            found.extend(_parameters(child, f"{prefix}.{key}" if prefix else key))
    return found


def sheet_differences(old: Any, new: Any, prefix: str = "") -> list[str]:
    """Dotted names of every field whose value differs between two inspector sheets, lists compared whole."""
    if isinstance(old, dict) and isinstance(new, dict):
        found = []
        for key in sorted(set(old) | set(new)):
            found.extend(sheet_differences(old.get(key), new.get(key), f"{prefix}.{key}" if prefix else key))
        return found
    return [] if old == new else [prefix]


def register_path(spec: dict[str, Any], package_root: Path) -> Path:
    """The Group 2 measurement register the specification aligns with: the override when set, else the monorepo copy beside the package."""
    return Path(REGISTER_OVERRIDE) if REGISTER_OVERRIDE else Path(package_root).parent / spec["aligned_with"]["measurement_register"]


def facts_table(spec: dict[str, Any], source: str) -> dict[str, list[str]]:
    """The catalog facts of one source, read from the facts table of its catalog run of record."""
    table = spec["sources"][source]["facts_table"]
    rows = {}
    with Path(table["path"]).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["source_id"] == source:
                rows[row["fact"]] = ast.literal_eval(row["values"])
    return rows


def fact_value(entry: dict[str, Any], facts: dict[str, list[str]]) -> Any:
    """The catalog value an entry cites, indexed and scaled into the entry's units."""
    raw = facts[entry["fact"]]
    index = entry.get("index")
    picked = raw if index is None else ([raw[i] for i in index] if isinstance(index, list) else raw[index])
    scale = float(entry.get("scale", 1.0))
    return [float(v) * scale for v in picked] if isinstance(picked, list) else float(picked) * scale


def _close(a: Any, b: Any) -> bool:
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b, strict=False))
    return abs(float(a) - float(b)) <= FACT_RTOL * max(abs(float(a)), abs(float(b)), 1e-300)


def check_facts(spec: dict[str, Any]) -> list[str]:
    """Every typed value that cites a catalog fact must equal it; every uncatalogued datasheet value must be a named gap."""
    problems: list[str] = []
    cached: dict[str, dict[str, list[str]]] = {}
    gap_ids = {row["id"] for row in spec.get("gaps", [])}
    for name, source in (spec.get("sources") or {}).items():
        table = source.get("facts_table")
        if table and _sha256(Path(table["path"])) != table["sha256"]:
            problems.append(f"source {name} facts table {table['path']} sha256 differs from the pinned {table['sha256'][:16]}")
    # the star tracker block cites its own catalog and is checked by check_star_tracker
    for dotted, entry in _parameters({k: v for k, v in spec.items() if k != "star_tracker"}, ""):
        if "fact" in entry:
            source = entry.get("source", "").split(" ")[0]
            if source not in cached:
                cached[source] = facts_table(spec, source)
            if entry["fact"] not in cached[source]:
                problems.append(f"{dotted} cites fact {entry['fact']} absent from the {source} facts table")
            elif not _close(entry["value"], fact_value(entry, cached[source])):
                problems.append(f"{dotted} value {entry['value']} differs from catalog fact {entry['fact']} {fact_value(entry, cached[source])}")
        elif entry.get("catalog_status") == "not_catalogued" and entry.get("gap_id") not in gap_ids:
            problems.append(f"{dotted} is not catalogued and names no gap in the gaps block")
    return problems


def defocus_blur_m(focal: float, f_number: float, focus_m: float, range_m: float) -> float:
    """Thin-lens geometric blur diameter on the detector for a point at range_m with the lens focused at focus_m."""
    if math.isinf(range_m):
        return focal**2 / (f_number * (focus_m - focal))
    return focal**2 * abs(range_m - focus_m) / (f_number * range_m * (focus_m - focal))


def focus_window(focal: float, f_number: float, coc: float, near: float, far: float) -> tuple[float, float]:
    """Fixed focus distances that hold every range from near to far within the circle of confusion; empty when the lower end exceeds the upper."""
    lo = far * (focal**2 + coc * f_number * focal) / (focal**2 + coc * f_number * far)
    den = focal**2 - coc * f_number * near
    hi = near * (focal**2 - coc * f_number * focal) / den if den > 0 else math.inf
    return lo, hi


def hyperfocal_m(focal: float, f_number: float, coc: float) -> float:
    """Hyperfocal distance for a circle of confusion."""
    return focal**2 / (f_number * coc) + focal


def focus_distance_m(spec: dict[str, Any]) -> float:
    """The configured thermal focus distance: the DT_LWIR_FOCUS_M knob, default the specification's design value."""
    return float(os.environ.get("DT_LWIR_FOCUS_M", spec["sensors"]["thermal_camera"]["lens"]["focus"]["focus_distance_m"]["value"]))


def _contract_range(package_root: Path, contract_path: str, quantity: str) -> float:
    contract = yaml.safe_load((Path(package_root) / contract_path).read_text(encoding="utf-8"))
    return float({row["id"]: row for row in contract["quantities"]}[quantity]["value"])


def lens_survey(spec: dict[str, Any], package_root: Path) -> list[dict[str, Any]]:
    """Every candidate thermal lens with its IFOV, lens-scaled NEDT factor, as-shipped coverage and refocus window, and whether the selection rule keeps it."""
    camera = spec["sensors"]["thermal_camera"]
    lens = camera["lens"]
    pitch = float(camera["pixel_pitch_m"]["value"])
    selection = lens["selection_range"]
    near = _contract_range(package_root, selection["mission_contract"], selection["near_quantity"])
    survey = _contract_range(package_root, selection["mission_contract"], selection["far_quantity"])
    coc = float(lens["focus"]["circle_of_confusion_m"]["value"])
    rows = []
    for name, body in lens["candidates"].items():
        focal = float(body["focal_length_m"]["value"])
        f_number = float(body["f_number"]["value"])
        transmission = float(body["transmission"]["value"])
        refocused = float(body["near_focus_refocused_m"]["value"])
        lo, hi = focus_window(focal, f_number, coc, near, survey)
        rows.append({"lens": name, "focal_length_m": focal, "f_number": f_number, "transmission": transmission, "mtf_nyquist": float(body["mtf_nyquist_on_axis"]["value"]),
                     "near_focus_as_shipped_m": float(body["near_focus_as_shipped_m"]["value"]), "near_focus_refocused_m": refocused,
                     "ifov_rad": pitch / focal, "netd_scale": f_number**2 / transmission, "selection_near_m": near, "selection_range_m": survey,
                     "survey_in_focus_as_shipped": float(body["near_focus_as_shipped_m"]["value"]) <= survey,
                     "circle_of_confusion_m": coc, "hyperfocal_m": hyperfocal_m(focal, f_number, coc),
                     "focus_window_lo_m": lo, "focus_window_hi_m": "inf" if math.isinf(hi) else hi,
                     "refocus_qualifies": lo <= hi and lo >= refocused})
    kept = [row for row in rows if row["refocus_qualifies"]]
    chosen = min(kept, key=lambda row: (row["ifov_rad"], row["netd_scale"]))["lens"] if kept else None
    for row in rows:
        row["selected_by_rule"] = row["lens"] == chosen
    return rows


def housing_mount(usd_path: Path, prim: str, clearance_m: float) -> list[float]:
    """Mount position by the published navigation-camera rule: lens bounds centre, moved to the baffle front plus the entrance-pupil clearance along +Y."""
    from pxr import Usd, UsdGeom  # optional: only the mount recomputation needs OpenUSD

    stage = Usd.Stage.Open(str(usd_path))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    lens = cache.ComputeWorldBound(stage.GetPrimAtPath(prim + "/Lens")).ComputeAlignedRange()
    baffle = cache.ComputeWorldBound(stage.GetPrimAtPath(prim + "/BlackBaffle")).ComputeAlignedRange()
    centre = [(lens.GetMin()[i] + lens.GetMax()[i]) / 2.0 for i in range(3)]
    centre[1] = baffle.GetMax()[1] + clearance_m
    return centre


def check_focus(spec: dict[str, Any], package_root: Path) -> list[str]:
    """The configured focus must sit in the selected lens's window, and every typed derived focus value must equal its recomputation."""
    problems: list[str] = []
    camera = spec["sensors"]["thermal_camera"]
    block = camera["lens"]["focus"]
    body = camera["lens"]["candidates"][camera["lens"]["selected"]]
    focal, f_number = float(body["focal_length_m"]["value"]), float(body["f_number"]["value"])
    pitch = float(camera["pixel_pitch_m"]["value"])
    coc = float(block["circle_of_confusion_m"]["value"])
    pixels = float(spec["observability"]["resolvable_pixels"]["value"])
    if not _close(coc, pixels * pitch):
        problems.append(f"circle of confusion {coc} is not {pixels:g} pixels of the {pitch} pitch")
    selection = camera["lens"]["selection_range"]
    near = _contract_range(package_root, selection["mission_contract"], selection["near_quantity"])
    far = _contract_range(package_root, selection["mission_contract"], selection["far_quantity"])
    lo, hi = focus_window(focal, f_number, coc, near, far)
    focus = focus_distance_m(spec)
    if not lo <= focus <= hi:
        problems.append(f"focus distance detected {focus} m lies outside the configured window [{lo}, {hi}] m for {near} m to {far} m")
    typed = float(block["focus_distance_m"]["value"])
    for name, recomputed in (("hyperfocal_m", hyperfocal_m(focal, f_number, coc)), ("focus_window_m", [lo, hi]), ("blur_at_infinity_m", defocus_blur_m(focal, f_number, typed, math.inf))):
        if not _close(block[name]["value"], recomputed):
            problems.append(f"lens.focus.{name} typed {block[name]['value']} differs from the recomputed {recomputed}")
    return problems


def check_thermal(spec: dict[str, Any], package_root: Path) -> list[str]:
    """The thermal camera's lens choice and mount must follow their stated rules, and the star tracker block must pass check_star_tracker."""
    problems: list[str] = []
    camera = spec["sensors"].get("thermal_camera")
    if camera:
        chosen = [row["lens"] for row in lens_survey(spec, package_root) if row["selected_by_rule"]]
        if chosen != [camera["lens"]["selected"]]:
            problems.append(f"thermal lens {camera['lens']['selected']} is not the rule's choice {chosen}")
        problems.extend(check_focus(spec, package_root))
        mount = spec["mounts"]["thermal_camera"]
        try:
            recomputed = housing_mount(Path(mount["usd"]), mount["value"]["source_prim"], float(mount["entrance_pupil_clearance_m"]["value"]))
        except ImportError:
            print("[INSPECTOR SPEC note] pxr not importable; thermal mount recomputation skipped")
        else:
            if max(abs(a - b) for a, b in zip(recomputed, mount["value"]["position_body_m"], strict=False)) > MOUNT_TOL_M:
                problems.append(f"thermal mount {mount['value']['position_body_m']} differs from the recomputed {recomputed}")
    problems.extend(check_star_tracker(spec, package_root))
    return problems


def check_star_tracker(spec: dict[str, Any], package_root: Path) -> list[str]:
    """A pending block must not already exist; a merged block must equal its pinned file and every value must equal its catalog fact."""
    tracker = spec.get("star_tracker")
    if not tracker:
        return []
    if tracker.get("status") == "pending":
        return [f"star tracker block {tracker['pending_file']} now exists; include it verbatim and clear the pending status"] if Path(tracker["pending_file"]).is_file() else []
    if tracker.get("status") != "merged":
        return [f"star tracker status {tracker.get('status')!r} is neither pending nor merged"]
    problems: list[str] = []
    origin, block = tracker["merged_from"], tracker["block"]
    copy_path = Path(package_root) / origin["readable_copy"]
    if not copy_path.is_file():
        print(f"[INSPECTOR SPEC note] star tracker source copy {copy_path} not readable; verbatim check skipped")
    elif _sha256(copy_path) != origin["sha256"]:
        problems.append(f"star tracker source copy {copy_path} sha256 differs from the pinned {origin['sha256'][:16]}")
    elif load(copy_path) != block:
        problems.append(f"star tracker block differs from {copy_path}; include it verbatim")
    table = Path(origin["facts_table"]["path"])
    if not table.is_file():
        return problems + [f"star tracker facts table {table} is not readable"]
    if _sha256(table) != origin["facts_table"]["sha256"]:
        problems.append(f"star tracker facts table {table} sha256 differs from the pinned {origin['facts_table']['sha256'][:16]}")
    rows = {}
    with table.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[(row["source_id"], row["fact"])] = (ast.literal_eval(row["values"]), row["page"])
    for name, entry in block["values"].items():
        key = (entry["source_id"], entry["fact"])
        if entry["source_id"] not in block["sources"]:
            problems.append(f"star_tracker.block.values.{name} cites {entry['source_id']}, absent from the block sources")
        if key not in rows:
            problems.append(f"star_tracker.block.values.{name} cites fact {key[1]} absent from the {key[0]} facts")
            continue
        raw, page = rows[key]
        if str(entry.get("page")) != str(page):
            problems.append(f"star_tracker.block.values.{name} page {entry.get('page')} differs from the catalog page {page}")
        if "value" in entry:
            catalog = [float(v) for v in raw] if isinstance(entry["value"], list) else float(raw[0])
            if (isinstance(entry["value"], list) and len(raw) != len(entry["value"])) or (not isinstance(entry["value"], list) and len(raw) != 1) or not _close(entry["value"], catalog):
                problems.append(f"star_tracker.block.values.{name} value {entry['value']} differs from catalog fact {key[1]} {raw}")
    return problems


def validate(spec: dict[str, Any], package_root: Path) -> list[str]:
    """Every problem the specification carries against the G1-23 acceptance and the Group 2 measurement register."""
    problems: list[str] = []
    extends = Path(spec["extends"]["path"])
    if not extends.is_file():
        problems.append(f"extended sheet {extends} does not exist")
    elif _sha256(extends) != spec["extends"]["sha256"]:
        problems.append(f"extended sheet {extends} sha256 differs from the pinned {spec['extends']['sha256'][:16]}")
    else:
        current = load(extends)
        for old in spec["extends"].get("superseded") or []:
            if not old.get("readable_copy"):
                problems.append(f"superseded sheet {old['sha256'][:16]} names no readable_copy, so its differences cannot be checked")
                continue
            copy_path = assetpaths.resolve(old["readable_copy"])
            if not copy_path.is_file():
                problems.append(f"superseded sheet copy {copy_path} is missing, so the differences of {old['sha256'][:16]} cannot be checked")
                continue
            if _sha256(copy_path) != old["sha256"]:
                problems.append(f"superseded sheet copy {copy_path} sha256 differs from its pinned {old['sha256'][:16]}")
                continue
            differences = sheet_differences(load(copy_path), current)
            if sorted(old.get("differs_in") or []) != differences:
                problems.append(f"superseded sheet {old['sha256'][:16]} differs_in {old.get('differs_in')} is not the measured {differences}")
    for name, source in (spec.get("sources") or {}).items():
        missing = [key for key in ("url", "retrieved_utc", "sha256", "bytes") if not source.get(key)]
        if missing:
            problems.append(f"source {name} lacks {missing}")
    for sensor, body in spec["sensors"].items():
        missing = [key for key in SENSOR_KEYS if not body.get(key)]
        if missing:
            problems.append(f"sensor {sensor} lacks {missing}")
        if not isinstance(body.get("noise_model"), dict) or not body["noise_model"].get("form"):
            problems.append(f"sensor {sensor} noise model states no form")
        if "sample_rate_hz" not in body and sensor != "camera":
            problems.append(f"sensor {sensor} declares no sample rate")
        for dotted, entry in _parameters(body, f"sensors.{sensor}"):
            if entry.get("basis") not in BASES:
                problems.append(f"{dotted} basis {entry.get('basis')!r} is not one of {BASES}")
            elif entry["basis"] in ("datasheet", "published", "measured") and not entry.get("source"):
                problems.append(f"{dotted} is {entry['basis']} but names no source")
            if entry.get("basis") == "datasheet" and entry.get("source", "").split(" ")[0] not in (spec.get("sources") or {}):
                problems.append(f"{dotted} cites a datasheet that is not in the sources block")
    register_file = register_path(spec, package_root)
    pinned = spec["aligned_with"].get("measurement_register_sha256")
    if not register_file.is_file():
        problems.append(f"measurement register {register_file} does not exist; set DT_MEASUREMENT_REGISTER in a package-only checkout")
    elif not pinned:
        problems.append("aligned_with pins no measurement_register_sha256")
    elif _sha256(register_file) != pinned:
        problems.append(f"measurement register {register_file} sha256 differs from the pinned {pinned[:16]}; the Group 2 interface changed")
    else:
        register = {row["field"]: row for row in json.loads(register_file.read_text(encoding="utf-8"))["fields"]}
        for row in spec.get("record_fields", []):
            if row["field"] not in register:
                problems.append(f"record field {row['field']} is not in the Group 2 measurement register")
            elif register[row["field"]]["model_access"] != row["access"]:
                problems.append(f"record field {row['field']} access {row['access']} differs from the register's {register[row['field']]['model_access']}")
    overlap = set(spec.get("observable_allowlist", [])) & set(spec.get("truth_only", []))
    if overlap:
        problems.append(f"fields both observable and truth-only: {sorted(overlap)}")
    for row in spec.get("record_fields", []):
        if row["field"] in spec.get("observable_allowlist", []) and row["access"].startswith("forbidden"):
            problems.append(f"record field {row['field']} is forbidden at inference but on the observable allowlist")
    for masked in spec.get("masked", []):
        if masked["field"] not in spec.get("truth_only", []):
            problems.append(f"masked field {masked['field']} is not declared truth-only")
    problems.extend(check_facts(spec))
    problems.extend(check_thermal(spec, package_root))
    return problems


def footprint_rows(spec: dict[str, Any], package_root: Path) -> list[dict[str, Any]]:
    """Pixel footprint and smallest resolvable feature at every range the mission contract and the published standoff declare."""
    published = yaml.safe_load(Path(spec["extends"]["path"]).read_text(encoding="utf-8"))
    ifov = float(published["camera"]["pixel_pitch_m"]) / float(published["camera"]["focal_length_m"])
    ranges_block = spec["observability"]["ranges"]
    contract = yaml.safe_load((Path(package_root) / ranges_block["mission_contract"]).read_text(encoding="utf-8"))
    quantities = {row["id"]: row for row in contract["quantities"]}
    ranges: list[tuple[float, str]] = []
    for quantity_id in ranges_block["mission_quantities"]:
        row = quantities[quantity_id]
        if row["units"] != "m":
            raise ValueError(f"mission quantity {quantity_id} is in {row['units']}, not metres")
        ranges.append((float(row["value"]), f"{ranges_block['mission_contract']}#{quantity_id}"))
    node: Any = published
    for part in ranges_block["published_standoff"].split("."):
        node = node[part]
    for index, value in enumerate(node):
        ranges.append((float(value), f"inspector_spec.yaml#{ranges_block['published_standoff']}[{index}]"))
    pixels = float(spec["observability"]["resolvable_pixels"]["value"])
    rows = [{"range_m": r, "range_source": s, "ifov_rad": ifov, "footprint_m": r * ifov, "resolvable_m": pixels * r * ifov} for r, s in sorted(ranges)]
    camera = spec["sensors"].get("thermal_camera")
    if camera:
        lens = camera["lens"]["candidates"][camera["lens"]["selected"]]
        thermal_ifov = float(camera["pixel_pitch_m"]["value"]) / float(lens["focal_length_m"]["value"])
        half_h = math.radians(float(lens["hfov_deg"]["value"])) / 2.0
        focal, f_number = float(lens["focal_length_m"]["value"]), float(lens["f_number"]["value"])
        pitch = float(camera["pixel_pitch_m"]["value"])
        coc = float(camera["lens"]["focus"]["circle_of_confusion_m"]["value"])
        focus = focus_distance_m(spec)
        for row in rows:
            r = row["range_m"]
            blur = defocus_blur_m(focal, f_number, focus, r)
            row.update({"thermal_ifov_rad": thermal_ifov, "thermal_footprint_m": r * thermal_ifov, "thermal_resolvable_m": pixels * r * thermal_ifov,
                        "thermal_swath_h_m": 2.0 * r * math.tan(half_h),
                        "thermal_in_focus_as_shipped": r >= float(lens["near_focus_as_shipped_m"]["value"]),
                        "thermal_in_focus_refocused": r >= float(lens["near_focus_refocused_m"]["value"]),
                        "thermal_focus_m": focus, "thermal_defocus_blur_m": blur, "thermal_defocus_blur_px": blur / pitch, "thermal_within_coc": blur <= coc})
    return rows


def write_footprint(spec_path: Path, package_root: Path) -> Path:
    """Regenerate the footprint table and its sidecar beside the specification."""
    spec = load(spec_path)
    rows = footprint_rows(spec, package_root)
    out = Path(package_root) / spec["observability"]["footprint_table"]
    columns = FOOTPRINT_COLUMNS + (THERMAL_COLUMNS if "thermal_camera" in spec["sensors"] else ())
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{row[key]:.9g}" if isinstance(row[key], float) else row[key]) for key in columns})
    sidecar = {"generated_by": f"python -m dtlib.inspector_spec --spec {spec_path} --write-footprint", "specification": str(spec_path), "extends": spec["extends"], "rows": len(rows), "table_sha256": _sha256(out)}
    if "thermal_camera" in spec["sensors"]:
        sidecar["thermal_lens_rule"] = spec["sensors"]["thermal_camera"]["lens"]["selection_rule"]
        sidecar["thermal_lens_survey"] = lens_survey(spec, package_root)
        focus = spec["sensors"]["thermal_camera"]["lens"]["focus"]
        sidecar["thermal_focus"] = {"focus_distance_m": focus_distance_m(spec), "knob": focus["focus_distance_m"]["knob"], "decision": focus["focus_distance_m"]["source"],
                                    "circle_of_confusion_m": focus["circle_of_confusion_m"]["value"], "blur_rule": "f^2 |s - s_f| / (N s (s_f - f))"}
    out.with_suffix(".sidecar.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=Path("interface/v2/inspector_spec_v0.yaml"))
    parser.add_argument("--package-root", type=Path, default=Path.cwd())
    parser.add_argument("--write-footprint", action="store_true")
    args = parser.parse_args(argv)
    problems = validate(load(args.spec), args.package_root)
    for problem in problems:
        print(f"[INSPECTOR SPEC problem] {problem}")
    if args.write_footprint:
        print(f"[INSPECTOR SPEC footprint] {write_footprint(args.spec, args.package_root)}")
    print(f"[INSPECTOR SPEC done] problems={len(problems)}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
