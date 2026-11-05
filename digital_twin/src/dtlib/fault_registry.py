"""Validate a G1-24 fault registry: at least three visual and three temporal families with three severity bands each, an explicit no-fault state, visual bands read from the G1-23 footprint table, truth that only reaches truth-only fields, confounders that exist, injections that name real programs, pinned scene and inspector paths, cross-target family classes, damage sites and a frozen sample budget. A fault_registry_v3 document goes through validate_v3."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

BANDS = ("minor", "moderate", "severe")
KINDS = ("target_damage", "inspector_fault", "environmental_disturbance")
INJECTION_STATUSES = ("implemented", "command", "specified")
MIN_VISUAL_FAMILIES = 3
MIN_TEMPORAL_FAMILIES = 3
# the footprint rows that bound the visual bands, in order: lower bound of minor, of moderate, of severe
BAND_RANGE_SOURCES = ("minimum_clearance", "survey_clearance", "initial_clearance")
VISUAL_CLASSES = ("blanket_loss", "membrane_or_panel_tear", "micrometeoroid_crater")
TEMPORAL_CLASSES = ("attitude_estimate_fault", "thrust_fault", "power_fault")
MATCHED_PAIRS = ("closeup", "reference", "occlusion_control", "below_resolution")
# fault_registry_v3: one visual family per damage profile family, impact energy bands by recurrence, temporal families from the v2 proposal
VISUAL_CLASSES_V3 = ("micrometeoroid_crater", "film_perforation", "membrane_or_panel_tear", "blanket_loss", "thermal_anomaly", "leak_plume")
TEMPORAL_PROFILE_FAMILIES = ("inspector_temporal",)
V3_SOURCES = ("damage_profile", "impact_severity", "temporal_faults", "inspector_spec")
V3_RECURRENCE_YEARS = (1.0, 10.0, 100.0)
SENSOR_CHANNELS = ("visible", "thermal_lwir")
DECISION_ID = re.compile(r"^D-[a-z0-9]+-\d{3}$")
PROVENANCE_KEYS = ("source", "sources", "basis", "derivation", "fact", "attempt", "verified_by", "profile_family", "evidence")
# the project seed is the one number the standard allows bare
PROVENANCE_EXEMPT = ("seed_base",)
SHARED_ASSETS = "/data/shared/assets/"
# where the Group 2 privilege register is read, in order; the package's sibling benchmark tree first, then that group's published entrance
PRIVILEGE_REGISTERS = tuple(
    item for item in os.environ.get("DT_PRIVILEGE_REGISTERS", "/data/groups/benchmark/source/interface/field_privilege_register_v2.json").split(",") if item
)


def load(path: Path) -> dict[str, Any]:
    """Read a registry document."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _resolvable_by_quantity(table: Path) -> dict[str, float]:
    with Path(table).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {row["range_source"].split("#", 1)[-1]: float(row["resolvable_m"]) for row in rows}


def _preset_exists(reference: str, root: Path) -> bool:
    path, _, key = reference.partition("#")
    file = Path(root) / path
    if not file.is_file():
        return False
    document = yaml.safe_load(file.read_text(encoding="utf-8"))
    if not key:
        return True
    node: Any = document
    for part in key.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, dict) and isinstance(node.get("presets"), dict) and part in node["presets"]:
            node = node["presets"][part]
        else:
            return False
    return True


def _knob_value(reference: str, root: Path) -> Any:
    """The value a `file#KEY` citation resolves to in a knob document, or None."""
    path, _, key = reference.partition("#")
    file = Path(root) / path
    if not key or not file.is_file():
        return None
    node = yaml.safe_load(file.read_text(encoding="utf-8"))
    if isinstance(node, dict) and isinstance(node.get("knobs"), dict) and key.split(".")[0] not in node:
        node = node["knobs"]
    for part in key.split("."):
        node = node.get(part) if isinstance(node, dict) else None
    return node["value"] if isinstance(node, dict) and "value" in node else node


def measurement_specification(registry: dict[str, Any], root: Path) -> Path | None:
    """The inspector measurement specification the registry's mission contract names, or None when it does not resolve."""
    contract = registry.get("mission_contract")
    if not contract or not (Path(root) / contract).is_file():
        return None
    named = ((yaml.safe_load((Path(root) / contract).read_text(encoding="utf-8")).get("mission") or {}).get("inspector") or {}).get("measurement_specification")
    return Path(root) / named if named and (Path(root) / named).is_file() else None


def _spec_citations(node: Any) -> set[str]:
    """Every inspector specification file the registry cites, anywhere in its text."""
    text = json.dumps(node)
    return set(re.findall(r"interface/v2/inspector_spec_v\d+\.yaml", text))


def _shared_asset_paths(node: Any) -> list[str]:
    """Every /data/shared/assets path the registry cites, without its key suffix."""
    return sorted({match.split("#", 1)[0] for match in re.findall(r"/data/shared/assets/[^\s\"',#}\]]+(?:#[^\s\"',}\]]+)?", json.dumps(node))})


def privilege_register(root: Path) -> Path | None:
    """The Group 2 field privilege register the denied-field check reads, or None when no copy is reachable."""
    for candidate in (Path(root).parent / "benchmark" / "interface" / "field_privilege_register_v2.json", *map(Path, PRIVILEGE_REGISTERS)):
        if candidate.is_file():
            return candidate
    return None


def _validate_budget(budget: dict[str, Any], root: Path) -> list[str]:
    problems = []
    if budget.get("status") != "frozen":
        problems.append(f"sample budget status {budget.get('status')!r} is not frozen")
    minimum = (budget.get("evaluation_minimum_per_cell") or {}).get("value")
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum <= 0:
        problems.append("sample budget evaluation_minimum_per_cell is not a positive integer")
    visual, temporal = budget.get("visual") or {}, budget.get("temporal") or {}
    variants = (visual.get("variants_per_cell") or {}).get("value")
    if isinstance(variants, bool) or not isinstance(variants, int) or variants <= 0:
        problems.append("sample budget visual variants_per_cell is not a positive integer")
    if tuple(visual.get("matched_pairs_per_variant") or ()) != MATCHED_PAIRS:
        problems.append(f"sample budget visual matched pairs {visual.get('matched_pairs_per_variant')} are not {list(MATCHED_PAIRS)}")
    episodes = (temporal.get("episodes_per_cell") or {}).get("value")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
        problems.append("sample budget temporal episodes_per_cell is not a positive integer")
    horizon = temporal.get("horizon_s") or {}
    cited = _knob_value(str(horizon.get("source", "")), root)
    if cited is None or float(cited) != float(horizon.get("value", -1)):
        problems.append(f"sample budget horizon {horizon.get('value')} does not equal its source {horizon.get('source')} ({cited})")
    return problems


def _node_at(document: Any, dotted: str) -> Any:
    node = document
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _resolve_ref(reference: str, root: Path) -> Any:
    """The node a `path#dotted.key` citation names, or None when the file or key is missing."""
    path, _, key = str(reference).partition("#")
    file = Path(root) / path
    if not file.is_file():
        return None
    document = yaml.safe_load(file.read_text(encoding="utf-8"))
    return _node_at(document, key) if key else document


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _visibility_problems(bands: dict[str, Any], table: Path) -> list[str]:
    """The observability size bands read from the footprint table, as v2 checks them."""
    problems = []
    if tuple(bands) != BANDS:
        return [f"visibility bands {tuple(bands)} are not {BANDS}"]
    if not table.is_file():
        return [f"footprint table {table} does not exist"]
    resolvable = _resolvable_by_quantity(table)
    for band, quantity in zip(BANDS, BAND_RANGE_SOURCES, strict=True):
        if quantity not in resolvable or bands[band]["min_size_m"] != resolvable[quantity]:
            problems.append(f"band {band} lower bound {bands[band]['min_size_m']} is not resolvable_m at {quantity} ({resolvable.get(quantity)})")
    for lower, upper in zip(BANDS, BANDS[1:], strict=False):
        if bands[lower]["max_size_m"] != bands[upper]["min_size_m"]:
            problems.append(f"band {lower} does not end where {upper} begins")
    return problems


def _unsourced_numbers(node: Any, path: str = "", sourced: bool = False) -> list[str]:
    """Paths of numeric values with no provenance key on their own mapping or any enclosing one."""
    out = []
    if isinstance(node, dict):
        here = sourced or any(k in node for k in PROVENANCE_KEYS)
        for key, value in node.items():
            child = f"{path}.{key}" if path else str(key)
            if child in PROVENANCE_EXEMPT:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool) and not here:
                out.append(child)
            elif isinstance(value, (dict, list)):
                out.extend(_unsourced_numbers(value, child, here))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            if isinstance(value, (int, float)) and not isinstance(value, bool) and not sourced:
                out.append(f"{path}[{i}]")
            elif isinstance(value, (dict, list)):
                out.extend(_unsourced_numbers(value, f"{path}[{i}]", sourced))
    return out


def validate_v3(registry: dict[str, Any], root: Path) -> dict[str, Any]:
    """Problems of a fault_registry_v3 document: sources pinned by digest, visual families that mirror the damage profile, impact-energy severity read from the severity table, temporal families that mirror the temporal proposal, the LWIR channel declared through the inspector spec, and every scratch reference marked unsealed."""
    root = Path(root)
    problems: list[str] = []
    if (registry.get("no_fault") or {}).get("truth", {}).get("fault_present") is not False:
        problems.append("no explicit no_fault state with truth fault_present false")
    for name, entry in {**(registry.get("sources") or {}), "extends": registry.get("extends") or {}, "basis": (registry.get("generated_by") or {}).get("basis") or {}}.items():
        file = root / str(entry.get("path", ""))
        if not file.is_file():
            problems.append(f"source {name} {entry.get('path')} does not exist")
        elif _sha256(file) != entry.get("sha256"):
            problems.append(f"source {name} {entry.get('path')} sha256 differs from the registry's pin; regenerate the registry")
    for name in V3_SOURCES:
        if name not in (registry.get("sources") or {}):
            problems.append(f"no {name} source is named")
    sources = {k: yaml.safe_load((root / v["path"]).read_text(encoding="utf-8")) for k, v in (registry.get("sources") or {}).items() if (root / str(v.get("path", ""))).is_file()}
    # the measurement specification: v1.1 may stand in for the contract's v1 only as its declared extension
    spec_path = measurement_specification(registry, root)
    spec_rel = registry.get("inspector_spec", "")
    spec = sources.get("inspector_spec") or {}
    if spec_path is None:
        problems.append("the registry names no mission contract whose mission.inspector.measurement_specification resolves")
    elif spec_rel != spec_path.relative_to(root).as_posix() and (spec.get("extends_specification") or {}).get("path") != spec_path.relative_to(root).as_posix():
        problems.append(f"inspector spec {spec_rel} neither is nor extends the contract's measurement specification {spec_path.relative_to(root).as_posix()}")
    truth_only = set(spec.get("truth_only") or [])
    truth_field = (registry.get("truth_access") or {}).get("register_field")
    if truth_field not in truth_only:
        problems.append(f"truth register field {truth_field!r} is not truth-only in {spec_rel}")
    thermal = registry.get("thermal_channel") or {}
    for key in ("sensor", "mount", "sampling"):
        if _resolve_ref(thermal.get(key, ""), root) is None:
            problems.append(f"thermal channel {key} {thermal.get(key)!r} does not resolve")
    for field in thermal.get("truth_only") or []:
        if field not in truth_only:
            problems.append(f"thermal truth field {field} is not truth-only in {spec_rel}")
    privilege = privilege_register(root)
    privilege_check = {"status": "not_checked", "reason": "no Group 2 privilege register is reachable from this root"}
    if privilege is not None:
        denied = set(json.dumps(json.loads(privilege.read_text(encoding="utf-8"))).replace('"', " ").split())
        missing = [f for f in (registry.get("truth_access") or {}).get("group2_denied_fields", []) if f not in denied]
        privilege_check = {"status": "fail" if missing else "pass", "register": str(privilege), "not_denied": missing}
        if missing:
            problems.append(f"Group 2 privilege register does not deny {missing}")
    problems.extend(_visibility_problems(registry.get("visibility_bands") or {}, root / (registry.get("observability") or {}).get("footprint_table", "")))
    for confounder in registry.get("confounders", []):
        if not _preset_exists(confounder["source"], root):
            problems.append(f"confounder {confounder['id']} source {confounder['source']} does not resolve")
    scene = registry.get("target_scene") or {}
    expected = f"{SHARED_ASSETS}digital_twin/{scene.get('deliverable')}/versions/{scene.get('version')}/"
    if not str(registry.get("target_stage", "")).startswith(expected):
        problems.append(f"target stage {registry.get('target_stage')} is not under the pinned scene version {expected}")
    for cited in _shared_asset_paths(registry):
        if "/versions/" not in cited:
            problems.append(f"{cited} is not a pinned versions/<version>/ path")
    problems.extend(_validate_budget(registry.get("sample_budget") or {}, root))
    for key in ("target_swap", "observability"):
        if not (registry.get("decisions") or {}).get(key):
            problems.append(f"no {key} decision is cited")
    rows = []
    profile = sources.get("damage_profile") or {}
    severity = sources.get("impact_severity") or {}
    temporal = sources.get("temporal_faults") or {}
    target = registry.get("target")
    for name, doc in sources.items():
        if name != "inspector_spec" and doc.get("target") != target:
            problems.append(f"source {name} names target {doc.get('target')!r}, the registry {target!r}")
    taxonomy_text = (root / profile["taxonomy"]).read_text(encoding="utf-8") if profile.get("taxonomy") and (root / profile["taxonomy"]).is_file() else ""
    visual = (registry.get("families") or {}).get("visual") or {}
    expected_visual = set(profile.get("families") or {}) - set(TEMPORAL_PROFILE_FAMILIES)
    if set(visual) != expected_visual:
        problems.append(f"visual families {sorted(visual)} are not the damage profile's {sorted(expected_visual)}")
    source_bands = [{k: b.get(k) for k in ("id", "recurrence_years", "energy_j")} for b in severity.get("bands") or []]
    if [b["recurrence_years"] for b in source_bands] != list(V3_RECURRENCE_YEARS):
        problems.append(f"impact severity recurrences {[b['recurrence_years'] for b in source_bands]} are not {list(V3_RECURRENCE_YEARS)}")
    seen = []
    for name, fam in visual.items():
        pf = (profile.get("families") or {}).get(name) or {}
        if fam.get("family_class") not in VISUAL_CLASSES_V3:
            problems.append(f"family {name} family_class {fam.get('family_class')!r} is not one of {VISUAL_CLASSES_V3}")
        seen.append(fam.get("family_class"))
        if bool(fam.get("applicable")) != bool(pf.get("applicable")):
            problems.append(f"family {name} applicable {fam.get('applicable')} is not the profile's {pf.get('applicable')}")
        if list(fam.get("host_classes") or []) != list(pf.get("host_classes") or []):
            problems.append(f"family {name} hosts {fam.get('host_classes')} are not the profile's {pf.get('host_classes')}")
        if fam.get("applicable"):
            if not fam.get("host_classes"):
                problems.append(f"family {name} is applicable and names no host class")
            for cls in fam.get("host_classes") or []:
                if not re.search(rf"\b{re.escape(cls)}\b", taxonomy_text):
                    problems.append(f"family {name} host class {cls} is not in {profile.get('taxonomy')}")
        elif not fam.get("not_applicable_reason"):
            problems.append(f"family {name} is not applicable and gives no reason")
        sev = fam.get("severity") or {}
        if sev.get("basis") == "impact_energy_by_recurrence":
            if [{k: b.get(k) for k in ("id", "recurrence_years", "energy_j")} for b in sev.get("bands") or []] != source_bands:
                problems.append(f"family {name} impact energy bands are not the severity table's")
            if sev.get("attempt") != (severity.get("provenance") or {}).get("attempt"):
                problems.append(f"family {name} severity attempt is not the severity table's")
        elif not sev.get("gap"):
            problems.append(f"family {name} severity basis {sev.get('basis')!r} is neither impact energy nor a declared gap")
        for channel, ref in (fam.get("channels") or {}).items():
            if channel in SENSOR_CHANNELS and _resolve_ref(ref, root) is None:
                problems.append(f"family {name} channel {channel} {ref} does not resolve")
        runs = fam.get("physics_runs")
        for run in runs if isinstance(runs, list) else []:
            attempt = str(run.get("attempt", ""))
            if not Path(attempt).is_dir():
                problems.append(f"family {name} physics run {attempt} does not exist")
            if run.get("status") != ("unsealed" if re.match(r"/data/scratch2?/", attempt) else "sealed"):
                problems.append(f"family {name} physics run {attempt} status {run.get('status')!r} does not match where it lives")
        if not (isinstance(runs, list) and runs) and not (isinstance(runs, dict) and runs.get("gap")):
            problems.append(f"family {name} names no physics run and declares no gap")
        if not fam.get("decisions") or any(not DECISION_ID.match(d) for d in fam.get("decisions") or []):
            problems.append(f"family {name} decisions {fam.get('decisions')} are missing or malformed")
        if not fam.get("truth_fields"):
            problems.append(f"family {name} declares no truth fields")
        rows.append({"family": name, "group": "visual", "kind": fam.get("kind"), "injection": None, "family_class": fam.get("family_class"),
                     "applicable": fam.get("applicable"), "hosts": fam.get("host_classes"), "severity_basis": sev.get("basis")})
    if len(seen) != len(set(seen)):
        problems.append(f"visual family classes {seen} repeat")
    entries = (registry.get("families") or {}).get("temporal") or {}
    if set(entries) != set(temporal.get("families") or {}):
        problems.append(f"temporal families {sorted(entries)} are not the temporal proposal's {sorted(temporal.get('families') or {})}")
    classes = []
    for name, fam in entries.items():
        source_family = (temporal.get("families") or {}).get(name) or {}
        key = fam.get("severity_key")
        if key and fam.get("severity") != source_family.get(key):
            problems.append(f"temporal family {name} severity is not the proposal's {key} block")
        if fam.get("family_class") not in TEMPORAL_CLASSES:
            problems.append(f"temporal family {name} family_class {fam.get('family_class')!r} is not one of {TEMPORAL_CLASSES}")
        classes.append(fam.get("family_class"))
        injection = fam.get("injection") or {}
        if injection.get("status") not in INJECTION_STATUSES:
            problems.append(f"temporal family {name} injection status {injection.get('status')!r} is not one of {INJECTION_STATUSES}")
        if injection.get("status") == "specified" and not injection.get("reason"):
            problems.append(f"temporal family {name} is only specified and gives no reason")
        for field in ("program", "module"):
            if injection.get(field) and not (root / injection[field]).is_file():
                problems.append(f"temporal family {name} names {field} {injection[field]!r} that does not exist")
        if not fam.get("truth_fields"):
            problems.append(f"temporal family {name} declares no truth fields")
        if not fam.get("decisions") or any(not DECISION_ID.match(d) for d in fam.get("decisions") or []):
            problems.append(f"temporal family {name} decisions {fam.get('decisions')} are missing or malformed")
        rows.append({"family": name, "group": "temporal", "kind": fam.get("kind"), "injection": injection.get("status"), "family_class": fam.get("family_class"),
                     "applicable": True, "hosts": ["inspector"], "severity_basis": f"{key} of {fam.get('source')}" if key else "gap"})
    if sorted(set(classes)) != sorted(TEMPORAL_CLASSES):
        problems.append(f"temporal family classes {sorted(set(c for c in classes if c))} do not cover {sorted(TEMPORAL_CLASSES)}")
    cited = set(re.findall(r"/data/scratch2?/[^\s'\"(),;]+", json.dumps({k: v for k, v in registry.items() if k != "unsealed_references"})))
    marked = {u.get("path") for u in registry.get("unsealed_references") or [] if u.get("status") == "unsealed"}
    if cited - marked:
        problems.append(f"{len(cited - marked)} scratch references are not marked unsealed: {sorted(cited - marked)[:3]}")
    # each top-level section stands on its own provenance; the registry's own sources list vouches for no number
    unsourced = [p for k, v in registry.items() if k != "unsealed_references" and k not in PROVENANCE_EXEMPT for p in (_unsourced_numbers(v, k) if isinstance(v, (dict, list)) else [k] if isinstance(v, (int, float)) and not isinstance(v, bool) else [])]
    if unsourced:
        problems.append(f"{len(unsourced)} numbers carry no source, basis, derivation or attempt: {unsourced[:5]}")
    verdict = {
        "visual": len(visual), "temporal": len(entries), "applicable_visual": sum(bool(f.get("applicable")) for f in visual.values()),
        "impact_banded": sum((f.get("severity") or {}).get("basis") == "impact_energy_by_recurrence" for f in visual.values()),
        "unsealed_references": len(marked), "privilege_register": privilege_check,
    }
    return {"problems": problems, "families": rows, "verdict": verdict}


def validate_v4(registry: dict[str, Any], root: Path) -> dict[str, Any]:
    """Problems of a fault_registry_v4 document: every v3 check of its families and sources, the v3 registry it was generated from pinned by digest, the LWIR channel declared through a specification that marks both thermal maps truth-only, and the truth maps resolving to a published surface thermal state whose files and arrays match their pins."""
    import numpy as np

    root = Path(root)
    base = validate_v3({**registry, "schema": "fault_registry_v3"}, root)
    problems = list(base["problems"])
    origin = (registry.get("generated_by") or {}).get("from") or {}
    if not (root / str(origin.get("path", ""))).is_file() or _sha256(root / origin["path"]) != origin.get("sha256"):
        problems.append(f"the v3 registry {origin.get('path')} it was generated from is missing or differs from its pin")
    thermal = registry.get("thermal_channel") or {}
    for key in ("sensor", "mount", "sampling", "zoom_sensor", "zoom_mount"):
        if _resolve_ref(thermal.get(key, ""), root) is None:
            problems.append(f"thermal channel {key} {thermal.get(key)!r} does not resolve")
    specification = thermal.get("specification") or {}
    spec_file = root / str(specification.get("path", ""))
    if not spec_file.is_file() or _sha256(spec_file) != specification.get("sha256"):
        problems.append(f"thermal channel specification {specification.get('path')} is missing or differs from its pin")
    else:
        marked = set(yaml.safe_load(spec_file.read_text(encoding="utf-8")).get("truth_only") or [])
        for field in thermal.get("truth_only") or []:
            if field not in marked:
                problems.append(f"thermal truth field {field} is not truth-only in {specification['path']}")
    truth = registry.get("thermal_truth") or {}
    for part in ("state", "record"):
        entry = truth.get(part) or {}
        if not (root / str(entry.get("path", ""))).is_file() or _sha256(root / entry["path"]) != entry.get("sha256"):
            problems.append(f"thermal truth {part} {entry.get('path')} is missing or differs from its pin")
    publication = truth.get("publication") or {}
    record = root / str(publication.get("path", "")) / "PUBLICATION.json"
    if not record.is_file() or json.loads(record.read_text()).get("manifest_sha256") != publication.get("manifest_sha256"):
        problems.append(f"thermal truth publication {publication.get('path')} manifest differs from its pin")
    state = root / str((truth.get("state") or {}).get("path", ""))
    if state.is_file():
        with np.load(state) as arrays:
            for field, names in (truth.get("fields") or {}).items():
                absent = [name for name in names if name not in arrays.files]
                if absent:
                    problems.append(f"thermal truth {field} names arrays {absent} the state does not carry")
    for field in thermal.get("truth_only") or []:
        if field not in (truth.get("fields") or {}):
            problems.append(f"thermal truth field {field} has no source in thermal_truth")
    return {"problems": problems, "families": base["families"], "verdict": base["verdict"]}


def validate(registry: dict[str, Any], root: Path) -> dict[str, Any]:
    """Every problem the registry carries, with the per-family table and a verdict on what can be generated today."""
    if registry.get("schema") == "fault_registry_v4":
        return validate_v4(registry, root)
    if registry.get("schema") == "fault_registry_v3":
        return validate_v3(registry, root)
    root = Path(root)
    problems: list[str] = []
    version_two = registry.get("schema") == "fault_registry_v2"
    if (registry.get("no_fault") or {}).get("truth", {}).get("fault_present") is not False:
        problems.append("no explicit no_fault state with truth fault_present false")
    spec_path = measurement_specification(registry, root)
    if spec_path is None:
        problems.append("the registry names no mission contract whose mission.inspector.measurement_specification resolves")
    else:
        stale = sorted({ref for ref in _spec_citations(registry) if ref != spec_path.relative_to(root).as_posix()})
        if stale:
            problems.append(f"citations of {stale} are not the contract's measurement specification {spec_path.relative_to(root).as_posix()}")
    truth_field = registry.get("truth_access", {}).get("register_field")
    if spec_path is not None and spec_path.is_file():
        truth_only = set(yaml.safe_load(spec_path.read_text(encoding="utf-8")).get("truth_only") or [])
        if truth_field not in truth_only:
            problems.append(f"truth register field {truth_field!r} is not truth-only in {spec_path.name}")
    privilege = privilege_register(root)
    privilege_check = {"status": "not_checked", "reason": "no Group 2 privilege register is reachable from this root", "searched": [str(root.parent / "benchmark" / "interface"), *PRIVILEGE_REGISTERS]}
    if privilege is not None:
        denied = set(json.dumps(json.loads(privilege.read_text(encoding="utf-8"))).replace('"', " ").split())
        missing = [f for f in registry.get("truth_access", {}).get("group2_denied_fields", []) if f not in denied]
        privilege_check = {"status": "fail" if missing else "pass", "register": str(privilege), "not_denied": missing}
        if missing:
            problems.append(f"Group 2 privilege register does not deny {missing}")
    bands = registry.get("severity_bands") or {}
    if tuple(bands) != BANDS:
        problems.append(f"severity bands {tuple(bands)} are not {BANDS}")
    table = root / registry.get("observability", {}).get("footprint_table", "")
    if table.is_file() and tuple(bands) == BANDS:
        resolvable = _resolvable_by_quantity(table)
        for band, quantity in zip(BANDS, BAND_RANGE_SOURCES, strict=True):
            if quantity not in resolvable or bands[band]["min_size_m"] != resolvable[quantity]:
                problems.append(f"band {band} lower bound {bands[band]['min_size_m']} is not resolvable_m at {quantity} ({resolvable.get(quantity)})")
        for lower, upper in zip(BANDS, BANDS[1:], strict=False):
            if bands[lower]["max_size_m"] != bands[upper]["min_size_m"]:
                problems.append(f"band {lower} does not end where {upper} begins")
    elif not table.is_file():
        problems.append(f"footprint table {table} does not exist")
    survey = registry.get("observability", {}).get("surface_survey")
    if survey and not (root / survey).is_file():
        problems.append(f"surface survey {survey} does not exist")
    for confounder in registry.get("confounders", []):
        if not _preset_exists(confounder["source"], root):
            problems.append(f"confounder {confounder['id']} source {confounder['source']} does not resolve")
    if version_two:
        scene = registry.get("target_scene") or {}
        stage = str(registry.get("target_stage", ""))
        expected = f"{SHARED_ASSETS}digital_twin/{scene.get('deliverable')}/versions/{scene.get('version')}/"
        if not stage.startswith(expected):
            problems.append(f"target stage {stage} is not under the pinned scene version {expected}")
        for cited in _shared_asset_paths(registry):
            if "/versions/" not in cited:
                problems.append(f"{cited} is not a pinned versions/<version>/ path")
        problems.extend(_validate_budget(registry.get("sample_budget") or {}, root))
    rows = []
    families = registry.get("families") or {}
    for group, minimum in (("visual", MIN_VISUAL_FAMILIES), ("temporal", MIN_TEMPORAL_FAMILIES)):
        entries = families.get(group) or {}
        if len(entries) < minimum:
            problems.append(f"{len(entries)} {group} families, fewer than {minimum}")
        classes = VISUAL_CLASSES if group == "visual" else TEMPORAL_CLASSES
        seen_classes = []
        for family_id, family in entries.items():
            if family.get("kind") not in KINDS:
                problems.append(f"family {family_id} kind {family.get('kind')!r} is not one of {KINDS}")
            injection = family.get("injection") or {}
            status = injection.get("status")
            if status not in INJECTION_STATUSES:
                problems.append(f"family {family_id} injection status {status!r} is not one of {INJECTION_STATUSES}")
            if status in ("implemented", "command") and not (root / injection.get("program", "")).is_file():
                problems.append(f"family {family_id} names program {injection.get('program')!r} that does not exist")
            for key in ("entrypoint", "reference_runtime"):
                if injection.get(key) and not (root / injection[key]).is_file():
                    problems.append(f"family {family_id} names {key} {injection[key]!r} that does not exist")
            if status == "specified" and not injection.get("reason"):
                problems.append(f"family {family_id} is only specified and gives no reason")
            if group == "temporal" and tuple(family.get("bands") or {}) != BANDS:
                problems.append(f"family {family_id} bands {tuple(family.get('bands') or {})} are not {BANDS}")
            if group == "visual" and status == "implemented" and set(family.get("representable_bands") or []) != set(BANDS):
                problems.append(f"family {family_id} is implemented but not representable in every band")
            if not family.get("truth_fields"):
                problems.append(f"family {family_id} declares no truth fields")
            if version_two:
                if family.get("family_class") not in classes:
                    problems.append(f"family {family_id} family_class {family.get('family_class')!r} is not one of {classes}")
                seen_classes.append(family.get("family_class"))
                if group == "visual":
                    selector = family.get("site_selector") or {}
                    if not selector.get("semantic_classes"):
                        problems.append(f"family {family_id} site selector names no semantic class")
                    capture = family.get("capture") or {}
                    if not capture.get("reference_view") or not capture.get("lighting_preset"):
                        problems.append(f"family {family_id} names no capture reference view and lighting preset")
                    for key in ("mapping", "flight_layout"):
                        constraint = (family.get("site_constraint") or {}).get(key)
                        if constraint and not (root / constraint).is_file():
                            problems.append(f"family {family_id} site constraint {constraint} does not exist")
                    substrate = family.get("substrate") or {}
                    if family.get("family_class") == "micrometeoroid_crater" and not Path(substrate.get("optical_constants", "")).is_file():
                        problems.append(f"family {family_id} names no substrate optical constants that exist")
            rows.append({"family": family_id, "group": group, "kind": family.get("kind"), "injection": status, "family_class": family.get("family_class")})
        if version_two and sorted(seen_classes) != sorted(classes):
            problems.append(f"{group} family classes {sorted(c for c in seen_classes if c)} are not one of each of {sorted(classes)}")
    implemented_damage = [r["family"] for r in rows if r["kind"] == "target_damage" and r["injection"] == "implemented"]
    verdict = {
        "visual": sum(r["group"] == "visual" for r in rows), "temporal": sum(r["group"] == "temporal" for r in rows),
        "generable_today": sum(r["injection"] in ("implemented", "command") for r in rows), "specified_only": sum(r["injection"] == "specified" for r in rows),
        "damaged_target_ready": bool(implemented_damage), "implemented_target_damage": implemented_damage,
        "privilege_register": privilege_check,
    }
    return {"problems": problems, "families": rows, "verdict": verdict}


def by_class(registry: dict[str, Any], group: str) -> dict[str, str]:
    """Map each family_class to the family id that carries it on this target."""
    return {family["family_class"]: family_id for family_id, family in (registry.get("families", {}).get(group) or {}).items() if family.get("family_class")}
