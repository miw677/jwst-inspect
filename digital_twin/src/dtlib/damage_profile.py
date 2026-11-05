"""Per-target damage profiles: load one, validate it against the facts of a damage-sources and an sph-materials attempt, and resolve the inputs each physics module takes."""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from dtlib import damage_sources as ds

SCHEMA = "damage_profile_v1"
FAMILIES = ("mirror_crater", "film_perforation_spray", "membrane_tear", "mli_damage", "thermal_spot", "leak_plume", "inspector_temporal")
# unit names a fact reference may carry and their factor to SI; a unit outside this table is kept as read
SI = {"nm": 1e-9, "um": 1e-6, "mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254, "ft": 0.3048, "km/s": 1e3, "g/cm3": 1e3, "kPa": 1e3, "MPa": 1e6, "GPa": 1e9,
      "N": 1.0, "J": 1.0, "K": 1.0, "W": 1.0, "kg": 1.0, "kg/m2": 1.0, "count": 1.0}
WORDS = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"])}
RAW_SUFFIX = (".pdf", ".html")
PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def profile_path(target: str, package_root: Path | None = None) -> Path:
    """Path of a target's damage profile."""
    return Path(package_root or PACKAGE_ROOT) / "config/targets" / target / "damage_profile.yaml"


def load(target: str, package_root: Path | None = None) -> dict[str, Any]:
    """Read a target's damage profile."""
    return yaml.safe_load(profile_path(target, package_root).read_text(encoding="utf-8"))


class Facts:
    """Matched facts of a damage-sources attempt and an sph-materials attempt, with their raw documents and material records."""

    def __init__(self, sources_attempt: Path, materials_attempt: Path | None = None):
        # a family that cites no materials-catalog value resolves without a materials attempt
        self.roots = {"sources": Path(sources_attempt), **({"materials": Path(materials_attempt)} if materials_attempt is not None else {})}
        self.tables = {k: pd.read_csv(v / "outputs/tables/facts.csv") for k, v in self.roots.items()}
        self.materials = json.loads((self.roots["materials"] / "outputs/materials.json").read_text()) if "materials" in self.roots else {}
        self.downloaded = set(pd.read_csv(self.roots["sources"] / "outputs/tables/source_manifest.csv").source_id)

    def values(self, key: str, catalog: str = "sources") -> list[str]:
        """Matched text groups of one fact key source_id.fact_id."""
        source, fact = key.split(".", 1)
        if catalog not in self.tables:
            raise LookupError(f"fact {key} cites the {catalog} catalog but no {catalog} attempt was given")
        table = self.tables[catalog]
        rows = table[(table.source_id == source) & (table.fact == fact)]
        if rows.empty:
            raise LookupError(f"fact {key} is not in the {catalog} attempt {self.roots[catalog].name}")
        return list(ast.literal_eval(rows["values"].iloc[0]))

    def raw(self, source: str, catalog: str = "sources") -> Path:
        """Downloaded document of one source in an attempt."""
        for suffix in RAW_SUFFIX:
            path = self.roots[catalog] / "outputs/raw" / f"{source}{suffix}"
            if path.exists():
                return path
        raise LookupError(f"no raw document for {source} in the {catalog} attempt {self.roots[catalog].name}")

    def table(self, name: str) -> Path:
        path = self.roots["sources"] / "outputs/tables" / name
        if not path.exists():
            raise LookupError(f"table {name} is not in the sources attempt {self.roots['sources'].name}")
        return path


def _number(text: str, word: bool) -> float:
    return float(WORDS[text.lower()]) if word else ds.number(text)


def resolve_ref(ref: dict[str, Any], facts: Facts) -> dict[str, Any]:
    """One fact reference read from its attempt: the matched text, the numbers as read and, when its unit has an SI factor, in SI."""
    catalog = ref.get("catalog", "sources")
    text = facts.values(ref["fact"], catalog)
    out = {"key": ref["fact"], "catalog": catalog, "text": text, "unit": ref.get("unit")}
    try:
        raw = [_number(t, ref.get("word", False)) for t in text]
    except (ValueError, KeyError):
        return out
    if "index" in ref:
        raw = raw[ref["index"]]
    out["raw"] = raw
    scale = SI.get(ref.get("unit"))
    if scale is not None:
        out["si"] = [v * scale for v in raw] if isinstance(raw, list) else raw * scale
    return out


def walk(node: Any, path: str = ""):
    """Every mapping in a profile node with its dotted path."""
    if isinstance(node, dict):
        yield path, node
        for k, v in node.items():
            yield from walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, f"{path}[{i}]")


def material_ids(family: dict[str, Any]) -> list[tuple[str, str]]:
    """Material ids a family names for its solids (stack, substrate, films and projectiles), with their paths; coatings are thermo-optical names and are not listed."""
    out = []
    for path, node in walk(family):
        if ".coatings" in path:
            continue
        material = node.get("material")
        if isinstance(material, str):
            out.append((path, material))
    return out


def validate(profile: dict[str, Any], facts: Facts, taxonomy: dict[str, Any], catalog: dict[str, Any]) -> dict[str, Any]:
    """Check a profile against the schema, its target's taxonomy, the materials attempt and every fact, statement, raw pattern, table and catalog key it cites; raises on the first defect class with every defect listed."""
    problems = []
    if profile.get("schema") != SCHEMA:
        problems.append(f"schema is {profile.get('schema')!r}, expected {SCHEMA}")
    classes = set(taxonomy.get("classes", {}))
    missing_materials = set(profile.get("catalogs", {}).get("materials", {}).get("missing", []))
    families = profile.get("families", {})
    for name in FAMILIES:
        if name not in families:
            problems.append(f"family {name} is missing")
    summary = {}
    for name, family in families.items():
        if name not in FAMILIES:
            problems.append(f"family {name} is not a damage_profile_v1 family")
        if not isinstance(family.get("applicable"), bool):
            problems.append(f"{name}: applicable must be true or false")
        if family.get("applicable") is False and not family.get("reason"):
            problems.append(f"{name}: a family that is not applicable needs a reason")
        for cls in family.get("host_classes", []):
            if cls not in classes:
                problems.append(f"{name}: host class {cls} is not in {profile.get('taxonomy')}")
        if family.get("applicable") and not family.get("host_classes") and not family.get("host"):
            problems.append(f"{name}: an applicable family names host classes or a shared host")
        for path, material in material_ids(family):
            if material not in facts.materials and material not in missing_materials:
                problems.append(f"{name}.{path}: material {material} is neither in the materials attempt nor listed missing")
        refs, gaps = 0, []
        for path, node in walk(family):
            try:
                if "fact" in node:
                    hit = resolve_ref(node, facts)
                    refs += 1
                    if node.get("unit") in SI and "raw" not in hit:
                        problems.append(f"{name}.{path}: {node['fact']} carries unit {node['unit']} but its text {hit['text']} is not numeric")
                if "statement" in node:
                    facts.values(node["statement"])
                    refs += 1
                if "raw" in node:
                    document = facts.raw(node["raw"], node.get("catalog", "sources"))
                    if "pattern" in node:
                        ds.find_fact(ds.document_pages(document, "pdf" if document.suffix == ".pdf" else "html"), node["pattern"])
                    refs += 1
                if "material_record" in node and node["field"] not in facts.materials[node["material_record"]]:
                    problems.append(f"{name}.{path}: material record {node['material_record']} has no {node['field']}")
                if isinstance(node.get("table"), str):
                    facts.table(node["table"])
                if "catalog_key" in node:
                    _catalog_key(catalog, node["catalog_key"])
                for key in node.get("facts", []) if isinstance(node.get("facts"), list) else []:
                    facts.values(key)
                    refs += 1
                for source in node.get("flight_data", []):
                    if source not in facts.downloaded:
                        problems.append(f"{name}.{path}: flight data source {source} was not downloaded in {facts.roots['sources'].name}")
                    refs += 1
            except (LookupError, KeyError, IndexError) as err:
                problems.append(f"{name}.{path}: {err}")
            if "gap" in node:
                if not str(node["gap"]).strip():
                    problems.append(f"{name}.{path}: an empty gap")
                gaps.append(path)
        if family.get("ready") is False and not gaps and family.get("applicable"):
            problems.append(f"{name}: ready false but no gap is named")
        summary[name] = {"applicable": family.get("applicable"), "ready": family.get("ready", True) if family.get("applicable") else False, "references": refs, "gaps": gaps,
                         "host_classes": family.get("host_classes", [])}
    for path, node in walk(profile.get("environment", {})):
        try:
            if "catalog_key" in node:
                _catalog_key(catalog, node["catalog_key"])
            if "statement" in node:
                facts.values(node["statement"])
        except (LookupError, KeyError) as err:
            problems.append(f"environment.{path}: {err}")
    if problems:
        raise ValueError(f"damage profile for {profile.get('target')} has {len(problems)} defect(s):\n" + "\n".join(f"  {p}" for p in problems))
    return summary


def _catalog_key(catalog: dict[str, Any], key: str) -> Any:
    node = catalog
    for part in key.split("."):
        node = node[part]
    return node


def area(aperture: dict[str, Any], facts: Facts) -> float:
    """Reflecting area of one mirror aperture from its shape and sourced size."""
    if aperture["shape"] == "hexagon":
        return float(math.sqrt(3) / 2 * resolve_ref(aperture["flat_to_flat"], facts)["raw"] ** 2)
    if aperture["shape"] == "circle":
        return float(math.pi / 4 * resolve_ref(aperture["diameter"], facts)["si"] ** 2)
    raise ValueError(f"aperture shape {aperture['shape']} has no area rule")


def _gaps(node: Any) -> list[str]:
    return [p for p, n in walk(node) if "gap" in n]


def resolve(target: str, family: str, sources_attempt: Path, materials_attempt: Path | None = None, package_root: Path | None = None, partial: bool = False) -> dict[str, Any]:
    """Inputs one family's physics module takes on one target, every value read from the attempts through the profile; a family that is not applicable returns its reason, one that is not ready returns its gaps unless partial asks for what its sourced values build."""
    profile = load(target, package_root)
    facts = Facts(sources_attempt, materials_attempt)
    spec = profile["families"][family]
    out = {"target": target, "family": family, "applicable": spec["applicable"], "host_classes": spec.get("host_classes", []), "gaps": _gaps(spec),
           "profile_sha256": ds.sha256_file(profile_path(target, package_root)), "sources_attempt": str(sources_attempt), "materials_attempt": str(materials_attempt) if materials_attempt else None}
    if not spec["applicable"]:
        return {**out, "reason": spec["reason"]}
    ready = spec.get("ready") is not False
    if not ready and not partial:
        return {**out, "ready": False}
    builder = {"mirror_crater": _crater, "film_perforation_spray": _film, "membrane_tear": _tear}.get(family)
    return {**out, "ready": ready, **(builder(spec, facts) if builder else {"values": {p: resolve_ref(n, facts) for p, n in walk(spec) if "fact" in n}})}


def _material(node: dict[str, Any]) -> str | None:
    """Material id of a node, or None where the profile names it a gap."""
    return node["material"] if isinstance(node.get("material"), str) else None


def _crater(spec: dict[str, Any], facts: Facts) -> dict[str, Any]:
    """Crater inputs: the solver material order (substrate, then the stack bottom up, then the projectile), the layers top down with their solver ids, the case facts, the strength and spall flags and the aperture area; a layer or projectile the profile names a gap is left out and listed."""
    substrate = spec["substrate"]["material"]
    sourced = [layer for layer in spec["stack"] if _material(layer) and "fact" in layer["thickness"]]
    solids = [substrate, *[layer["material"] for layer in reversed(sourced)]]
    layers = [(solids.index(layer["material"]), resolve_ref(layer["thickness"], facts)["si"]) for layer in sourced]
    lab, flight = spec["lab_gate"], spec["flight_case"]
    flight_layers = [] if flight["layers"].get("none") else layers
    test_projectile, flight_projectile = _material(lab["projectile"]), _material(flight["projectile"])
    strength = spec["substrate"].get("strength") or {}
    spall = spec["substrate"].get("spall") or {}
    return {"test_materials": [*solids, test_projectile] if test_projectile else None, "test_layers": layers, "test_projectile": test_projectile, "test_case": lab.get("case"),
            "flight_materials": [*([substrate] if not flight_layers else solids), *([flight_projectile] if flight_projectile else [])], "flight_layers": flight_layers,
            "flight_projectile": flight_projectile, "flight_name": flight["name"], "flight_energy": flight["energy"], "flight_derived": flight.get("derived", {}),
            "strength_material": substrate if strength.get("model") == "steinberg" else None, "wave_material": substrate, "substrate": substrate,
            "roles": {layer["role"]: layer["material"] for layer in sourced}, "layer_gaps": [layer["role"] for layer in spec["stack"] if layer not in sourced],
            "lab_facts": {k: resolve_ref(v, facts) for k, v in lab.get("facts", {}).items()},
            "layer_facts": {layer["role"]: resolve_ref(layer["thickness"], facts) for layer in sourced},
            "flight_facts": {k: resolve_ref(v, facts) for k, v in flight.get("facts", {}).items()}, "raw_patterns": flight.get("raw_patterns", {}),
            "strength": strength or None, "spall": spall if "gap" not in spall else None,
            "coating_spall": {layer["role"]: resolve_ref(layer["spall"], facts) for layer in sourced if "fact" in layer.get("spall", {})},
            "overcoat_spall_bracket": resolve_ref(spec["overcoat_spall_bracket"], facts) if "overcoat_spall_bracket" in spec else None,
            "aperture": spec["aperture"], "aperture_area_m2": area(spec["aperture"], facts), "fracture": _fracture(spec["substrate"], facts)}


def _fracture(substrate: dict[str, Any], facts: Facts) -> dict[str, Any] | None:
    """Grady-Kipp inputs of a substrate the profile flags for brittle fracture: the Weibull fit facts, the specimen diameter read from its document, the stressed-volume gap and its labelled bracket; None when no fracture model is flagged."""
    node = substrate.get("fracture") or {}
    if node.get("model") != "grady_kipp":
        return None
    out = {"material": substrate["material"], "model": node["model"], "decision": node.get("decision")}
    for key, ref in node.items():
        if isinstance(ref, dict) and "fact" in ref:
            out[key] = resolve_ref(ref, facts)
        elif isinstance(ref, dict) and "raw" in ref:
            document = facts.raw(ref["raw"], ref.get("catalog", "sources"))
            hit = ds.find_fact(ds.document_pages(document, "pdf" if document.suffix == ".pdf" else "html"), ref["pattern"])
            out[key] = {"raw": ref["raw"], "page": hit["page"], "text": hit["groups"], "unit": ref.get("unit"), "si": ds.number(hit["groups"][0]) * SI[ref["unit"]]}
        elif isinstance(ref, dict) and ("gap" in ref or "bracket" in ref):
            out[key] = ref
    return out


def _film_case(spec: dict[str, Any], facts: Facts) -> dict[str, Any]:
    """The perforation case inputs alone: the case film material and thickness and the gate projectiles, films and constants."""
    by_layer = {i: layer for layer in spec["layers"] for i in layer["layers"]}
    case = by_layer[spec["case_film"]["layers"][0]]
    if any(by_layer[i]["thickness"] != case["thickness"] or by_layer[i]["material"] != case["material"] for i in spec["case_film"]["layers"]):
        raise ValueError("the case film layers do not share one material and thickness")
    gates = spec["gates"]
    return {"film_material": case["material"], "film_thickness": resolve_ref(case["thickness"], facts),
            "nk_projectile": gates["neish_kibe"]["projectile"]["material"], "nk_constant": resolve_ref(gates["neish_kibe"]["constant"], facts),
            "nk_a_and_b": resolve_ref(gates["neish_kibe"]["a_and_b"], facts), "kent_projectile": gates["kent"]["projectile"]["material"],
            "kent_film_material": gates["kent"]["film"]["material"], "kent_film_thickness": resolve_ref(gates["kent"]["film"]["thickness"], facts),
            "kent_tolerance_pct": resolve_ref(gates["kent"]["tolerance_pct"], facts), "kent_shots_table": str(facts.table(gates["kent"]["shots_table"]))}


def _film(spec: dict[str, Any], facts: Facts) -> dict[str, Any]:
    """Perforation inputs: the case film and gates, every layer resolved, and the spacings."""
    return {**_film_case(spec, facts), "layer_count": resolve_ref(spec["layer_count"], facts)["raw"],
            "layers": [{"layers": layer["layers"], "material": layer["material"], "thickness": resolve_ref(layer["thickness"], facts),
                        "coatings": [{**c, "thickness": resolve_ref(c["thickness"], facts)} for c in layer.get("coatings", [])]} for layer in spec["layers"]],
            "spacing_edge": resolve_ref(spec["spacing"]["edge"], facts), "spacing_raw_patterns": spec["spacing"].get("raw_patterns", {})}


def resolve_film_case(target: str, sources_attempt: Path, package_root: Path | None = None) -> dict[str, Any]:
    """The perforation case inputs of a target resolved against a sources attempt whose catalog carries only the case and gate facts, not the whole film stack."""
    spec = load(target, package_root)["families"]["film_perforation_spray"]
    if not spec["applicable"] or spec.get("ready") is False:
        raise LookupError(f"{target} film_perforation_spray is not runnable: {spec.get('reason') or _gaps(spec)}")
    return {"target": target, "family": "film_perforation_spray", "profile_sha256": ds.sha256_file(profile_path(target, package_root)), "sources_attempt": str(sources_attempt),
            **_film_case(spec, Facts(sources_attempt))}


def _tear(spec: dict[str, Any], facts: Facts) -> dict[str, Any]:
    """Tear inputs: film material and thickness, design tension, rip-stop pitch, tear and elastic properties and the largest recorded tear."""
    props = {k: (resolve_ref(v, facts) if "fact" in v else {"key": f"{v['material_record']}.{v['field']}", "si": facts.materials[v["material_record"]][v["field"]]} if "material_record" in v else v)
             for k, v in spec["tear_properties"].items()}
    return {"film_material": spec["film"]["material"], "film_thickness": resolve_ref(spec["film"]["thickness"], facts), "tension": resolve_ref(spec["tension"], facts),
            "ripstop_pitch": resolve_ref(spec["ripstop"]["pitch"], facts), "properties": props, "largest_tear": resolve_ref(spec["largest_tear"], facts)}


def check(target: str, sources_attempt: Path, materials_attempt: Path, package_root: Path | None = None) -> dict[str, Any]:
    """Validate one target's profile against the two attempts, its taxonomy and the source catalog it names."""
    root = Path(package_root or PACKAGE_ROOT)
    profile = load(target, root)
    if profile.get("target") != target:
        raise ValueError(f"{profile_path(target, root)} declares target {profile.get('target')!r}")
    taxonomy = yaml.safe_load((root / profile["taxonomy"]).read_text(encoding="utf-8"))
    catalog = yaml.safe_load((root / profile["catalogs"]["sources"]["catalog"]).read_text(encoding="utf-8"))
    return validate(profile, Facts(sources_attempt, materials_attempt), taxonomy, catalog)


def fact_keys(node: Any) -> list[str]:
    """Every fact and statement key a profile node cites."""
    return sorted({n[k] for _, n in walk(node) for k in ("fact", "statement") if k in n and re.match(r"^\w+\.\w+$", str(n[k]))})
