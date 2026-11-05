"""Derive a target's untouched and limited-adaptation transfer evaluation configurations from the mission contract, the pinned releases, the target layers and the label contracts, so every value a consumer reads traces to its source."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml
from scipy import constants

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from programs.target_adapter_check import newest_schema, shape_keys  # noqa: E402

SCHEMA = "dt-transfer-evaluation-config-v1"
SPEC_SCHEMA = "dt-transfer-evaluation-spec-v1"
REPORT_SCHEMA = "dt-transfer-evaluation-report-v1"
SHAPE_SECTION = "geometry_and_shape"
LABELS = "semantic_labels_v1.json"
SIGNIFICANT = int(os.environ.get("DT_TRANSFER_SIGNIFICANT", "6"))
RADIUS_RTOL = float(os.environ.get("DT_TRANSFER_RADIUS_RTOL", "1e-6"))


def sig(x: float) -> float:
    """A derived float at the configured significant digits, so a regeneration reproduces the file byte for byte."""
    return float(f"{x:.{SIGNIFICANT}g}")


def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def located(text: str) -> Path:
    """A path a source names, resolved against the package root when relative."""
    path = Path(text)
    return path if path.is_absolute() else PACKAGE_ROOT / path


def shown(path: Path) -> str:
    """A path as the configs print it: package-relative inside the package, absolute outside it."""
    return str(path.relative_to(PACKAGE_ROOT)) if path.is_relative_to(PACKAGE_ROOT) else str(path)


def read_yaml(path: Path) -> Any:
    """A YAML document."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def knob(layer: dict[str, Any], name: str) -> Any:
    """A target-layer knob's value, written bare or with a note beside it."""
    entry = layer["knobs"][name]
    return entry["value"] if isinstance(entry, dict) and "value" in entry else entry


def zone_shells(stage_path: Path) -> list[dict[str, Any]]:
    """Every authored zone shell of a release stage with its radius, envelope ratio and provenance, read through OpenUSD."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(stage_path), load=Usd.Stage.LoadNone)
    if stage is None:
        raise SystemExit(f"release stage does not open: {stage_path}")
    shells = []
    for prim in stage.Traverse():
        ratio = prim.GetAttribute("zone:envelopeRatio")
        if not (ratio and ratio.HasAuthoredValue()):
            continue
        radius = prim.GetAttribute("radius")
        if not (radius and radius.HasAuthoredValue()):
            raise SystemExit(f"zone {prim.GetPath()} carries an envelope ratio but no authored radius")
        provenance = prim.GetAttribute("zone:provenance")
        shells.append({"prim": str(prim.GetPath()), "radius_m": float(radius.Get()), "envelope_ratio": float(ratio.Get()), "provenance": str(provenance.Get()) if provenance else None})
    if not shells:
        raise SystemExit(f"no zone shell with zone:envelopeRatio in {stage_path}")
    return shells


def bounding_radius(shells: list[dict[str, Any]], stage_path: Path) -> float:
    """The observatory bounding radius every shell was sized from, refused when the shells disagree."""
    radii = [shell["radius_m"] / shell["envelope_ratio"] for shell in shells]
    mean = sum(radii) / len(radii)
    spread = max(abs(r - mean) for r in radii) / mean
    if spread > RADIUS_RTOL:
        raise SystemExit(f"zone shells of {stage_path} imply bounding radii {radii}; relative spread {spread:.3g} exceeds DT_TRANSFER_RADIUS_RTOL={RADIUS_RTOL}")
    return mean


def release_block(stage_path: Path, frames: str) -> dict[str, Any]:
    """The pinned release a target is evaluated on, with its publication identity and gate verdict."""
    root = stage_path.parent
    publication = json.loads((root / "PUBLICATION.json").read_text(encoding="utf-8"))
    acceptance = json.loads((root / "acceptance_report.json").read_text(encoding="utf-8"))
    contract = root / "scene_contract.yaml"
    return {
        "stage": str(stage_path),
        "version_root": str(root),
        "version": publication["version"],
        "publication_manifest_sha256": publication["manifest_sha256"],
        "files": publication["files"],
        "coordinate_frames": frames,
        "scene_contract": str(contract) if contract.is_file() else None,
        "labels": str(root / LABELS),
        "release_gate": {"report": str(root / "acceptance_report.json"), "green": acceptance["green"], "dimensions_passing": acceptance["dimensions_passing"], "dimensions_total": acceptance["dimensions_total"]},
    }


def label_families(labels_path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """A label contract's header facts and its class-to-family table."""
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    families = {name: entry["group2_mask"] for name, entry in labels["classes"].items()}
    header = {"path": str(labels_path), "schema_version": labels["schema_version"], "frozen_by_run": labels["frozen_by_run"], "classes_total": labels["classes_total"], "classes_present_in_hierarchy": labels["classes_present_in_hierarchy"]}
    return header, families


def grouped(families: dict[str, str]) -> dict[str, list[str]]:
    """Class names grouped under their family, in the contract's id order."""
    out: dict[str, list[str]] = {}
    for name, family in families.items():
        out.setdefault(family, []).append(name)
    return out


def crosswalk(target: str, source: str, target_labels: Path, source_labels: Path) -> dict[str, Any]:
    """The taxonomy crosswalk between two published label contracts: shared and one-sided families and class names."""
    target_header, target_families = label_families(target_labels)
    source_header, source_families = label_families(source_labels)
    shared_names = [name for name in target_families if name in source_families]
    return {
        f"{target}_labels": target_header,
        f"{source}_labels": source_header,
        f"{target}_families": grouped(target_families),
        f"{source}_families": grouped(source_families),
        "shared_families": sorted(set(target_families.values()) & set(source_families.values())),
        f"{target}_only_families": sorted(set(target_families.values()) - set(source_families.values())),
        f"{source}_only_families": sorted(set(source_families.values()) - set(target_families.values())),
        "shared_class_names": {name: {f"{target}_family": target_families[name], f"{source}_family": source_families[name]} for name in shared_names},
        "shared_names_in_different_families": [name for name in shared_names if target_families[name] != source_families[name]],
        f"{target}_only_class_names": [name for name in target_families if name not in source_families],
    }


def encounter_quantities(contract: dict[str, Any], encounter: dict[str, Any], encounter_path: str) -> dict[str, Any]:
    """Every contract quantity the encounter parameters source, at the target encounter's own value."""
    out = {}
    for quantity in contract["quantities"]:
        source = str(quantity.get("source", ""))
        if not (source.startswith("config/observatory/encounter_") and "#parameters." in source):
            continue
        key = source.split("#parameters.", 1)[1]
        if key not in encounter["parameters"]:
            raise SystemExit(f"contract quantity {quantity['id']} sources parameters.{key}, which {encounter_path} does not carry")
        out[quantity["id"]] = {"quantity": quantity["quantity"], "value": encounter["parameters"][key], "units": quantity["units"], "contract_value": quantity["value"], "source": f"{encounter_path}#parameters.{key}", "classification": quantity["classification"]}
    return out


def shells_against_floor(shells: list[dict[str, Any]], radius: float, floor_m: float) -> dict[str, Any]:
    """Each shell's height above the bounding sphere, and the shells that sit below the contract's clearance floor."""
    heights = {shell["prim"].rsplit("/", 1)[-1]: sig(shell["radius_m"] - radius) for shell in shells}
    return {"bounding_radius_m": sig(radius), "height_above_bounding_sphere_m": heights, "below_floor": [name for name, height in heights.items() if height < floor_m]}


def fidelity(contract: dict[str, Any], process: str) -> dict[str, Any]:
    """One fidelity-register row of the contract, verbatim."""
    rows = {row["process"]: row for row in contract["fidelity_register"]}
    if process not in rows:
        raise SystemExit(f"the mission contract has no fidelity row {process!r}")
    return rows[process]


def mission_state(path: Path, attributes: list[str]) -> dict[str, Any]:
    """The named mission-state rows with their value, state and first citation."""
    state = read_yaml(path)["attributes"]
    out = {}
    for name in attributes:
        row = state[name]
        out[name] = {"value": row["value"], "units": row.get("units"), "state": row["state"], "source": row["sources"][0]["url"], "note": row.get("note")}
    return out


def deviations(path: Path) -> list[dict[str, Any]]:
    """The published references whose model extent carries a recorded deviation, with the gap."""
    out = []
    for name, entry in read_yaml(path)["references"].items():
        deviation = entry.get("model_deviation")
        if deviation:
            published, measured = float(entry["value"]), float(deviation["expected_m"])
            out.append({"reference": name, "component": entry["component"], "published": published, "model_measured": sig(measured), "gap_fraction": sig(measured / published - 1.0), "units": entry["units"]})
    return out


def inspector_release(contract: dict[str, Any]) -> Path:
    """The published inspector specification the contract's scenarios fly."""
    for scenario in contract["scenarios"]:
        for item in scenario.get("inputs") or []:
            if str(item).startswith("/data/shared/assets/") and str(item).endswith("inspector_spec.yaml"):
                return Path(item)
    raise SystemExit("no scenario of the mission contract names a published inspector_spec.yaml")


def build(spec_path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """The two configs as text, keyed by their package-relative path, and the derived facts the run report records."""
    spec = read_yaml(spec_path)
    if spec.get("schema") != SPEC_SCHEMA:
        raise SystemExit(f"{spec_path} is not a {SPEC_SCHEMA} specification")
    target, source = spec["target"], spec["source_target"]
    contract_path = located(spec["mission_contract"])
    contract = read_yaml(contract_path)
    if contract.get("status") != "frozen":
        raise SystemExit(f"{contract_path} is not frozen (status {contract.get('status')})")
    targets = contract["mission"]["targets"]
    scenario = next((s for s in contract["scenarios"] if s["id"] == spec["scenario"]), None)
    if scenario is None:
        raise SystemExit(f"{contract_path} has no scenario {spec['scenario']!r}")
    stage = {name: Path(targets[name]["release"]) for name in (target, source)}
    if str(stage[target]) not in scenario["inputs"]:
        raise SystemExit(f"scenario {scenario['id']} does not fly the contract's {target} release {stage[target]}")
    layers = {name: read_yaml(located(targets[name]["target_layer"])) for name in (target, source)}
    encounter_paths = {name: targets[name]["encounter"] for name in (target, source)}
    encounters = {name: json.loads(located(path).read_text(encoding="utf-8")) for name, path in encounter_paths.items()}
    shells = {name: zone_shells(stage[name]) for name in (target, source)}
    radius = {name: bounding_radius(shells[name], stage[name]) for name in (target, source)}
    quantities = encounter_quantities(contract, encounters[target], encounter_paths[target])
    floor_m = float(quantities[spec["zone_floor_quantity"]]["value"])
    survey_m = float(quantities[spec["survey_quantity"]]["value"])
    schema = read_yaml(newest_schema(PACKAGE_ROOT / "interface" / "v2"))
    bars = {name: {key: knob(layers[name], key) for key in shape_keys(schema, layers[name]["knobs"], SHAPE_SECTION)} for name in (target, source)}
    mass = {name: read_yaml(located(knob(layers[name], "MASS_BUDGET"))) for name in (target, source)}
    target_params, source_params = encounters[target]["parameters"], encounters[source]["parameters"]
    differing = sorted(key for key in set(target_params) | set(source_params) if target_params.get(key) != source_params.get(key))
    gravity = {name: {"at_survey_sphere": sig(constants.G * mass[name]["total_mass_kg"] / (radius[name] + survey_m) ** 2), "at_minimum_clearance_sphere": sig(constants.G * mass[name]["total_mass_kg"] / (radius[name] + floor_m) ** 2)} for name in (target, source)}
    inspector = inspector_release(contract)
    inspector_publication = json.loads((inspector.parent / "PUBLICATION.json").read_text(encoding="utf-8")) if (inspector.parent / "PUBLICATION.json").is_file() else {}
    camera_exposure = read_yaml(located(spec["inspector_spec"]))["sensors"]["camera"]["exposure_s"]
    access = contract["observation_access"]["fields"]
    scored_from = next(q for q in contract["quantities"] if q["id"] == spec["scored_from_quantity"])
    epoch = next(q for q in contract["quantities"] if q["id"] == scenario["epoch"])

    environment = {
        "scenario": {"id": scenario["id"], "description": scenario["description"], "epoch": {"id": epoch["id"], "value": epoch["value"], "time_context": epoch["time_context"], "quantity": epoch["quantity"]}, "inputs": scenario["inputs"], "note": scenario.get("note")},
        "release": release_block(stage[target], targets[target]["coordinate_frames"]),
        "target_layer": targets[target]["target_layer"],
        "encounter": {"path": encounter_paths[target], "contract_quantities": quantities},
        "rule": spec["environment_rule"],
        "sensor": {
            "rule": spec["sensor_rule"],
            "inspector_spec": {"path": spec["inspector_spec"], "sha256": sha256(located(spec["inspector_spec"]))},
            "inspector_release": {"spec": str(inspector), "version_root": str(inspector.parent), "publication_manifest_sha256": inspector_publication.get("manifest_sha256")},
            "camera_exposure_s": {"value": camera_exposure["value"], "basis": camera_exposure["basis"], "source": camera_exposure["source"]},
        },
        "observation_access": {level: [name for name, value in access.items() if value == level] for level in contract["observation_access"]["levels"]},
        "safety": {
            "rule": spec["safety_rule"],
            "release_zone_shells": [{**shell, "radius_m": sig(shell["radius_m"]), "envelope_ratio": sig(shell["envelope_ratio"])} for shell in shells[target]],
            "zone_heights_against_floor": {
                "floor_quantity": spec["zone_floor_quantity"],
                "floor_m": floor_m,
                "height_rule": "shell radius less the bounding radius, the encounter's conservative target sphere; the encounter also subtracts the inspector's own bound, so the clearance an inspector holds on a shell is smaller still",
                target: shells_against_floor(shells[target], radius[target], floor_m),
                source: shells_against_floor(shells[source], radius[source], floor_m),
            },
        },
        "dynamics": {
            "fidelity": fidelity(contract, spec["fidelity_processes"]["dynamics"]),
            "encounter_parameters": {"compared_with": encounter_paths[source], "parameters": len(set(target_params) | set(source_params)), "differing": differing},
            "target_mass_kg": {"value": mass[target]["total_mass_kg"], "uncertainty_kg": mass[target]["total_uncertainty_kg"], "source": knob(layers[target], "MASS_BUDGET")},
            "target_point_gravity_m_s2": {**gravity[target], "formula": "G M / (R + d)^2 with R the zone bounding radius and d the survey or minimum clearance", "G": constants.G, "G_source": "scipy.constants.G (CODATA)"},
        },
        "trajectory_and_attitude": {
            "trajectory": fidelity(contract, spec["fidelity_processes"]["trajectory"]),
            "scored_from": {"id": scored_from["id"], "value": scored_from["value"], "time_context": scored_from["time_context"], "note": scored_from.get("note")},
            "attitude": fidelity(contract, spec["fidelity_processes"]["attitude"]),
            "mission_state": {"path": spec["mission_state"], "rows": mission_state(located(spec["mission_state"]), spec["mission_state_attributes"])},
        },
        "shape_bars": {"schema": newest_schema(PACKAGE_ROOT / "interface" / "v2").name, target: bars[target], source: bars[source]},
        "taxonomy": {"rule": spec["taxonomy_rule"], **crosswalk(target, source, stage[target].parent / LABELS, stage[source].parent / LABELS)},
        "caveats": {
            "discrepancy_card": spec["discrepancy_card"],
            "recorded_deviations": deviations(located(spec["reference_dimensions"])),
            "contract_exclusions": [{"excluded": e["excluded"], "limits_claims": e["limits_claims"]} for e in contract["exclusions"]],
        },
    }
    environment_sha = hashlib.sha256(json.dumps(environment, sort_keys=True, default=str).encode()).hexdigest()
    texts = {}
    for mode, entry in spec["modes"].items():
        document = {
            "schema": SCHEMA,
            "task_card": spec["task_card"],
            "target": target,
            "source_target": source,
            "mode": mode,
            "generated_by": "tools/build_transfer_configs.py",
            "specification": shown(spec_path),
            "mission_contract": {"path": spec["mission_contract"], "version": contract["version"], "sha256": sha256(contract_path)},
            "consumers": spec["consumers"],
            "ownership": spec["ownership"],
            "models": {key: value for key, value in entry.items() if key != "file"},
            "reporting": spec["reporting"],
            "environment_sha256": environment_sha,
            "environment": environment,
        }
        header = f"# Generated by tools/build_transfer_configs.py from {shown(spec_path)}; regenerate after any change to a source rather than editing this file.\n"
        texts[entry["file"]] = header + yaml.safe_dump(document, sort_keys=False, width=4096, allow_unicode=True)
    facts = {"target": target, "source_target": source, "environment_sha256": environment_sha, "bounding_radius_m": {k: sig(v) for k, v in radius.items()}, "floor_m": floor_m, "survey_clearance_m": survey_m, "gravity_m_s2": gravity, "encounter_differing": differing, "controller_scale_m_s2": sig(float(target_params[spec["controller_scale"]["gain_parameter"]]) * float(target_params[spec["controller_scale"]["offset_parameter"]])), "controller_scale_formula": f"{spec['controller_scale']['gain_parameter']} x {spec['controller_scale']['offset_parameter']}", "taxonomy": environment["taxonomy"], "zone_heights": environment["safety"]["zone_heights_against_floor"]}
    return texts, facts


def consumer_compatibility(map_path: Path, facts: dict[str, Any]) -> dict[str, Any]:
    """How a consumer's published common-class map covers the derived crosswalk, without editing it."""
    target, source = facts["target"], facts["source_target"]
    consumer = json.loads(map_path.read_text(encoding="utf-8"))
    taxonomy = facts["taxonomy"]
    target_map, source_map = consumer.get(f"{target}_family_to_common", {}), consumer.get(f"{source}_family_to_common", {})
    guard = set(consumer.get(f"{target}_only_label_names", []))
    shared = taxonomy["shared_class_names"]
    split = {}
    for name in taxonomy["shared_names_in_different_families"]:
        a, b = shared[name][f"{source}_family"], shared[name][f"{target}_family"]
        split[name] = {f"{source}_family": a, f"{source}_common": source_map.get(a), f"{target}_family": b, f"{target}_common": target_map.get(b), "scored_as_match": source_map.get(a) is not None and source_map.get(a) == target_map.get(b)}
    cited = str(consumer.get(f"{target}_contract", ""))
    return {
        "path": str(map_path),
        "sha256": sha256(map_path),
        "version": consumer.get("version"),
        "status": consumer.get("status"),
        "scored_common_classes": consumer.get("scored_common_classes"),
        f"{target}_families_unmapped": [f for f in taxonomy[f"{target}_families"] if f not in target_map],
        f"{target}_families_unsupported": [f for f in taxonomy[f"{target}_families"] if f in target_map and target_map[f] is None],
        f"{source}_families_unmapped": [f for f in taxonomy[f"{source}_families"] if f not in source_map],
        f"{target}_only_names_missing_from_guard": [n for n in taxonomy[f"{target}_only_class_names"] if n not in guard],
        f"{target}_contract_cited": cited,
        f"{target}_contract_cited_is_current": taxonomy[f"{target}_labels"]["path"] in cited,
        "shared_names_in_different_families": split,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=PACKAGE_ROOT / "config/targets/roman/transfer_evaluation.yaml")
    parser.add_argument("--out-dir", type=Path, help="write the configs under this directory at their package-relative paths instead of into the package")
    parser.add_argument("--check", action="store_true", help="compare the generated configs with the committed files and write nothing into the package")
    parser.add_argument("--report", type=Path, help="write the derived facts, file hashes and the committed comparison as JSON")
    parser.add_argument("--consumer-class-map", type=Path, default=Path(os.environ["DT_TRANSFER_CONSUMER_CLASS_MAP"]) if os.environ.get("DT_TRANSFER_CONSUMER_CLASS_MAP") else None, help="a consumer's published common-class map to check the crosswalk against")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    spec = args.spec.resolve()
    print(f"[TRANSFER CONFIGS start] spec={shown(spec)} out_dir={args.out_dir} check={args.check} report={args.report} consumer_map={args.consumer_class_map} significant={SIGNIFICANT} radius_rtol={RADIUS_RTOL}", flush=True)
    texts, facts = build(spec)
    files, mismatched = {}, []
    for relative, text in texts.items():
        committed = PACKAGE_ROOT / relative
        same = committed.is_file() and committed.read_text(encoding="utf-8") == text
        if not same:
            mismatched.append(relative)
        if args.check:
            destination = None
        else:
            destination = (args.out_dir / relative) if args.out_dir else committed
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_text(text, encoding="utf-8")
            temporary.replace(destination)
        digest = hashlib.sha256(text.encode()).hexdigest()
        files[relative] = {"sha256": digest, "bytes": len(text.encode()), "written": str(destination) if destination else None, "matches_committed": same}
        print(f"[TRANSFER CONFIGS file] {relative} sha256={digest[:12]} bytes={len(text.encode()):,} written={destination} matches_committed={same}", flush=True)
    heights = facts["zone_heights"]
    for name in (facts["target"], facts["source_target"]):
        print(f"[TRANSFER CONFIGS zones] target={name} bounding_radius_m={heights[name]['bounding_radius_m']} heights_m={heights[name]['height_above_bounding_sphere_m']} floor_m={heights['floor_m']} below_floor={heights[name]['below_floor'] or 'none'}", flush=True)
    print(f"[TRANSFER CONFIGS dynamics] encounter parameters differing from {facts['source_target']}={facts['encounter_differing'] or 'none'} point_gravity_m_s2={facts['gravity_m_s2']} controller_scale_m_s2={facts['controller_scale_m_s2']} ({facts['controller_scale_formula']})", flush=True)
    taxonomy = facts["taxonomy"]
    print(f"[TRANSFER CONFIGS taxonomy] shared_families={taxonomy['shared_families']} {facts['target']}_only={taxonomy[facts['target'] + '_only_families']} {facts['source_target']}_only={taxonomy[facts['source_target'] + '_only_families']} shared_names_in_different_families={taxonomy['shared_names_in_different_families']}", flush=True)
    report = {"schema": REPORT_SCHEMA, "spec": shown(spec), "spec_sha256": sha256(spec), "files": files, "mismatched_with_committed": mismatched, "facts": facts}
    if args.consumer_class_map:
        report["consumer_class_map"] = consumer_compatibility(args.consumer_class_map, facts)
        c = report["consumer_class_map"]
        print(f"[TRANSFER CONFIGS consumer map] {c['path']} sha256={c['sha256'][:12]} version={c['version']} " + " ".join(f"{k}={v}" for k, v in c.items() if k.endswith(("_unmapped", "_unsupported", "_missing_from_guard", "_is_current"))), flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        temporary.replace(args.report)
    status = "FAILED" if args.check and mismatched else "MEASURED"
    print(f"[TRANSFER CONFIGS done] status={status} files={len(files)} mismatched_with_committed={mismatched or 'none'} environment_sha256={facts['environment_sha256'][:12]} report={args.report} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 1 if args.check and mismatched else 0


if __name__ == "__main__":
    sys.exit(main())
