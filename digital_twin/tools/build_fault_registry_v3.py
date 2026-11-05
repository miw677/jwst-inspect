#!/usr/bin/env python
"""Compose config/targets/<target>/fault_registry_v3.yaml from the target's damage profile, impact severity table, temporal fault proposal, the v2 registry it extends and inspector_spec_v1_1, with the choices in config/damage/fault_registry_v3_basis.yaml, then validate it."""

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

from dtlib import damage_profile as dp  # noqa: E402
from dtlib import fault_registry as fr  # noqa: E402

BASIS = os.environ.get("DT_FR3_BASIS", "config/damage/fault_registry_v3_basis.yaml")
SPEC = os.environ.get("DT_FR3_INSPECTOR_SPEC", "interface/v2/inspector_spec_v1_1.yaml")
# sections of the v2 registry the v3 registry carries unchanged
CARRIED = ("authority", "mission_contract", "target_scene", "target_stage", "seed_base", "no_fault", "truth_access", "observability", "controls", "confounders", "sample_budget")
SCRATCH = re.compile(r"/data/scratch2?/[^\s'\"(),;]+")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(rel: str) -> dict:
    return yaml.safe_load((PACKAGE / rel).read_text(encoding="utf-8"))


def source_entry(rel: str) -> dict:
    return {"path": rel, "sha256": sha256(PACKAGE / rel)}


def visual_families(target: str, profile: dict, basis: dict, severity: dict, severity_rel: str, spec_rel: str) -> dict:
    """One registry family per profile damage family, with host, applicability, severity basis, channels and runs."""
    out = {}
    runs = (basis.get("physics_runs") or {}).get(target) or {}
    for name, fam in profile["families"].items():
        if name == basis["temporal"]["profile_family"]:
            continue
        if name not in basis["visual"]:
            raise SystemExit(f"[registry v3] {target} profile family {name} has no entry in {BASIS}")
        b = basis["visual"][name]
        gaps = [p for p, n in dp.walk(fam) if isinstance(n, dict) and "gap" in n]
        entry = {
            "kind": "target_damage", "family_class": b["family_class"], "profile_family": f"config/targets/{target}/damage_profile.yaml#families.{name}",
            "applicable": bool(fam.get("applicable")), "host_classes": list(fam.get("host_classes") or []),
        }
        if entry["applicable"]:
            entry["host_evidence"] = fam.get("host_evidence")
            entry["profile_ready"] = fam.get("ready") is not False
            entry["profile_gaps"] = len(gaps)
        else:
            entry["not_applicable_reason"] = fam.get("reason")
        if b["severity_basis"] == "impact_energy_by_recurrence":
            entry["severity"] = {
                "basis": "impact_energy_by_recurrence", "units": severity["energy_units"], "source": f"{severity_rel}#bands",
                "bands": [{k: band[k] for k in ("id", "recurrence_years", "energy_j", "energy_k_interval_j")} for band in severity["bands"]],
                "attempt": severity["provenance"]["attempt"], "slurm_job": severity["provenance"]["slurm_job"], "model": severity["provenance"]["model"],
            }
        else:
            entry["severity"] = {"basis": b["severity_basis"], "gap": b["severity_gap"]}
        entry["channels"] = {c: (f"{spec_rel}#{basis['thermal_channel']['sensor']}" if c == "thermal_lwir" else f"{spec_rel}#sensors.camera" if c == "visible" else "not a sensor channel; carried by the episode dynamics or scene volume") for c in b["channels"]}
        entry["physics_runs"] = [{**r, "status": "unsealed" if SCRATCH.match(str(r.get("attempt", ""))) else "sealed"} for r in runs.get(name, [])] or {"gap": "no run of record yet"}
        entry["truth_fields"] = list(basis["truth_fields"]["visual"])
        entry["decisions"] = list(b["decisions"])
        if b.get("note"):
            entry["note"] = b["note"]
        out[name] = entry
    return out


def temporal_families(temporal: dict, temporal_rel: str, basis: dict) -> dict:
    """One registry family per temporal_faults_v2 family, carrying its severity block verbatim."""
    t = basis["temporal"]
    out = {}
    for name, fam in temporal["families"].items():
        if name not in t["family_class"]:
            raise SystemExit(f"[registry v3] temporal family {name} has no family_class in {BASIS}")
        key = next((k for k in t["severity_keys"] if k in fam), None)
        out[name] = {
            "kind": "inspector_fault", "family_class": t["family_class"][name], "channel": fam.get("channel"),
            "source": f"{temporal_rel}#families.{name}", "severity_key": key, "severity": copy.deepcopy(fam[key]) if key else {"gap": "the proposal carries no severity block"},
            "injection": dict(t["injection"]), "decisions": list(t["decisions"]) + list((t.get("extra_decisions") or {}).get(name, [])),
            "truth_fields": list(basis["truth_fields"]["temporal"]),
        }
    return out


def build(target: str) -> tuple[dict, Path]:
    """Compose one target's v3 registry."""
    basis = load(BASIS)
    v2_rel, profile_rel = f"config/targets/{target}/fault_registry.yaml", f"config/targets/{target}/damage_profile.yaml"
    severity_rel, temporal_rel = f"config/targets/{target}/impact_severity_v3.yaml", f"config/targets/{target}/temporal_faults_v2.yaml"
    v2, profile, severity, temporal, spec = load(v2_rel), load(profile_rel), load(severity_rel), load(temporal_rel), load(SPEC)
    for name, doc in (("profile", profile), ("severity", severity), ("temporal", temporal)):
        if doc.get("target") != target:
            raise SystemExit(f"[registry v3] {name} names target {doc.get('target')!r}, expected {target}")
    recurrences = [b["recurrence_years"] for b in severity["bands"]]
    if recurrences != basis["impact_severity"]["bands_recurrence_years"]:
        raise SystemExit(f"[registry v3] {severity_rel} recurrences {recurrences} are not {basis['impact_severity']['bands_recurrence_years']}")
    tc = basis["thermal_channel"]
    reg = {
        "schema": "fault_registry_v3", "task_cards": list(basis["task_cards"]), "status": "proposed", "target": target,
        "generated_by": {"tool": "tools/build_fault_registry_v3.py", "basis": source_entry(BASIS)},
        "extends": source_entry(v2_rel),
        "sources": {"damage_profile": source_entry(profile_rel), "impact_severity": source_entry(severity_rel), "temporal_faults": source_entry(temporal_rel), "inspector_spec": source_entry(SPEC)},
        "inspector_spec": SPEC,
        **{k: copy.deepcopy(v2[k]) for k in CARRIED if k in v2},
        "visibility_bands": copy.deepcopy(v2["severity_bands"]),
        "observability_rule": dict(basis["observability"]),
        "impact_severity": {"source": f"{severity_rel}#provenance", "decisions": list(basis["impact_severity"]["decisions"]), **{k: severity["provenance"].get(k) for k in ("model", "rate_fitted_to", "norm_route", "attempt", "slurm_job", "sources_attempt", "seed")}},
        "thermal_channel": {"sensor": f"{SPEC}#{tc['sensor']}", "mount": f"{SPEC}#{tc['mount']}", "sampling": f"{SPEC}#{tc['sampling']}", "truth_only": list(tc["truth_only"]),
                            "spec_status": spec.get("status"), "extends_specification": spec["extends_specification"]["path"], "model": spec["sensors"]["thermal_camera"].get("model")},
        "temporal_generated_by": dict(temporal["generated_by"]),
        "decisions": {"target_swap": [basis["target_swap_decision"]], "observability": [basis["observability"]["decision"]]},
        "families": {"visual": visual_families(target, profile, basis, severity, severity_rel, SPEC), "temporal": temporal_families(temporal, temporal_rel, basis)},
    }
    reg["unsealed_references"] = [{"path": p, "status": "unsealed"} for p in sorted(set(SCRATCH.findall(json.dumps(reg))))]
    return reg, PACKAGE / f"config/targets/{target}/fault_registry_v3.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", default=os.environ.get("DT_FR3_TARGETS", "jwst,roman"))
    parser.add_argument("--check", action="store_true", help="validate the files on disk and fail if a rebuild would change them")
    args = parser.parse_args()
    failed = False
    for target in args.targets.split(","):
        reg, path = build(target)
        header = f"# G1-24 fault registry v3 for {target}, generated by tools/build_fault_registry_v3.py from the sources listed below; regenerate it, never edit it by hand.\n"
        text = header + yaml.safe_dump(reg, sort_keys=False, allow_unicode=True, width=200)
        print(f"[registry v3] {target}: {len(reg['families']['visual'])} visual, {len(reg['families']['temporal'])} temporal, {len(reg['unsealed_references'])} unsealed references")
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                print(f"[registry v3] {path} is stale against its sources")
                failed = True
        else:
            tmp = path.with_suffix(".yaml.tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
            print(f"[registry v3] wrote {path.relative_to(PACKAGE)} sha256={sha256(path)[:12]}")
        result = fr.validate(fr.load(path), PACKAGE)
        for row in result["families"]:
            print(f"[registry v3] {target} {row['group']} {row['family']} class={row['family_class']} applicable={row.get('applicable')} severity={row.get('severity_basis')}")
        for problem in result["problems"]:
            print(f"[registry v3] {target} problem: {problem}")
        print(f"[registry v3 done] {target} problems={len(result['problems'])} verdict={json.dumps(result['verdict'], default=str)[:300]}")
        failed |= bool(result["problems"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
