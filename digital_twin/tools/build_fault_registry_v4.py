#!/usr/bin/env python
"""Compose config/targets/<target>/fault_registry_v4.yaml from the target's fault_registry_v3.yaml: the same families and sources, the LWIR channel declared through inspector specification v1.2 (the wide and zoom thermal cameras of inspector v3), and the simulator-truth temperature and emissivity maps sourced from the published surface_thermal_states version, each pinned by digest; then validate it."""

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))

from dtlib import fault_registry as fr  # noqa: E402

SPEC = os.environ.get("DT_FR4_INSPECTOR_SPEC", "/data/shared/assets/digital_twin/inspector_microsat/versions/v3/inspector_spec_v1_2.yaml")
STATES = os.environ.get("DT_FR4_THERMAL_STATES", "/data/shared/assets/digital_twin/surface_thermal_states/versions/v2")
# the truth fields the specification marks truth-only, and the state arrays that carry them, front and back face of every triangle
TRUTH_FIELDS = {"simulator_truth.temperature_map": ["temperature_front_k", "temperature_back_k"], "simulator_truth.emissivity_map": ["emittance_front", "emittance_back"]}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned(path: str) -> dict:
    return {"path": path, "sha256": sha256(PACKAGE / path)}


def thermal_truth(target: str) -> dict:
    """The published state that carries the target's truth maps: its version, the state files by digest, the arrays per field, the case it was solved for and the sealed run it reproduces."""
    root = Path(STATES)
    publication = json.loads((root / "PUBLICATION.json").read_text())
    reproduce = json.loads((root / "REPRODUCE.json").read_text())
    record = json.loads((root / target / "state.json").read_text())
    if record["state_npz"]["sha256"] != sha256(root / target / "state.npz"):
        raise SystemExit(f"[registry v4] {root / target / 'state.npz'} differs from its state.json digest")
    return {
        "publication": {"path": str(root), "deliverable": publication["deliverable"], "version": publication["version"], "manifest_sha256": publication["manifest_sha256"]},
        "state": {"path": str(root / target / "state.npz"), "sha256": record["state_npz"]["sha256"]},
        "record": {"path": str(root / target / "state.json"), "sha256": sha256(root / target / "state.json")},
        "fields": {field: list(arrays) for field, arrays in TRUTH_FIELDS.items()},
        "release": {"path": record["release"], "sha256": record["release_sha256"]},
        "case": {**record["case"], "source": f"{root / target / 'state.json'}#case"} if isinstance(record["case"], dict) else record["case"],
        "run_record": reproduce["run_record"],
        "commit": reproduce["commit"],
        "units": record.get("units"),
        "role": "nominal surface temperature and emittance of every triangle of the release, front and back face; truth-only, never an inspector input",
    }


def build(target: str) -> tuple[dict, Path]:
    v3_rel = f"config/targets/{target}/fault_registry_v3.yaml"
    v3 = yaml.safe_load((PACKAGE / v3_rel).read_text(encoding="utf-8"))
    spec = yaml.safe_load(Path(SPEC).read_text(encoding="utf-8"))
    for key in ("sensors.thermal_camera", "mounts.thermal_camera", "timing.sampling_chart.thermal_camera", "sensors.thermal_zoom", "mounts.thermal_zoom"):
        if fr._resolve_ref(f"{SPEC}#{key}", PACKAGE) is None:
            raise SystemExit(f"[registry v4] {SPEC} has no {key}")
    missing = [field for field in TRUTH_FIELDS if field not in (spec.get("truth_only") or [])]
    if missing:
        raise SystemExit(f"[registry v4] {SPEC} does not mark {missing} truth-only")
    reg = copy.deepcopy(v3)
    reg["schema"] = "fault_registry_v4"
    reg["generated_by"] = {"tool": "tools/build_fault_registry_v4.py", "basis": copy.deepcopy(v3["generated_by"]["basis"]), "from": pinned(v3_rel)}
    reg["thermal_channel"] = {
        "sensor": f"{SPEC}#sensors.thermal_camera",
        "mount": f"{SPEC}#mounts.thermal_camera",
        "sampling": f"{SPEC}#timing.sampling_chart.thermal_camera",
        "zoom_sensor": f"{SPEC}#sensors.thermal_zoom",
        "zoom_mount": f"{SPEC}#mounts.thermal_zoom",
        "specification": {"path": SPEC, "sha256": sha256(Path(SPEC)), "status": spec.get("status"), "extends_specification": spec["extends_specification"]["path"]},
        "truth_only": list(TRUTH_FIELDS),
        "model": spec["sensors"]["thermal_camera"].get("model"),
        "replaces": copy.deepcopy(v3["thermal_channel"]),
    }
    reg["thermal_truth"] = thermal_truth(target)
    spot = (reg.get("families") or {}).get("visual", {}).get("thermal_spot")
    if spot and spot.get("severity", {}).get("gap") is not None:
        spot["severity"]["baseline"] = {"source": reg["thermal_truth"]["state"]["path"], "sha256": reg["thermal_truth"]["state"]["sha256"],
                                        "note": "the nominal surface temperature the spot's contrast is measured against; the spot's own severity run is still the gap above"}
    reg["unsealed_references"] = [row for row in v3.get("unsealed_references", []) if Path(row["path"]).exists()]
    return reg, PACKAGE / f"config/targets/{target}/fault_registry_v4.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", default=os.environ.get("DT_FR4_TARGETS", "jwst,roman"))
    parser.add_argument("--check", action="store_true", help="validate the files on disk and fail if a rebuild would change them")
    args = parser.parse_args()
    failed = False
    for target in args.targets.split(","):
        reg, path = build(target)
        header = f"# G1-24 fault registry v4 for {target}, generated by tools/build_fault_registry_v4.py from its v3 registry, inspector specification v1.2 and the published surface thermal states; regenerate it, never edit it by hand.\n"
        text = header + yaml.safe_dump(reg, sort_keys=False, allow_unicode=True, width=200)
        print(f"[registry v4] {target}: thermal truth from {reg['thermal_truth']['publication']['deliverable']} {reg['thermal_truth']['publication']['version']} state {reg['thermal_truth']['state']['sha256'][:12]}, LWIR channel {SPEC}", flush=True)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                print(f"[registry v4] {path} is stale against its sources")
                failed = True
        else:
            tmp = path.with_suffix(".yaml.tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
            print(f"[registry v4] wrote {path.relative_to(PACKAGE)} sha256={sha256(path)[:12]}")
        result = fr.validate(fr.load(path), PACKAGE)
        for problem in result["problems"]:
            print(f"[registry v4] {target} problem: {problem}")
        print(f"[registry v4 done] {target} problems={len(result['problems'])} verdict={json.dumps(result['verdict'], default=str)[:300]}")
        failed |= bool(result["problems"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
