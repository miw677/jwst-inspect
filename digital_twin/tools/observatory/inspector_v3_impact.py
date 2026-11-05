"""Inspector v3 impact matrix: read every consumer in the consumer map, record its digest and the inspector versions it names, measure which inspector aspects v3 changes from the v2 and v3 records, and mark which consumers a move to v3 forces to change.

A file walk and a few JSON comparisons with no image, mesh or tensor work, so it runs on the login session or the CPU partition.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import yaml

PIN = re.compile(r"inspector_microsat/versions/(v\d+)")
MASS_TOLERANCE_KG = float(os.environ.get("OBS_IMPACT_MASS_TOLERANCE_KG", "1e-6"))  # a dry-mass change below this is no change
INERTIA_TOLERANCE = float(os.environ.get("OBS_IMPACT_INERTIA_TOLERANCE", "1e-6"))  # largest inertia element change, kg m2, below which inertia is unchanged


def changed_aspects(v2_engineering: dict, v3_engineering: dict, sheet_v1_1: dict, sheet_v1_2: dict, v2_asset: Path, v3_asset: Path) -> dict:
    """Which inspector aspects differ between the published v2 and the v3 build, with the measured evidence."""
    dry2, dry3 = v2_engineering["dry"], v3_engineering["dry"]
    mass2 = float(dry2["mass_kg"])
    mass3 = float(dry3.get("mass_kg_v3", dry3["mass_kg"]))
    inertia2 = np.asarray(dry2["inertia_com_body_kg_m2"], dtype=float)
    inertia3 = np.asarray(dry3.get("inertia_com_kg_m2_v3", dry3["inertia_com_body_kg_m2"]), dtype=float)
    nav2 = sheet_v1_1.get("sensors", {}).get("camera")
    nav3 = sheet_v1_2.get("sensors", {}).get("camera")
    added_sensors = sorted(set(sheet_v1_2.get("sensors", {})) - set(sheet_v1_1.get("sensors", {})))
    v3_payload = v3_engineering.get("payload_v3", {})
    return {
        "asset_hash": {"changed": hashlib.sha256(v2_asset.read_bytes()).hexdigest() != hashlib.sha256(v3_asset.read_bytes()).hexdigest(), "evidence": f"{v2_asset.name} vs {v3_asset.name}"},
        "mass_inertia": {"changed": abs(mass3 - mass2) > MASS_TOLERANCE_KG or float(np.abs(inertia3 - inertia2).max()) > INERTIA_TOLERANCE, "evidence": f"dry {mass2:.3f} -> {mass3:.3f} kg, largest inertia change {float(np.abs(inertia3 - inertia2).max()):.3f} kg m2"},
        "navigation_camera": {"changed": nav2 != nav3, "evidence": "sheet sensors.camera v1.1 vs v1.2 " + ("identical" if nav2 == nav3 else "differ")},
        "new_sensors": {"changed": bool(added_sensors) or bool(v3_payload.get("cameras")), "evidence": f"sheet sensors added {added_sensors}; payload cameras {len(v3_payload.get('cameras', []))}, star trackers {len(v3_payload.get('star_trackers', []))}"},
        "lamps": {"changed": bool(v3_payload.get("spots")), "evidence": f"floodlights kept, spot heads added {len(v3_payload.get('spots', []))}"},
        "power": {"changed": True, "evidence": "v3 adds the payload loads and the strobe load (payload_trade_v1 budgets; power_validation_v1)"},
        "lighting_policy": {"changed": True, "evidence": "the inspection fill lights are outside the published scene lighting; the brief's lighting policy retires them for evaluation"},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True, help="the inspector_v3_build_v1 run's package directory")
    parser.add_argument("--v2", type=Path, required=True, help="the published inspector v2 version directory")
    parser.add_argument("--sheet-v1-1", type=Path, required=True, help="the measurement sheet v1.1 the v1.2 sheet supersedes")
    parser.add_argument("--team-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="impact matrix CSV; a JSON of the measured aspects is written beside it")
    args = parser.parse_args()
    started = time.perf_counter()
    consumer_map = yaml.safe_load(args.map.read_text(encoding="utf-8"))
    print(f"[IMPACT before] map={args.map} consumers={len(consumer_map['consumers'])} package={args.package} v2={args.v2}", flush=True)
    aspects = changed_aspects(json.loads((args.v2 / "engineering.json").read_text(encoding="utf-8")), json.loads((args.package / "engineering_v3.json").read_text(encoding="utf-8")),
                              yaml.safe_load(args.sheet_v1_1.read_text(encoding="utf-8")), yaml.safe_load((args.package / "inspector_spec_v1_2.yaml").read_text(encoding="utf-8")),
                              args.v2 / "inspector_microsat_v2.usd", args.package / "inspector_microsat_v3.usda")
    for name, record in aspects.items():
        print(f"[IMPACT aspect] {name} changed={record['changed']} evidence={record['evidence']}", flush=True)
    rows = []
    for consumer in consumer_map["consumers"]:
        raw = consumer["path"].replace("PACKAGE", str(args.package))
        path = Path(raw) if raw.startswith("/") else args.team_root / raw
        exists = path.is_file()
        text = path.read_text(encoding="utf-8", errors="replace") if exists else ""
        forced = [a for a in consumer["depends_on"] if aspects[a]["changed"]]
        rows.append({"id": consumer["id"], "group": consumer["group"], "consumer": consumer["consumer"], "path": str(path), "exists": exists, "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if exists else "",
                     "pins": ";".join(sorted(set(PIN.findall(text)))), "depends_on": ";".join(consumer["depends_on"]), "changed_dependencies": ";".join(forced), "forced": bool(forced),
                     "regeneration": consumer["regeneration"] if forced else "none", "change": consumer["change"]})
        print(f"[IMPACT consumer] {consumer['id']} exists={exists} pins={rows[-1]['pins'] or '-'} forced={bool(forced)} by={forced} regeneration={rows[-1]['regeneration']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, args.out)
    side = args.out.with_suffix(".aspects.json")
    side.write_text(json.dumps({"map": str(args.map), "map_sha256": hashlib.sha256(args.map.read_bytes()).hexdigest(), "package": str(args.package), "v2": str(args.v2), "aspects": aspects}, indent=1), encoding="utf-8")
    counts = {g: sum(1 for r in rows if r["group"] == g and r["forced"]) for g in sorted({r["group"] for r in rows})}
    print(f"[IMPACT after] consumers={len(rows)} missing={sum(1 for r in rows if not r['exists'])} forced_by_group={counts} regeneration={ {k: sum(1 for r in rows if r['regeneration'] == k) for k in ('regenerate', 'rerun', 'retrain')} } out={args.out} elapsed_s={time.perf_counter() - started:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
