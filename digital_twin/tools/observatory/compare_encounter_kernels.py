"""Advance retained encounter intervals with the reference loop and the compiled kernel from the same restored state and report the largest difference in every recorded quantity."""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from observatory import encounter as encounter_module  # noqa: E402
from observatory.common import atomic_json, knob, utc  # noqa: E402
from observatory.encounter import Encounter  # noqa: E402


def numeric_leaves(value, prefix=""):
    """Every numeric leaf of a nested record, keyed by its path."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from numeric_leaves(item, f"{prefix}.{key}" if prefix else key)
    elif isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value)
        if array.dtype.kind in "biuf" and array.size:
            yield prefix, array.astype(float).ravel()
        else:
            for index, item in enumerate(value):
                yield from numeric_leaves(item, f"{prefix}[{index}]")
    elif isinstance(value, (bool, np.bool_, int, float, np.integer, np.floating)):
        yield prefix, np.array([float(value)])


def restored(checkpoint):
    """Restore a retained checkpoint under this source: the identity is re-stamped because only its file hashes differ, not the physics it pins."""
    core = copy.deepcopy(checkpoint)
    fresh = Encounter(core["engineering"], core["config"], core["environment"])
    core["identity"] = fresh.identity
    return Encounter.restore(core)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounter-dir", type=Path, required=True)
    parser.add_argument("--phases", default=str(knob("OBS_KERNEL_COMPARE_PHASES", "approach,survey")))
    parser.add_argument("--count", type=int, default=int(knob("OBS_KERNEL_COMPARE_INTERVALS", 6)), help="consecutive intervals per phase, advanced as one chain")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    paths = sorted(args.encounter_dir.glob("*.checkpoint.json"), key=lambda path: path.stat().st_mtime)
    records = [json.loads(path.read_text()) for path in paths]
    receipts = {}
    for record in records:
        body = json.loads(Path(record["receipt"]).read_text())
        receipts[float(body["state"]["et"])] = body
    report = {"schema": "observatory-encounter-kernel-comparison-v1", "created_utc": utc(), "encounter_dir": str(args.encounter_dir), "python": sys.executable, "chains": []}
    for phase in [phase for phase in args.phases.split(",") if phase]:
        start = next((index for index, record in enumerate(records) if record["core"]["phase"] == phase and record["core"]["status"] == "running"), None)
        if start is None:
            print(f"kernel compare phase={phase} no retained checkpoint", flush=True)
            continue
        environments = []
        for record in records[start + 1 : start + 1 + args.count]:
            environments.append(receipts[float(record["core"]["et"])]["environment"])
        chain = {"phase": phase, "start_et": records[start]["core"]["et"], "intervals": len(environments)}
        results = {}
        for kernel in ("python", "numba"):
            os.environ["OBS_ENCOUNTER_KERNEL"] = kernel
            core = restored(records[start]["core"])
            walls, rows, fallbacks = [], [], []
            for environment in environments:
                began = time.perf_counter()
                core.advance(copy.deepcopy(environment))
                walls.append(time.perf_counter() - began)
                rows.extend(core.interval_records)
                fallbacks.append(encounter_module.LAST_INTEGRATION.get("fallback_step"))
            results[kernel] = {"state": core.state(), "rows": rows, "walls": walls, "fallbacks": fallbacks, "events": copy.deepcopy(core.event_log)}
            print(f"kernel compare phase={phase} kernel={kernel} intervals={len(walls)} wall_s={[round(w, 4) for w in walls]} fallbacks={fallbacks}", flush=True)
        reference, compiled = results["python"], results["numba"]
        differences = {}
        for label, left, right in (("state", reference["state"], compiled["state"]), ("rows", reference["rows"], compiled["rows"])):
            a, b = dict(numeric_leaves(left)), dict(numeric_leaves(right))
            if set(a) != set(b):
                differences[f"{label}.keys"] = {"only_reference": sorted(set(a) - set(b))[:10], "only_compiled": sorted(set(b) - set(a))[:10]}
            for key in sorted(set(a) & set(b)):
                if a[key].shape != b[key].shape:
                    differences[f"{label}.{key}"] = {"shape": [list(a[key].shape), list(b[key].shape)]}
                    continue
                gap = float(np.max(np.abs(a[key] - b[key]))) if a[key].size else 0.0
                scale = float(np.max(np.abs(a[key]))) if a[key].size else 0.0
                group = f"{label}." + "".join(ch if not ch.isdigit() else "#" for ch in key).replace("[#]", "[]")
                current = differences.get(group, {"max_abs": 0.0, "scale": 0.0})
                differences[group] = {"max_abs": max(current["max_abs"], gap), "scale": max(current["scale"], scale)}
        strings_equal = [r["phase"] for r in reference["rows"]] == [r["phase"] for r in compiled["rows"]] and [r["status"] for r in reference["rows"]] == [r["status"] for r in compiled["rows"]]
        chain.update(
            walls={"python": reference["walls"], "numba": compiled["walls"]},
            speedup=float(np.sum(reference["walls"]) / max(np.sum(compiled["walls"]), 1e-12)),
            fallbacks=compiled["fallbacks"],
            phases_and_status_equal=bool(strings_equal),
            events_equal=reference["events"] == compiled["events"],
            differences=differences,
        )
        worst = sorted(((value.get("max_abs", 0.0), key) for key, value in differences.items() if "max_abs" in value), reverse=True)[:12]
        print(f"kernel compare phase={phase} speedup={chain['speedup']:.1f} phases_equal={strings_equal} events_equal={chain['events_equal']} worst={[(k, f'{v:.3e}') for v, k in worst]}", flush=True)
        report["chains"].append(chain)
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / "comparison.json", report)
    print(f"kernel compare done out={args.out / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
