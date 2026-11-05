#!/usr/bin/env python
"""Judge the telemetry schema a release is consumed through, as a separately named check of the release gate.

The schema is the inspector measurement specification the mission contract names: which fields a sample carries,
which of them a sensor-conditioned model may read, and what each sensor states about its units, noise, validity
and time. It has to be frozen, agree with the Group 2 measurement register it pins, and keep observations apart
from simulator truth. Headless and CPU-only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from dtlib import gaterows, inspector_spec
from programs.mission_frames_check import newest_contract, sha256_file

CHECK = "telemetry_schema"
FROZEN = "frozen"
FORBIDDEN_PREFIX = "forbidden"


def row(name: str, expected: str, measured: str, threshold: str, passed: bool | None, detail: list[str] | None = None, *, blocked: bool = False) -> dict[str, Any]:
    """One line of this check."""
    return gaterows.row(CHECK, name, expected, measured, threshold, passed, detail, blocked=blocked)


def named_specification(contract: Path, root: Path) -> Path:
    """The measurement specification a mission contract names for its inspector."""
    named = ((yaml.safe_load(contract.read_text(encoding="utf-8")).get("mission") or {}).get("inspector") or {}).get("measurement_specification")
    if not named:
        raise KeyError(f"{contract.name} names no mission.inspector.measurement_specification")
    return root / named


def check_schema(*, root: Path, contract: Path | None = None, specification: Path | None = None) -> dict[str, Any]:
    """Judge the telemetry schema; `specification` replaces the one the contract names, for a fixture derived from it."""
    root = Path(root).resolve()
    contract = contract or newest_contract(root / "interface" / "v2")
    specification = specification or named_specification(contract, root)
    spec = inspector_spec.load(specification)
    rows = [row("frozen", f"the specification {contract.name} names is frozen", f"{specification.name} status {spec.get('status')!r}", f"status {FROZEN!r}", spec.get("status") == FROZEN)]

    sensors = spec.get("sensors") or {}
    lacking = [f"{name} lacks {key}" for name, body in sensors.items() for key in inspector_spec.SENSOR_KEYS if not body.get(key)]
    rows.append(row("sensor_statements", f"each of {len(sensors)} sensors states {', '.join(inspector_spec.SENSOR_KEYS)}", f"{len(lacking)} statements missing", "0 missing", bool(sensors) and not lacking, lacking))

    fields = spec.get("record_fields") or []
    observable, truth = set(spec.get("observable_allowlist") or []), set(spec.get("truth_only") or [])
    problems = [f"{name} is both observable and truth-only" for name in sorted(observable & truth)]
    problems += [f"{entry['field']} is on the observable allowlist with access {entry['access']}" for entry in fields if entry["field"] in observable and entry["access"].startswith(FORBIDDEN_PREFIX)]
    problems += [f"{entry['field']} is truth-only with access {entry['access']}" for entry in fields if entry["field"] in truth and not entry["access"].startswith(FORBIDDEN_PREFIX)]
    problems += [f"{entry['field']} is forbidden at inference and not declared truth-only" for entry in fields if entry["access"].startswith(FORBIDDEN_PREFIX) and entry["field"] not in truth]
    problems += [f"masked field {entry['field']} is not declared truth-only" for entry in spec.get("masked") or [] if entry["field"] not in truth]
    rows.append(row("truth_separation", f"{len(observable)} observable and {len(truth)} truth-only fields stay apart, and every forbidden field is declared truth-only", f"{len(problems)} problems", "0 problems", not problems, problems))

    register_file = inspector_spec.register_path(spec, root)
    pinned = (spec.get("aligned_with") or {}).get("measurement_register_sha256")
    if not register_file.is_file():
        rows.append(row("register_pin", "the Group 2 measurement register the specification pins", "absent", "present", None, [f"no register at {register_file}; set DT_MEASUREMENT_REGISTER in a package-only checkout"], blocked=True))
        rows.append(row("register_agreement", "every record field is in the register with the same access", "not judged", "0 differing", None, ["the register is absent"], blocked=True))
    else:
        found = sha256_file(register_file)
        rows.append(row("register_pin", "the register is the one the specification pins", f"pinned {str(pinned)[:16]}, register is {found[:16]}", "equal", pinned == found, [] if pinned == found else [f"register {register_file.name} changed after the specification pinned it"]))
        register = {entry["field"]: entry for entry in yaml.safe_load(register_file.read_text(encoding="utf-8"))["fields"]}
        differing = [f"{entry['field']} is not in the register" for entry in fields if entry["field"] not in register]
        differing += [f"{entry['field']} access {entry['access']}, register {register[entry['field']]['model_access']}" for entry in fields if entry["field"] in register and register[entry["field"]]["model_access"] != entry["access"]]
        rows.append(row("register_agreement", f"each of {len(fields)} record fields is in the register with the same access", f"{len(differing)} differing", "0 differing", bool(fields) and not differing, differing))

    remaining = inspector_spec.validate(spec, root)
    rows.append(row("validator", "the specification's own validator reports no problem", f"{len(remaining)} problems", "0 problems", not remaining, remaining))
    return {"check": CHECK, "specification": specification.name, "contract": contract.name, "passed": gaterows.passed(rows), "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="the package root the contract and specification are read from")
    parser.add_argument("--specification", type=Path, default=None, help="judge this specification instead of the one the mission contract names")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-fail", action="store_true", help="write the report and exit 0 even when a row fails, for a dry run")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    print(f"[TELEMETRY SCHEMA start] root={args.root} specification={args.specification or 'the one the mission contract names'}", flush=True)
    result = check_schema(root=args.root, specification=args.specification)
    for line in result["rows"]:
        print(f"[TELEMETRY SCHEMA {line['status']}] {line['check']} expected={line['expected']} measured={line['measured']} threshold={line['threshold']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(f"[TELEMETRY SCHEMA done] status={'MEASURED' if result['passed'] else 'FAILED'} passed={result['passed']} specification={result['specification']} contract={result['contract']} rows={len(result['rows'])} failed={gaterows.failed(result['rows']) or 'none'} out={args.out} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0 if result["passed"] or args.allow_fail else 1


if __name__ == "__main__":
    sys.exit(main())
