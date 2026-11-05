"""Assemble the connected VERITAS mission from the passed legs and build the archive the runtime serves: python -m observatory.data prepare mission_sequence --attempt R [--leg leg_a --leg leg_b --leg leg_c | --leg <leg.json> ...]"""

import argparse
import hashlib
import json
from pathlib import Path

from observatory.cli.data.prepare_mission_archive import latest_leg_record
from observatory.cli.data.prepare_veritas_adapter import current_adapter
from observatory.common import atomic_json, sha256
from observatory.ephemeris import Reference
from observatory.mission_sequencer import build_sequence


def main(root, legs):
    root = Path(root).resolve()
    configuration = json.loads((root / "outputs/config.json").read_text())
    reference = Reference(root, configuration)
    adapter = current_adapter(root)
    engineering_path = Path(adapter["engineering"])
    records = [Path(leg).resolve() if "/" in str(leg) else latest_leg_record(root, str(leg)) for leg in legs]
    for record in records:
        print(f"Mission sequence leg record={record} sha256={sha256(record)[:12]}", flush=True)
    identity = hashlib.sha256(json.dumps([sha256(record) for record in records]).encode()).hexdigest()[:12]
    output = root / "outputs/mission/veritas_mission_v1/sequence" / identity
    sequence = build_sequence(root, reference, engineering_path, records, output)
    manifest = Path(json.loads(sequence.read_text())["archive"]["manifest"])
    pointer = root / "outputs/mission/veritas_mission_v1/archive/latest.json"
    atomic_json(pointer, {"manifest": str(manifest), "sha256": sha256(manifest), "legs": [str(path) for path in records], "sequence": str(sequence), "sequence_sha256": sha256(sequence)})
    atomic_json(root / "outputs/mission/veritas_mission_v1/sequence/latest.json", {"sequence": str(sequence), "sha256": sha256(sequence), "archive": str(manifest)})
    print(f"Mission sequence latest pointer {pointer} -> {manifest} (sequence {sequence})", flush=True)
    return sequence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--leg", action="append", default=None, help="a leg name (its latest passed record is used) or a leg.json path; repeat in flight order; default leg_a leg_b leg_c")
    args = parser.parse_args()
    main(args.attempt, args.leg or ["leg_a", "leg_b", "leg_c"])
