"""Join the recorded ascent and the passed transfer legs into the mission archive the runtime serves: python -m observatory.data prepare mission_archive --attempt R [--leg leg_a/<id>/leg.json ...]"""

import argparse
import json
from pathlib import Path

from observatory.cli.data.prepare_veritas_adapter import current_adapter
from observatory.common import atomic_json, sha256
from observatory.ephemeris import Reference
from observatory.mission_archive import build_archive


def latest_leg_record(root, name):
    """The most recently passed record of a leg under the mission tree; an explicit --leg path overrides it."""
    candidates = sorted((Path(root) / "outputs/mission/veritas_mission_v1/legs" / name).glob("*/leg.json"), key=lambda path: path.stat().st_mtime)
    passed = [path for path in candidates if json.loads(path.read_text()).get("status") == "passed"]
    if not passed:
        raise FileNotFoundError(f"no passed {name} record under {Path(root) / 'outputs/mission/veritas_mission_v1/legs' / name}")
    return passed[-1]


def main(root, legs):
    root = Path(root).resolve()
    configuration = json.loads((root / "outputs/config.json").read_text())
    reference = Reference(root, configuration)
    adapter = current_adapter(root)
    engineering_path = Path(adapter["engineering"])
    records = [Path(leg).resolve() if "/" in str(leg) else latest_leg_record(root, str(leg)) for leg in legs]
    for record in records:
        print(f"Mission archive leg record={record} sha256={sha256(record)[:12]}", flush=True)
    key = sha256(records[0])[:12]
    output = root / "outputs/mission/veritas_mission_v1/archive" / key
    manifest = build_archive(reference, records, output, engineering_path)
    atomic_json(root / "outputs/mission/veritas_mission_v1/archive/latest.json", {"manifest": str(manifest), "sha256": sha256(manifest), "legs": [str(path) for path in records]})
    print(f"Mission archive latest pointer {root / 'outputs/mission/veritas_mission_v1/archive/latest.json'} -> {manifest}", flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--leg", action="append", default=None, help="a leg name (its latest passed record is used) or a leg.json path; repeat in flight order; default leg_a")
    args = parser.parse_args()
    main(args.attempt, args.leg or ["leg_a"])
