"""Build the recorded ascent and its injection reconciliation for one launch epoch: python -m observatory.data prepare ascent_record --attempt R --launch-utc ..."""

import argparse
import hashlib
import json
from pathlib import Path

from observatory.layout import package_root

study = package_root()
from observatory.ascent_record import build
from observatory.cli.data.prepare_veritas_adapter import current_adapter
from observatory.common import knob
from observatory.ephemeris import Reference


def main(root, launch_utc, azimuth_deg, output):
    root = Path(root).resolve()
    configuration = json.loads((root / "outputs/config.json").read_text())
    reference = Reference(root, configuration)
    engineering = json.loads(Path(current_adapter(root)["engineering"]).read_text())
    payload_mass = float(engineering["initial_wet"]["mass_kg"])
    if output is None:
        key = hashlib.sha256(json.dumps({"launch_utc": launch_utc, "azimuth_deg": azimuth_deg}, sort_keys=True).encode()).hexdigest()[:12]
        output = root / "outputs/mission/veritas_mission_v1/ascent" / key
    return build(root, reference, launch_utc, azimuth_deg, payload_mass, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--launch-utc", required=True, help="liftoff epoch, UTC ISO text; chosen by the mission sequencer")
    parser.add_argument("--azimuth-deg", type=float, default=knob("OBS_ASCENT_AZIMUTH_DEG", 90.0), help="launch azimuth from the pad, degrees east of north")
    parser.add_argument("--output", type=Path, help="record directory; default is keyed by epoch and azimuth under outputs/mission/veritas_mission_v1/ascent")
    args = parser.parse_args()
    main(args.attempt, args.launch_utc, args.azimuth_deg, args.output)
