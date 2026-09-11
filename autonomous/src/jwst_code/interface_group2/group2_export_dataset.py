"""Write per-episode flight_data.csv from archived RGB pairs and truth records."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import tempfile


COLUMNS = (
    "step", "time_s", "rt_path", "pt_path", "x", "y", "z",
    "qx", "qy", "qz", "qw", "vx", "vy", "vz", "wx", "wy", "wz",
)
STATE_FIELDS = (("position_m", 3), ("quaternion_xyzw", 4),
                ("linear_velocity_mps", 3), ("angular_velocity_radps", 3))
CSV_NAME = "flight_data.csv"


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def flight_data_row(record: dict) -> list:
    """Flatten truth without changing units or interpreting camera pose as body pose."""
    for key, expected in (("state_source", "truth"), ("coordinate_frame", "target"),
                          ("units", "m-rad-s"), ("quaternion_order", "xyzw"),
                          ("freeze_check", "passed"),
                          ("camera_pose_source", "physx_world_pose_with_fixed_camera_extrinsics")):
        if record.get(key) != expected:
            raise ValueError(f"Unsupported or unverified capture: {key} must be {expected!r}")
    step, seconds, dt = record.get("control_step"), record.get("sim_time_s"), record.get("dt_s")
    if type(step) is not int or step < 0:
        raise ValueError("control_step must be a non-negative integer")
    if not _finite(seconds) or seconds < 0 or not _finite(dt) or dt <= 0:
        raise ValueError("Capture time and timestep must be finite and valid")
    if not math.isclose(seconds, step * dt, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("sim_time_s does not match control_step * dt_s")
    state = record.get("true_state", {})
    values = []
    for name, width in STATE_FIELDS:
        vector = state.get(name) if isinstance(state, dict) else None
        if not isinstance(vector, list) or len(vector) != width or not all(map(_finite, vector)):
            raise ValueError(f"true_state.{name} must contain {width} finite numbers")
        values.extend(vector)
    if not math.isclose(math.sqrt(sum(v*v for v in values[3:7])), 1., abs_tol=1e-4):
        raise ValueError("true_state quaternion must be normalized (xyzw)")
    folder = f"step_{step:08d}"
    return [step, seconds, f"{folder}/rgb_rt.png", f"{folder}/rgb_pt.png", *values]


def initialize_flight_csv(episode_dir):
    """Create an empty table as part of a new episode's staging directory."""
    with (Path(episode_dir) / CSV_NAME).open("x", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(COLUMNS)
        stream.flush()
        os.fsync(stream.fileno())


def append_flight_row(episode_dir, row):
    """Append one committed pair; the storage writer lock protects this file."""
    with (Path(episode_dir) / CSV_NAME).open("r+", encoding="utf-8", newline="") as stream:
        stream.seek(0, os.SEEK_END)
        previous_end = stream.tell()
        try:
            csv.writer(stream).writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.seek(previous_end)
            stream.truncate()
            raise


def export_episode(episode_dir) -> Path:
    """Rebuild one stopped episode atomically, including after a process crash.

    Read adjacent archived PNGs, not the old absolute/cache paths in JSON.
    Legacy captures without the PhysX camera-follow marker are rejected.
    This is a table export, not a certification of visual training quality.
    """
    # Reuse storage's path containment checks without importing Isaac or the Factory.
    from interface_group2.group2_storage import _contained

    root = Path(episode_dir).expanduser().resolve(strict=True)
    metadata = json.loads(_contained(root, root / "episode.json").read_text(encoding="utf-8"))
    if metadata.get("schema") != "group3-image-storage-v1":
        raise ValueError("Expected an archived Group 3 episode directory")
    destination = _contained(root, root / CSV_NAME)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                         dir=root, prefix=".flight_data_", suffix=".tmp") as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            previous_step = -1
            for folder in sorted(root.glob("step_*")):
                record_path = _contained(root, folder / "frame.json")
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if any(record.get(key) != metadata[key] for key in ("episode_id", "seed", "run_id", "episode_key")):
                    raise ValueError(f"Frame belongs to another episode: {record_path}")
                row = flight_data_row(record)
                if folder.name != f"step_{row[0]:08d}" or row[0] <= previous_step:
                    raise ValueError(f"Frame directory and control step disagree: {folder}")
                for relative in row[2:4]:
                    image = _contained(root, root / relative)
                    if not image.is_file() or not image.stat().st_size:
                        raise ValueError(f"Missing or empty archived image: {image}")
                writer.writerow(row)
                previous_step = row[0]
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path, help="Archived episode directory; stop its writer first")
    args = parser.parse_args()
    try:
        path = export_episode(args.episode_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Flight data export: {exc}\n")
    print(path)


if __name__ == "__main__":
    main()
