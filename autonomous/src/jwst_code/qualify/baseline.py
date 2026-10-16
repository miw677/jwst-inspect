"""The baseline pointer: which commit and evidence folder the team compares against, and the file hashes.

``baseline.json`` beside this module carries, for every run of the baseline gate set, the SHA-256 of
``telemetry.csv`` and ``episodes.csv``. Hash identity is checked first; a known additive schema may separately
prove equality of the original CSV bytes by hashing the legacy-column projection. The baseline moves only through a
merge request that replaces its pointer together with the evidence that justifies it.
"""

from __future__ import annotations

import hashlib
import csv
import io
import json
import math
from pathlib import Path
from typing import Any

BASELINE_PATH = Path(__file__).with_name("baseline.json")
BASELINE_SCHEMA = "g3-qualification-baseline-v1"
HASHED_FILES = ("telemetry.csv", "episodes.csv")


def reference_runs(baseline: dict[str, Any]) -> str | None:
    """The published folder whose runs are byte-identical to the baseline (small files per run), if recorded."""
    value = baseline.get("reference_runs")
    return str(value) if value else None


def load_baseline(path: Path | None = None) -> dict[str, Any]:
    """Read and check the pointer; a malformed pointer must fail loudly, never compare against nothing."""
    data = json.loads((path or BASELINE_PATH).read_text(encoding="utf-8"))
    if data.get("schema") != BASELINE_SCHEMA:
        raise ValueError(f"baseline.json must use schema {BASELINE_SCHEMA}")
    for key in ("tag", "main", "evidence"):
        if not data.get("baseline", {}).get(key):
            raise ValueError(f"baseline.json lacks baseline.{key}")
    runs = data.get("runs", {})
    if not runs:
        raise ValueError("baseline.json names no runs")
    for name, record in runs.items():
        for key in ("telemetry_csv_sha256", "episodes_csv_sha256"):
            value = record.get(key, "")
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"baseline.json run {name}: {key} is not a SHA-256 hex digest")
    return data


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_hashes(baseline: dict[str, Any], run_name: str) -> dict[str, str] | None:
    """Return {file: sha256} for a run name such as ``jwst-050``, or None when the baseline has no such run."""
    record = baseline["runs"].get(run_name)
    if record is None:
        return None
    return {"telemetry.csv": record["telemetry_csv_sha256"], "episodes.csv": record["episodes_csv_sha256"]}


def compare_additive_schema(directory: Path, baseline: dict[str, Any], run_name: str) -> dict[str, Any]:
    """Hash the exact legacy CSV projection after validating the known additive schema.

    No private reference file is read. Both projected byte streams must match the canonical baseline hashes;
    changed values, order or row counts therefore fail without numeric tolerance or re-baselining.
    """
    from autonomous.evaluation.recorder import (
        EPISODE_CSV_COLUMNS, EPISODE_CSV_GROUPS, TELEMETRY_CSV_COLUMNS, TELEMETRY_CSV_GROUPS,
    )

    result = {"legacy_fields_identical": False, "comparison": "legacy_projection_hash",
              "projected_hashes": {}, "reasons": []}
    try:
        expected = expected_hashes(baseline, run_name)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("telemetry_schema"), manifest.get("episode_schema")) != (
                "jwst-telemetry-v13", "jwst-episode-metrics-v14"):
            raise ValueError("additive comparison requires telemetry v13 and episode metrics v14")
        if expected is None:
            raise ValueError("no baseline run to compare with")
        for name, groups, columns in (
            ("telemetry.csv", TELEMETRY_CSV_GROUPS, TELEMETRY_CSV_COLUMNS),
            ("episodes.csv", EPISODE_CSV_GROUPS, EPISODE_CSV_COLUMNS),
        ):
            original_columns = tuple(column for title, fields in groups if title != "Component inspection"
                                     for column in fields)
            result["projected_hashes"][name] = _legacy_projection_hash(directory / name, original_columns, columns)
        differing = [name for name in HASHED_FILES if result["projected_hashes"][name] != expected[name]]
        if differing:
            raise ValueError("original CSV projection differs from canonical baseline hashes: " + ", ".join(differing))
        result["legacy_fields_identical"] = True
    except (OSError, ValueError, TypeError, KeyError) as error:
        result["reasons"].append(str(error))
    return result


def _legacy_projection_hash(path: Path, original_columns: tuple, current_columns: tuple) -> str:
    """Stream the recorder's original UTF-8/CRLF CSV dialect through SHA-256, retaining one row at a time."""
    digest = hashlib.sha256()
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    prefix = len(original_columns)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.reader(handle)
        if tuple(next(rows, ())) != current_columns or current_columns[:prefix] != original_columns:
            raise ValueError(f"{path.name}: current header is not the known additive schema")
        writer.writerow(original_columns)
        digest.update(buffer.getvalue().encode("utf-8"))
        for row_number, row in enumerate(rows, start=2):
            if len(row) != len(current_columns):
                raise ValueError(f"{path.name}: invalid row width at row {row_number}")
            _validate_appended_fields(dict(zip(current_columns[prefix:], row[prefix:])),
                                      f"{path.name} row {row_number}")
            buffer.seek(0)
            buffer.truncate()
            writer.writerow(row[:prefix])
            digest.update(buffer.getvalue().encode("utf-8"))
    return digest.hexdigest()


def _validate_appended_fields(values: dict[str, str], context: str) -> None:
    """Validate the known extension without confusing new progress metadata with original flight equivalence."""
    from autonomous.environment.segment_nbv_planner import SEGMENT_TELEMETRY_DEFAULTS

    for name, value in values.items():
        default = SEGMENT_TELEMETRY_DEFAULTS.get(name, 0)
        if value == "" and default is None:
            continue
        valid = True
        if isinstance(default, bool):
            valid = value in {"True", "False"}
        elif isinstance(default, str):
            # A gate flight never runs a regional task, so every appended string field must hold its default:
            # ``total_nbv`` for the mode and the empty string for planning mode, regions, status and semantics.
            valid = value == default
        else:
            try:
                number = float(value)
                valid = math.isfinite(number) and number >= 0
                if "coverage" in name and name != "coverage_as_of_step":
                    valid = valid and number <= 1
                else:
                    valid = valid and number.is_integer()
            except ValueError:
                valid = False
        if not valid:
            raise ValueError(f"{context}: invalid additive field {name}={value!r}")


def build_pointer(root: Path, *, tag: str, main: str, evidence: str, note: str = "") -> dict[str, Any]:
    """Hash every ``<scene>-<seed>/`` run under a campaign root into a new pointer (used when re-baselining)."""
    runs = {}
    for directory in sorted(p for p in root.iterdir() if p.is_dir() and "-" in p.name):
        scene, _, seed = directory.name.rpartition("-")
        if not seed.isdigit() or not all((directory / f).is_file() for f in HASHED_FILES):
            continue
        runs[directory.name] = {
            "scene": scene, "seed": int(seed),
            "telemetry_csv_sha256": sha256_of(directory / "telemetry.csv"),
            "episodes_csv_sha256": sha256_of(directory / "episodes.csv"),
            "telemetry_bytes": (directory / "telemetry.csv").stat().st_size,
        }
    return {"schema": BASELINE_SCHEMA,
            "baseline": {"tag": tag, "main": main, "evidence": evidence, "note": note}, "runs": runs}
