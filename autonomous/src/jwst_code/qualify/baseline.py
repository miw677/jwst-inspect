"""The baseline pointer: which commit and evidence folder the team compares against, and the file hashes.

``baseline.json`` beside this module carries, for every run of the baseline gate set, the SHA-256 of
``telemetry.csv`` and ``episodes.csv``. A flight with every setting at its default reproduces those files byte
for byte, so the comparison is a hash, and the baseline moves only through a merge request that replaces this
file together with the evidence that justifies it.
"""

from __future__ import annotations

import hashlib
import json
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
