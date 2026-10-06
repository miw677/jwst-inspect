"""We write every export of the harness atomically: text, JSON, schema-ordered CSV, the sha256 manifest and the package README."""

from __future__ import annotations

import hashlib
import csv
import json
import os
import secrets
from pathlib import Path

from r2p_harness import pairs

MANIFEST_NAME = "MANIFEST.sha256.csv"
MANIFEST_COLUMNS = ("relative_path", "sha256", "bytes")
README_NAME = "README.md"
IDENTITY_NAME = "identity.json"
_BOOL_TEXT = {True: "true", False: "false"}
_TMP_SUFFIX = ".tmp"
_TMP_HEX_BYTES = 6
# os.open with this mode lets the process umask decide the final bits, unlike mkstemp which fixes 0o600 and hides exports from teammates under the team run folder
_CREATE_MODE = 0o666


def sha256_file(path) -> str:
    """We return the sha256 hex digest of the file at PATH."""
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def atomic_write_text(path, text: str) -> Path:
    """We write TEXT to PATH through a temporary file in the same directory and os.replace, never under a forbidden tree."""
    if not isinstance(text, str):
        raise ValueError(f"atomic_write_text {path}: expected str, detected {type(text).__name__}")
    target = _target(path)
    _replace_with(target, lambda fh: fh.write(text))
    print(f"atomic_write_text path={target} bytes={target.stat().st_size} mode={oct(target.stat().st_mode & 0o777)}", flush=True)
    return target


def atomic_write_json(path, obj) -> Path:
    """We write OBJ as indented JSON with sorted keys through a temporary file and os.replace."""
    try:
        text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValueError(f"atomic_write_json {path}: object is not JSON serializable: {exc}") from exc
    target = _target(path)
    _replace_with(target, lambda fh: fh.write(text))
    print(f"atomic_write_json path={target} bytes={target.stat().st_size} mode={oct(target.stat().st_mode & 0o777)} top_level_keys={len(obj) if isinstance(obj, dict) else 'n/a'}", flush=True)
    return target


def write_csv(path, rows, columns) -> Path:
    """We write ROWS under the exact COLUMNS order, refusing any key outside the columns and filling a missing key with the empty string."""
    columns = list(columns)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError(f"write_csv {path}: columns must be non-empty and unique, detected {columns}")
    if not isinstance(rows, list):
        raise ValueError(f"write_csv {path}: rows must be a list, detected {type(rows).__name__}")
    allowed = set(columns)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"write_csv {path}: row {index} must be a dict, detected {type(row).__name__}")
        unknown = [key for key in row if key not in allowed]
        if unknown:
            raise ValueError(f"write_csv {path}: row {index} carries keys outside the columns: {unknown}; the columns are {columns}")
    target = _target(path)

    def _emit(fh):
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(row.get(column)) for column in columns])

    _replace_with(target, _emit)
    print(f"write_csv path={target} rows={len(rows)} columns={len(columns)} bytes={target.stat().st_size} mode={oct(target.stat().st_mode & 0o777)}", flush=True)
    return target


def write_manifest(exports_dir) -> Path:
    """We list every file under EXPORTS_DIR except the manifest itself with its sha256 and byte count, sorted by relative path."""
    exports = Path(exports_dir)
    if not exports.is_dir():
        raise FileNotFoundError(f"write_manifest: {exports} is not a directory")
    rows = []
    for candidate in sorted(exports.rglob("*")):
        if not candidate.is_file():
            continue
        relative = candidate.relative_to(exports).as_posix()
        if relative == MANIFEST_NAME:
            continue
        if candidate.name.startswith(".") and candidate.name.endswith(_TMP_SUFFIX):
            raise ValueError(f"write_manifest: stray temporary file {candidate} under the exports; an interrupted atomic write must be cleaned up before the manifest is written")
        rows.append({"relative_path": relative, "sha256": sha256_file(candidate), "bytes": candidate.stat().st_size})
    if not rows:
        raise ValueError(f"write_manifest: no files under {exports}; refusing to write an empty manifest")
    rows.sort(key=lambda row: row["relative_path"])
    print(f"write_manifest exports={exports} files={len(rows)} total_bytes={sum(row['bytes'] for row in rows)}", flush=True)
    return write_csv(exports / MANIFEST_NAME, rows, MANIFEST_COLUMNS)


def write_package_readme(exports_dir, plan: dict, validation: dict) -> Path:
    """We write a short README in team voice naming the attempt, scenario, pairs, modes, commits, validation and files, with every number read from the plan or the report and no absolute path, so the package can be published."""
    exports = Path(exports_dir)
    if not exports.is_dir():
        raise FileNotFoundError(f"write_package_readme: {exports} is not a directory")
    for key in ("attempt_id", "created_utc", "scenario_id", "scenario_digest", "policy", "mode", "project_seed", "derivation_version", "pairs"):
        if key not in plan:
            raise ValueError(f"write_package_readme: plan lacks {key!r}; keys {sorted(plan)}")
    for key in ("checks", "overall"):
        if key not in validation:
            raise ValueError(f"write_package_readme: validation report lacks {key!r}; keys {sorted(validation)}")
    identity_path = exports.parent / IDENTITY_NAME
    identity = _read_identity(identity_path)
    base = identity.get("base_identity") or {}
    harness = identity.get("harness_identity") or {}
    policy = plan["policy"]
    pair_count = len(plan["pairs"])
    arm_count = sum(len(pair["arms"]) for pair in plan["pairs"])
    modes = _modes_in_tables(exports) or [plan["mode"]]
    files = sorted(p.relative_to(exports).as_posix() for p in exports.rglob("*") if p.is_file() and p.relative_to(exports).as_posix() not in (README_NAME, MANIFEST_NAME))
    checks = validation["checks"]
    lines = [
        f"# R2P Attempt {plan['attempt_id']}",
        "",
        f"We produced this package with the G3-08 paired rasterized-versus-path-traced harness from attempt `{plan['attempt_id']}`; this directory is `exports/` of that attempt root. Every number below is read from `plan.json`, `identity.json` or `exports/validation_report.json` in that attempt, and every table row traces to a launcher output under `pairs/`. Paths in this package are relative to the attempt root, so no file here names the private tree the attempt ran in.",
        "",
        "## Contents",
        "",
        "- [Attempt](#attempt)",
        "- [Provenance](#provenance)",
        "- [Validation](#validation)",
        "- [Files](#files)",
        "",
        "## Attempt",
        "",
        f"- **Attempt:** `{plan['attempt_id']}` created {plan['created_utc']}.",
        f"- **Scenario:** `{plan['scenario_id']}` with digest `{plan['scenario_digest']}`; the settings it digests are in `plan.json`.",
        f"- **Policy:** `{policy['policy_id']}` ({policy['policy_kind']}); consumes images: {_BOOL_TEXT[bool(policy['consumes_images'])]}.",
        f"- **Pairs:** {pair_count} pair(s) and {arm_count} arm run(s); the plan mode is `{plan['mode']}`.",
        f"- **Modes exported:** {', '.join(f'`{mode}`' for mode in modes)}.",
        f"- **Seeds:** project seed {plan['project_seed']} under derivation `{plan['derivation_version']}`; per-pair substream seeds are in `seed_records.csv`.",
        "",
        "## Provenance",
        "",
        f"- **Base code commit:** `{_text(base.get('commit'))}`; dirty: {_text(base.get('dirty'))}.",
        f"- **Harness commit:** `{_text(harness.get('commit'))}`; dirty: {_text(harness.get('dirty'))}.",
        f"- **Identity source:** `{IDENTITY_NAME}` in the attempt root beside `{exports.name}/`" + (" (present)." if identity_path.is_file() else " (absent at README time)."),
        "",
        "## Validation",
        "",
        f"- **Overall:** {validation['overall']} over {len(checks)} check(s) in `validation_report.json`.",
    ]
    for check in checks:
        details = check.get("details")
        tail = f" {details}" if isinstance(details, str) and details else ""
        lines.append(f"- **{check.get('name')}:** {check.get('status')}.{tail}")
    lines.extend(["", "## Files", ""])
    for relative in files:
        lines.append(f"- `{relative}`")
    lines.append(f"- `{MANIFEST_NAME}` lists the sha256 and byte count of every file in this directory and is written after this README.")
    lines.append("")
    target = atomic_write_text(exports / README_NAME, "\n".join(lines))
    print(f"write_package_readme path={target} pairs={pair_count} arms={arm_count} modes={modes} overall={validation['overall']} files_listed={len(files)}", flush=True)
    return target


def _target(path) -> Path:
    """We resolve PATH, refuse forbidden trees and create the parent directory."""
    target = pairs.refuse_forbidden_root(Path(path), "export")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _replace_with(target: Path, emit) -> None:
    """We run EMIT against a temporary file beside TARGET created under the umask, fsync it, and move it into place with os.replace."""
    tmp_name = target.parent / f".{target.name}.{secrets.token_hex(_TMP_HEX_BYTES)}{_TMP_SUFFIX}"
    fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _CREATE_MODE)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            emit(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _cell(value) -> str:
    """We render one CSV cell: None as empty, booleans as true or false, containers as canonical JSON, everything else as str."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return _BOOL_TEXT[value]
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def _text(value) -> str:
    """We render a provenance value for the README, naming an absent value instead of inventing one."""
    if value is None or value == "":
        return "unavailable"
    if isinstance(value, bool):
        return _BOOL_TEXT[value]
    return str(value)


def _read_identity(path: Path) -> dict:
    """We read identity.json when it exists and return an empty dict otherwise, so the README names what is missing."""
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict):
        raise ValueError(f"write_package_readme: {path} must hold a JSON object, detected {type(doc).__name__}")
    return doc


def _modes_in_tables(exports: Path) -> list[str]:
    """We collect the distinct values of every mode column in the CSV tables already under EXPORTS."""
    modes: set[str] = set()
    for table in sorted(exports.glob("*.csv")):
        if table.name == MANIFEST_NAME:
            continue
        with open(table, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or "mode" not in reader.fieldnames:
                continue
            for row in reader:
                if row["mode"]:
                    modes.add(row["mode"])
    return sorted(modes)
