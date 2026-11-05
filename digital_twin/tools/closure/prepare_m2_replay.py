#!/usr/bin/env python3
"""Prepare a private writable replay view for the immutable Digital Twin M2 source."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import yaml
import sys
from pathlib import Path


READ_BLOCK_BYTES = int(os.environ.get("DT_REPLAY_READ_BLOCK_BYTES", str(8 * 1024 * 1024)))
PROGRESS_EVERY = int(os.environ.get("DT_REPLAY_PROGRESS_EVERY", "100"))


def digest(path: Path) -> str:
    """Return a SHA-256 digest."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(READ_BLOCK_BYTES), b""):
            hasher.update(block)
    return hasher.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    """Write text atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def copy_tree(source: Path, destination: Path) -> None:
    """Copy a tree as independent bytes while preserving links."""
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copytree(source, destination, symlinks=True, copy_function=shutil.copy2)


def make_private_writable(root: Path) -> None:
    """Make an independent replay copy owner-writable without changing source custody."""
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            continue
        mode = path.stat().st_mode
        if path.is_dir():
            path.chmod(0o700)
        else:
            executable = bool(mode & 0o100)
            path.chmod(0o700 if executable else 0o600)
    root.chmod(0o700)


def assert_owner_writable(root: Path) -> None:
    """Fail if any regular file under root is not owner-writable."""
    failures = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or path.is_dir():
            continue
        if not os.access(path, os.W_OK):
            failures.append(str(path))
    preview = failures[: int(os.environ.get("DT_REPLAY_WRITABLE_FAIL_PREVIEW", "8"))]
    if failures:
        raise RuntimeError(f"replay copy is not owner-writable count={len(failures)} sample={preview}")
    print(f"[REPLAY writable] root={root} regular_files_owner_writable=true", flush=True)


def snapshot_hashes(paths: list[tuple[str, Path]], out: Path) -> None:
    """Write hashes for protected regular files and symlink identities."""
    rows = []
    for role, root in paths:
        if root.is_file():
            candidates = [root]
            base = root.parent
        else:
            candidates = [path for path in sorted(root.rglob("*")) if path.is_file() or path.is_symlink()]
            base = root
        for path in candidates:
            is_link = path.is_symlink()
            rows.append(
                {
                    "role": role,
                    "root": str(root),
                    "path": path.relative_to(base).as_posix(),
                    "type": "symlink" if is_link else "file",
                    "bytes": path.lstat().st_size,
                    "sha256": "" if is_link else digest(path),
                    "symlink_target": os.readlink(path) if is_link else "",
                }
            )
    temporary = out.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["role", "root", "path", "type", "bytes", "sha256", "symlink_target"])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(out)


def prepare(closure: Path, addendum: Path, destination: Path) -> None:
    """Create one replay root and its environment contract."""
    if destination.exists():
        raise FileExistsError(f"replay destination exists: {destination}")
    if not (closure / "seal.json").is_file() or not (addendum / "seal.json").is_file():
        raise RuntimeError("closure and dependency addendum must both be sealed")
    destination.mkdir(parents=True)
    workspace = destination / "workspace"
    copy_tree(closure / "source/team_root", workspace)
    make_private_writable(workspace)
    for path in (
        destination / "runs",
        destination / "cache",
        destination / "interface",
        destination / "interface_test",
        destination / "assets",
        destination / "data",
        destination / "dependencies",
        destination / "logs",
        destination / "enroot-data",
        destination / "ov-cache",
        destination / "omniverse-home",
    ):
        path.mkdir()

    seed = closure / "dependencies/interface/sun_vector_at_epoch.json"
    if not seed.is_file():
        raise FileNotFoundError(seed)
    shutil.copy2(seed, destination / "interface/sun_vector_at_epoch.json")

    dependency_manifest = addendum / "manifests/dependencies.csv"
    with dependency_manifest.open(encoding="utf-8", newline="") as handle:
        dependency_rows = list(csv.DictReader(handle))
    schema = next((row for row in dependency_rows if row["role"] == "benchmark_schema"), None)
    if schema is None:
        raise RuntimeError("dependency addendum has no Benchmark schema")
    schema_source = addendum / schema["path"]
    schema_destination = destination / "dependencies/synthetic_schema_v0.json"
    shutil.copy2(schema_source, schema_destination)
    if digest(schema_destination) != schema["sha256"]:
        raise RuntimeError("Benchmark schema copy failed verification")

    source_data = closure / "source/team_root/data"
    if source_data.is_dir():
        shutil.copytree(source_data, destination / "data", dirs_exist_ok=True, copy_function=shutil.copy2)

    writable_roots = (
        destination / "interface",
        destination / "interface_test",
        destination / "data",
        destination / "dependencies",
        destination / "assets",
        destination / "cache",
        destination / "runs",
        destination / "logs",
        destination / "enroot-data",
        destination / "ov-cache",
        destination / "omniverse-home",
    )
    for writable_root in writable_roots:
        make_private_writable(writable_root)
        assert_owner_writable(writable_root)

    # Every week-YAML knob that names a historical or shared absolute path is remapped into the private namespace,
    # because the registry lets a YAML value beat the directory-level knobs and job 4261 wrote two interface records through such a value.
    remap = (
        ("/data/groups/digital_twin/interface_test", destination / "interface_test"),
        ("/data/groups/digital_twin/interface", destination / "interface"),
        ("/data/groups/digital_twin/runs/_cache", destination / "cache"),
        ("/data/shared/assets", destination / "assets"),
    )
    # config and plans values are read-only inputs whose bytes equal the workspace copies and differ per week, so they stay unmapped.
    yaml_overrides: dict[str, str] = {}
    for config_path in sorted((workspace / "config").glob("week_0*.yaml")):
        knobs = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        for section in knobs.values() if isinstance(knobs, dict) else ():
            if not isinstance(section, dict):
                continue
            for key, spec in section.items():
                value = spec.get("value") if isinstance(spec, dict) else None
                if not isinstance(value, str) or not value.startswith("/"):
                    continue
                for prefix, target in remap:
                    if value == prefix or value.startswith(prefix + "/"):
                        mapped = str(target) + value[len(prefix):]
                        previous = yaml_overrides.get(f"DT_{key}")
                        if previous not in (None, mapped):
                            raise RuntimeError(f"knob {key} maps to two private targets: {previous} and {mapped}")
                        yaml_overrides[f"DT_{key}"] = mapped
                        break
    print(f"[REPLAY remap] yaml_knobs_overridden={len(yaml_overrides)} keys={sorted(yaml_overrides)}", flush=True)

    environment = {
        **yaml_overrides,
        "DT_TEAM_ROOT": str(workspace),
        "DT_RUNS_ROOT": str(destination / "runs"),
        "DT_LEDGER": str(destination / "runs/ledger.csv"),
        "DT_INTERFACE_DIR": str(destination / "interface"),
        "DT_INTERFACE_DIR_TEST": str(destination / "interface_test"),
        "DT_CACHE_ROOT": str(destination / "cache"),
        "DT_TEAM_DATA_DIR": str(destination / "data"),
        "DT_ASSETS_ROOT": str(destination / "assets"),
        "DT_BENCHMARK_SCHEMA": str(schema_destination),
        "DT_RELEASE_PACKAGE": str(destination / "assets/jwst_inspect_scene_v1_1"),
        "DT_REMEDIATION_EVIDENCE": str(destination / "evidence"),
        "DT_REMEDIATION_LOGDIR": str(destination / "logs"),
        "DT_ENROOT_DATA_PATH": str(destination / "enroot-data"),
        "DT_OV_CACHE_ROOT": str(destination / "ov-cache"),
        "DT_OMNIVERSE_HOME": str(destination / "omniverse-home"),
        "DT_PUBLISH_ENABLED": "true",
        "DT_EXPORT_ON_GREEN": "1",
        "DT_CACHE_REFRESH": "true",
        "DT_EXPORT_CACHE_REFRESH": "false",
        "DT_RESUME_COMPLETED_WEEKS": "false",
        "DT_RELEASE_CAPTURE_WORKERS": os.environ.get("DT_REPLAY_RELEASE_CAPTURE_WORKERS", "1"),
        "DT_FILMSTRIP_CAPTURE_WORKERS": os.environ.get("DT_REPLAY_FILMSTRIP_CAPTURE_WORKERS", "1"),
        "DT_RUN_MODE": os.environ.get("DT_REPLAY_RUN_MODE", "full"),
        "PYTHONPATH": str(workspace / "src"),
    }
    protected = (
        Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/interface"),
        Path("/data/shared/assets/jwst_inspect_scene_v1_1"),
        Path("/data/shared/assets/jwst_inspect_scene_v1.usd"),
        Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/notebooks"),
        Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/config"),
        Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/src"),
        Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/plans"),
    )
    for name, value in environment.items():
        if name in {"PYTHONPATH", "DT_TEAM_ROOT"}:
            continue
        resolved = Path(value).resolve() if value.startswith("/") else None
        if resolved and any(resolved == root or root in resolved.parents for root in protected):
            raise RuntimeError(f"replay write target {name} points into protected storage: {resolved}")
    env_path = destination / "replay.env"
    atomic_text(env_path, "".join(f"export {name}={json.dumps(value)}\n" for name, value in sorted(environment.items())))
    snapshot_hashes(
        [
            ("historical_interface", protected[0]),
            ("scene_release", protected[1]),
            ("scene_pointer", protected[2]),
            ("historical_notebooks", protected[3]),
            ("historical_config", protected[4]),
            ("historical_source", protected[5]),
            ("historical_plans", protected[6]),
        ],
        destination / "protected_before.csv",
    )
    metadata = {
        "schema": "digital-twin-m2-private-replay-v1",
        "closure": str(closure),
        "closure_manifest_sha256": json.loads((closure / "seal.json").read_text())["manifest_sha256"],
        "dependency_addendum": str(addendum),
        "workspace": str(workspace),
        "output_root": str(destination),
        "bootstrap": {"sun_vector": str(seed), "classification": "historical_compatibility_seed"},
        "publication": {"live": False, "private_root": str(destination / "assets"), "enabled_in_private_namespace": True},
        "upstream_selection": "isolated replay runs only",
        "safe_replay": "prepared_pending_execution",
    }
    atomic_text(destination / "replay.json", json.dumps(metadata, indent=2) + "\n")
    print(f"[REPLAY prepared] root={destination} workspace={workspace} mode={environment['DT_RUN_MODE']}", flush=True)


def compare(before: Path, after: Path) -> None:
    """Compare two protected-state snapshots exactly."""
    if before.read_bytes() != after.read_bytes():
        raise RuntimeError(f"protected state changed: {before} differs from {after}")
    print(f"[REPLAY protected] unchanged=true before={before} after={after}", flush=True)


def parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    result = argparse.ArgumentParser(description=__doc__)
    subparsers = result.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--closure", type=Path, required=True)
    prepare_parser.add_argument("--addendum", type=Path, required=True)
    prepare_parser.add_argument("--destination", type=Path, required=True)
    snapshot_parser = subparsers.add_parser("snapshot-protected")
    snapshot_parser.add_argument("--out", type=Path, required=True)
    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--before", type=Path, required=True)
    compare_parser.add_argument("--after", type=Path, required=True)
    return result


def main(argv: list[str] | None = None) -> int:
    """Prepare a replay or validate its non-mutation evidence."""
    args = parser().parse_args(argv)
    if args.command == "prepare":
        prepare(args.closure.resolve(), args.addendum.resolve(), args.destination.resolve())
    elif args.command == "snapshot-protected":
        execution = Path("/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution")
        snapshot_hashes(
            [
                ("historical_interface", execution / "interface"),
                ("scene_release", Path("/data/shared/assets/jwst_inspect_scene_v1_1")),
                ("scene_pointer", Path("/data/shared/assets/jwst_inspect_scene_v1.usd")),
                ("historical_notebooks", execution / "notebooks"),
                ("historical_config", execution / "config"),
                ("historical_source", execution / "src"),
                ("historical_plans", execution / "plans"),
            ],
            args.out.resolve(),
        )
    else:
        compare(args.before.resolve(), args.after.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
