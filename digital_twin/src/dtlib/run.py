"""Run identity, atomic writes, the artifact manifest, and lookup of completed upstream runs."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import random
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_SEED = 50
# A stage id is an experiment id from the research registry, or a historical week id such as week_06.
RUN_DIR_PATTERN = re.compile(r"^(?P<stamp>\d{8}T\d{6}Z)_(?P<stage>[a-z][a-z0-9_]*?)(?:_(?P<mode>full|test))?$")
STAGE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
SUMMARY_RELATIVE = Path("reports/run_summary.json")


def utc_stamp() -> str:
    """Return the compact UTC stamp used in run identifiers."""
    return dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: Path, *, chunk_bytes: int = 1 << 20) -> str:
    """Return the sha256 of a file, read in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def file_age_s(path: Path | str) -> float:
    """Seconds since a file was last written, the cache age every cache-hit line reports."""
    return max(0.0, time.time() - Path(path).stat().st_mtime)


def sha256_text(text: str) -> str:
    """Return the sha256 of a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tree_digest(paths: list[Path]) -> str:
    """Return one sha256 over a list of files, by sorted relative name and content, as a code identity for a tree that is not a git checkout."""
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: str(p)):
        digest.update(path.name.encode("utf-8"))
        digest.update(sha256_file(path).encode("utf-8"))
    return digest.hexdigest()


def seed_everything(seed: int = PROJECT_SEED) -> dict[str, str]:
    """Seed the libraries this project draws randomness from, and report what was seeded and what was not."""
    random.seed(seed)
    np.random.seed(seed)
    seeded: dict[str, str] = {"random": str(seed), "numpy": str(seed)}
    try:
        import cupy  # noqa: PLC0415
    except ImportError:
        seeded["cupy"] = "unseeded_not_installed"
        return seeded
    # A device RNG can only be seeded where a device is reachable, and outside an allocation none is.
    try:
        cupy.random.seed(seed)
    except Exception as exc:  # noqa: BLE001 - cupy raises driver-specific errors when no device is granted
        seeded["cupy"] = f"unseeded_{type(exc).__name__}"
    else:
        seeded["cupy"] = str(seed)
    return seeded


def git_identity(repo_root: Path) -> dict[str, str]:
    """Return the commit and worktree state of the tree that owns this code."""
    def run(*args: str) -> str:
        try:
            done = subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return done.stdout.strip() if done.returncode == 0 else ""

    commit = run("rev-parse", "HEAD")
    if not commit:
        return {"commit": "not_a_git_worktree", "state": "unknown"}
    # scoped to the package, as the attempt allocator and the submit scripts scope it, so another group's files cannot mark this tree dirty
    return {"commit": commit, "state": "dirty" if run("status", "--porcelain", "--", ".") else "clean"}


@dataclass
class Artifact:
    """One file this run produced or consumed, with the identity a reader needs to verify it."""

    path: Path
    role: str
    origin: str
    bytes: int
    sha256: str

    def row(self, root: Path) -> dict[str, Any]:
        try:
            relative = self.path.relative_to(root)
        except ValueError:
            relative = self.path
        return {"path": str(relative), "role": self.role, "origin": self.origin, "bytes": self.bytes, "sha256": self.sha256}


@dataclass(frozen=True)
class CompletedRun:
    """A run directory whose summary exists, with what a consumer needs to choose it."""

    root: Path
    stage: str
    stamp: str
    run_mode: str
    green: bool
    age_s: float


@dataclass
class Run:
    """One execution of one stage: its directory tree, its identity, and its artifact manifest."""

    stage: str
    root: Path
    run_id: str
    config_hash: str
    run_mode: str = "full"
    plan_sha256: str = ""
    artifacts: list[Artifact] = field(default_factory=list)
    _dirs: dict[str, Path] = field(default_factory=dict, repr=False)

    @classmethod
    def open(
        cls,
        stage: str,
        runs_root: Path,
        config_hash: str,
        *,
        run_mode: str = "full",
        run_id: str | None = None,
        subdirs: tuple[str, ...] = (),
        resolved_config_yaml: str = "",
    ) -> Run:
        """Create or re-enter this run's directory tree under the shared runs root and return its handle."""
        if not STAGE_ID_PATTERN.match(stage) or stage.endswith(("_full", "_test")):
            raise ValueError(f"stage id {stage!r} must be lowercase [a-z0-9_], start with a letter, and not end with _full or _test")
        resolved = run_id if run_id is not None else f"{utc_stamp()}_{stage}_{run_mode}"
        root = runs_root / resolved
        run = cls(stage=stage, root=root, run_id=resolved, config_hash=config_hash, run_mode=run_mode)
        base = ("figures", "reports", "logs", "tables")
        for name in (*base, *subdirs):
            path = root / name
            path.mkdir(parents=True, exist_ok=True)
            run._dirs[name] = path
        if resolved_config_yaml:
            run.write_text(root / "reports" / "resolved_config.yaml", resolved_config_yaml, role="config")
        return run

    @staticmethod
    def completed(runs_root: Path, stage: str, *, modes: tuple[str, ...] = ("full",)) -> list[CompletedRun]:
        """List this stage's runs that reached their summary, newest first, filtered by run mode."""
        found: list[CompletedRun] = []
        if not runs_root.is_dir():
            return found
        now = time.time()
        for entry in runs_root.iterdir():
            match = RUN_DIR_PATTERN.match(entry.name)
            if match is None or match.group("stage") != stage or not entry.is_dir():
                continue
            summary_path = entry / SUMMARY_RELATIVE
            if not summary_path.is_file():
                continue
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            mode = match.group("mode") or str(summary.get("run_mode", "full"))
            if mode not in modes:
                continue
            found.append(
                CompletedRun(
                    root=entry,
                    stage=stage,
                    stamp=match.group("stamp"),
                    run_mode=mode,
                    green=bool(summary.get("acceptance_green", False)),
                    age_s=max(0.0, now - summary_path.stat().st_mtime),
                )
            )
        return sorted(found, key=lambda r: r.stamp, reverse=True)

    @staticmethod
    def latest(runs_root: Path, stage: str, relative: str, *, modes: tuple[str, ...] = ("full",), require_green: bool = False) -> Path:
        """Return the newest completed run's copy of an artifact, or raise naming exactly what was searched."""
        runs = Run.completed(runs_root, stage, modes=modes)
        for candidate in runs:
            if require_green and not candidate.green:
                continue
            artifact = candidate.root / relative
            if artifact.exists() and (artifact.is_dir() or artifact.stat().st_size > 0):
                print(f"[LATEST] stage={stage} artifact={relative} run={candidate.root.name} age_h={candidate.age_s / 3600:.2f} green={candidate.green} scanned={len(runs)}", flush=True)
                return artifact
        raise FileNotFoundError(
            f"no completed {stage} run under {runs_root} carries {relative}: scanned={len(runs)} modes={','.join(modes)} require_green={require_green}; run {stage} first"
        )

    def dir(self, name: str) -> Path:
        """Return one of this run's output directories, creating it on first use."""
        if name not in self._dirs:
            path = self.root / name
            path.mkdir(parents=True, exist_ok=True)
            self._dirs[name] = path
        return self._dirs[name]

    def write_text(self, path: Path, text: str, *, role: str = "report", origin: str = "generated", register: bool = True) -> Path:
        """Write text atomically and register the result."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
        if register:
            self.register(path, role=role, origin=origin)
        return path

    def write_json(self, path: Path, payload: Any, *, role: str = "report", origin: str = "generated") -> Path:
        """Write JSON atomically with the run identity attached."""
        if isinstance(payload, dict):
            payload = {"run_id": self.run_id, "stage": self.stage, "config_hash": self.config_hash, **payload}
        return self.write_text(path, json.dumps(payload, indent=2, sort_keys=False, default=str) + "\n", role=role, origin=origin)

    def register(self, path: Path, *, role: str, origin: str = "generated") -> Artifact:
        """Validate a written file and add it to the manifest."""
        if not path.exists():
            raise FileNotFoundError(f"artifact {path} was registered but does not exist")
        size = path.stat().st_size
        if size == 0:
            raise OSError(f"artifact {path} exists but is empty")
        artifact = Artifact(path=path, role=role, origin=origin, bytes=size, sha256=sha256_file(path))
        self.artifacts.append(artifact)
        return artifact

    def manifest_rows(self) -> list[dict[str, Any]]:
        """Return the artifact manifest as table rows."""
        return [a.row(self.root) for a in self.artifacts]

    def identity(self) -> dict[str, str]:
        """Return everything a reader needs to attribute this run's numbers."""
        return {
            "run_id": self.run_id,
            "stage": self.stage,
            "run_mode": self.run_mode,
            "config_hash": self.config_hash,
            "plan_sha256": self.plan_sha256,
            "root": str(self.root),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID", ""),
            "slurm_shards": os.environ.get("SLURM_SHARDS_ON_NODE", ""),
        }


def assert_plan_baseline(plan_revision_json: Path) -> dict[str, str]:
    """Verify the frozen plan revision on disk against the sha256 its change-control record ratifies."""
    record = json.loads(plan_revision_json.read_text(encoding="utf-8"))
    plan_path = Path(record["path"])
    expected = record["sha256"]
    if not plan_path.exists():
        # Compatibility adaptation: the frozen record names the pre-relocation absolute path, so a missing target resolves beside the record itself.
        relocated = plan_revision_json.parent / plan_path.name
        if relocated.exists():
            plan_path = relocated
    if not plan_path.exists():
        raise FileNotFoundError(f"plan revision {record['revision']} is recorded at {plan_path} but the file is absent")
    measured = sha256_file(plan_path)
    if measured != expected:
        raise ValueError(f"plan baseline mismatch: path={plan_path} expected={expected} measured={measured}")
    return {"revision": str(record["revision"]), "path": str(plan_path), "sha256": measured, "frozen_utc": record.get("frozen_utc", "")}
