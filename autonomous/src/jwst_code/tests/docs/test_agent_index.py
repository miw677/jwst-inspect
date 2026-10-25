"""The agent index must only point at files that exist.

`AGENTS.md` and `CLAUDE.md` at the repository root and `code_explain/WHERE_TO_LOOK_AI_read.md` are read by
coding agents. This test extracts every repository path they mention and fails when one does not exist, so a
rename or removal must update the index in the same change. Ignored on purpose: absolute workstation paths,
URLs, placeholders in angle brackets, GitLab branch names, evidence-folder names, the files and folders that
flights or training produce, and anything under a heading that contains "Pending" (work on branches).
Paths are resolved through git's index so a sparse checkout (for example one that holds only `autonomous/`) still
sees the other teams' folders; without git, the tree is walked.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[2]          # autonomous/src/jwst_code
REPO_ROOT = PACKAGE_ROOT.parents[2]                          # repository root
INDEX_FILES = {
    "AGENTS.md": REPO_ROOT / "AGENTS.md",
    "CLAUDE.md": REPO_ROOT / "CLAUDE.md",
    "code_explain/WHERE_TO_LOOK_AI_read.md": PACKAGE_ROOT / "code_explain" / "WHERE_TO_LOOK_AI_read.md",
}
# First path segments that mark a repository path; a token with a slash and another first segment is a branch
# name, an evidence folder or an output layout and is not checked.
KNOWN_FIRST_SEGMENTS = {
    "autonomous", "interface", "launchers", "gpu", "sbatch", "tests", "code_explain", "docs", "digital_twin",
    "benchmark", "data", "bin", "assets", "src", "r2p_harness", "group1", "group2", "isaac", "dashboard",
    "group1_scene", "dashboard_static", "dashboard_policy", "isaac_policy", "environment", "evaluation",
    "controllers", "behavior_cloning", "ppo", "scenes", "G2_benchmark",
}
# Files that flights, training or campaigns produce; they are described, not shipped.
PRODUCED_FILES = {
    "status.json", "gate.json", "episodes.csv", "telemetry.csv", "telemetry.jsonl", "manifest.json",
    "inspection_tasks.json", "surface_samples.json",
    "policy.pt", "training_env.json", "training_manifest.json", "agent.yaml", "plan.json", "lane_chain.txt",
    "truth_state.csv", "observations.csv", "commands.csv", "events.csv", "contract.json", "comparison.json",
    "synthetic_schema_v2.json", "replicator.py", "class_labels.py", "observation_contract_v1.json",
    "inspector_spec.yaml", "lane_v2.sbatch", "requirements.txt", "identity.json", "arm_receipt.json", "propellant_ledger.csv", "drift.json",
    # Capture archives, deliveries, trajectory datasets and qualification sessions (described in the guides, produced by runs).
    "frame.json", "frames.jsonl", "frames.csv", "labels.csv", "pairs.csv", "calibration.json", "episode.json", "capture.json",
    "camera.json", "index.csv", "REPRODUCE.json", "qualify_measure.json",
    # Output-layout folders under a member's result root.
    "bc/learning", "bc/model", "gpu/profiles", "lane_logs", "runs", "latest.json", "summary.md", "tests.log",
}
EXTENSIONS = (".py", ".md", ".json", ".sbatch", ".sh", ".usda", ".usd", ".js", ".html", ".css", ".csv", ".toml",
              ".txt", ".yaml")
SKIP_DIRS = {".git", "output", "node_modules", "__pycache__", ".pytest_cache"}


def _tracked_files() -> tuple[set[str], set[str]] | None:
    """Return every tracked or new path and basename from git, which lists files a sparse checkout omits."""
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "--full-name", "--cached", "--others", "--exclude-standard"],
                             capture_output=True, text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    files = {line for line in out.splitlines() if line}
    if not files:
        return None
    dirs = {parent.as_posix() for f in files for parent in Path(f).parents if parent.as_posix() != "."}
    return files | dirs, {Path(f).name for f in files}


def _repository_files() -> tuple[set[str], set[str]]:
    """Return every repository-relative path and basename: from git when available, else by walking the tree."""
    tracked = _tracked_files()
    if tracked is not None:
        return tracked
    paths, names = set(), set()
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        rel = Path(root).relative_to(REPO_ROOT)
        for f in files:
            p = (rel / f).as_posix()
            paths.add(p)
            names.add(f)
        for d in dirs:
            paths.add((rel / d).as_posix())
    return paths, names


REPO_PATHS, REPO_NAMES = _repository_files()


def _sections_to_check(text: str) -> str:
    """Drop sections whose heading mentions pending work; those name files that live on branches."""
    kept, skip = [], False
    for line in text.splitlines():
        if line.startswith("#"):
            skip = "pending" in line.lower()
        if not skip:
            kept.append(line)
    return "\n".join(kept)


def _candidates(text: str) -> set[str]:
    """Return backticked tokens that look like repository paths."""
    found = set()
    for match in re.finditer(r"`([^`\n]+)`", text):
        token = match.group(1).strip()
        if token.startswith(("/", "http", "$", "--", "<", "@")) or any(ch in token for ch in " <>*?=\"'(),"):
            continue
        if "{" in token:
            brace = re.match(r"([\w./-]*)\{([\w,.-]+)\}([\w./-]*)$", token)
            if brace is None:
                continue
            head, group, tail = brace.groups()
            for item in group.split(","):
                found.add(f"{head}{item}{tail}")
            continue
        if "/" in token:
            if token.split("/", 1)[0] in KNOWN_FIRST_SEGMENTS:
                found.add(token.rstrip("/"))
        elif token.endswith(EXTENSIONS):
            found.add(token)
    return found


def _exists(token: str) -> bool:
    if token in PRODUCED_FILES or Path(token).name in PRODUCED_FILES:
        return True
    if "/" in token:
        return token in REPO_PATHS or any(p.endswith("/" + token) for p in REPO_PATHS)
    # A bare file or directory name resolves by basename anywhere in the tree.
    return token in REPO_NAMES or token in REPO_PATHS or any(p.endswith("/" + token) for p in REPO_PATHS)


@pytest.mark.parametrize("name", ["AGENTS.md", "code_explain/WHERE_TO_LOOK_AI_read.md"])
def test_every_path_in_the_index_exists(name):
    path = INDEX_FILES[name]
    assert path.is_file(), f"{name} is missing at {path}"
    tokens = _candidates(_sections_to_check(path.read_text(encoding="utf-8")))
    assert len(tokens) > 20, f"{name} names too few repository paths; the extractor or the file changed shape"
    missing = sorted(token for token in tokens if not _exists(token))
    assert not missing, f"{name} points at paths that do not exist (update the index in this change): {missing}"


def test_claude_entry_point_imports_the_shared_guide():
    text = INDEX_FILES["CLAUDE.md"].read_text(encoding="utf-8")
    assert "@AGENTS.md" in text, "CLAUDE.md must import AGENTS.md so every tool reads one guide"


def test_root_guide_points_at_the_detailed_index_and_this_test():
    text = INDEX_FILES["AGENTS.md"].read_text(encoding="utf-8")
    assert "code_explain/WHERE_TO_LOOK_AI_read.md" in text
    assert "tests/docs/test_agent_index.py" in text, "AGENTS.md must name the test that keeps the index true"
