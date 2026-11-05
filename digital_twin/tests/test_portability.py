"""Tracked defaults name shared, published or sealed paths, never one account's home or scratch folder, except where an exemption says why."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCOPES = ("analysis", "config", "environment", "interface", "notebooks", "sbatch", "src", "tools")
PRIVATE = re.compile(r"/home/[a-z][\w.-]*/\S*|/data/scratch2?/[a-z][\w.-]*/\S*|[\"'(]~/\S*")
EXEMPTIONS_FILE = "config/portability_exemptions.yaml"
EXEMPTIONS = yaml.safe_load((ROOT / EXEMPTIONS_FILE).read_text(encoding="utf-8"))["exemptions"]


def tracked_hits() -> list[tuple[str, int, str]]:
    """Every private-path occurrence in the tracked files of the scanned scopes, as (path, line, text)."""
    files = subprocess.run(["git", "ls-files", "-z", *SCOPES], cwd=ROOT, check=True, capture_output=True).stdout.decode().split("\0")
    hits = []
    for name in filter(None, files):
        if name == EXEMPTIONS_FILE:
            continue
        path = ROOT / name
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            hits.extend((name, number, match.group(0)) for match in PRIVATE.finditer(line))
    return hits


def exempted(hit: tuple[str, int, str], line: str) -> bool:
    return any(entry["path"] == hit[0] and entry["contains"] in line for entry in EXEMPTIONS)


def test_every_private_path_in_a_tracked_default_carries_an_exemption():
    unexempted = []
    for name, number, text in tracked_hits():
        line = (ROOT / name).read_text(encoding="utf-8").splitlines()[number - 1]
        if not exempted((name, number, text), line):
            unexempted.append(f"{name}:{number}: {text}")
    assert unexempted == []


def test_every_exemption_still_matches_and_gives_a_reason():
    stale = [entry["path"] for entry in EXEMPTIONS if entry["contains"] not in (ROOT / entry["path"]).read_text(encoding="utf-8")]
    assert stale == []
    assert all(entry.get("reason") for entry in EXEMPTIONS)
