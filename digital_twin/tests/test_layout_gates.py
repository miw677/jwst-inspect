"""Research-layout, frozen-drift, generated-content, and reference-hygiene gates for the Group 1 package."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import freeze_manifest  # noqa: E402

ALLOWED_TOP_LEVEL = {
    ".gitattributes", "CITATION.cff", "CONTRIBUTING.md", "README.md", "START_HERE.md", "pyproject.toml",
    "analysis", "archive", "assets", "config", "data", "docs", "environment", "interface", "notebooks", "plans", "releases", "research", "sbatch", "src", "tests", "tools",
    # owner-placed root documents tracked as they stand (owner order 2026-09-16, request 21): the physics guide's
    # PDF and the flight demo plan and as-built report with its PDF, plus the week-1 run records under runs/
    "omniverse_physics.pdf", "omniverse_physics_demo.md", "omniverse_physics_demo.pdf", "omniverse_physics_demo_brief.md", "omniverse_physics_demo_brief.pdf", "runs",
}
# Group records and deployed agent standards live beside the published source at the group root and are never tracked.
GROUP_RECORD_ENTRIES = {"records", "agent_logs", "decisions.md", "SOURCE_GENERATION.json", "AGENTS.md", "CLAUDE.md", "GEMINI.md"}
GENERATED_SUFFIXES = {".pyc", ".pyo", ".log", ".ipynb_checkpoints"}
GENERATED_DIRS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", ".ruff_cache"}
STUDIES = {"scene_reconstruction", "materials_radiometry", "lighting_epochs", "semantics_zones_anomalies", "inspector_physics", "render_fidelity_regression", "reuse_reproduction"}
WEEK_COUNT = int(os.environ.get("DT_PLAN_WEEK_COUNT", "21"))


def tracked_files() -> list[Path]:
    """Files Git tracks under the package outside the retained pre-M2 archive, so untracked scratch never fails the gate."""
    out = subprocess.run(["git", "ls-files", "-z", "--", str(ROOT)], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / item for item in out.split("\0") if item and not item.startswith("archive/pre_m2/")]


def test_top_level_layout_is_allowlisted():
    """Unknown top-level folders are how weeks and scratch creep back into the package."""
    unexpected = sorted(p.name for p in ROOT.iterdir() if p.name not in ALLOWED_TOP_LEVEL | GROUP_RECORD_ENTRIES and not p.name.startswith("."))
    assert unexpected == [], f"unexpected top-level entries: {unexpected}"


def test_no_generated_content_is_tracked():
    """Caches, bytecode, and logs never enter Git."""
    bad = [p for p in tracked_files() if p.suffix in GENERATED_SUFFIXES or GENERATED_DIRS & set(p.parts)]
    assert bad == [], f"generated content tracked: {bad[:10]}"


def test_frozen_m2_paths_match_manifest():
    """Weeks 1 to 6 source stays byte-identical to the freeze manifest."""
    manifest = ROOT / "research/freeze_m2.csv"
    assert manifest.is_file(), "freeze manifest missing; run tools/freeze_manifest.py write under review"
    assert freeze_manifest.check(ROOT, manifest) == 0


def test_frozen_weekly_status_reports_match_manifest():
    """A dated faculty status report and its PDF never change after the day they are generated."""
    manifest = ROOT / "docs/reports/weekly_status/freeze.csv"
    assert manifest.is_file(), "weekly status freeze manifest missing; run tools/freeze_manifest.py write --set weekly_status"
    assert freeze_manifest.check(ROOT, manifest, freeze_manifest.WEEKLY_STATUS_GLOBS) == 0


def test_registry_names_every_week_and_study():
    """The registry is the single index behind weeks, studies, and milestones."""
    registry = yaml.safe_load((ROOT / "research/registry.yaml").read_text(encoding="utf-8"))
    assert {s["id"] for s in registry["studies"]} == STUDIES
    weeks = registry["weeks"]
    assert [w["number"] for w in weeks] == list(range(1, WEEK_COUNT + 1))
    for week in weeks:
        assert (ROOT / f"research/timeline/weeks/{week['id']}.md").is_file(), week["id"]
        assert set(week["studies"]) <= STUDIES, week["id"]
    for study in STUDIES:
        for folder in ("protocols", "experiments", "analysis", "findings"):
            assert (ROOT / "research/studies" / study / folder).is_dir(), f"{study}/{folder}"


def test_week_indexes_carry_no_payload():
    """Week files navigate; they hold no numbers presented as results and no data tables."""
    metric_pattern = re.compile(r"\b\d+(\.\d+)?\s*(%|of\s+\d+)")
    for path in sorted((ROOT / "research/timeline/weeks").glob("week_*.md")):
        text = path.read_text(encoding="utf-8")
        assert "|" not in text or "Contents" in text, f"table in {path.name}"
        assert not metric_pattern.search(text), f"result literal in {path.name}"


def test_future_package_paths_avoid_absolute_team_root():
    """Research-layout files reference records relatively or through the entrance, never through a live working tree path."""
    forbidden = re.compile(r"/data/groups/digital_twin/(notebooks|config|src|runs)/")
    offenders = []
    for path in (ROOT / "research").rglob("*.md"):
        if "timeline" in path.parts:
            continue
        if forbidden.search(path.read_text(encoding="utf-8")):
            offenders.append(path.relative_to(ROOT).as_posix())
    assert offenders == [], offenders


def test_findings_cite_sealed_records_only():
    """A finding without a records path is an unsealed claim."""
    for path in (ROOT / "research/studies").glob("*/findings/*.md"):
        text = path.read_text(encoding="utf-8")
        assert "records/" in text, f"{path} cites no retained record"


OBSERVATORY_EXPERIMENTS = ("native_observatory_v1", "observatory_startup_fit_v1", "observatory_recorder_lifecycle_v1", "observatory_acceptance_performance_v1", "observatory_sun_earth_layers_v1", "veritas_local_encounter_v1", "veritas_connected_mission_v1", "roman_stationkeeping_v1", "veritas_surface_detail_v1")


def test_shipped_observatory_documents_name_no_private_folder():
    """What the observatory publication ships and what every member reads first names records, the published package or a placeholder, never one account's home or scratch folder."""
    sys.path.insert(0, str(ROOT / "src"))
    from observatory.publication import DOC_SETS, local_accounts, private_matches

    scopes = (*DOC_SETS, "README.md", "START_HERE.md", *[f"research/studies/reuse_reproduction/experiments/{name}.yaml" for name in OBSERVATORY_EXPERIMENTS])
    accounts = set(local_accounts())
    offenders = {}
    for path in tracked_files():
        relative = path.relative_to(ROOT).as_posix()
        if not any(relative == scope or relative.startswith(scope + "/") for scope in scopes):
            continue
        hits = private_matches(path.read_bytes(), accounts, 3)
        if hits:
            offenders[relative] = hits
    assert offenders == {}, offenders


def test_archive_pre_m2_is_not_imported():
    """Superseded source is history, not a dependency."""
    hits = []
    for path in list((ROOT / "src").rglob("*.py")) + list((ROOT / "notebooks").glob("*.py")) + list((ROOT / "tools").glob("*.py")):
        if re.search(r"archive\.pre_m2|archive/pre_m2", path.read_text(encoding="utf-8")):
            hits.append(path.relative_to(ROOT).as_posix())
    assert hits == [], hits


@pytest.mark.parametrize("name", ["records/", "/data/scratch2/", "/data/scratch/"])
def test_contributing_names_execution_boundaries(name):
    """The contributing guide states where outputs and records go."""
    assert name in (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
