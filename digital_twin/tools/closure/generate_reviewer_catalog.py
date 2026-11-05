#!/usr/bin/env python3
"""Generate reviewer catalog and week navigation from the locked plan headings."""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path

import yaml


PLAN_WEEK = re.compile(r"^### Week (\d+): (.+)$")
STUDIES = (
    "scene_reconstruction",
    "materials_radiometry",
    "lighting_epochs",
    "semantics_zones_anomalies",
    "inspector_physics",
    "render_fidelity_regression",
    "reuse_reproduction",
)
# Week-to-study map follows the Phase Plan table in the source plan, not measured scores.
WEEK_STUDIES = {
    1: ("reuse_reproduction", "semantics_zones_anomalies"),
    2: ("scene_reconstruction", "reuse_reproduction"),
    3: ("scene_reconstruction", "lighting_epochs", "materials_radiometry"),
    4: ("semantics_zones_anomalies", "materials_radiometry", "render_fidelity_regression"),
    5: ("scene_reconstruction", "lighting_epochs", "render_fidelity_regression"),
    6: ("reuse_reproduction", "render_fidelity_regression"),
    7: ("scene_reconstruction", "lighting_epochs", "render_fidelity_regression"),
    8: ("scene_reconstruction", "lighting_epochs", "render_fidelity_regression"),
    9: ("inspector_physics", "materials_radiometry", "semantics_zones_anomalies"),
    10: ("semantics_zones_anomalies", "scene_reconstruction", "lighting_epochs"),
    11: ("scene_reconstruction", "lighting_epochs", "reuse_reproduction"),
    12: ("reuse_reproduction", "materials_radiometry", "scene_reconstruction"),
    13: ("materials_radiometry", "reuse_reproduction"),
    14: ("scene_reconstruction", "inspector_physics", "reuse_reproduction"),
    15: ("semantics_zones_anomalies", "reuse_reproduction"),
    16: ("reuse_reproduction", "scene_reconstruction"),
    17: ("render_fidelity_regression", "reuse_reproduction"),
    18: ("reuse_reproduction",),
    19: ("render_fidelity_regression", "reuse_reproduction"),
    20: ("render_fidelity_regression", "reuse_reproduction"),
    21: ("reuse_reproduction",),
}


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


def parse_weeks(plan_text: str) -> list[dict[str, object]]:
    """Extract week numbers and titles from plan headings."""
    weeks = []
    for line in plan_text.splitlines():
        match = PLAN_WEEK.match(line)
        if not match:
            continue
        number = int(match.group(1))
        title = match.group(2).strip()
        closed = 1 <= number <= 6
        weeks.append(
            {
                "id": f"week_{number:02d}",
                "number": number,
                "title": title,
                "status": "closed_historical" if closed else "planned",
                "milestone": "m2" if closed else ("m3" if number <= 11 else "later"),
                "studies": list(WEEK_STUDIES.get(number, ())),
            }
        )
    if len(weeks) != 21:
        raise RuntimeError(f"expected 21 week headings, found {len(weeks)}")
    return weeks


def atomic_write(path: Path, text: str) -> None:
    """Write text atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def week_markdown(week: dict[str, object], *, historical_root: str) -> str:
    """Build one navigation-only week index."""
    number = int(week["number"])
    title = str(week["title"])
    status = str(week["status"])
    studies = ", ".join(f"`{item}`" for item in week["studies"]) or "none recorded"
    lines = [
        f"# Week {number:02d} {title}",
        "",
        "This file is generated navigation. It does not own payloads, scores, or run bytes.",
        "",
        "## Contents",
        "",
        "- [1. Status](#1-status)",
        "- [2. Studies](#2-studies)",
        "- [3. Where To Look](#3-where-to-look)",
        "",
        "## 1. Status",
        "",
    ]
    if status == "closed_historical":
        lines.extend(
            [
                f"- **Record:** Closed under the M2 exact-byte closure at `{historical_root}/records/milestones/m2_weeks_01_06/closure_001`.",
                f"- **Source:** Tracked frozen source `archive/m2_weeks_01_06/notebooks/week_{number:02d}.py` and config `archive/m2_weeks_01_06/config/week_{number:02d}.yaml`.",
                f"- **Execution record:** Executed notebooks, runs, and the historical interface live under `{historical_root}/records/milestones/m2_weeks_01_06/execution/`.",
                "- **Scores:** Read the post-remediation audit and the sealed manifests. This index does not restate measured values.",
                "",
            ]
        )
    elif number == 7:
        lines.extend(
            [
                "- **Record:** Planned future work. The existing Week 7 notebook and config are an abandoned scaffold archived in place.",
                "- **Do not rebuild** from that scaffold. A later study-owned attempt replaces it.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "- **Record:** Planned. No accepted experiment owns this week yet.",
                "- **Navigation only:** Create study-owned attempts rather than writing a new payload into this week folder.",
                "",
            ]
        )
    lines.extend(
        [
            "## 2. Studies",
            "",
            f"- **Mapped studies:** {studies}",
            "- **Mapping source:** Phase themes in the locked plan heading file, not a new measurement.",
            "",
            "## 3. Where To Look",
            "",
            "- **Plan heading:** `archive/m2_weeks_01_06/plans/digital_twin_plan_original_main.md`",
            f"- **Catalog:** `{historical_root}/records/catalog/index.yaml`",
            "- **Decisions:** one scope log at `decisions.md`.",
            "",
        ]
    )
    return "\n".join(lines)


def study_readme(study_id: str) -> str:
    """Build a study README that states purpose without inventing results."""
    titles = {
        "scene_reconstruction": "Scene Reconstruction",
        "materials_radiometry": "Materials And Radiometry",
        "lighting_epochs": "Lighting And Epochs",
        "semantics_zones_anomalies": "Semantics, Zones, And Anomalies",
        "inspector_physics": "Inspector Physics",
        "render_fidelity_regression": "Render Fidelity Regression",
        "reuse_reproduction": "Reuse And Reproduction",
    }
    title = titles[study_id]
    return (
        f"# {title}\n"
        "\n"
        "This study owns future experiments for one scientific question. Weeks are navigation, not payload owners.\n"
        "\n"
        "## Contents\n"
        "\n"
        "- [1. Question](#1-question)\n"
        "- [2. Protocols](#2-protocols)\n"
        "- [3. Experiments](#3-experiments)\n"
        "- [4. Findings](#4-findings)\n"
        "\n"
        "## 1. Question\n"
        "\n"
        "State the next accepted question in a protocol before opening an attempt. Do not treat a calendar week as the question.\n"
        "\n"
        "## 2. Protocols\n"
        "\n"
        "Author protocols under `protocols/` as they are ratified. An empty protocol directory means no new protocol is accepted yet.\n"
        "\n"
        "## 3. Experiments\n"
        "\n"
        "Private attempts live under scratch. Accepted evidence is published into records, never into this README.\n"
        "\n"
        "## 4. Findings\n"
        "\n"
        "Findings cite stored artifacts. This file carries no measured values and no placeholder results.\n"
    )


def write_team_catalog(weeks: list[dict[str, object]], team_root: Path, plan: Path) -> None:
    """Write reviewer catalog files into the historical team root."""
    catalog = team_root / "records/catalog"
    archive = team_root / "archive"
    index = {
        "schema": "digital-twin-reviewer-catalog-v1",
        "generated_from": {
            "plan": str(plan),
            "closure": str(team_root / "records/milestones/m2_weeks_01_06/closure_001"),
            "seal": str(team_root / "records/milestones/m2_weeks_01_06/closure_001/seal.json"),
            "audit": str(team_root / "archive/m2_weeks_01_06/docs/group_1_status_report_2026-09-05_post_remediation.md"),
        },
        "source_entrance": {
            "path": str(team_root),
            "status": "published_generation_materialized_at_group_root",
        },
        "records": [
            {
                "id": "m2_weeks_01_06_closure_001",
                "kind": "milestone_closure",
                "path": "records/milestones/m2_weeks_01_06/closure_001",
                "scientific_completion": "see_seal",
                "preservation": "see_seal",
                "safe_replay": "see_seal",
                "portable_reproduction": "see_seal",
            }
        ],
        "archived_in_place": [
            {
                "id": "abandoned_week_07_scaffold",
                "classification": "abandoned_scaffold",
                "movement": "archived-in-place",
                "paths": ["archive/m2_weeks_01_06/notebooks/week_07.py", "archive/m2_weeks_01_06/config/week_07.yaml"],
                "reason": "Week 7 scaffold is not a valid future baseline; later work is study-owned.",
            }
        ],
        "weeks": weeks,
        "studies": [{"id": study_id} for study_id in STUDIES],
    }
    atomic_write(catalog / "index.yaml", yaml.safe_dump(index, sort_keys=False))
    atomic_write(catalog / "weeks.yaml", yaml.safe_dump({"schema": "digital-twin-week-index-v1", "weeks": weeks}, sort_keys=False))
    atomic_write(
        catalog / "README.md",
        "# Reviewer Catalog\n"
        "\n"
        "Generated indexes for retained records, week navigation, and in-place archive marks.\n"
        "\n"
        "## Contents\n"
        "\n"
        "- [1. How To Use](#1-how-to-use)\n"
        "- [2. Files](#2-files)\n"
        "\n"
        "## 1. How To Use\n"
        "\n"
        "Start at `START_HERE.md`. Use this catalog to find a record. Do not treat a week file as an evidence owner.\n"
        "\n"
        "## 2. Files\n"
        "\n"
        "- **`index.yaml`** machine-readable catalog.\n"
        "- **`weeks.yaml`** week titles copied from locked plan headings.\n"
        "- **`timeline/week_NN.md`** navigation pages.\n"
        "- **`milestones/m2.md`** M2 navigation.\n",
    )
    atomic_write(
        catalog / "milestones/m2.md",
        "# Milestone M2 First Handoffs\n"
        "\n"
        "M2 is closed as a sealed research record. This page is navigation.\n"
        "\n"
        "## Contents\n"
        "\n"
        "- [1. Record](#1-record)\n"
        "- [2. States](#2-states)\n"
        "\n"
        "## 1. Record\n"
        "\n"
        "- **Closure:** `records/milestones/m2_weeks_01_06/closure_001`\n"
        "- **Audit:** `docs/group_1_status_report_2026-09-05_post_remediation.md`\n"
        "- **Authority chain:** `records/milestones/m2_weeks_01_06/closure_001/manifests/input/chain.json`\n"
        "\n"
        "## 2. States\n"
        "\n"
        "Read `seal.json` for scientific completion, preservation, safe replay, and portable reproduction. This page does not restate those fields.\n",
    )
    for week in weeks:
        atomic_write(catalog / f"timeline/{week['id']}.md", week_markdown(week, historical_root=str(team_root)))
    catalog_csv = archive / "catalog.csv"
    if not catalog_csv.exists():
        raise RuntimeError(f"archive registry missing; run build_archive_catalog.py first: {catalog_csv}")
    print(f"[CATALOG team] weeks={len(weeks)} catalog={catalog} archive_csv={catalog_csv}", flush=True)


def write_research_draft(weeks: list[dict[str, object]], destination: Path, plan: Path) -> None:
    """Write a personal research-layout draft that does not claim published source."""
    registry = {
        "schema": "digital-twin-research-registry-v1",
        "status": "personal_draft_pending_gitemu_publication",
        "generated_from": str(plan),
        "historical_root": "/data/groups/digital_twin",
        "m2_closure": "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/closure_001",
        "studies": [{"id": study_id, "status": "open"} for study_id in STUDIES],
        "weeks": weeks,
        "milestones": [
            {"id": "m2", "title": "First Handoffs", "status": "closed_historical", "closure": "records/milestones/m2_weeks_01_06/closure_001"},
            {"id": "m3", "title": "Fidelity Releases", "status": "planned"},
        ],
    }
    atomic_write(destination / "research/registry.yaml", yaml.safe_dump(registry, sort_keys=False))
    atomic_write(
        destination / "README.md",
        "# Digital Twin Research Layout Draft\n"
        "\n"
        "Personal draft of the durable research layout. It is not the published Group 1 source entrance.\n"
        "\n"
        "## Contents\n"
        "\n"
        "- [1. Status](#1-status)\n"
        "- [2. Historical Record](#2-historical-record)\n"
        "- [3. Studies](#3-studies)\n"
        "\n"
        "## 1. Status\n"
        "\n"
        "The published Group 1 source is materialized at `/data/groups/digital_twin`. Author in a personal clone and submit through GitTemu.\n"
        "\n"
        "## 2. Historical Record\n"
        "\n"
        "Weeks 1 through 6 remain in the historical team root and in the sealed M2 closure. This draft does not copy those bytes.\n"
        "\n"
        "## 3. Studies\n"
        "\n"
        "Each study directory holds protocols, experiment notes, analysis, and findings. None of those files invent results.\n",
    )
    questions = (
        ("rq_scene_identity", "Can the published JWST scene be rebuilt from raw sources under a frozen contract?"),
        ("rq_appearance", "Do materials and lighting reproduce the glare and saturation regime the inspection task needs?"),
        ("rq_reuse", "Can another team load the published interface without waiting on unpublished Group 1 work?"),
    )
    for question_id, text in questions:
        atomic_write(
            destination / f"research/questions/{question_id}.md",
            f"# {question_id}\n"
            "\n"
            f"{text}\n"
            "\n"
            "Accepted evidence lives in records. This question file does not store scores.\n",
        )
    for study_id in STUDIES:
        root = destination / "research/studies" / study_id
        atomic_write(root / "README.md", study_readme(study_id))
        for folder in ("protocols", "experiments", "analysis", "findings"):
            atomic_write(root / folder / ".gitkeep", "")
    for week in weeks:
        atomic_write(
            destination / f"research/timeline/weeks/{week['id']}.md",
            week_markdown(week, historical_root="/data/groups/digital_twin"),
        )
    atomic_write(
        destination / "research/timeline/milestones/m2.md",
        "# M2 First Handoffs\n"
        "\n"
        "Closed historical milestone. Follow the sealed closure and the post-remediation audit. This page stores no scores.\n",
    )
    print(f"[CATALOG research-draft] destination={destination}", flush=True)


def parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--plan", type=Path, default=Path(knob("DT_PLAN_HEADINGS", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/plans/digital_twin_plan_original_main.md")))
    result.add_argument("--team-root", type=Path, default=Path(knob("DT_TEAM_ROOT", "/data/groups/digital_twin")))
    result.add_argument("--research-draft", type=Path, default=Path(knob("DT_RESEARCH_DRAFT", str(Path.home() / "digital-twin-research"))))
    return result


def main(argv: list[str] | None = None) -> int:
    """Generate catalog and research-draft navigation."""
    args = parser().parse_args(argv)
    plan_text = args.plan.read_text(encoding="utf-8")
    weeks = parse_weeks(plan_text)
    write_team_catalog(weeks, args.team_root, args.plan)
    write_research_draft(weeks, args.research_draft, args.plan)
    print(f"[CATALOG done] week_count={len(weeks)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
