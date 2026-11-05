#!/usr/bin/env python
"""Judge one published anomaly scene on fault truth, as a separately named check of the release gate.

Truth is supervision and evaluation only. A scene ships it in three places a consumer chooses to open: the truth
document, the masks and the labelled stage. The stage a sensor renders must carry none of it as a semantic label,
because a semantic annotator hands every such label to whatever reads the frame. Headless and CPU-only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from pxr import Usd

from dtlib import anomaly_release, anomaly_scene, gaterows

CHECK = "fault_truth"
LABEL_ATTRIBUTES = tuple(f"semantics:labels:{kind}" for kind in anomaly_release.LABEL_TYPES)
TRUTH_SCHEMA = anomaly_scene.truth_document([], [], "")["schema"]
TRUTH_KEYS = set(anomaly_scene.truth_document([], [], ""))
LABELLED_SUFFIX = "_labeled"
ROOT_PATTERN = "anomaly_scene*.usda"
# attribute namespaces a damage prim carries in the rendered stage; reported for the owner of the truth rule, never judged here
PLAIN_NAMESPACES = ("anomaly:", "damage:")


def row(name: str, expected: str, measured: str, threshold: str, passed: bool | None, detail: list[str] | None = None, *, blocked: bool = False) -> dict[str, Any]:
    """One line of this check."""
    return gaterows.row(CHECK, name, expected, measured, threshold, passed, detail, blocked=blocked)


def truth_labels(stage_path: Path) -> list[str]:
    """Every prim of a stage that carries a truth label a semantic annotator would read, as path and attribute."""
    stage = Usd.Stage.Open(str(stage_path))
    if not stage:
        raise FileNotFoundError(f"cannot open {stage_path}")
    return [f"{prim.GetPath()} {name}" for prim in stage.TraverseAll() for name in LABEL_ATTRIBUTES if prim.HasAttribute(name)]


def plain_attributes(stage_path: Path) -> list[str]:
    """Attributes in the damage namespaces that the rendered stage carries, which no annotator reads."""
    stage = Usd.Stage.Open(str(stage_path))
    return sorted({f"{prim.GetPath()} {attribute.GetName()}" for prim in stage.TraverseAll() for attribute in prim.GetAttributes() if attribute.GetName().startswith(PLAIN_NAMESPACES)})


def document_problems(document: dict[str, Any]) -> list[str]:
    """What is wrong with a truth document: its schema, where it keeps truth, and whether it states the access rule."""
    problems = []
    if document.get("schema") != TRUTH_SCHEMA:
        problems.append(f"schema is {document.get('schema')!r}, not {TRUTH_SCHEMA!r}")
    outside = sorted(set(document) - TRUTH_KEYS)
    if outside:
        problems.append(f"fields outside the truth document's own: {', '.join(outside)}")
    holder, field = anomaly_scene.TRUTH_FIELD
    held = document.get(holder)
    if not isinstance(held, dict) or set(held) != {field} or not isinstance(held.get(field), list):
        problems.append(f"truth is not carried as a list under {holder}.{field} alone")
    if not str(document.get("access") or "").strip():
        problems.append("no access rule is stated")
    return problems


def scene_roots(scene_dir: Path) -> tuple[list[Path], list[Path]]:
    """The stages of a scene a sensor renders, and their labelled counterparts."""
    roots = sorted(scene_dir.glob(ROOT_PATTERN))
    labelled = [path for path in roots if path.stem.endswith(LABELLED_SUFFIX)]
    return [path for path in roots if path not in labelled], labelled


def check_scene(scene_dir: Path, *, rendered: list[Path] | None = None, truth_document: Path | None = None) -> dict[str, Any]:
    """Judge one scene; `rendered` and `truth_document` replace the scene's own, for a fixture derived from it."""
    own_rendered, labelled = scene_roots(scene_dir)
    rendered = own_rendered if rendered is None else rendered
    truth_path = truth_document or scene_dir / "truth" / f"{anomaly_scene.TRUTH_FIELD[0]}.json"
    rows = []
    document: dict[str, Any] = {}
    if truth_path.is_file():
        document = json.loads(truth_path.read_text(encoding="utf-8"))
        problems = document_problems(document)
        rows.append(row("document", f"schema {TRUTH_SCHEMA}, truth only under {'.'.join(anomaly_scene.TRUTH_FIELD)}, access rule stated", f"{len(problems)} problems", "0 problems", not problems, problems))
    else:
        rows.append(row("document", "a truth document", "absent", "present", False, [f"no truth document at {truth_path}"]))
    if not rendered:
        rows.append(row("rendered_stage", "at least one rendered stage", "0 stages", "1 stage", False, [f"no {ROOT_PATTERN} in {scene_dir}"]))
    for stage_path in rendered:
        leaked = truth_labels(stage_path)
        rows.append(row(f"rendered_stage[{stage_path.name}]", "no prim carries " + ", ".join(LABEL_ATTRIBUTES), f"{len(leaked)} truth labels", "0 truth labels", not leaked, leaked))
        plain = plain_attributes(stage_path)
        rows.append(row(f"plain_attributes[{stage_path.name}]", "reported, not judged", f"{len(plain)} attributes in {', '.join(PLAIN_NAMESPACES)}", "none", None, plain))
    usable = not document_problems(document) if document else False
    for stage_path in labelled:
        if not usable:
            rows.append(row(f"labelled_stage[{stage_path.name}]", "labels checked against the truth document", "truth document unusable", "usable", False, blocked=True))
            continue
        base = stage_path.with_name(stage_path.name.replace(LABELLED_SUFFIX, ""))
        present = anomaly_release.present_subtrees(base, document) if base.is_file() else None
        overlay = anomaly_release.check_overlay(stage_path, document, present)
        detail = [f"missing {m}" for m in overlay["missing"]] + [f"wrong {w}" for w in overlay["wrong"]] + [f"stray {s}" for s in overlay["stray"]]
        rows.append(row(f"labelled_stage[{stage_path.name}]", "every composed damage subtree carries its truth labels and no other prim does", f"{overlay['labeled']}/{overlay['expected']} labelled, {len(overlay['stray'])} stray", "all, 0 stray", overlay["status"] == "PASS", detail))
    return {"check": CHECK, "scene": str(scene_dir), "passed": gaterows.passed(rows), "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", type=Path, action="append", required=True, help="a published anomaly scene directory; repeat for several")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-fail", action="store_true", help="write the report and exit 0 even when a scene fails, for a dry run")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    print(f"[FAULT TRUTH start] scenes={len(args.scene)} labels={','.join(LABEL_ATTRIBUTES)} truth_field={'.'.join(anomaly_scene.TRUTH_FIELD)}", flush=True)
    scenes = []
    for index, scene_dir in enumerate(args.scene, 1):
        result = check_scene(scene_dir)
        scenes.append(result)
        failed = [r["check"] for r in result["rows"] if r["status"] == "FAIL"]
        print(f"[FAULT TRUTH {'pass' if result['passed'] else 'FAIL'}] {index}/{len(args.scene)} scene={scene_dir.name} rows={len(result['rows'])} failed={failed or 'none'} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    report = {"check": CHECK, "green": bool(scenes) and all(s["passed"] for s in scenes), "scenes_total": len(scenes), "scenes_passing": sum(1 for s in scenes if s["passed"]), "scenes": scenes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(f"[FAULT TRUTH done] status={'MEASURED' if report['green'] else 'FAILED'} green={report['green']} scenes={report['scenes_passing']}/{report['scenes_total']} out={args.out} elapsed_s={time.perf_counter() - started:,.1f}", flush=True)
    return 0 if report["green"] or args.allow_fail else 1


if __name__ == "__main__":
    sys.exit(main())
