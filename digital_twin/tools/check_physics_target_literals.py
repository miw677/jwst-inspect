"""Fail when a physics module names a target, a target component, a material or a source fact by literal; such values belong in the per-target damage profile, so the list this prints is the rewiring to-do list."""

import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
# the physics module families of the target-swap contract (plan section 6b)
MODULE_GLOBS = tuple(os.environ.get("DT_LITERAL_MODULE_GLOBS", "sph_*.py,pd_*.py,thermal*.py,leak*.py,mli*.py,impact_env*.py,inspector_faults*.py").split(","))
KINDS = tuple(os.environ.get("DT_LITERAL_KINDS", "target,component,material,source").split(","))
# words of a display name that name no particular target
# string literals with these prefixes are environment paths whose names happen to carry a project word, not target content
ALLOW_PREFIXES = tuple(p for p in os.environ.get("DT_LITERAL_ALLOW_PREFIXES", "/data/shared/env/").split(",") if p)
# a knob in this list may carry a target id as its documented inline default, os.environ.get(KNOB, "<default>")
ALLOW_KNOBS = set(k for k in os.environ.get("DT_LITERAL_ALLOW_KNOBS", "DT_TARGET").split(",") if k)
# the inspector is not a target: keys that subscript its own engineering sheet (core.engineering["propulsion"]) name inspector subsystems, so they pass only in these modules, only as that subscript, only for these keys
INSPECTOR_SHEET_MODULES = tuple(g for g in os.environ.get("DT_LITERAL_INSPECTOR_SHEET_MODULES", "inspector_faults*.py").split(",") if g)
INSPECTOR_SHEET_ATTR = os.environ.get("DT_LITERAL_INSPECTOR_SHEET_ATTR", "engineering")
INSPECTOR_SHEET_KEYS = set(k for k in os.environ.get("DT_LITERAL_INSPECTOR_SHEET_KEYS", "propulsion").split(",") if k)
GENERIC_WORDS = set(os.environ.get("DT_LITERAL_GENERIC_WORDS", "space,telescope,observatory,the,of,nancy,grace,james").split(","))


def vocabulary(root: Path) -> dict[str, set[str]]:
    """Target names, component class ids, material ids and source ids read from the package configuration, never typed here."""
    targets, components, materials, sources = set(), set(), set(), set()
    for target_dir in sorted((root / "config/targets").iterdir()):
        target_yaml = target_dir / "target.yaml"
        if not target_yaml.exists():
            continue
        knobs = yaml.safe_load(target_yaml.read_text())["knobs"]
        targets.add(knobs["TARGET_ID"]["value"].lower())
        targets |= {w.lower() for w in re.findall(r"[A-Za-z]+", knobs.get("TARGET_DISPLAY_NAME", {}).get("value", "")) if w.lower() not in GENERIC_WORDS}
        taxonomy = yaml.safe_load((root / knobs["TAXONOMY"]["value"]).read_text())
        for cls, spec in taxonomy.get("classes", {}).items():
            if spec.get("subtree") != "residual":
                components.add(cls)
                components.add(spec.get("subtree", cls))
        profile = target_dir / "damage_profile.yaml"
        if profile.exists():
            doc = yaml.safe_load(profile.read_text())
            materials |= set(doc.get("catalogs", {}).get("materials", {}).get("missing", []))
            stack = [doc]
            while stack:
                node = stack.pop()
                if isinstance(node, dict):
                    if isinstance(node.get("material"), str):
                        materials.add(node["material"])
                    stack.extend(node.values())
                elif isinstance(node, list):
                    stack.extend(node)
    for catalog in sorted((root / "config/damage").glob("*.yaml")):
        doc = yaml.safe_load(catalog.read_text()) or {}
        sources |= {s["id"] for s in doc.get("sources", [])}
        materials |= {m["id"] for m in doc.get("lasl_materials", [])}
    return {"target": targets, "component": components, "material": materials, "source": sources}


def knob_defaults(tree: ast.AST) -> dict[int, str]:
    """String defaults of os.environ.get calls on the allowed knobs, by node id, with the knob each belongs to."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" and len(node.args) == 2 \
                and isinstance(node.args[0], ast.Constant) and node.args[0].value in ALLOW_KNOBS and isinstance(node.args[1], ast.Constant):
            out[id(node.args[1])] = node.args[0].value
    return out


def inspector_sheet_keys(tree: ast.AST) -> set[int]:
    """Node ids of allowed string keys that subscript the inspector engineering sheet attribute directly."""
    return {id(node.slice) for node in ast.walk(tree) if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == INSPECTOR_SHEET_ATTR
            and isinstance(node.slice, ast.Constant) and node.slice.value in INSPECTOR_SHEET_KEYS}


def string_literals(tree: ast.AST, sheet_keys: bool = False):
    """String constants of a module with their line, the allowed knob whose default each is, and whether each is an allowed inspector sheet key, docstrings excepted."""
    defaults = knob_defaults(tree)
    sheet = inspector_sheet_keys(tree) if sheet_keys else set()
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            docstrings.add(id(node.body[0].value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            yield node.lineno, node.value, defaults.get(id(node)), id(node) in sheet


def hits(text: str, vocab: dict[str, set[str]]) -> list[tuple[str, str]]:
    """Vocabulary entries a string literal names: whole word tokens for ids, and target names also inside underscore-joined identifiers."""
    tokens = set(re.findall(r"[A-Za-z0-9_]+", text))
    parts = {p.lower() for t in tokens for p in t.split("_") if p}
    found = []
    for kind in KINDS:
        for word in sorted(vocab[kind]):
            if kind == "target":
                if word in parts:
                    found.append((kind, word))
            elif word in tokens:
                found.append((kind, word))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", default=str(PACKAGE))
    parser.add_argument("--out", default=os.environ.get("DT_LITERAL_OUT", ""), help="optional JSON report path")
    args = parser.parse_args()
    root = Path(args.package_root)
    vocab = vocabulary(root)
    modules = sorted({p for g in MODULE_GLOBS for p in (root / "src/dtlib").glob(g)})
    print(f"[literals] scanning {len(modules)} physics modules {[m.name for m in modules]} for {', '.join(f'{len(vocab[k])} {k}' for k in KINDS)} literals", flush=True)
    violations, allowed = [], []
    for module in modules:
        tree = ast.parse(module.read_text(), filename=str(module))
        is_inspector = any(module.match(g) for g in INSPECTOR_SHEET_MODULES)
        for line, text, knob, sheet_key in sorted(string_literals(tree, is_inspector), key=lambda r: (r[0], r[1])):
            if text.startswith(ALLOW_PREFIXES):
                allowed.extend({"module": module.name, "line": line, "string": text, "reason": "environment path (prefix in DT_LITERAL_ALLOW_PREFIXES)"} for _ in hits(text, vocab)[:1])
                continue
            if sheet_key:
                allowed.extend({"module": module.name, "line": line, "string": text, "reason": f"inspector {INSPECTOR_SHEET_ATTR} sheet key (DT_LITERAL_INSPECTOR_SHEET_KEYS)"} for _ in hits(text, vocab)[:1])
                continue
            if knob:
                allowed.extend({"module": module.name, "line": line, "string": text, "reason": f"inline default of knob {knob} (DT_LITERAL_ALLOW_KNOBS)"} for _ in hits(text, vocab)[:1])
                continue
            for kind, word in hits(text, vocab):
                violations.append({"module": module.name, "line": line, "kind": kind, "literal": word, "string": text[:120]})
    for v in violations:
        print(f"[literals] {v['module']}:{v['line']} {v['kind']} '{v['literal']}' in {v['string']!r}", flush=True)
    by_module = {}
    for v in violations:
        by_module.setdefault(v["module"], {}).setdefault(v["kind"], 0)
        by_module[v["module"]][v["kind"]] += 1
    for a in allowed:
        print(f"[literals] allowed {a['module']}:{a['line']} {a['string']!r}: {a['reason']}", flush=True)
    print(f"[literals done] violations={len(violations)} allowed={len(allowed)} by_module={by_module} clean={[m.name for m in modules if m.name not in by_module]}", flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"modules": [m.name for m in modules], "vocabulary_sizes": {k: len(v) for k, v in vocab.items()}, "violations": violations, "allowed": allowed, "by_module": by_module}, indent=2))
    sys.exit(1 if violations else 0)


if __name__ == "__main__":
    main()
