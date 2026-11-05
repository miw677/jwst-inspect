#!/usr/bin/env python3
"""Derive the checkpoint contract from the notebook: for each `%%step_checkpoint` region, the names it binds that a
later cell reads. STEP_CKPT_PROVIDES has to hold exactly those names, because a resume restores that pickle and
nothing else; a name missing from it is a NameError on resume and a name too many is dead weight in the pickle.

Usage: ckpt_provides.py [notebook] [--check]
  no flag   print the derived dict, and the difference against the notebook's own STEP_CKPT_PROVIDES
  --check   exit non-zero when the notebook's dict is missing any derived name
"""
import ast
import builtins
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from check_order import CellScope

NB = Path(__file__).resolve().parents[2] / "phase1_weeks1_2.ipynb"
# Names restored by other machinery or deliberately recomputed on every attempt.
EXCLUDE = {"_", "__"}


def cell_bodies(cells):
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        step = None
        match = re.match(r"%%step_checkpoint (\w+)", source)
        if match:
            step = match.group(1)
        body = source.split("\n", 1)[1] if source.lstrip().startswith("%%") and "\n" in source else source
        yield index, step, body


def scope_of(body):
    scope = CellScope()
    for node in ast.parse(body).body:
        scope.visit(node)
    return scope


def derive(cells):
    """A region provides a name when a later cell reads it without binding it first, and no cell between the region
    and that reader rebinds it. Reading a name a cell also binds (a loop variable, a comprehension target, a figure
    handle) is not a dependency on the region, which is what keeps this from proposing `i` and `row`."""
    parsed = [(index, step, scope_of(body)) for index, step, body in cell_bodies(cells)]
    steps = {}
    for index, step, scope in parsed:
        if step:
            steps.setdefault(step, {"cells": [], "bound": set()})
            steps[step]["cells"].append(index)
            # No underscore exclusion. A leading underscore is this notebook's convention for a cell-local
            # temporary, and treating it as one here hid seven names that six regions bind and later cells read;
            # the first of them ended a resumed run with a NameError twelve steps past the region that built it.
            # What decides whether a name belongs in the contract is whether it crosses the boundary.
            steps[step]["bound"] |= set(scope.bound) - EXCLUDE
    derived = {}
    for step, entry in steps.items():
        last, region = max(entry["cells"]), set(entry["cells"])
        needed, rebound = set(), set()
        for index, _, scope in parsed:
            if index <= last or index in region:
                continue
            for name, _line in scope.read:
                if name in entry["bound"] and name not in scope.bound and name not in rebound:
                    needed.add(name)
            rebound |= scope.bound
        derived[step] = sorted(needed - set(dir(builtins)))
    return derived


def notebook_contract(cells):
    for index, _, body in cell_bodies(cells):
        if "STEP_CKPT_PROVIDES = {" not in body:
            continue
        for node in ast.walk(ast.parse(body)):
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "STEP_CKPT_PROVIDES":
                return index, ast.literal_eval(node.value)
    raise AssertionError("no STEP_CKPT_PROVIDES assignment found")


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    nb = Path(args[0]) if args else NB
    cells = json.loads(nb.read_text())["cells"]
    derived = derive(cells)
    _, current = notebook_contract(cells)
    missing_steps = sorted(set(derived) - set(current))
    problems = []
    for step in sorted(derived):
        missing = sorted(set(derived[step]) - set(current.get(step, [])))
        extra = sorted(set(current.get(step, [])) - set(derived[step]))
        if missing or extra or step in missing_steps:
            problems.append((step, missing, extra))
            print(f"{step}: {len(missing)} name(s) missing from the contract {missing}, {len(extra)} name(s) the analysis does not require {extra}")
    print(f"checkpoint contract: {len(derived)} guarded step(s), {sum(1 for _, m, _ in problems if m)} step(s) missing a downstream name")
    if "--print" in argv:
        print(json.dumps(derived, indent=4))
    if "--check" in argv:
        return 1 if any(m for _, m, _ in problems) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
