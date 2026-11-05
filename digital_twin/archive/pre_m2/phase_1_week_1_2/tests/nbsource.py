"""Load pieces of phase1_weeks1_2.ipynb so the tests exercise the notebook's own code.

The notebook is the deliverable, so a test suite that re-implements its mathematics tests the
re-implementation. Everything here pulls the real source out of the real file: a named top-level
function by abstract syntax tree, a knob's default value from its `knob(...)` call, the block of a
cell between two markers. Each function is executed in a namespace the test supplies, so a helper
that reads module-level globals (a grid, a knob, a calibration) is tested against explicit values
rather than against whatever a full run happened to leave behind.
"""
from __future__ import annotations

import ast
import json
from functools import lru_cache
from pathlib import Path

P1_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = P1_ROOT / "phase1_weeks1_2.ipynb"


@lru_cache(maxsize=1)
def cells():
    """Every cell of the notebook as (index, cell_type, source), with cell-magic lines stripped from code."""
    raw = json.loads(NB_PATH.read_text())["cells"]
    out = []
    for i, cell in enumerate(raw):
        source = cell["source"]
        source = "".join(source) if isinstance(source, list) else source
        if cell["cell_type"] == "code" and source.lstrip().startswith("%%"):
            source = source.split("\n", 1)[1] if "\n" in source else ""
        out.append((i, cell["cell_type"], source))
    return tuple(out)


def code_cells():
    return tuple((i, src) for i, kind, src in cells() if kind == "code")


def markdown_cells():
    return tuple((i, src) for i, kind, src in cells() if kind == "markdown")


def notebook_text():
    """Every cell joined by blank lines, which is the form the notebook's own document linter reads."""
    return "\n\n".join(src for _, _, src in cells())


@lru_cache(maxsize=None)
def function_source(name):
    """The source of the single top-level `def name(...)` in the notebook, with the cell it came from."""
    found = []
    for index, source in code_cells():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                found.append((index, ast.get_source_segment(source, node)))
    assert len(found) == 1, f"expected exactly one top-level definition of {name}, found {len(found)} in cells {[i for i, _ in found]}"
    return found[0]


def load_function(name, env=None):
    """Compile the notebook's definition of `name` in a namespace seeded with `env` and return the function."""
    _, source = function_source(name)
    namespace = dict(env or {})
    exec(compile(source, f"<notebook {name}>", "exec"), namespace)
    return namespace[name]


def load_functions(names, env=None):
    """Compile several notebook functions into one shared namespace, so helpers that call each other work."""
    namespace = dict(env or {})
    for name in names:
        _, source = function_source(name)
        exec(compile(source, f"<notebook {name}>", "exec"), namespace)
    return namespace


@lru_cache(maxsize=None)
def knob_call(name):
    """The `knob(...)` call node for one knob, so tests can read its ratified default and units."""
    for index, source in code_cells():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or getattr(node.func, "id", None) != "knob":
                continue
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == name:
                return index, node
    raise AssertionError(f"no knob named {name} is registered in the notebook")


def knob_default(name):
    """The literal default of one knob, or the source text of the expression when it is computed."""
    index, node = knob_call(name)
    default = node.args[1]
    try:
        return ast.literal_eval(default)
    except ValueError:
        return ast.unparse(default)


@lru_cache(maxsize=None)
def embedded_script(name):
    """The value of one embedded container script, from its single `NAME = r'''...'''` assignment.

    The scripts the notebook writes for in-container execution are string literals in its cells, so a test can
    read exactly the bytes a run would write and import them, rather than testing a copy that a previous run
    happened to leave in a run tree.
    """
    for index, source in code_cells():
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
                assert isinstance(node.value, ast.Constant) and isinstance(node.value.value, str), \
                    f"{name} in cell {index} is not a plain string literal, so its value depends on the run that renders it"
                return index, node.value.value
    raise AssertionError(f"no embedded script named {name} is assigned in the notebook")


def cell_containing(marker, kind="code"):
    """The index and source of the one cell holding `marker`."""
    hits = [(i, src) for i, cell_kind, src in cells() if cell_kind == kind and marker in src]
    assert len(hits) == 1, f"marker {marker[:60]!r} matches {len(hits)} {kind} cell(s), need exactly 1"
    return hits[0]


def block(marker, start, end=None):
    """The slice of one cell's source from `start` up to `end` (or the cell's end), for executable fragments."""
    _, source = cell_containing(marker)
    begin = source.index(start)
    stop = source.index(end, begin) if end else len(source)
    return source[begin:stop]
