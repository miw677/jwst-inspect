#!/usr/bin/env python3
"""Prove an editing pass touched only prose, and lint the prose it produced.

The equality half compares the current notebook against a pre-edit baseline and refuses any change
outside comments, docstrings and markdown bodies: cell structure, per-cell executable content (the
same normalization the notebook's own step checkpoints key on), stored outputs, markdown headings and
anchors. The lint half scores the prose that is there now, so a cleanup pass can see what is left.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

P1 = Path(__file__).resolve().parents[2]
NB_PATH = P1 / "phase1_weeks1_2.ipynb"

COMMENT_LINE_MAX = 120
DOCSTRING_MAX = 120
COMMENT_BLOCK_MAX = 3
EM_DASH = "\u2014"
EN_DASH = "\u2013"
BLOCK_STARTS = ("-", "*", "+", "#", ">", "|", "<", "```", "~~~", "1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.")

# Comment strings the test suite uses as block delimiters or cell markers; they must survive byte-identical.
PROTECTED_COMMENTS = (
    "# The graph is the authority.",
    "# One authoritative result object",
    "# Load both Horizons ephemeris files into GPU dataframes",
    "# Determinism pair.",
    "# Silhouette of the written frame",
    "# Steady state:",
    "# Hero-camera frustum",
    "# The samples-per-pixel benchmark",
    "# The two acceptance rows",
    "# Isaac Sim 6.0 deprecates",
    "#<<<SWEEP_RENDER_SETTINGS>>>",
    "#<<<SWEEP_QUALITY_PRODUCT>>>",
    "#<<<SWEEP_STAGE_SETUP>>>",
)


def load(path):
    return json.loads(Path(path).read_text())["cells"]


def joined(cell):
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else source


def body(source):
    """One cell's source with its leading cell-magic line removed, which is how the tests read it."""
    if source.lstrip().startswith("%%"):
        return source.split("\n", 1)[1] if "\n" in source else ""
    return source


def executable_content(source):
    """The code in a cell with comments, formatting and docstrings removed."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        first = node.body[0] if node.body else None
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def real_comments(source):
    """Line number and text of every comment token, so text inside embedded script literals is excluded."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []
    return [(token.start[0], token.line.rstrip("\n"), token.string) for token in tokens if token.type == tokenize.COMMENT]


def structure_lines(source):
    """The heading lines and anchors of one markdown cell, which the contents list and tests index."""
    return [line.rstrip() for line in source.split("\n")
            if re.match(r"\s*#{1,6}\s", line) or "<a id=" in line]


def equality_problems(base_cells, now_cells):
    problems = []
    if len(base_cells) != len(now_cells):
        return [f"cell count changed: {len(base_cells)} to {len(now_cells)}"]
    for index, (was, now) in enumerate(zip(base_cells, now_cells)):
        if was["cell_type"] != now["cell_type"]:
            problems.append(f"cell {index}: type changed from {was['cell_type']} to {now['cell_type']}")
            continue
        if now["cell_type"] != "code":
            if structure_lines(joined(was)) != structure_lines(joined(now)):
                problems.append(f"cell {index}: a markdown heading or anchor changed, which the contents list indexes")
            continue
        if json.dumps(was.get("outputs", []), sort_keys=True) != json.dumps(now.get("outputs", []), sort_keys=True):
            problems.append(f"cell {index}: stored outputs changed")
        if was.get("execution_count") != now.get("execution_count"):
            problems.append(f"cell {index}: execution_count changed")
        was_head = joined(was).split("\n", 1)[0] if joined(was).lstrip().startswith("%%") else None
        now_head = joined(now).split("\n", 1)[0] if joined(now).lstrip().startswith("%%") else None
        if was_head != now_head:
            problems.append(f"cell {index}: the cell-magic line changed, which keys the step: {was_head!r} to {now_head!r}")
        try:
            if executable_content(body(joined(was))) != executable_content(body(joined(now))):
                problems.append(f"cell {index}: EXECUTABLE CONTENT CHANGED, so this is not a prose-only edit")
        except SyntaxError as failure:
            problems.append(f"cell {index}: does not parse after the edit: {failure}")
    now_text = "\n\n".join(joined(cell) for cell in now_cells)
    for marker in PROTECTED_COMMENTS:
        was_in = [index for index, cell in enumerate(base_cells) if marker in joined(cell)]
        now_in = [index for index, cell in enumerate(now_cells) if marker in joined(cell)]
        if was_in != now_in:
            problems.append(f"protected marker {marker!r} was in cells {was_in} and is now in {now_in}; "
                            f"the tests locate blocks by it")
    for retired in ("negative control", "synthetic defect", "crossover study"):
        if retired in now_text.lower() and "no " + retired not in now_text.lower() and "retired" not in now_text.lower():
            problems.append(f"retired term {retired!r} may have lost its license; run tests/test_document_lint.py")
    return problems


def lint_cell(index, kind, source):
    problems = []
    if kind == "markdown":
        lines = source.split("\n")
        fenced = False
        for position, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("```"):
                fenced = not fenced
                continue
            if fenced or not stripped:
                continue
            if EM_DASH in line or EN_DASH in line:
                problems.append(f"cell {index} line {position + 1}: em or en dash")
            if " -- " in line:
                problems.append(f"cell {index} line {position + 1}: double hyphen used as punctuation")
            if "\t" in line:
                problems.append(f"cell {index} line {position + 1}: tab character")
            if stripped in ("---", "***", "___"):
                problems.append(f"cell {index} line {position + 1}: horizontal rule used as a section break")
            previous = lines[position - 1].strip() if position else ""
            if previous and not previous.startswith("```") and not stripped.startswith(BLOCK_STARTS):
                problems.append(f"cell {index} line {position + 1}: paragraph continues across a line break: {stripped[:60]!r}")
        return problems

    code = body(source)
    run = 0
    for _, line, text in real_comments(code):
        if len(line.rstrip()) > COMMENT_LINE_MAX:
            problems.append(f"cell {index}: comment line of {len(line.rstrip())} characters: {text[:60]!r}")
        if EM_DASH in text or EN_DASH in text:
            problems.append(f"cell {index}: em or en dash in a comment: {text[:60]!r}")
        if " -- " in text:
            problems.append(f"cell {index}: double hyphen in a comment: {text[:60]!r}")
    # Only standalone comment lines form a block. A run of trailing comments on consecutive imports is not one,
    # and a bare `#` line is a paragraph break rather than a line of prose.
    numbers = [number for number, line, text in real_comments(code)
               if line.lstrip().startswith("#") and text.strip() != "#"]
    for position, number in enumerate(numbers):
        run = run + 1 if position and number == numbers[position - 1] + 1 else 1
        if run == COMMENT_BLOCK_MAX + 1:
            problems.append(f"cell {index}: comment block longer than {COMMENT_BLOCK_MAX} lines at line {number - COMMENT_BLOCK_MAX}")
    if code.strip() and not re.match(r"\s*#", code):
        problems.append(f"cell {index}: opens with no lead comment")
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return problems
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        text = ast.get_docstring(node, clean=False)
        if text is None:
            continue
        if "\n" in text.strip():
            problems.append(f"cell {index}: docstring of {node.name} spans {len(text.strip().split(chr(10)))} lines")
        elif len(text.strip()) > DOCSTRING_MAX:
            problems.append(f"cell {index}: docstring of {node.name} is {len(text.strip())} characters")
    return problems


def counts(cells):
    comment_lines = docstring_lines = wrapped = 0
    for cell in cells:
        source = joined(cell)
        if cell["cell_type"] == "code":
            code = body(source)
            comment_lines += len(real_comments(code))
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    text = ast.get_docstring(node, clean=False)
                    if text:
                        docstring_lines += len(text.strip().split("\n"))
        else:
            lines = source.split("\n")
            for position, line in enumerate(lines):
                if position and line.strip() and lines[position - 1].strip() and not line.strip().startswith(BLOCK_STARTS):
                    wrapped += 1
    return comment_lines, docstring_lines, wrapped


def main():
    parser = argparse.ArgumentParser(description="prove a notebook edit was prose only, then lint the prose")
    parser.add_argument("--baseline", default=None, help="pre-edit notebook (default: newest backup/*.pre_prose_*.ipynb)")
    parser.add_argument("--notebook", default=str(NB_PATH))
    parser.add_argument("--cells", default=None, help="limit the lint to a cell range, for example 121-138")
    parser.add_argument("--lint-only", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="print counts and verdicts without the per-problem list")
    args = parser.parse_args()

    now_cells = load(args.notebook)
    failures = 0

    if not args.lint_only:
        baseline = args.baseline
        if baseline is None:
            candidates = sorted((P1 / "backup").glob("phase1_weeks1_2.pre_prose_*.ipynb"))
            assert candidates, "no backup/phase1_weeks1_2.pre_prose_*.ipynb baseline exists; take one before editing"
            baseline = candidates[-1]
        problems = equality_problems(load(baseline), now_cells)
        print(f"equality against {Path(baseline).name}: {len(problems)} problem(s) over {len(now_cells)} cells")
        for problem in problems:
            print(f"  {problem}")
        failures += len(problems)

    low, high = 0, len(now_cells)
    if args.cells:
        low, high = (int(part) for part in args.cells.split("-"))
        high += 1
    lint = []
    for index, cell in enumerate(now_cells):
        if low <= index < high:
            lint += lint_cell(index, cell["cell_type"], joined(cell))
    comment_lines, docstring_lines, wrapped = counts(now_cells)
    print(f"prose lint over cells {low} to {high - 1}: {len(lint)} problem(s)")
    if not args.quiet:
        for problem in lint:
            print(f"  {problem}")
    print(f"notebook prose now: {comment_lines} comment line(s), {docstring_lines} docstring line(s), "
          f"{wrapped} wrapped markdown line(s)")
    print("VERDICT: prose-only edit" if failures == 0 else f"VERDICT: {failures} equality problem(s), NOT prose-only")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
